"""镜头纠正试用下的实际计时转身与带阻尼回线；无输入I/O。"""
import math
from collections import deque
from dataclasses import dataclass

from .brain import ALIGN, ANCHOR, CRUISE, FAILED, PIVOT, SKIP, Brain, BrainConfig
from .geometry import angle_diff, bearing
from .guidance import lookahead, project, pursuit_course, yaw_pixels


@dataclass
class SettledCourseConfig(BrainConfig):
    pivot_tap_scale: float = 1.
    settled_turn_enabled: bool = True
    course_damping_enabled: bool = True


def measured_arrow(t, st):
    values = (st.arrow_captured_at, st.arrow_heading, st.arrow_sigma)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        return None
    stamp, heading, sigma = values
    return (stamp, heading, sigma) if 0 <= t-stamp <= .4 and 0 < sigma <= 8. else None


class SettledCourseBrain(Brain):
    def __init__(self, *args, **kwargs):
        self._motion_epoch = -1
        self._motion_pressed = self._motion_released = None
        self._motion_confirmed = False
        self._brake_completed = None
        self._motion_cutoff = kwargs.get('now', 0.)
        super().__init__(*args, **kwargs)

    def _reset_point(self, t, *, keep_stalls=False):
        self._measured_turn = None
        self._launch = None
        self._damping_rows = deque(maxlen=16)
        self._damping_leg = None
        self._line_captured = False
        self._damping_weight = 0.
        self._last_damping_event = -math.inf
        self._motion_cutoff = t
        super()._reset_point(t, keep_stalls=keep_stalls)

    def observe_motion(self, *, epoch, pressed_at, ended_at=None, released_at=None,
                       release_confirmed=False, interrupted=False):
        if (type(epoch) is not int or epoch < self._motion_epoch or isinstance(pressed_at, bool)
                or not isinstance(pressed_at, (int, float)) or not math.isfinite(pressed_at)
                or pressed_at < self._motion_cutoff):
            return
        if interrupted:
            self._measured_turn = None
            self._motion_cutoff = max(pressed_at, ended_at or pressed_at)
            return
        if epoch > self._motion_epoch:
            self._motion_epoch = epoch
            self._motion_pressed = float(pressed_at)
            self._motion_released = None
            self._motion_confirmed = False
            self._brake_completed = None
        if ended_at is not None and release_confirmed and released_at is not None:
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (ended_at, released_at)) and pressed_at <= ended_at <= released_at:
                self._motion_released = float(released_at)
                self._motion_confirmed = True

    def on_brake_completed(self, t):
        self._brake_completed = float(t)

    def pending_brake(self, t):
        """仅当前转身已确认松W、未完成刹车且原等待期限内可重试。"""
        turn = self._measured_turn
        pulse = turn['pulse'] if turn is not None else None
        if self.phase != PIVOT or pulse is None or pulse['release_requested'] is None:
            return False
        requested = pulse['release_requested']
        return (pulse['epoch'] == self._motion_epoch and self._motion_confirmed
                and self._motion_released is not None and self._motion_released >= requested
                and (self._brake_completed is None or self._brake_completed < requested)
                and 0 <= t-requested < self.cfg.stop_timeout_s
                and t-turn['started'] < self.cfg.pivot_max_s+self.cfg.stop_timeout_s)

    def safety_target(self):
        return None

    def _needs_pivot(self, st):
        if not self.cfg.settled_turn_enabled:
            return super()._needs_pivot(st)
        arrow = measured_arrow(st.t, st)
        if not (self.cfg.pivot_enabled and self.cfg.brake_enabled) or arrow is None:
            return super()._needs_pivot(st)
        gap = abs(angle_diff(st.camera_yaw, arrow[1]))
        return gap > self.cfg.pivot_exit_gap_deg and gap/max(st.turn_rate,1.) >= self.cfg.pivot_min_turn_s

    def _align(self, t, st, fixes, wp, dist, dt, cmd):
        if self.cfg.settled_turn_enabled:
            self._pivot_done=False
        super()._align(t, st, fixes, wp, dist, dt, cmd)
        if self.cfg.settled_turn_enabled and self.phase == PIVOT and self._measured_turn is None:
            self._measured_turn = dict(started=t, taps=0, pulse=None, pause_at=None,
                                       aligned_at=None, goal=st.camera_yaw, ready=[])
            self.events.append(dict(event='settled_turn_start', at=t, cursor=self.cursor,
                                    tap_seconds=.35*self.cfg.pivot_tap_scale))

    def _turn_end(self, t, reason, *, reached=False):
        turn = self._measured_turn
        if turn is None:
            return
        self.events.append(dict(event='settled_turn_end', at=t, cursor=self.cursor,
                                reason=reason, reached=reached, taps=turn['taps'],
                                seconds=t-turn['started']))
        self._measured_turn = self._pivot = None
        if not reached:
            self._force_brake = True
            self._stall(t, reason)
            if self.phase not in (SKIP, FAILED):
                self._begin_stop(t, after=ANCHOR, reason=reason)

    def _launch_after_turn(self, t, st, dist, cmd, reason, *, reached=False):
        turn=self._measured_turn
        arrow=measured_arrow(t,st)
        if arrow is None:
            self._turn_end(t,'settled_launch_arrow_unavailable')
            return
        desired=pursuit_course(self.g,st.position,*self.leg(),st.speed)
        if abs(angle_diff(desired,arrow[1]))>120.:
            self._turn_end(t,'settled_launch_gap_too_large')
            return
        self.events.append(dict(event='settled_turn_end',at=t,cursor=self.cursor,reason=reason,
                                reached=reached,taps=turn['taps'],seconds=t-turn['started']))
        self._launch=dict(started=t,course=st.camera_yaw,ready=[],origin=st.position,
                          held_at=self._motion_pressed if st.holding else None)
        self._measured_turn=self._pivot=None
        self._set(CRUISE,t)
        self._course=st.camera_yaw
        self._progress=(self._held_total,dist)
        cmd.hold=True
        self.events.append(dict(event='settled_launch_start',at=t,cursor=self.cursor,
                                reason=reason,raw_gap=angle_diff(desired,arrow[1])))

    def _pivot_tick(self, t, st, fixes, wp, dist, dt, cmd):
        turn = self._measured_turn
        if turn is None:
            return super()._pivot_tick(t, st, fixes, wp, dist, dt, cmd)
        if t-turn['started'] >= self.cfg.pivot_max_s:
            if turn['pulse'] is None:
                pause_done = turn['pause_at'] is None or t-turn['pause_at'] >= self.cfg.pivot_pause_s
                if not st.holding and st.speed <= self.cfg.stop_speed_m*self.cfg.units and pause_done:
                    self._launch_after_turn(t,st,dist,cmd,'tap_budget_exhausted')
                elif t-turn['started'] >= self.cfg.pivot_max_s+self.cfg.stop_timeout_s:
                    self._turn_end(t,'settled_stop_unconfirmed')
                return
            pulse=turn['pulse']
            if pulse['epoch'] is None:
                self._turn_end(t,'settled_hold_unconfirmed')
                return
            if pulse['release_requested'] is None:
                pulse['release_requested']=t
                self._force_brake=True
                return
            if t-turn['started'] >= self.cfg.pivot_max_s+self.cfg.stop_timeout_s:
                self._turn_end(t,'settled_turn_timeout')
                return
        pulse = turn['pulse']
        if pulse is not None:
            if pulse['epoch'] is None:
                if self._motion_epoch > pulse['previous_epoch'] and self._motion_pressed >= pulse['requested']:
                    pulse['epoch'], pulse['pressed'] = self._motion_epoch, self._motion_pressed
                    self.events.append(dict(event='settled_tap_started', at=t, cursor=self.cursor,
                                            epoch=pulse['epoch'], pressed_at=pulse['pressed'],
                                            requested_at=pulse['requested'], seconds=.35*self.cfg.pivot_tap_scale))
                elif t-pulse['requested'] > .6:
                    self._turn_end(t, 'settled_hold_unconfirmed')
                    return
                else:
                    cmd.hold = True
                    return
            if pulse['release_requested'] is None:
                if self._motion_released is not None or not st.holding:
                    self._turn_end(t, 'settled_hold_interrupted')
                    return
                arrow=measured_arrow(t,st)
                desired=pursuit_course(self.g,st.position,*self.leg(),st.speed)
                rows=turn['ready']
                rows[:]=[r for r in rows if t-r[0]<=.4 and r[0]>=pulse['pressed']+.15]
                if arrow and arrow[0]>=pulse['pressed']+.15 and abs(angle_diff(desired,arrow[1]))<=self.cfg.pivot_exit_gap_deg:
                    if not rows or arrow[0]>rows[-1][0]:rows.append(arrow)
                else:rows.clear()
                if t-pulse['pressed'] < .35*self.cfg.pivot_tap_scale:
                    cmd.hold = True
                    return
                if len(rows)>=2 and rows[-1][0]-rows[0][0]>=.1:
                    self._launch_after_turn(t,st,dist,cmd,'measured_while_held',reached=True)
                    return
                pulse['release_requested'] = t
                self._force_brake = True
                return
            if (self._motion_epoch == pulse['epoch'] and self._motion_confirmed
                    and self._motion_released is not None and self._brake_completed is not None
                    and self._brake_completed >= pulse['release_requested']):
                turn['pause_at'] = max(self._motion_released, self._brake_completed)
                turn['pulse'] = None
                turn['ready'].clear()
                self.events.append(dict(event='settled_tap_released', at=t, cursor=self.cursor,
                                        epoch=pulse['epoch'], held_seconds=self._motion_released-pulse['pressed'],
                                        released_at=self._motion_released, brake_completed_at=self._brake_completed))
            elif self.pending_brake(t):
                self._force_brake = True
            elif t-pulse['release_requested'] > self.cfg.stop_timeout_s:
                self._turn_end(t, 'settled_release_unconfirmed')
            return
        if turn['pause_at'] is not None and t-turn['pause_at'] < self.cfg.pivot_pause_s:
            return
        if st.holding or st.speed > self.cfg.stop_speed_m*self.cfg.units:
            return
        desired = pursuit_course(self.g, st.position, *self.leg(), 0.)
        if abs(angle_diff(desired,turn['goal'])) > self.cfg.align_tolerance_deg:
            turn['goal'] = desired
            turn['ready'].clear()
            turn['aligned_at'] = None
        if abs(angle_diff(desired, st.camera_yaw)) > self.cfg.align_tolerance_deg:
            cmd.yaw_pixels = yaw_pixels(desired, st.camera_yaw, st.pixels_per_degree,
                                        max_pixels=self.cfg.align_max_pixels, deadband_deg=.5)
            turn['ready'].clear()
            turn['aligned_at'] = None
            return
        if turn['aligned_at'] is None:
            turn['aligned_at'] = t
        if t-turn['aligned_at'] < self.cfg.align_settle_s:
            return
        arrow = measured_arrow(t, st)
        if arrow is None:
            return
        gap = abs(angle_diff(desired, arrow[1]))
        rows = turn['ready']
        cutoff = max(turn['aligned_at'], turn['pause_at'] or turn['started'])
        rows[:] = [r for r in rows if r[0] >= cutoff and t-r[0] <= .4]
        if gap <= self.cfg.pivot_exit_gap_deg:
            if arrow[0] >= cutoff and (not rows or arrow[0] > rows[-1][0]):
                rows.append(arrow)
            if len(rows)>=2 and rows[-1][0]-rows[0][0] >= .1:
                self._launch_after_turn(t,st,dist,cmd,'measured_direction_ready',reached=True)
            return
        rows.clear()
        if turn['taps'] >= self.cfg.pivot_max_taps:
            self._turn_end(t, 'settled_tap_limit')
            return
        turn['taps'] += 1
        turn['pulse'] = dict(requested=t, previous_epoch=self._motion_epoch, epoch=None,
                             pressed=None, release_requested=None)
        cmd.hold = True

    def _record_fixes(self, t, st, fixes):
        if self._damping_leg != self.cursor:
            self._damping_rows.clear()
            self._damping_leg = self.cursor
            self._damping_weight = 0.
            self._line_captured = False
        latest = self._damping_rows[-1]['captured_at'] if self._damping_rows else -math.inf
        fresh = sorted((r for r in fixes if r['source']=='sift' and r['captured_at']>latest
                        and r['captured_at']>=self._cursor_at and 0<=t-r['captured_at']<=1.2),
                       key=lambda r:r['captured_at'])
        for row in fresh:
            if self._damping_rows and row['captured_at']<=self._damping_rows[-1]['captured_at']:
                continue
            self._damping_rows.append(row)
        while self._damping_rows and t-self._damping_rows[0]['captured_at']>1.2:
            self._damping_rows.popleft()

    def _damped_course(self, t, st, a, b, desired):
        arrow = measured_arrow(t, st)
        rows = list(self._damping_rows)
        if (not self.cfg.course_damping_enabled or self._switched or arrow is None or len(rows)<3
                or t-rows[-1]['captured_at']>.4 or rows[-1]['captured_at']-rows[0]['captured_at']<.5
                or st.speed<2.*self.cfg.units):
            return desired, False
        length = math.dist(a,b)
        if length<1e-6:
            return desired, False
        ux,uy = (b[0]-a[0])/length,(b[1]-a[1])/length
        heading = bearing(ux,uy)
        if abs(angle_diff(arrow[1],heading)) > 65.:
            return desired, False
        fraction,_,_=project(st.position,a,b)
        if (1.-fraction)*length <= max(self.target.radius,lookahead(self.g,st.speed)):
            return desired, False
        sigma = max(r['sigma'] for r in rows)
        if sigma>3.*self.cfg.units:
            return desired, False
        for first,second in zip(rows,rows[1:]):
            elapsed=second['captured_at']-first['captured_at']
            if elapsed<=0 or math.dist(first['position'],second['position'])>1.5*self.cfg.cruise_speed*elapsed+2.*self.cfg.units:
                return desired, False
        times=[r['captured_at'] for r in rows]
        values=[-(r['position'][0]-a[0])*uy+(r['position'][1]-a[1])*ux for r in rows]
        mt=sum(times)/len(times);me=sum(values)/len(values)
        denom=sum((x-mt)**2 for x in times)
        lateral=sum((x-mt)*(y-me) for x,y in zip(times,values))/denom
        residual=max(abs(y-me-lateral*(x-mt)) for x,y in zip(times,values))
        if residual>max(self.cfg.units,2.*sigma) or abs(lateral)>1.2*self.cfg.cruise_speed:
            return desired, False
        expected=st.speed*math.sin(math.radians(angle_diff(arrow[1],heading)))
        if lateral*expected < 0 or abs(lateral-expected)>max(2.*self.cfg.units,.4*st.speed):
            return desired, False
        error=-(st.position[0]-a[0])*uy+(st.position[1]-a[1])*ux
        # 阻尼只提前撤回正在回线的横向修正；不逆转目标或妨碍原有转弯。
        look=lookahead(self.g,st.speed)
        band=min(1.5*self.cfg.units,max(.5*self.cfg.units,st.position_sigma))
        if self._line_captured and abs(error)>1.5*band:
            self._line_captured=False
        if abs(error)<=band and abs(lateral)<=.6*self.cfg.units:
            self._line_captured=True
        corrected=error
        if error*lateral<0 and abs(lateral)>=1.5*self.cfg.units:
            # 只处理临近越线的快速横移，普通渐近回线沿用原制导。
            crossing=abs(error/lateral)
            if crossing<=self.g.lookahead_k:
                horizon=min(.9,self.g.latency_s+.5*abs(angle_diff(arrow[1],heading))/max(st.turn_rate,20.))
                predicted=error+lateral*horizon
                corrected=math.copysign(max(0.,abs(predicted)),error) if predicted*error>0 else 0.
        if self._line_captured:
            corrected=0.
        course=(heading-math.degrees(math.atan2(corrected,look)))%360.
        return course, True

    def _cruise(self,t,st,fixes,wp,dist,dt,cmd):
        launch=self._launch
        if launch is not None:
            if st.holding:
                if launch['held_at'] is None:
                    launch['held_at']=t-st.hold_seconds
            elif launch['held_at'] is not None:
                self._launch_abort(t,'launch_hold_interrupted')
                return
            arrow=measured_arrow(t,st)
            if arrow is None or self._lost(t,st):
                self._launch_abort(t,'launch_observation_unavailable')
                return
            a,b=self.leg()
            fraction,q,length=project(st.position,a,b)
            deviation=math.dist(st.position,q)/self.cfg.units
            if deviation>max(12.,launch.get('initial_cross',deviation)+3.):
                self._launch_abort(t,'launch_corridor_limit')
                return
            launch.setdefault('initial_cross',deviation)
            desired=pursuit_course(self.g,st.position,a,b,st.speed)
            rows=launch['ready']
            rows[:]=[r for r in rows if t-r[0]<=.4]
            if abs(angle_diff(desired,arrow[1]))<=self.cfg.pivot_exit_gap_deg:
                if not rows or arrow[0]>rows[-1][0]:rows.append(arrow)
            else:rows.clear()
            if len(rows)>=3 and rows[-1][0]-rows[0][0]>=.25:
                self.events.append(dict(event='settled_launch_end',at=t,cursor=self.cursor,
                                        reason='direction_captured',reached=True))
                self._launch=None
            elif t-launch['started']>=2.5:
                self._launch_abort(t,'launch_timeout')
                return
        super()._cruise(t,st,fixes,wp,dist,dt,cmd)

    def _launch_abort(self,t,reason):
        self.events.append(dict(event='settled_launch_end',at=t,cursor=self.cursor,reason=reason,reached=False))
        self._launch=None
        self._force_brake=True
        self._stall(t,reason)
        if self.phase not in (SKIP,FAILED):self._begin_stop(t,after=ANCHOR,reason=reason)

    def _steer(self, t, st, cmd, dt, *, reset):
        super()._steer(t, st, cmd, dt, reset=reset)
        if self._launch is not None and not self._switched:
            target=pursuit_course(self.g,st.position,*self.leg(),st.speed)
            limit=self.cfg.cruise_max_pixels/st.pixels_per_degree*min(max(dt,0.),1/12)
            # 交接只慢变目标；镜头估计仍立即反映实测校正。
            limit=max(1.,limit*6.)
            course=self._launch['course']
            course=(course+max(-limit,min(limit,angle_diff(target,course))))%360.
            self._launch['course']=self._course=course
            cmd.yaw_pixels=yaw_pixels(course,st.camera_yaw,st.pixels_per_degree,
                                      max_pixels=self.cfg.cruise_max_pixels,deadband_deg=self.cfg.cruise_deadband_deg)
            return
        if self._switched:
            self._damping_weight=0.
            self._line_captured=False
            return
        a,b=self.leg()
        desired=pursuit_course(self.g,st.position,a,b,st.speed)
        damped,valid=self._damped_course(t,st,a,b,desired)
        self._damping_weight=min(1.,self._damping_weight+max(0.,dt)/.4) if valid else 0.
        if self._damping_weight<=0:
            return
        goal=(self._course+self._damping_weight*angle_diff(damped,desired))%360.
        if abs(angle_diff(damped,desired))>1. and t-self._last_damping_event>=1.:
            self.events.append(dict(event='course_damping',at=t,cursor=self.cursor,
                                    original_course=desired,damped_course=damped,
                                    weight=self._damping_weight,line_captured=self._line_captured))
            self._last_damping_event=t
        cmd.yaw_pixels=yaw_pixels(goal,st.camera_yaw,st.pixels_per_degree,
                                  max_pixels=self.cfg.cruise_max_pixels,deadband_deg=self.cfg.cruise_deadband_deg)

    def _begin_stop(self,t,*,after,reason):
        if self._launch is not None:
            self.events.append(dict(event='settled_launch_end',at=t,cursor=self.cursor,
                                    reason='normal_stop:'+reason,reached=False))
            self._launch=None
        super()._begin_stop(t,after=after,reason=reason)

    def _finish(self, st, cmd):
        yaw=cmd.yaw_pixels
        result=super()._finish(st,cmd)
        if self.phase==PIVOT and self._measured_turn is not None and not st.holding and not cmd.hold:
            result.yaw_pixels=yaw
        return result

    def tick(self, t, st, fixes):
        self._record_fixes(t,st,fixes)
        if self._measured_turn is not None and self._lost(t,st):
            self._turn_end(t,'lost')
        return super().tick(t,st,fixes)

    def resume(self, t, reason):
        self._measured_turn=self._launch=None
        self._damping_rows.clear()
        self._line_captured=False
        self._damping_weight=0.
        self._motion_cutoff=t
        super().resume(t,reason)

    def interrupt(self, t, reason, *, skip=False):
        self._measured_turn=self._launch=None
        self._damping_rows.clear()
        self._line_captured=False
        self._damping_weight=0.
        self._motion_cutoff=t
        super().interrupt(t,reason,skip=skip)
