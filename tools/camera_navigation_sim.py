"""镜头巡航离线物理替身：不导入 OS 捕获、键盘、鼠标后端。

真实角色有 W 启动坡道和非瞬时角度跟随，镜头转动本身不转角色。
模拟器只证明控制协议与时序；不能证明游戏的识别准确率或实际飞行。
"""
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from types import SimpleNamespace

from src.image.character_heading import CharacterHeading
from src.map.geometry import Point
from src.map.wasd_navigation import Context, Measurement, NavigationError


@dataclass(frozen=True)
class SimMotion:
    key: str
    epoch: int
    previous_key: str | None
    pressed_at: float
    sampled_at: float
    elapsed_before: float
    elapsed_after: float
    held_seconds: float
    ended_at: float | None=None
    released_at: float | None=None
    release_confirmed: bool=False
    interruption_reason: str | None=None


class SimClock:
    def __init__(self):
        self.now=100.
        self.physics=None
    def perf_counter(self):return self.now
    def monotonic(self):return self.now+500.
    def sleep(self,seconds):
        steps=max(1,math.ceil(seconds/.005))
        dt=seconds/steps
        for _ in range(steps):
            if self.physics is not None:self.physics.advance(dt,self.now)
            self.now+=dt


class SimPhysics:
    def __init__(self,clock,*,speed=12.,true_ppd=15.,lag=.15,blocked=False):
        self.clock=clock
        clock.physics=self
        self.position=Point(0.,0.)
        self.camera=0.
        self.character=0.
        self.speed=speed
        self.true_ppd=true_ppd
        self.lag=lag
        self.blocked=blocked
        self.w_started=None
        self.yaw_at=100.
        self.coast_seconds=0.
        self.velocity=0.
        self.velocity_heading=0.
        self.release_at=None
        self.release_velocity=0.
        self.speed_schedule=None
        self.brake_effective=True
        self.brakes=0
        self.turn_rate=None
    def brake(self):
        """点按 S：游戏实测可收住松 W 后的惯性；brake_effective=False 模拟没吃到。"""
        self.brakes+=1
        if self.brake_effective and self.w_started is None:
            self.release_at=None
            self.velocity=0.
    def advance(self,dt,now):
        if self.w_started is None:
            if self.release_at is None or self.coast_seconds<=0.:
                self.velocity=0.
                return
            fraction=max(0.,1.-(now-self.release_at)/self.coast_seconds)
            speed=self.release_velocity*fraction
            a=math.radians(self.velocity_heading)
            self.position=Point(self.position.x+math.cos(a)*speed*dt,
                                self.position.y+math.sin(a)*speed*dt)
            self.velocity=speed
            return
        self.release_at=None
        age=now-self.w_started
        if now-self.yaw_at>=self.lag:
            error=(self.camera-self.character+180)%360-180
            step=error*min(1.,dt/.08)
            if self.turn_rate is not None:  # 弧线测试：角色持 W 跟随有角速度上限
                step=max(-self.turn_rate*dt,min(self.turn_rate*dt,step))
            self.character=(self.character+step)%360
        nominal=self.speed_schedule(now) if callable(self.speed_schedule) else self.speed
        # 重按不重置残速；加速度连续，松键慢衰减造成的弧线必须由控制器承担。
        speed=0. if self.blocked else min(nominal,self.velocity+nominal*dt/.9)
        a=math.radians(self.character)
        self.position=Point(self.position.x+math.cos(a)*speed*dt,
                            self.position.y+math.sin(a)*speed*dt)
        self.velocity,self.velocity_heading=speed,self.character


class SimFlight:
    HEARTBEAT_SECONDS=1.8
    def __init__(self,task,physics,clock):
        self.task,self.physics,self.clock=task,physics,clock
        self._lock=threading.RLock()
        self._held_keys=set()
        self._pending=[]
        self._started=None
        self._sampled=0.
        self.epoch=0
        self.cancelled=False
        self.fail_yaw=False
        self.fail_forward=False
        self.events=[]
        self.verified_at=clock.monotonic()
        self.yaw_latency=.02
        self.last_yaw_dispatch=None
    def _queue(self,ended=False):
        if self._started is None:return
        now=self.clock.monotonic();age=now-self._started
        self._pending.append(SimMotion('W',self.epoch,None,self._started,now,
            self._sampled,age,age-self._sampled,now if ended else None,
            now if ended else None,ended,None))
        self._sampled=age
    def refresh_direction(self,*,screen_guard):
        if self.cancelled:return False
        if self._held_keys and self.clock.monotonic()-self.verified_at>self.HEARTBEAT_SECONDS:
            self.cancelled=True;self.release_all();return False
        if not screen_guard():
            self.cancelled=True;self.release_all();return False
        if self._held_keys and self.clock.monotonic()-self.verified_at>self.HEARTBEAT_SECONDS:
            self.cancelled=True;self.release_all();return False
        self.verified_at=self.clock.monotonic();return True
    @property
    def direction_held(self):return 'W' if self._held_keys else None
    def start_direction(self,key,*,screen_guard):
        assert key=='W'
        if self.fail_forward or not self.refresh_direction(screen_guard=screen_guard):return False
        if self._held_keys:return True
        self._held_keys={'W'};self.epoch+=1
        self._started=self.clock.monotonic();self._sampled=0.
        self.physics.w_started=self.clock.perf_counter()
        self.events.append(dict(event='W_down',at=self.clock.perf_counter()))
        return True
    def release_all(self):
        if self._held_keys:
            self._queue(ended=True)
            self.events.append(dict(event='W_up',at=self.clock.perf_counter()))
        if self._held_keys:
            self.physics.release_at=self.clock.perf_counter()
            self.physics.release_velocity=self.physics.velocity
        self._held_keys.clear();self._started=None;self.physics.w_started=None
    def drain_direction_motion(self):
        self._queue()
        result=self._pending;self._pending=[]
        return result
    def cardinal_pulse(self,key,duration,*,max_wall_seconds=.5,screen_guard=None):
        assert key=='S' and not self._held_keys, '刹车点按必须在松 W 之后'
        self.events.append(dict(event='S_tap',at=self.clock.perf_counter(),seconds=duration))
        if self.cancelled or (screen_guard is not None and not screen_guard()):
            self.cancelled=True;return None
        self.clock.sleep(duration)
        self.physics.brake()
        return SimpleNamespace(held_seconds=duration,interruption_reason=None)
    def camera_yaw(self,pixels,*,screen_guard):
        assert not self._held_keys
        return self._yaw(pixels,screen_guard,moving=False)
    def camera_yaw_moving(self,pixels,*,screen_guard):
        assert self._held_keys=={'W'}
        return self._yaw(pixels,screen_guard,moving=True)
    def _yaw(self,pixels,guard,moving):
        self.events.append(dict(event='yaw',at=self.clock.perf_counter(),pixels=pixels,moving=moving))
        if self.fail_yaw or self.cancelled or not guard():
            self.cancelled=True;self.release_all();return False
        self.physics.camera=(self.physics.camera-pixels/self.physics.true_ppd)%360
        self.physics.yaw_at=self.clock.perf_counter()
        started=self.clock.perf_counter()
        self.clock.sleep(self.yaw_latency)
        self.last_yaw_dispatch=dict(at=started,mouse_dx=pixels,status='dispatched',
                                    mouse_send_seconds=self.yaw_latency,elapsed_seconds=self.yaw_latency)
        if self._held_keys and self.clock.monotonic()-self.verified_at>self.HEARTBEAT_SECONDS:
            self.cancelled=True;self.release_all();return False
        return True


class SimReader:
    def __init__(self,*,visible=lambda f:True,latency=0.,clock=None):
        self.visible=visible;self.latency=latency;self.clock=clock
    def read(self,frame,*,source,center=None):
        if self.latency:self.clock.sleep(self.latency)
        if not self.visible(frame):return CharacterHeading(source=source)
        return CharacterHeading(frame.character,.99,.2,(32.,32.),source,'离线角色测量')


class SimMatcher:
    def __init__(self,*,visible=lambda f:True,offset=lambda f:Point(0.,0.),latency=0.,clock=None):
        self.visible,self.offset,self.latency,self.clock=visible,offset,latency,clock
        self.calls=[]
    def locate(self,frame,**kwargs):
        self.calls.append(dict(stamp=frame.stamp,**kwargs))
        if self.latency:self.clock.sleep(self.latency)
        if not self.visible(frame):return None
        offset=self.offset(frame)
        return ((frame.position.x+offset.x,frame.position.y+offset.y),.6,'sim_real_position')


class SimTask:
    def __init__(self,clock,physics,route,*,strategy='大地图+小地图',budget=90.):
        self.clock,self.physics=clock,physics
        self.config={'小地图可信分数':0.,'小地图警戒分数':0.,'小地图图标遮挡掩膜':False,
                     '小地图watch融合权重':.3,'大地图校准间隔(秒)':60.}
        self.storage_root=Path('.')
        self._patrol_units=1.
        self._patrol_control_settings=dict(mode='转镜头 + W（实验）',pixels_per_degree=15.,
                                          invert=False,max_pixels=200,deadzone_deg=3.)
        self._patrol_route_pulse_cap=600
        self._patrol_run_pulse_cap=1000
        self._patrol_run_pulses=0
        self._patrol_active_route_id='sim'
        self._wasd_context=Context('sim','camera','speed','session')
        self._first_report={'teleport':{'target':dict(x=route[0]['x'],y=route[0]['y'])},'trajectory':[],'pulses':[]}
        self.strategy=strategy
        self.budget=budget
        self._minimap_matcher=SimMatcher()
        self._flight=SimFlight(self,physics,clock)
        self.logs=[];self.traces=[];self.map_events=[];self.detections=[]
        self.path_visits=[]
        self.info={}
        self.map_info=[]
        self.guard_denied=False
        self.guard_latency=0.
        self.frame_age=0.
        self.repeat_frame=False
        self.pause_at=None
        self.anchor_offset=Point(0.,0.)
        self.map_heading_available=True
        self.map_latency=.6
        self._frame=None
        self.map_open=False
        self.map_samples=[]
        self.map_verify_offset=Point(0.,0.)
        self.map_processing_latency=0.
        self.map_close_latency=0.
        self.map_close_denied=False
        self.map_closes=[]
        self.hud_panel=None
        self.hud_interval=10.
        self.hud_latency=0.
        self._hud_last_read=None
    def _patrol_strategy_config(self):return dict(strategy=self.strategy)
    def _patrol_budget(self):
        if self.pause_at is not None and self.clock.now>=self.pause_at:
            raise NavigationError('离线模拟暂停/失焦')
        if self.clock.now>100.+self.budget:raise NavigationError('离线模拟预算耗尽')
    def _patrol_cruise_guard(self):
        self._patrol_budget()
        if self.guard_denied:return False
        if self.guard_latency:
            self.clock.sleep(self.guard_latency)
        if self._frame is None or not self.repeat_frame:
            self._frame=SimpleNamespace(stamp=self.clock.now-self.frame_age,character=self.physics.character,
                                        position=self.physics.position)
        self._patrol_last_world_frame=self._frame
        self._patrol_last_world_stamp=self._frame.stamp
        return True
    def info_set(self,key,value):self.info[key]=value
    def _first_stage(self,text):self.logs.append(text)
    def log_info(self,text,**kwargs):self.logs.append(text)
    def _patrol_trace(self,position,error,kind,**kwargs):
        row=dict(kind=kind,x=position.x,y=position.y,error=error,**kwargs)
        self.traces.append(row);self._first_report['trajectory'].append(row)
    def _patrol_waypoint_altitude(self,entry,cursor,position,*,brake=True):
        if entry.get('altitude_seconds'):
            self._flight.release_all();self.clock.sleep(abs(entry['altitude_seconds']))
    def _patrol_waypoint_radius(self,entry):return 12.
    def _patrol_must_reach_radius(self):return 8.
    def _special_capture(self,frame,**kwargs):self.detections.append(dict(stamp=frame.stamp,**kwargs))
    def _patrol_record(self,measurement,error,label):pass
    def _record_path_visits(self,path,uncertainty,label):
        self.path_visits.append(dict(path=[(p.x,p.y) for p in path],uncertainty=uncertainty,label=label))
        return []
    def _first_transition(self,target,*,fatal=True):
        assert not self._flight._held_keys, '关图期间必须保持松键'
        if target!='world':raise NavigationError('离线模拟仅提供关图转换')
        self._patrol_budget()
        started=self.clock.now
        self.clock.sleep(self.map_close_latency)
        if self.map_close_denied:raise NavigationError('离线关图确认被拒绝')
        self.map_open=False
        self.map_closes.append(dict(started_at=started,ready_at=self.clock.now))

    def _publish_hud(self,frame,*,airborne=True,captured_at=None):
        from src.image.flight_hud import HudSample
        if (self.hud_panel is None or not airborne or self._hud_last_read is not None
                and self.clock.now-self._hud_last_read<self.hud_interval):return None
        self._hud_last_read=self.clock.now
        value=self.hud_panel(frame) if callable(self.hud_panel) else self.hud_panel
        self.clock.sleep(self.hud_latency)
        return HudSample(speed=value,speed_stamp=self._hud_last_read+500.,
                         speed_captured_at=captured_at)

    def _patrol_observe_with_retry(self,label,*,attempts=3,leave_map_open=False):
        assert not self._flight._held_keys, '开图前必须确认全部松键'
        if not self.map_open:
            self.map_events.append(dict(label=label,at=self.clock.now,position=self.physics.position))
        self.map_open=True
        self.map_samples.append(label)
        self.map_info.append(dict(self.info))
        self.clock.sleep(self.map_latency)
        stamp=self.clock.now
        offset=self.map_verify_offset if '_verify' in label else Point(0.,0.)
        p=Point(self.physics.position.x+self.anchor_offset.x+offset.x,self.physics.position.y+self.anchor_offset.y+offset.y)
        available=self.map_heading_available(label) if callable(self.map_heading_available) else self.map_heading_available
        self._camera_bigmap_heading=dict(heading=self.physics.character if available else None,
                                         captured_at=stamp)
        processing=self.map_processing_latency(label) if callable(self.map_processing_latency) else self.map_processing_latency
        self.clock.sleep(processing)
        measurement=Measurement(p,stamp,label,self._wasd_context,True,source='bigmap_player_marker')
        if not leave_map_open:self._first_transition('world')
        return measurement,1.


def short_route(*points):
    return [dict(point_id=f'sim-{i}',x=x,y=y,kind='waypoint',must_reach=False,
                 altitude_seconds=0.,ground_arrival=False) for i,(x,y) in enumerate([(0.,0.),*points])]


def fixture(route=None,*,true_ppd=15.,speed=12.,lag=.15,blocked=False,strategy='大地图+小地图',origin_verified=False,panel_prior=894.,
            config=None,speed_prior=None):
    from src.map.camera_patrol import CameraPatrolRunner
    route=route or short_route((0.,90.))
    clock=SimClock();physics=SimPhysics(clock,speed=speed,true_ppd=true_ppd,lag=lag,blocked=blocked)
    task=SimTask(clock,physics,route,strategy=strategy)
    task._first_report['speed_source']=dict(source='sim_prior',value=panel_prior)
    task.config.update(config or {})
    if speed_prior is not None:
        task._camera_speed_prior=speed_prior
    controller=SimpleNamespace(heading=0.,speed=12.,safe_leg=lambda a,b:True,clearance=lambda p:10000.)
    origin=Measurement(Point(0.,0.),100.,'origin',task._wasd_context,origin_verified,
                       source='bigmap_player_marker' if origin_verified else 'tp_observation_cache')
    reader=SimReader()
    runner=CameraPatrolRunner(task,controller,route,origin,2.,start_counter=0,clock=clock,heading_reader=reader)
    return runner,task,physics,clock
