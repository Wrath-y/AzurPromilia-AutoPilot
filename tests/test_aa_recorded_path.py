"""录制104的真实坐标/半径，12Hz闭环、4Hz延迟绝对定位；无游戏输入或用户数据读写。"""
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_continuity import recorded_lookahead, sift_speed
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import BrainConfig, Waypoint
from src.autopilot.geometry import angle_diff, bearing, unit
from src.autopilot.guidance import GuidanceConfig, cross_track
from tests import test_aa_continuity as continuity


class RecordedPathTests(unittest.TestCase):
    U, PRIOR = 3.2768, 29.720576
    # 080065... 的 meta.waypoints（只保留相关五点；第一个是已执行的停车升降）。
    POINTS = [(1423.5005254054367,208.64411269305037,'w1',1.),
              (1434.3569381394252,239.20001878878963,'w25',0.),
              (1436.211678950091,244.8835337470905,'w26',.9),
              (1448.5919074864237,322.35718095422817,'w39',1.1),
              (1483.2498399768547,503.0001660971966,'w66',0.)]

    def rig(self, recorded):
        f = continuity.AAContinuityTests(); f.setUp()
        r = f.runner
        r.units, r.speed = self.U, self.PRIOR
        r.bcfg, r.gcfg = BrainConfig(cruise_speed=r.speed), GuidanceConfig()
        route=[Waypoint(x,y,12*self.U,has_action=bool(s),point_id=name) for x,y,name,s in self.POINTS]
        r.brain=AABrain(route,r.bcfg,r.gcfg,start_cursor=1,departure=route[0].xy)
        r.brain.phase='cruise'
        r.route=[dict(point_id=name,altitude_seconds=s,altitude_mode='smooth' if s else None) for x,y,name,s in self.POINTS]
        r.est.recent_fixes=deque(maxlen=24)
        if recorded:
            r.brain.recorded_context=r.controller,r.route
            r._recorded_since,r._recorded_epoch=0.,None
            r.auto_report['recorded_planning']=dict(last_sift_m_s=None,captured_at=None,windows=0)
        return f,r

    def section(self, factor, recorded, *, cold=False, reject=False, direct=False, chain=False):
        f,r=self.rig(recorded)
        target_index=1 if direct else 2
        # 热态对照是进入此段前已持W，并非假定真实w1执行后仍持W。冷态另测实际停车位置。
        a,b=(r.brain.route[i].xy for i in (0,1))
        incoming=bearing(b[0]-a[0],b[1]-a[1]); ux,uy=unit(incoming)
        x,y=(1420.006685,223.409108) if cold else (a[0]-ux*145.,a[1]-uy*145.)
        if direct: x,y=a
        seconds=abs(r.route[target_index]['altitude_seconds'])
        camera=45.2 if cold else incoming
        heading=84.44 if cold else incoming
        speed=0. if cold else self.PRIOR*factor
        dt=1/12; held=not cold; since=0.; stable_after=.4; lag=deque([camera]*2,maxlen=2)
        if cold: r.brain.phase='align'
        receipt=None; pending=deque(); fixes=[]; stops=0; max_lateral=0.
        poly=[(x,y)]+[wp.xy for wp in r.brain.route[1:]]
        if held:
            first=(x-ux*speed*.12, y-uy*speed*.12)
            f.fix(.88,xy=first);r.est.recent_fixes[-1]['sigma']=4.9;fixes.append((.88,first))
        for tick in range(200):
            t=tick*dt+1.; stamp=t-.012; r.clock.t=t
            # 角色有0.16秒跟随滞后和有限转速，速度与配置值相互独立。
            if held:
                heading+=max(-90.*dt,min(90.*dt,angle_diff(lag[0],heading)))
                speed=min(self.PRIOR*factor,speed+self.PRIOR*factor*dt/.9)
                dx,dy=unit(heading);x+=speed*dx*dt;y+=speed*dy*dt
            max_lateral=max(max_lateral,min(cross_track((x,y),p,q) for p,q in zip(poly,poly[1:]))/self.U)
            lag.append(camera)
            if tick%3==0:
                pending.append((stamp,(x+.32*math.sin(tick),y+.22*math.cos(tick))))
            while pending and t-pending[0][0]>=.09:
                ts,xy=pending.popleft();f.fix(ts,xy=xy);r.est.recent_fixes[-1]['sigma']=4.9;fixes.append((ts,xy))
            last=fixes[-1][0] if fixes else None
            dx,dy=unit(heading);r.act.holding=held
            st=f.sample(t,position=(x,y),velocity=(dx*speed,dy*speed),speed=speed,
                hold_seconds=(t-since if held else 0),holding=held,steady=held and t>=stable_after and abs(angle_diff(camera,heading))<=3.,
                last_fix_at=last,camera_yaw=camera,character_heading=heading,arrow_heading=heading,
                pixels_per_degree=15.,turn_rate=90.,turn_rate_samples=4,position_sigma=2.)
            if reject and r.brain.cursor==target_index:r._tick_arrow=ArrowReading(None,score=.47,reason='score')
            if receipt:
                elapsed=t-start
                snap=replace(receipt,sampled_at=t+10.)
                if elapsed+1e-8>=seconds:
                    snap=replace(snap,status='ended',vertical_owned=False,reason='deadline_expired',release_confirmed=True,
                                 held_seconds=seconds,released_at=start+10.+seconds)
                r.flight.vertical_hold_snapshot.return_value=snap
            cmd=r._decide(t,st)
            if held and not cmd.hold:
                stops+=1
                if r.brain.cursor>=target_index:break
            if cmd.hold and not held:
                r.act.stats['holds']+=1;since=t;stable_after=t+.4
            held=cmd.hold
            if cmd.yaw_pixels:
                camera=(camera-cmd.yaw_pixels/15.)%360
                stable_after=t+.35+abs(angle_diff(camera,heading))/90.
            cmd=r._safety(t,st,cmd)
            if r._vertical_queue and not r._vertical:
                start=t;signed=r._vertical_queue[0]['seconds'];seconds=abs(signed)
                receipt=f.receipt(action_token=r._vertical_sequence+1,direction='ascend' if signed>0 else 'descend',
                    key='space' if signed>0 else 'ctrl',requested_seconds=seconds,registered_at=t+10.,admission_deadline=t+10.1,
                    dispatch_started_at=t+10.,pressed_at=t+10.,deadline=t+10.+seconds,sampled_at=t+10.)
                r.act.start_vertical.return_value=receipt
                r._start_vertical(t,st,cmd)
            if target_index+int(chain) in r.task._patrol_altitude_done:break
            if r._vertical is None:receipt=None
        return dict(stops=stops,point=r.brain.cursor,mode='smooth' if target_index in r.task._patrol_altitude_done else 'fallback',
                    passed=r.brain.passed,actions=r.report.get('altitude_actions',[]),t=t,
                    reason=r._vertical_fallback,planning=r.auto_report.get('recorded_planning'),fixes=fixes,
                    max_lateral_m=max_lateral,events=r.brain.events)

    def test_w25_w26_speed_matrix(self):
        for factor in (.8,1.,1.2):
            for recorded in (False, True):
                for cold in (False,True):
                    new=self.section(factor,recorded,cold=cold)
                    with self.subTest(factor=factor,recorded=recorded,cold=cold):
                        self.assertEqual((new['stops'],new['mode']),(0,'smooth'))
                        self.assertEqual([p['point_id'] for p in new['passed']],['w25','w26'])
                        self.assertEqual(new['actions'][0]['actual_hold_seconds'],.9)

    def test_w748_keeps_w_at_three_verified_speeds(self):
        self.POINTS=[(796.0070410184035,1439.0002540310065,'w705',-.3),
                     (791.0038405554933,1503.000449439473,'w748',.2),
                     (778.0032004629111,1573.001172450799,'w761',-.3),
                     (757.0172824997189,1637.000683929633,'w763',-.3)]
        for factor in (.8,1.,1.2):
            for recorded in (False,True):
                new=self.section(factor,recorded,direct=True)
                self.assertEqual((new['stops'],new['mode']),(0,'smooth'))
                action=new['actions'][0];self.assertEqual(action['actual_hold_seconds'],.2)
                self.assertEqual(action['hold_receipt']['requested_seconds'],.2)
                self.assertTrue(action['release_confirmed']);passed,=new['passed']
                self.assertEqual(passed['point_id'],'w748')
                proof=passed['captured_at'];ts=[t for t,p in new['fixes'] if t<=proof and math.dist(p,self.POINTS[1][:2])<=12*self.U]
                self.assertEqual(ts[-1],proof);self.assertGreaterEqual(ts[-1]-ts[0],.15)

    def test_w705_w748_same_hold_two_independent_actions(self):
        self.POINTS=[(796.00576083324,1376.000214949313,'w676',-.5),
                     (796.0070410184035,1439.0002540310065,'w705',-.3),
                     (791.0038405554933,1503.000449439473,'w748',.2),
                     (778.0032004629111,1573.001172450799,'w761',-.3),
                     (757.0172824997189,1637.000683929633,'w763',-.3)]
        for factor in (.8,1.,1.2):
            new=self.section(factor,True,direct=True,chain=True)
            self.assertEqual(new['stops'],0)
            self.assertEqual([p['point_id'] for p in new['passed']],['w705','w748'])
            rows=new['actions'][:2];self.assertEqual([row['altitude_seconds'] for row in rows],[-.3,.2])
            self.assertEqual([row['actual_hold_seconds'] for row in rows],[.3,.2])
            for index,row in enumerate(rows,1):
                receipt=row['hold_receipt'];self.assertEqual(receipt['action_token'],index)
                self.assertTrue(receipt['release_confirmed'])
                proof=new['passed'][index-1]['captured_at'];start=0. if index==1 else new['passed'][0]['captured_at']
                inside=[ts for ts,p in new['fixes'] if start<ts<=proof and math.dist(p,self.POINTS[index][:2])<=12*self.U]
                self.assertEqual(inside[-1],proof);self.assertGreaterEqual(proof-inside[0],.15)

    def test_no_credit_for_rejected_arrow_or_missing_native_fix(self):
        for factor in (.8,1.,1.2):
            res=self.section(factor,True,reject=True)
            self.assertEqual((res['mode'],res['stops']),('fallback',1))
            self.assertFalse(res['actions'])
        f,r=self.rig(True); w=r.brain.route[2];r.brain.cursor=2
        # 真正决定w26停车的一帧(317715.877)，不是从失败后的低分箭头反推。
        st=f.sample(1.,position=(1431.6,241.9),velocity=(20.,22.),speed=29.7,camera_yaw=37.7,
                    arrow_heading=48.61758,turn_rate_samples=4,steady=False,position_sigma=2.)
        r.brain.recorded_clear=st.t
        self.assertEqual(r._can_start_vertical(1.,st)[1],'native_fix_missing')
        a,b=r.brain.leg();self.assertEqual(r.brain._recorded_incoming(a,w,st),a)

    def test_reversal_gap_and_obstacle_disable_lookahead(self):
        f,r=self.rig(True);a,b=r.brain.leg();wp=r.brain.target;st=f.sample(1.,position=b,position_sigma=1.)
        nxt=replace(wp,x=a[0],y=a[1]);r.brain.recorded_clear=1.
        self.assertIsNone(recorded_lookahead(st,[a,wp,nxt],speed=r.speed,guidance=r.gcfg,controller=r.controller))
        r.controller.safe_leg.return_value=False
        self.assertIsNone(recorded_lookahead(st,[a,wp,r.brain.route[2]],speed=r.speed,guidance=r.gcfg,controller=r.controller))
        r.route[2]['recording_gap_before']=True
        r._recorded_planning(1.,st);self.assertIsNone(r.brain.recorded_clear)
        self.assertEqual(r.auto_report['recorded_planning']['veto'],'gap_or_ground')

    def test_v14_original_ticks_distinguish_verified_unsteady_arrival_from_rejected_frames(self):
        # 本机只读实录，缺少附件就显式跳过，不替换成“全绿”合成状态。
        from src.map.wasd_navigation import CruiseTestController
        data = Path(__file__).resolve().parents[1]/'out/recorded-follow-14-local-20261119/ready/data'
        run = data/'checkpoints/short_full_patrol/44d3f98a535c46b1b9525d3c0ccb6adf'
        trace = run/'autopilot/route_rec-99a6c519b849-all_1/trace.jsonl'
        if not trace.is_file(): self.skipTest('未附本机 v14 原始 trace 和地图')
        rows = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
        summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
        map_data = json.loads((data/'assets/map/sprout_valley.json').read_text(encoding='utf-8'))
        f,r = self.rig(True)
        r.controller = CruiseTestController(boundary=map_data['boundary'], holes=map_data.get('holes', []))
        r.bcfg = BrainConfig(**summary['autopilot']['brain_config'])
        r.gcfg = GuidanceConfig(**summary['autopilot']['guidance_config'])
        route = [Waypoint(**w) for w in rows[0]['waypoints']]
        r.route = [dict(point_id=w.point_id, altitude_seconds={'w26':.9,'w39':1.1}.get(w.point_id,0.),
                        altitude_mode='smooth' if w.has_action else None) for w in route]
        r.brain = AABrain(route,r.bcfg,r.gcfg,start_cursor=rows[0]['start_cursor'],departure=rows[0]['departure'])
        r.brain.phase = 'cruise'; r.brain.recorded_context = r.controller,r.route
        ticks = [v for v in rows if v['type']=='tick']
        edges = [v for v in rows if v.get('event')=='W_started']
        last_arrow = None
        def state(row, *, steady):
            nonlocal last_arrow
            t = r.clock.t = row['t']; r._control_frame_stamp = row['stamp']
            reading = r._tick_arrow = ArrowReading(**row['arrow'])
            if reading.accepted: last_arrow = (reading,row['stamp'])
            current,stamp = last_arrow if last_arrow else (reading,None)
            r.guard.update(row['guard']['stamp'],row['guard']['screen'],row['guard']['flight'])
            began = max(e['at'] for e in edges if e['at']<t)
            return replace(f.state,t=t,position=(row['x'],row['y']),velocity=(row['vx'],row['vy']),
                speed=row['speed'],speed_gain=row['gain'],position_sigma=row['sigma'],camera_yaw=row['camera'],
                character_heading=row['character'],arrow_heading=current.heading,arrow_sigma=current.sigma_deg,
                arrow_captured_at=stamp,pixels_per_degree=row['ppd'],hold_seconds=t-began,holding=row['holding'],
                steady=steady,last_fix_at=r.est.recent_fixes[-1]['captured_at'])
        def load_fixes(cursor, now):
            r.est.recent_fixes.clear()
            for tick in ticks:
                fix = tick['fix']
                if tick['cursor']==cursor and tick['t']<=now and fix and fix['accepted']:
                    self.assertEqual(fix['backend'],'sift')
                    f.fix(fix['captured_at'],xy=fix['position']);r.est.recent_fixes[-1]['sigma']=fix['sigma']
        t26 = next(v for v in ticks if v['cursor']==3 and v['phase']=='stopping'); load_fixes(3,t26['t'])
        r.brain.cursor = 3
        offer,reason = r._can_start_vertical(t26['t'],state(t26,steady=False))
        self.assertIsNone(offer);self.assertIn(reason,('arrival_not_verified','current_arrow_missing','native_fix_missing'))
        r.brain.cursor=4
        relevant=[v for v in ticks if 347830.42<v['t']<347830.6];self.assertEqual(len(relevant),3)
        for index,row in enumerate(relevant):
            t=row['t'];load_fixes(4,t);st=state(row,steady=False)
            offer,reason=r._can_start_vertical(t,st)
            if index==0:
                self.assertAlmostEqual(r._tick_arrow.heading,78.99,places=2)
                self.assertEqual(offer['proof'],347830.1627556)
            else:
                self.assertIsNone(offer);self.assertEqual(reason,'current_arrow_missing')
        self.assertFalse(r.brain.passed);r.act.start_vertical.assert_not_called()
        post = [v for v in ticks if v['cursor']==5]
        self.assertEqual(len(post),107);self.assertTrue(all(v['arrow']['heading'] is None and not v['hold'] for v in post))
        self.assertFalse(any(e['cursor']==5 for e in edges))

    def test_speed_window_survives_one_benign_miss_but_cannot_authorize_on_it(self):
        f,r = self.rig(True); r._recorded_epoch=r.act.stats['holds']
        for i in range(9): f.fix(.95+i*.25,xy=(24.*i*.25,0.))
        def run(t, reason=None):
            st=f.sample(t,last_fix_at=2.95,hold_seconds=4.,speed=24.,velocity=(24.,0.))
            if reason: r._tick_arrow=ArrowReading(None,reason=reason)
            r._recorded_planning(t,st)
        run(3.); self.assertIsNotNone(r.brain.recorded_speed)
        run(3.08,'score'); self.assertEqual(r._recorded_since,0.);self.assertIsNone(r.brain.recorded_clear)
        self.assertIsNone(r.brain.recorded_speed)
        run(3.16); self.assertIsNotNone(r.brain.recorded_speed)
        run(3.24,'margin');run(3.32,'score');self.assertEqual(r._recorded_since,3.32)
        run(3.4);self.assertIsNone(r.brain.recorded_speed)

    def test_speed_rejects_non_native_reset_jitter_turn_or_stale_fix(self):
        f,r=self.rig(True); st=f.sample(3.,velocity=(24.,0.),speed=24.,last_fix_at=2.97,hold_seconds=4.)
        rows=[dict(source='sift',captured_at=2.97-i*.25,position=(80.-i*6.,0.),sigma=4.) for i in reversed(range(8))]
        measure=lambda state,fs:sift_speed(state,fs,since=0.,prior=r.speed,units=r.units)
        self.assertAlmostEqual(measure(st,rows),24.)
        for changes in (dict(source='sift_scale_guarded'),dict(reset=True),dict(position=(200.,30.)),
                        dict(captured_at=rows[2]['captured_at']),dict(sigma=50.)):
            bad=rows.copy();bad[3]=bad[3]|changes;self.assertIsNone(measure(st,bad))
        self.assertIsNone(measure(replace(st,arrow_heading=120.),rows));self.assertIsNone(measure(replace(st,t=4.),rows))
