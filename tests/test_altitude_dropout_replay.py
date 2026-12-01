"""w39 的闭环验收。沿实录航线飞入；只注入观测或外界故障，不伪造授权、回执或过点。"""
import unittest

from tests.test_parallel_altitude_replay import DEPARTURE, PREFIX, replay, sim


# 来自同一 v17 run 的动作窗末张原始 ROI / summary（像素与时间身份另由实录验收核对）。
# 原 raw 角度保持不变；这些帧不是模拟世界拍到的，后续读数也不是实机未来帧。
DROPS = {
    '5afb82': dict(score=.7788, margin=.0813, area=58.4, area_ratio=.682, raw_heading=77.76,
                   rival_heading=210., scale=.46, sigma_deg=5.4),
    'c26e41': dict(score=.7796, margin=.0789, area=53.7, area_ratio=.627, raw_heading=77.5,
                   rival_heading=208., scale=.46, sigma_deg=5.43),
    '30f712': dict(score=.5918, margin=.1091, area=119.5, area_ratio=1.397, raw_heading=2.02,
                   rival_heading=138., scale=.46, sigma_deg=9.7),
}


class W39Probe:
    def __init__(self, source, fault, at):
        self.reading = sim.ArrowReading(heading=None, reason='score', **DROPS[source])
        self.fault, self.at = fault, at
        self.count = 0
        self.samples = []
        self.watch = None

    def setup(self, r, t, clock, io):
        read = r.reader.read_frame
        def reader(frame):
            if self.inject:
                self.count += 1
                return self.reading
            return read(frame)
        self.inject = False
        r.reader.read_frame = reader
        locate = r.localizer.locate
        def localize(frame, captured_at, **kw):
            value = locate(frame, captured_at, **kw)
            if self.fault == 'lost_fix' and r._vertical and r._vertical['cursor'] == 4:
                return sim.Fix(None, None, captured_at, accepted=False, backend='sift', reason='not_found')
            return value
        r.localizer.locate = localize
        self.guard_cut = None
        update=r.guard.update
        def delayed(stamp, screen, airborne):
            # 后置守卫线程没有及时交付新结果；箭头、定位和导航仍按正常节拍运行。
            if self.guard_cut is not None and stamp>self.guard_cut and clock.monotonic()<self.guard_return:
                return
            update(stamp,screen,airborne)
        if self.fault=='late_verdict':
            r.guard.update=delayed

    @staticmethod
    def state(r, t, clock, io):
        hb = r.act.heartbeat_snapshot()
        nav = r.est.state(clock.t)
        # 不调用 vertical_hold_snapshot：它还会执行 _verify_locked。测试探针不可代替 watchdog。
        return dict(t=clock.t, mono=clock.monotonic(), keys=sorted(io._pressed_keys),
                    verified=hb['verified_at_monotonic'], refresh=hb['refresh_requested_at'],
                    controller_keys=hb['owned_keys'], epoch=r.act.stats['holds'], cursor=r.brain.cursor,
                    queue=[a['cursor'] for a in r._vertical_queue], done=sorted(t._patrol_altitude_done),
                    passed=[p['point_id'] for p in r.passed], arrow_at=nav.arrow_captured_at,
                    arrow_heading=nav.arrow_heading, fix_at=nav.last_fix_at,
                    guard_stamp=r.guard.verdict().stamp,
                    evidence_until=(r._vertical or {}).get('evidence_until'), edges=len(io.edges))

    def before(self, r, t, clock, io):
        self.inject = False
        self.row = None
        a = r._vertical
        if not a or a['cursor'] != 4:
            return
        start = a['record']['hold_receipt']['pressed_at']
        self.inject = (clock.monotonic() - start >= self.at - 1e-6 and
                       (self.count == 0 or self.fault == 'sustained'))
        if self.fault == 'normal':
            self.inject = False
        if self.inject and self.fault == 'raw_conflict':
            # 保持弱帧合格的分数/形态，只改 raw 方向，独立检验角冲突而非先触发 score 门。
            self.reading = sim.ArrowReading(heading=None, reason='score',
                                           **dict(DROPS['5afb82'],raw_heading=2.02))
        if self.count == 1 and self.watch is None and self.fault in ('stall','focus','guard'):
            if self.fault == 'focus':
                t.focus = 99
            if self.fault == 'guard':
                t.screen = 'map'
                r.guard.update(clock.t, 'map', 'unavailable')
            # 不再 tick 导航，记录由真实 watcher 发出的配对 up（不是 shutdown）。
            clock.sleep(.5)
            self.watch = self.state(r, t, clock, io)
        elif self.fault == 'late_post' and self.watch is None and clock.monotonic() >= start+1.1:
            # 此时仅辅助键已经正常截止。导航不再采证，先看 W 是否独立失权，再允许迟来的一帧。
            assert sorted(io._pressed_keys) == ['w']
            self.tail_start = self.state(r, t, clock, io)
            clock.sleep(.85)
            self.watch = self.state(r, t, clock, io)
        if self.fault=='late_verdict' and self.guard_cut is None and clock.monotonic()>=start+1.1:
            self.guard_cut=clock.t
            self.guard_return=start+1.1+.61
            self.tail_start=self.state(r,t,clock,io)
        self.row = dict(before=self.state(r,t,clock,io), weak=self.inject)

    def after(self, r, t, clock, io):
        if self.row is not None:
            self.row['after'] = self.state(r,t,clock,io)
            self.row['reading'] = r._tick_arrow.to_dict() if r._tick_arrow else None
            self.samples.append(self.row)


def scenario(source='5afb82', fault='recover', sign=1, *, at=None, map_rings=None):
    # .50s 正好是仿真 W 应续心跳的 tick；空操作不能碰续期路径。
    if at is None:
        at = {'lost_fix':.75, 'normal_deadline':1.075}.get(fault, .50)
    probe = W39Probe(source, fault, at)
    rr = replay(sign=sign, route_rows=PREFIX, map_rings=map_rings,
                segment=dict(origin=DEPARTURE, heading=70., cursor=2, until='w39'),
                setup=probe.setup, before_tick=probe.before, after_tick=probe.after)
    rr.update(fault=fault, source=source, samples=probe.samples, watchdog_only=probe.watch,
              tail_start=getattr(probe,'tail_start',None))
    return rr


class DropoutReplayTests(unittest.TestCase):
    def assert_pause(self, result, key):
        samples = [s for s in result['samples'] if s['weak']]
        self.assertTrue(samples)
        s = samples[0]; a, b = s['before'], s['after']
        self.assertIsNone(s['reading']['heading'])
        for field in ('verified','refresh','keys','controller_keys','epoch','cursor','queue','done','passed',
                      'edges','arrow_at','arrow_heading'):
            self.assertEqual(a[field], b[field], field)
        self.assertLess(a['arrow_at'], a['t'])
        self.assertEqual(b['keys'],sorted((key,'w')))
        self.assertEqual(b['controller_keys'],b['keys'])
        self.assertNotIn('w39',b['passed']); self.assertNotIn(4,b['done'])
        self.assertLessEqual(b['evidence_until'], a['evidence_until'])
        events = [e for e in result['events'] if e['event']=='aa_vertical_arrow_pause']
        self.assertEqual(len(events),1)
        return s

    def assert_completed(self, rr, key):
        self.assertIsNone(rr['error']); self.assertTrue(rr['horizon_completed'])
        a = rr['actions'][-1]; rc = a['hold_receipt']
        self.assertEqual((a['id'],a['status'],a['mode'],a['edge_pair']),('w39','completed','smooth',True))
        self.assertEqual((rc['key'],rc['down_confirmed'],rc['release_confirmed'],rc['reason']),
                         (key,True,True,'deadline_expired'))
        self.assertAlmostEqual(a['overlap_s'],1.1,delta=.011); self.assertGreater(a['moved_world'],0.)
        self.assertTrue(a['w_at_aux_up']); self.assertEqual(a['w_releases'],0)
        self.assertEqual([p['point_id'] for p in rr['published_passes']],['w25','w26','w39'])
        self.assertEqual([p['point_id'] for p in rr['passed']],['w25','w26','w39'])
        self.assertEqual(rr['done'],[3,4])
        # 仅位置证明时内部 cursor 已到 5；实际公开通过须晚于辅助键 up 且消费新证据。
        self.assertTrue(any(s['after']['keys']==['w'] and 4 not in s['after']['done'] for s in rr['samples']))
        success = rr['samples'][-1]['after']
        self.assertGreater(success['mono'],rc['released_at'])
        self.assertEqual(success['arrow_at'],success['t'])
        seen_up=next(s['before'] for s in rr['samples'] if s['before']['keys']==['w'])
        self.assertGreater(min(success['guard_stamp'],success['arrow_at']),seen_up['t'])
        self.assertEqual(sum(e['event']=='waypoint_passed' and e['point_id']=='w39' for e in rr['events']),1)

    def assert_interrupted(self, rr):
        self.assertTrue(rr['error']); self.assertFalse(rr['horizon_completed'])
        self.assertEqual([a['id'] for a in rr['actions']],['w26','w39'])
        w39=rr['actions'][-1]; rc=w39['hold_receipt']
        self.assertEqual(w39['status'],'interrupted'); self.assertTrue(w39['edge_pair'])
        self.assertTrue(rc['release_confirmed']); self.assertTrue(w39['interruption_reason'])
        self.assertNotIn(4,rr['done']); self.assertNotIn('w39',[p['point_id'] for p in rr['published_passes']])
        self.assertNotIn('w39',[p['point_id'] for p in rr['passed']])
        self.assertFalse(any(e['event']=='waypoint_passed' and e['point_id']=='w39' for e in rr['events']))
        edges=[e for e in rr['edges'] if e['at']>=rc['pressed_at'] and e['kind']=='down']
        self.assertEqual([e['value'] for e in edges],[rc['key']])
        self.assertEqual(rr['edges'][-1]['keys'],[])
        return w39

    def test_isolated_real_weak_readings_recover_on_new_simulated_frame_both_signs(self):
        for source in ('5afb82','c26e41'):
            for sign,key in ((1,'space'),(-1,'ctrl')):
                with self.subTest(source=source,sign=sign):
                    rr=scenario(source,sign=sign)
                    pause=self.assert_pause(rr,key); self.assert_completed(rr,key)
                    ordinary=scenario(source,'normal',sign)
                    same=next(s for s in ordinary['samples'] if s['before']['t']==pause['before']['t'])
                    # 对照证实恰是原本会调用 controller 刷新的 tick（不是选中了天然空闲的 tick）。
                    self.assertGreater(same['after']['verified'],same['before']['verified'])
                    resume=next(s for s in rr['samples'] if s['before']['t']>pause['after']['t'])
                    self.assertGreater(resume['after']['arrow_at'],pause['after']['t'])
                    self.assertGreater(resume['after']['verified'],pause['after']['verified'])
                    self.assertEqual(sum(e['event']=='aa_vertical_arrow_resume' for e in rr['events']),1)

    def test_conflict_or_second_miss_never_invents_progress(self):
        for source,fault in (('30f712','recover'),('5afb82','sustained')):
            with self.subTest(source=source):
                rr=scenario(source,fault)
                self.assert_interrupted(rr)
                if source=='30f712':
                    self.assertFalse(any(e['event']=='aa_vertical_arrow_pause' for e in rr['events']))
                else:
                    self.assert_pause(rr,'space')
                    self.assertEqual(sum(s['weak'] for s in rr['samples']),2)
                last=rr['samples'][-1]; edges=rr['edges'][last['before']['edges']:]
                self.assertTrue(all(e['kind']=='up' for e in edges))

    def test_angle_conflict_alone_is_a_hard_failure(self):
        rr=scenario(fault='raw_conflict'); a=self.assert_interrupted(rr)
        self.assertEqual(a['interruption_reason'],'arrow_conflict')
        self.assertFalse(any(e['event']=='aa_vertical_arrow_pause' for e in rr['events']))

    def test_aux_deadline_wins_before_recovery_even_if_duration_met(self):
        for sign,key in ((1,'space'),(-1,'ctrl')):
            with self.subTest(sign=sign):
                rr=scenario(fault='normal_deadline',sign=sign)
                self.assert_pause(rr,key); a=self.assert_interrupted(rr); rc=a['hold_receipt']
                self.assertAlmostEqual(a['overlap_s'],1.1,delta=.011)
                self.assertEqual((rc['reason'],a['interruption_reason']),('deadline_expired','arrow_pause_deadline'))
                wall=next(e['until_monotonic'] for e in rr['events'] if e['event']=='aa_vertical_arrow_pause')
                self.assertEqual(wall,rc['deadline'])
                self.assertEqual(rr['samples'][-1]['before']['keys'],[])
                self.assertFalse(any(e['event']=='aa_vertical_arrow_resume' for e in rr['events']))

    def test_pause_does_not_keep_w_alive_without_control_or_world_or_focus(self):
        for fault in ('stall','guard','focus'):
            with self.subTest(fault=fault):
                rr=scenario(fault=fault); self.assert_pause(rr,'space'); self.assert_interrupted(rr)
                self.assertEqual(rr['watchdog_only']['keys'],[])
                self.assertEqual(rr['watchdog_only']['controller_keys'],[])

    def test_native_fix_loss_disallows_completion(self):
        rr=scenario(fault='lost_fix'); a=self.assert_interrupted(rr)
        self.assertEqual(a['interruption_reason'],'native_fix_missing')
        self.assertFalse(any(e['event']=='aa_vertical_arrow_pause' for e in rr['events']))
        self.assertTrue(all(s['after']['fix_at']==rr['samples'][0]['after']['fix_at'] for s in rr['samples']))

    def test_late_guard_alone_with_continuing_navigation_hits_absolute_post_wall(self):
        rr=scenario(fault='late_verdict'); self.assert_pause(rr,'space'); a=self.assert_interrupted(rr)
        rc=a['hold_receipt']; self.assertEqual(a['interruption_reason'],'no_post_release_frame')
        self.assertEqual((rc['reason'],rc['safety_reason']),('deadline_expired','no_post_release_frame'))
        self.assertAlmostEqual(a['overlap_s'],1.1,delta=.011)
        tail=[s['after'] for s in rr['samples'] if s['after']['keys']==['w']]
        self.assertGreater(len(tail),2); self.assertEqual(len({s['guard_stamp'] for s in tail}),1)
        self.assertGreater(tail[-1]['arrow_at'],tail[0]['arrow_at']); self.assertGreater(tail[-1]['fix_at'],tail[0]['fix_at'])
        wup=next(e['at'] for e in rr['edges'] if e['at']>=rc['released_at'] and e['kind']=='up' and e['value']=='w')
        self.assertGreaterEqual(wup,rc['deadline']+.6); self.assertLessEqual(wup,rc['deadline']+.611)
        self.assertEqual(rr['samples'][-1]['before']['keys'],[])

    def test_normal_aux_deadline_does_not_prove_post_release_confirmation(self):
        rr=scenario(fault='late_post'); self.assert_pause(rr,'space'); a=self.assert_interrupted(rr)
        self.assertEqual(a['hold_receipt']['reason'],'deadline_expired'); self.assertAlmostEqual(a['overlap_s'],1.1,delta=.011)
        self.assertEqual(rr['tail_start']['keys'],['w']); self.assertEqual(rr['watchdog_only']['keys'],[])
        self.assertNotIn(4,rr['watchdog_only']['done'])


if __name__=='__main__':
    unittest.main()
