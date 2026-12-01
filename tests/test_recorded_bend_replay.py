"""末段真实坐标与假世界：比较物理转向和持键，不把 v16 的后续帧移植到新版轨迹。"""
import math
import unittest

from tests.test_parallel_altitude_replay import replay, sim


# f6301e3e... 的 w131→w263；保留 w217/218/220 的真实下降动作与弯后形状。
BEND = (
    ('w131', 1548.9144301945953, 863.2696597915857, 0.),
    ('w217', 1932.5040005786386, 989.7500195408466, -.2),
    ('w218', 1941.336161753297, 991.88123060512, -.3),
    ('w220', 1951.9975996528165, 985.9999609183069, -.1),
    ('w223', 1966.9939191204694, 973.5000879338099, 0.),
    ('w230', 1977.2464794907983, 958.2500341964815, 0.),
    ('w235', 1985.4974396296711, 936.7500537373285, 0.),
    ('w240', 2012.9820774076989, 879.0003321943932, 0.),
    ('w252', 2017.6509866134925, 809.1564458428287, 0.),
    ('w263', 2019.219473267391, 753.5443395235325, 0.),
)
# 两种不同入口：第一个从动作前稳定飞入；第二个直接从日志中 w220 完成时的估计姿态冷启动。
ENTRIES = {
    'approach': dict(cursor=1, origin=BEND[0][1:3], heading=18., until='w235'),
    'post_action': dict(cursor=4, origin=(1927.1633058499272, 982.606258784846),
                        heading=92.12309434109845, camera=39.71223949213288, until='w235'),
}


def dropout_reader(world, clock):
    reader = sim.FakeReader(world)
    good = reader.read_frame
    start = clock.t

    previous = [world.heading]

    def read(frame):
        elapsed = clock.t-start
        # 保留原单张拒识的分数和相对上一合格方向的差；raw 不等于可用观测。
        if 3.27 <= elapsed < 3.37:
            return sim.ArrowReading(heading=None, raw_heading=(previous[0]-12.06)%360.,
                                    score=.7718, margin=.05, sigma_deg=6.2, reason='score')
        if elapsed >= 5.08:
            return sim.ArrowReading(heading=None, score=.76, margin=.04, reason='score')
        accepted = good(frame)
        previous[0] = accepted.heading
        return accepted

    reader.read_frame = read
    return reader


ENTRIES['post_dropout'] = dict(ENTRIES['post_action'], reader=dropout_reader)


def sustained_dropout_reader(world, clock):
    reader = dropout_reader(world, clock)
    ordinary = reader.read_frame
    start = clock.t
    reader.read_frame = lambda frame: (ordinary(frame) if clock.t-start < 3.27 else
                                       sim.ArrowReading(heading=None, raw_heading=world.heading,
                                                        score=.77, margin=.05, reason='score'))
    return reader


ENTRIES['sustained_dropout'] = dict(ENTRIES['post_action'], reader=sustained_dropout_reader, until='w252')


def distance_to_leg(x, y, a, b):
    dx, dy = b[1]-a[1], b[2]-a[2]
    along = max(0., min(1., ((x-a[1])*dx + (y-a[2])*dy)/(dx*dx + dy*dy)))
    return math.hypot(x-a[1]-along*dx, y-a[2]-along*dy)


def measure(entry, recorded, map_rings=None):
    rr = replay(route_rows=BEND, dense=False, segment=ENTRIES[entry], recorded=recorded, map_rings=map_rings)
    # 只量目标点 w223/w230 及到 w235 的转弯窗口；不把完成后 _shutdown 的正常松 W 算作刹车。
    track = [r for r in rr['segment_track'] if 4 <= r[1] <= 6]
    started = next((t for t, i, x, y, camera, held in track if held), None)
    end = rr['segment_track'][-1][0] if rr['segment_track'] else 0.
    edges = [e for e in rr['edges'] if started is not None and started <= e['at'] < end-1e-7]
    offsets = [min(distance_to_leg(x, y, a, b) for a, b in zip(BEND[2:7], BEND[3:8])) / sim.U
               for _, _, x, y, _, _ in track]
    # 实际模拟位移和弯道整体前进方向的点积，计量回追里程而不是用命令标签猜轨迹。
    dx, dy = BEND[6][1]-BEND[3][1], BEND[6][2]-BEND[3][2]
    backtrack = sum(max(0., -((b[2]-a[2])*dx+(b[3]-a[3])*dy))
                    for a,b in zip(track,track[1:])) / (math.hypot(dx,dy)*sim.U)
    return dict(entry=entry, recorded=recorded, reached=rr['horizon_completed'], error=rr['error'],
                passed=[p['point_id'] for p in rr['published_passes']], passes=rr['passed'],
                w_releases=sum(e['kind']=='up' and e['value']=='w' for e in edges),
                brakes=sum(e['kind']=='down' and e['value']=='s' for e in edges),
                max_offset_m=max(offsets, default=None), backwards_m=backtrack,
                reapproaches=sum(e['event']=='stall' and e.get('reason')=='reapproach' and
                                 e.get('cursor') in (4, 5, 6) for e in rr['events']),
                actions=[(a['id'], a['status']) for a in rr['actions']], edges=rr['edges'], track=rr['segment_track'],
                plans=[e for e in rr['events'] if e['event']=='corner_plan' and e.get('cursor') in (4, 5, 6)])


class RecordedBendReplayTests(unittest.TestCase):
    def test_editor_route_keeps_two_short_leg_stops(self):
        rr = measure('approach', False)
        self.assertTrue(rr['reached'], rr['error'])
        self.assertEqual([p['plan']['reason'] for p in rr['plans'][:2]], ['legs_too_short']*2)
        self.assertEqual((rr['w_releases'], rr['brakes']), (2, 2))
        self.assertEqual(rr['passed'], [p[0] for p in BEND[1:7]])

    def test_recorded_shape_sequence_and_actual_w_edges(self):
        for entry in ('approach', 'post_action'):
            with self.subTest(entry=entry):
                rr = measure(entry, True)
                self.assertTrue(rr['reached'], rr['error'])
                self.assertEqual(rr['passed'], [p[0] for p in BEND[ENTRIES[entry]['cursor']:7]])
                self.assertEqual(rr['actions'], [(p[0], 'completed') for p in BEND[1:4]] if entry=='approach' else [])
                self.assertEqual((rr['w_releases'],rr['brakes'],rr['reapproaches']), (0,0,0))
                self.assertTrue(all(p.get('arrival_evidence')=='native_sift_ordered_cross_section'
                                    for p in rr['passes'][-3:]))
                if entry=='approach':
                    self.assertLess(rr['backwards_m'], .25)
                    self.assertLess(rr['max_offset_m'], 3.)
                self.assertTrue(all(p.get('kind') != 'skipped' for p in rr['passes']))
                self.assertLess(rr['max_offset_m'], 10.)

    def test_dropouts_cannot_substitute_for_turn_evidence(self):
        old = measure('post_dropout', False)
        self.assertFalse(old['reached']); self.assertIn('重确认超时', old['error'])
        rr = measure('post_dropout', True)
        for p in rr['passes']:
            if p.get('arrival_evidence')=='native_sift_ordered_cross_section':
                self.assertLess(p['captured_at'], 105.08)
                self.assertFalse(103.27 <= p['captured_at'] < 103.37)
        self.assertTrue(rr['reached'], rr['error'])
        self.assertEqual((rr['w_releases'],rr['brakes']), (0,0))
        self.assertFalse(any(e['kind']=='down' and e['value']=='w' and e['at']>=135.08 for e in rr['edges']))

    def test_sustained_weak_arrows_cannot_repeat_shape_grace(self):
        rr = measure('sustained_dropout', True)
        self.assertFalse(rr['reached']); self.assertTrue(rr['error'])
        self.assertFalse(any(e['kind']=='down' and e['value']=='w' and e['at']>=133.27 for e in rr['edges']))
        self.assertFalse(any(p.get('arrival_evidence')=='native_sift_ordered_cross_section' and
                             p['captured_at']>=103.27 for p in rr['passes']))
