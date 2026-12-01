"""手飞后处理：内存合成观测和只读按键替身；不打开游戏、不读写用户数据。"""
import math
import unittest
from collections import defaultdict
from copy import deepcopy
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

from skibo.recording_observer import ForegroundSource
from skibo.recording_trace import Trace


WORLD = SimpleNamespace(boundary=[(-5000,-5000),(5000,-5000),(5000,5000),(-5000,5000)], holes=[],
                        teleports=[dict(x=0., y=0.)], bosses=[])


def recording(samples):
    trace = Trace('test-map', '长按空格', 0.)
    for stamp, xy, phase in samples:
        trace.frame(stamp, xy, None, phase)
    trace.finish(trace.frame_at+.01)
    return trace


def interval(keys, a, b, seg=1):
    return seg, keys, a, b, True


def straight(count=101, speed=1.):
    return recording((i*.1, (speed*i, 0.), 'airborne') for i in range(count))


def noisy(count):
    # 锯齿、高频平移键切换、原地等待、直角与掉头，均不靠随机数或真实系统时钟。
    def position(i):
        n = count//4
        if i < n:
            return .45*math.sin(i), .45*math.cos(i)
        jitter = 3.5*(-1 if i%2 else 1)
        if i < 2*n:
            return (i-n)*.65, jitter
        if i < 3*n:
            return n*.65+jitter, (i-2*n)*.65
        return n*.65+jitter, (4*n-i)*.65
    trace = recording((.1*i, position(i), 'airborne') for i in range(count))
    for i in range(count//4, count-2, 2):
        trace.intervals.append(interval(('W','A') if i%4 else ('W','D'), .1*i, .1*(i+2)))
    return trace


class TraceGeometryTests(unittest.TestCase):
    def assert_audited(self, trace, result):
        source = {a['id']:a for a in trace.actions() if a['confirmed'] and a['kind'] in ('ascend','descend')}
        rows = {w['id']:w for w in result['route']['waypoints']}
        parts = defaultdict(list)
        for group in result['altitude_groups']:
            row = rows[group['waypoint_id']]
            self.assertNotIn('altitude_mode', row)
            self.assertEqual(row['altitude_seconds'], 0.)
            self.assertAlmostEqual(group['net_seconds'], math.fsum(p['seconds'] for p in group['inputs']))
            for p in group['inputs']:
                self.assertGreater(p['end'], p['start'])
                sign = 1 if source[p['id']]['kind'] == 'ascend' else -1
                self.assertAlmostEqual(p['seconds'], sign*(p['end']-p['start']))
                parts[p['id']].append(p)
        self.assertEqual(set(source), set(parts))
        for aid, pieces in parts.items():
            self.assertAlmostEqual(source[aid]['start'], pieces[0]['start'])
            self.assertAlmostEqual(source[aid]['end'], pieces[-1]['end'])
            for prev, nxt in zip(pieces, pieces[1:]):
                self.assertAlmostEqual(prev['end'], nxt['start'])

    def test_signed_net_before_quantization_including_zero_and_subresolution(self):
        for up, down, quantized in ((.5,1.,-.5), (.04,.08,0.), (.56,.56,0.)):
            with self.subTest(up=up, down=down):
                tr = straight()
                tr.intervals += [interval(('W',),0.,5.), interval(('Space',),1.,1.+up),
                                 interval(('Ctrl',),2.,2.+down)]
                result = tr.full_draft(WORLD)
                self.assert_audited(tr, result)
                g = result['altitude_groups']
                self.assertTrue(all(v['mode']=='smooth' for v in g))
                self.assertAlmostEqual(sum(v['net_seconds'] for v in g),up-down)
                spans = [a for a in result['route']['input_track']['intervals'] if a['key'] in ('Space','Ctrl')]
                self.assertEqual([a['key'] for a in spans],['Space','Ctrl'])
                self.assertAlmostEqual(spans[0]['end']-spans[0]['start'],up)
                self.assertAlmostEqual(spans[1]['end']-spans[1]['start'],down)

    def test_shape_independent_of_short_maneuver_before_corner(self):
        xy = [(0.,0.), (10.86,30.56), (12.71,36.24), (25.09,113.71)]
        tr = recording((i*.8, p, 'airborne') for i,p in enumerate(xy))
        for strength in (0,50,100):
            with self.subTest(strength=strength):
                tr.intervals=[]
                expected=tr.full_draft(WORLD,strength)['route']['waypoints']
                tr.intervals=[interval(('Ctrl',),1.58,1.61)]
                route=tr.full_draft(WORLD,strength)['route']
                self.assertEqual(route['waypoints'],expected)
                action,=route['input_track']['intervals']
                self.assertEqual((action['start'],action['end']),(1.58,1.61))

    def test_local_representative_keeps_midflight_and_distant_actions_off_tp(self):
        tr = straight(1001)
        tr.intervals += [interval(('W',),0.,90.), interval(('Space',),20.,20.5),
                         interval(('Ctrl',),20.8,21.8), interval(('Space',),45.,45.5)]
        result = tr.full_draft(WORLD)
        self.assert_audited(tr, result)
        self.assertEqual([(a['key'],a['start']) for a in result['route']['input_track']['intervals']],
                         [('W',0.),('Space',20.),('Ctrl',20.8),('Space',45.)])
        self.assertTrue(all(p['altitude_seconds']==0. for p in result['route']['waypoints']))

    def test_initial_stop_climb_stays_on_origin_and_partial_overlap_is_split(self):
        tr = recording((i*.1, (max(0.,i-50),0.), 'ground' if i < 10 else 'airborne') for i in range(150))
        tr.intervals += [interval(('Space',),1.,2.5), interval(('Ctrl',),6.,9.), interval(('W',),7.,8.),
                         interval(('Space',),10.,11.)]
        result = tr.full_draft(WORLD)
        self.assert_audited(tr, result)
        g = result['altitude_groups']
        self.assertEqual([(r['mode'], r['net_seconds']) for r in g],
                         [('stop',1.5), ('stop',-1.), ('smooth',-1.), ('stop',-1.), ('stop',1.)])
        self.assertEqual(g[0]['waypoint_id'], 'w1')
        self.assertEqual(result['route']['waypoints'][0]['altitude_seconds'], 0.)
        self.assertEqual([(a['start'],a['end'],a['phase']) for a in result['route']['input_track']['intervals']
                          if a['key']=='Space'], [(1.,2.5,'air'),(10.,11.,'air')])

    def test_corner_inside_vertical_action_splits_exact_time(self):
        tr = recording((i*.1, (min(i,50),max(0,i-50)), 'airborne') for i in range(110))
        tr.intervals += [interval(('Space',),3.,7.), interval(('W',),2.,8.)]
        result = tr.full_draft(WORLD)
        self.assert_audited(tr, result)
        self.assertEqual([g['net_seconds'] for g in result['altitude_groups']], [4.])
        self.assertIn('w51',[w['id'] for w in result['route']['waypoints']])
        space, = [a for a in result['route']['input_track']['intervals'] if a['key']=='Space']
        self.assertEqual((space['start'],space['end']), (3.,7.))

    def test_overflow_with_reversals_splits_net_using_only_actual_samples(self):
        tr = straight(800, speed=.015)
        tr.intervals += [interval(('W',),1.,73.), interval(('Space',),2.,28.), interval(('Ctrl',),30.,50.),
                         interval(('Space',),51.,72.)]
        result = tr.full_draft(WORLD)
        self.assert_audited(tr, result)
        self.assertEqual([g['net_seconds'] for g in result['altitude_groups']], [26.,-20.,21.])
        for p in result['route']['waypoints']:
            self.assertEqual((p['x'],p['y']), (tr.points[int(p['id'][1:])-1]['x'],0.))
        tr.intervals = [interval(('Space',),.1,65.4)]
        result = tr.full_draft(WORLD)
        self.assert_audited(tr, result)
        self.assertAlmostEqual(sum(g['net_seconds'] for g in result['altitude_groups']), 65.3)
        self.assertEqual(len(result['route']['input_track']['intervals']), 1)

    def test_phase_and_gap_endpoints_including_singleton(self):
        tr = recording([(0.,(0,0),'airborne'), (1.,(1,0),'airborne'), (2.,(2,0),'ground'),
                        (3.,(3,0),'airborne'), (4.,(4,0),'airborne'), (7.,(10,0),'airborne'),
                        (10.,(20,0),'airborne'), (11.,(30,0),'airborne')])
        tr.intervals += [interval(('Space',),.1,.8), interval(('Ctrl',),3.,3.6),
                         interval(('Ctrl',),10.,10.5,3)]
        result = tr.full_draft(WORLD,100)
        self.assert_audited(tr, result)
        rows = result['route']['waypoints']
        self.assertEqual([rows[i]['x'] for i in result['gap_edges']], [10.,20.])
        self.assertEqual([rows[i-1]['x'] for i in result['gap_edges']], [4.,10.])
        self.assertEqual(len(result['altitude_groups']),3)
        self.assertEqual(result['stats'], dict(samples=8,waypoints=len(rows),gaps=2))
        self.assertEqual(result['route']['follow_mode'], 'recorded_path')
        self.assertEqual([i for i, p in enumerate(rows) if p.get('recording_gap_before')], result['gap_edges'])
        # 单独导出第三段没有前一段，段首不能带一个不存在的入段缺口。
        self.assertEqual(tr.draft(3,WORLD)['route']['waypoints'],
                         [{**{k:v for k,v in p.items() if k != 'recording_gap_before'},
                           'track_t': p['track_t']-10.} for p in rows[-2:]])
        self.assertEqual(tr.full_draft(WORLD,100), result)

    def test_singletons_only_and_failed_draft_do_not_fabricate_samples(self):
        tr = recording([(0.,(0,0),'ground'), (3.,(0,0),'ground')])
        result = tr.full_draft(WORLD)
        self.assertEqual(result['gap_edges'], [1])
        self.assertEqual(result['stats']['waypoints'],2)
        with self.assertRaises(ValueError):
            tr.draft(1,WORLD)
        for strength in (True,-1,101,2.5):
            with self.assertRaises(ValueError):
                tr.full_draft(WORLD, strength)
        with self.assertRaises(ValueError):
            recording([(0.,(1,1),'ground')]).full_draft(WORLD)
        tr = straight(2)
        tr.intervals += [interval(('Space',),.01,.09), interval(('W',),.03,.05)]
        # 形状只有两点，也足以保留独立的亚帧输入时钟。
        track=tr.full_draft(WORLD)['route']['input_track']
        self.assertEqual([(a['start'],a['end']) for a in track['intervals']],[(.01,.09),(.03,.05)])

    def test_no_truncation_at_waypoint_limit(self):
        tr = recording((i*.1, (i,3.*(-1)**i), 'airborne' if i%2 and i<2000 else 'ground') for i in range(2500))
        with self.assertRaisesRegex(ValueError, '2048'):
            tr.full_draft(WORLD, 0)
        self.assertEqual(len(tr.points),2500)

    def test_sprint_overlaps_exactly_and_only_high_bit_is_observed(self):
        source = object.__new__(ForegroundSource)
        source.gui = SimpleNamespace(GetForegroundWindow=lambda: 11)
        source.foreground = Mock(return_value=(11,22))
        source.key_state = lambda vk: -32767 if vk == 0x10 else 1
        self.assertEqual(source.keys((11,22)), {'Shift'})
        tr = Trace('test-map','双击空格',0.)
        for i in range(80):
            keys = set()
            if 4 <= i < 35 or i >= 75: keys.add('Shift')
            if 5 <= i < 25: keys.add('W')
            if 10 <= i < 30: keys.add('A')
            if 15 <= i < 20: keys.add('Space')
            if 20 <= i < 26: keys.add('Ctrl')
            tr.frame(i*.1,(min(i,18),max(0,i-18)),None,'airborne')
            tr.keys(i*.1, keys)
        tr.finish(8.)
        expected = [(4,5,[]),(5,10,['W']),(10,15,['W','A']),(15,20,['W','A','Space']),
                    (20,25,['W','A','Ctrl']),(25,26,['A','Ctrl']),(26,30,['A']),(30,35,[])]
        raw = [a for a in tr.actions() if a['kind'] == 'sprint']
        self.assertFalse(raw[-1]['confirmed'])
        self.assertEqual([(round(a['start']*10),round(a['end']*10),a['keys'][1:]) for a in raw[:-1]],expected)
        self.assertTrue(all(a['keys'][0]=='Shift' for a in raw))
        result = tr.full_draft(WORLD)
        self.assert_audited(tr, result)
        intervals = result['route']['input_track']['intervals']
        self.assertEqual([(round(a['start']*10),round(a['end']*10)) for a in intervals if a['key']=='Shift'],
                         [(4,35),(75,79)])
        self.assertTrue(any('松开' in s for s in result['route']['input_track']['issues']))
        self.assertFalse(any('sprint_intervals' in w for w in result['route']['waypoints']))

    def test_large_noisy_traces_benchmark_and_source_immutability(self):
        for n in (1000,2000,4000):
            with self.subTest(n=n):
                tr = noisy(n)
                before = deepcopy(tr.snapshot(0.))
                durations = []
                for _ in range(3):
                    start = perf_counter()
                    result = tr.full_draft(WORLD)
                    durations.append(perf_counter()-start)
                rows = result['route']['waypoints']
                self.assertLess(len(rows),16)
                self.assertGreaterEqual(len(rows),4)
                k = n//4
                for target in ((.65*k,0.),(.65*k,.65*k)):
                    self.assertTrue(any(math.dist((w['x'],w['y']),target) < 6. for w in rows))
                for w in rows:
                    source = tr.points[int(w['id'][1:])-1]
                    self.assertLessEqual(math.dist((w['x'],w['y']), (source['x'],source['y'])),6.000001)
                self.assertEqual(tr.snapshot(0.),before)
                self.assertEqual(tr.full_draft(WORLD), result)
                self.assertLess(median(durations),2.)
                print(f'{n} samples -> {len(rows)} waypoints; median full_draft {1000*median(durations):.1f} ms')

    def test_filtered_curve_is_bounded_but_pinned_samples_are_exact(self):
        tr = recording((i*.1,(i*.5,20*math.sin(i/35)+1.4*(-1)**i),'airborne') for i in range(300))
        tr.intervals.append(interval(('Space',),10.,10.3))
        result = tr.full_draft(WORLD)
        rows = result['route']['waypoints']
        pins = {rows[0]['id'], rows[-1]['id']}
        ordinary = []
        for w in rows:
            raw = tr.points[int(w['id'][1:])-1]
            difference = math.dist((w['x'],w['y']), (raw['x'],raw['y']))
            if w['id'] in pins:
                self.assertEqual(difference,0.)
            else:
                ordinary.append(difference)
        self.assertTrue(any(d > 1. for d in ordinary))
        self.assertLessEqual(max(ordinary),6.)

    def test_smoothing_changes_density_and_preserves_sharp_out_and_back(self):
        tr = recording((i*.1,(i,2.1*(-1)**i),'airborne') for i in range(200))
        low, high = (tr.full_draft(WORLD,x)['route']['waypoints'] for x in (0,100))
        self.assertLess(len(high),len(low)//10)
        self.assertEqual(high[0],low[0]); self.assertEqual(high[-1],low[-1])
        sparse = recording([(0.,(0.,0.),'airborne'), (.2,(12.,0.),'airborne'), (.4,(0.,0.),'airborne')])
        self.assertEqual([w['x'] for w in sparse.full_draft(WORLD,100)['route']['waypoints']], [0.,12.,0.])
        for end in ((0.,0.),(4.,8.)):
            tr = recording((i*.1, (5*i,0.) if i <= 20 else
                            (100+(end[0]-100)*(i-20)/20,end[1]*(i-20)/20), 'airborne') for i in range(41))
            rows = tr.full_draft(WORLD,100)['route']['waypoints']
            self.assertIn((100.,0.), [(w['x'],w['y']) for w in rows])


if __name__ == '__main__':
    unittest.main()
