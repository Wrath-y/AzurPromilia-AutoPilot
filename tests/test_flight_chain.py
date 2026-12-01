"""完整原几何前缀；设备与世界均为固定步长替身。"""
from dataclasses import replace
import json
import math
import unittest

from src.autopilot.flight_chain import ChainPilot
from src.autopilot.guidance import project
from src.map.flight_chain import compile_chain
from src.map.flight_nodes import compile_nodes
from tests.test_flight_corner import DT, FIXTURE, Motion, RATE, START, UNITS


class FlightChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE.is_file():
            raise unittest.SkipTest('需要本机只读路线夹具')
        cls.original = FIXTURE.read_bytes()
        route = json.loads(cls.original)['maps']['sprout_valley']['routes']['r-efed79f5']
        cls.plan = compile_nodes(route['input_track'], route['waypoints'])
        cls.chain = compile_chain(cls.plan, speed=6., delay=.15, rate=RATE)

    def simulate(self, *, delay=.15, fault=None):
        pilot = ChainPilot(self.chain, start=START)
        motion = Motion(self.plan.nodes[0].xy, self.chain.pieces[0].heading, delay=delay)
        trace, receipts = [], []
        active = None
        for _ in range(math.ceil(45/DT)+1):
            fix, now = motion.observe(), motion.now
            if fault == 'stale' and 5. < now-START < 5.1:
                fix = trace[-1][0]
            if fault == 'course' and 5. < now-START < 5.1:
                fix = replace(fix, course=(fix.course+90.) % 360.)
            intent = pilot.step(fix, now)
            trace.append((fix, intent))
            if not intent.forward and intent.reason != 'recorded_preparation':
                break
            if intent.vertical and active is None:
                active = (self.plan.actions[pilot.action_index-1], now)
            if intent.reason == 'await_release' and active is not None:
                action, began = active
                up = began+action.seconds
                self.assertLessEqual(up, now)
                self.assertLess(now-up, DT+1e-8)
                receipts.append((action.source_id, up-began))
                if fault != 'missing':
                    pilot.release_receipt(action.source_id, up-began, confirmed=fault != 'unknown')
                active = None
            motion.advance(intent)
        return pilot, trace, receipts

    def test_full_source_prefix_and_climbs(self):
        pilot, trace, receipts = self.simulate()
        self.assertEqual(trace[-1][1].reason, 'path_end', (trace[-1], pilot.cursor, len(self.chain.pieces)))
        self.assertEqual(self.plan.until, 20.)
        self.assertEqual(FIXTURE.read_bytes(), self.original)
        self.assertEqual(pilot.credited, ['k2', 'k3', 'k4', 'k5'])
        self.assertEqual([key for key, _ in receipts], pilot.credited)
        for (_, seconds), action in zip(receipts, self.plan.actions):
            self.assertAlmostEqual(seconds, action.seconds, places=9)
        self.assertTrue(all(intent.forward for _, intent in trace[:-1] if intent.reason != 'recorded_preparation'))
        self.assertTrue(all(a[1].progress <= b[1].progress for a,b in zip(trace, trace[1:])))
        self.assertAlmostEqual(trace[-1][1].progress, self.plan.progress[-1])
        self.assertTrue(all(intent.vertical in ('Space', None) for _, intent in trace))
        anchors = dict(zip((n.t for n in self.plan.nodes), self.plan.progress))
        starts = [intent.progress for i, (_, intent) in enumerate(trace) if intent.vertical
                  and (i == 0 or trace[i-1][1].vertical is None)]
        self.assertEqual(len(starts), 4)
        for progress, action in zip(starts, self.plan.actions):
            self.assertTrue(0 <= (progress-anchors[action.start_t])/UNITS <= .25)
        self.assertEqual([key for key, _ in pilot.release_offsets], pilot.credited)
        # 匀速替身只保时长，不能把这个结果冒称保持原松键的空间落点。
        self.assertTrue(all(-4.1 < offset < -2.5 for _, offset in pilot.release_offsets))
        original = tuple(zip(self.plan.nodes, self.plan.nodes[1:]))
        self.assertLess(max(min(math.dist(fix.xy, project(fix.xy, a.xy, b.xy)[1]) for a,b in original)
                            for fix,_ in trace)/UNITS, 1.8)

    def test_delay_matrix_reports_only_tested_combinations(self):
        for delay in (.05, .10, .15, .20, .25, .30, .40, .60):
            with self.subTest(delay=delay):
                pilot, trace, _ = self.simulate(delay=delay)
                if delay <= .30:
                    self.assertEqual(trace[-1][1].reason, 'path_end')
                    self.assertEqual(len(pilot.credited), 4)
                else:
                    self.assertEqual(trace[-1][1].reason, 'chain_tracking_lost')
                    self.assertEqual(pilot.credited, [])

    def test_unreliable_observation_and_receipts_stop(self):
        for fault, reason in (('stale', 'nonfresh_observation'), ('course', 'course_unconfirmed'),
                              ('unknown', 'unknown_receipt'), ('missing', 'release_timeout')):
            with self.subTest(fault=fault):
                pilot, trace, _ = self.simulate(fault=fault)
                self.assertEqual(trace[-1][1].reason, reason)
                self.assertEqual(pilot.credited, [])
        pilot, trace, _ = self.simulate(delay=.60)
        self.assertIn(trace[-1][1].reason, ('chain_tracking_lost', 'ordered_progress_unconfirmed'))
        self.assertLess(pilot.progress, self.plan.progress[-1])

    def test_infeasible_chain_and_required_turn_are_rejected(self):
        with self.assertRaises(ValueError):
            compile_chain(self.plan, speed=16., delay=.15, rate=RATE)
        nodes = tuple(replace(n, required=True) if 4.87 < n.t < 4.88 else n for n in self.plan.nodes)
        with self.assertRaises(ValueError):
            compile_chain(replace(self.plan, nodes=nodes), speed=6., delay=.15, rate=RATE)
