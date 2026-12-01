"""派生辅助键提交、真实缺口和源手势只消费一次的反例。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from src.autopilot.recorded_feedback_runner import FeedbackOwner, RecordedFeedbackRunner
from src.map.input_timeline import Edge, ReplayDenied
from src.map.recorded_route_edit import project
from src.tasks.input_track_policy import RECORDED_V32
from tests.test_route_workbench_execution import recorded, edited


class FeedbackBoundaryTests(unittest.TestCase):
    def test_source_gap_remains_explicit_and_not_merged_into_chord(self):
        route = recorded()
        route['input_track']['samples'][3]['segment'] = 2
        for p in route['input_track']['samples'][4:]:
            p['segment'] = 2
        for a in route['input_track']['intervals'][1:]:
            a['segment'] = 2
        # 直接投影已绑定的合法分段源；不把缺口当编辑成功的新定位。
        route['input_track']['intervals'][0]['end'] = 2.
        result = edited(route)
        self.assertTrue(any(leg.gap for leg in project(result)))
        self.assertTrue(all(not l.gap for l in project(result) if l.start_t >= 3.))

    def test_final_commit_rejects_expired_evidence_after_slow_permission(self):
        clock = [10.]
        sent = []
        class IO:
            def down(self, key, permission):
                clock[0] += .06
                permission()
                sent.append(key)
                return True
            def up(self, key):
                return True
        owner = FeedbackOwner(IO(), lambda: True, 100., clock=lambda: clock[0], policy=RECORDED_V32)
        owner.evidence_until = 10.05
        with self.assertRaises(ReplayDenied):
            owner.apply(Edge(0., 'down', 'Space', until=.2), 10.,
                        admission=lambda _: owner.evidence_until)
        self.assertFalse(sent)
        owner.close()

    def test_preconsumed_space_is_subtracted_from_signed_net(self):
        result = edited(recorded())
        runner = object.__new__(RecordedFeedbackRunner)
        runner.feedback_legs = project(result)
        selected = next(i for i, leg in enumerate(runner.feedback_legs) if leg.edited)
        runner.route = [dict(_feedback_index=selected)]
        runner.brain = SimpleNamespace(cursor=0)
        runner._leg_clock, runner._leg_index = None, None
        runner._feedback_pending = {}
        runner._takeoff_consumed = result['input_track']['intervals'][0]
        clock = runner._current_leg(10.)
        self.assertEqual(clock.leg.net_seconds, -1.)
        self.assertEqual(clock.leg.vertical_due(.5, 0.), {'Space': 0., 'Ctrl': .5})
        self.assertIs(runner._current_leg(11.), clock)

    def test_double_space_gesture_checks_flight_only_after_both_presses(self):
        actions = [dict(id='a', key='Space', start=1., end=1.05, phase='takeoff', segment=0),
                   dict(id='b', key='Space', start=1.17, end=1.22, phase='takeoff', segment=0)]
        calls = []
        runner = object.__new__(RecordedFeedbackRunner)
        runner.source_route = dict(input_track=dict(intervals=actions))
        runner._consumed_gestures = set()
        runner._feedback_reports = []
        runner.task = SimpleNamespace(_patrol_budget=lambda: None, _patrol_world_guard=lambda: True,
            sleep=lambda seconds: calls.append(('gap', round(seconds, 2))),
            _flight=SimpleNamespace(takeoff_key='Space', release_all=lambda: True,
                hold=lambda key, seconds, **kw: calls.append((key, round(seconds, 2))) or True),
            _patrol_flight_state=lambda _: len([c for c in calls if c[0] == 'Space']) == 2)
        runner._source_takeoff(actions[0])
        self.assertEqual(calls, [('Space', .05), ('gap', .12), ('Space', .05)])
        self.assertEqual(runner._consumed_gestures, {'a', 'b'})

    def test_split_gesture_consumed_once_using_full_source_duration(self):
        calls = []
        source = dict(id='landing', key='Ctrl', start=2., end=4., phase='landing', segment=1)
        runner = object.__new__(RecordedFeedbackRunner)
        runner.source_route = dict(input_track=dict(intervals=[source]))
        runner._consumed_gestures = set()
        runner._feedback_reports = []
        runner.task = SimpleNamespace(_flight=SimpleNamespace(descend_key='Ctrl',
            release_all=lambda: True, hold=lambda key, duration, **kw: calls.append((key, duration)) or True),
            _patrol_ground_guard=lambda: True, _patrol_flight_state=lambda _: False)
        runner._consume_boundary(SimpleNamespace(intervals=[dict(source, end=3.)]))
        runner._consume_boundary(SimpleNamespace(intervals=[dict(source, start=3.)]))
        self.assertEqual(calls, [('Ctrl', 2.)])
        self.assertEqual(runner._consumed_gestures, {'landing'})
