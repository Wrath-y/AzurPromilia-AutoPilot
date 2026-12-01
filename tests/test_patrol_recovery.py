"""Recovery capabilities and queued starts using synthetic routes and a fake runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from skibo.engine import EngineRuntime
from skibo.server.api import Api
from src.autopilot.brain import Command
from src.autopilot.runner import AutopilotPatrolRunner
from src.map.map_data import WorldMap
from src.map.patrol_recovery import (ActionState, Candidate, FailureCode, LEGACY_KEY, POLICY_KEY,
                                     Policy, RouteExecutionFailure, altitude_ledger, policy_for)
from src.map.patrol_routes import PatrolRoute, RouteWaypoint
from src.map.wasd_navigation import NavigationError
from viewer.result import project_result


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.world = WorldMap('synthetic', [(-10., -10.), (100., -10.), (100., 10.), (-10., 10.)])
        self.route = PatrolRoute('110', 'test', tuple(RouteWaypoint(f'p{i}', float(i)*20., 0., altitude_seconds=2.)
                                                     for i in range(4)))
        report = {'pipeline_stopped': True}
        failure = RouteExecutionFailure('missing arrow', code=FailureCode.RECONFIRM_TIMEOUT,
                                        cursor=3, confirmed=('p1',), pulses=8, report=report)
        self.records = [dict(waypoint_index=i, waypoint_id=f'p{i}', status=status)
                        for i, status in enumerate(('completed', 'interrupted', 'fallback'))]
        self.candidate = Candidate.create(batch_id='batch', attempt_id='attempt', world=self.world, units=1.,
                                          route=self.route, failure=failure, records=self.records)
        self.runtime = EngineRuntime(Path(temp.name))
        self.task = self.runtime.task = SimpleNamespace(enabled=False, paused=False, config={POLICY_KEY: 'rejoin'},
            _patrol_recovery_candidates=(self.candidate,), _patrol_recovery_generation=0,
            validate_patrol_recovery=Mock(side_effect=lambda candidate, *_: candidate.validate(self.world, 1., self.route)))
        self.runner = self.runtime.runner = SimpleNamespace(start=Mock(return_value=True), resume=Mock(),
                                                            stop=Mock(return_value=True), cleanup_error=None)
        self.queue = []
        self.runtime._run_action = lambda _, action: self.queue.append(action) or True

    def token(self):
        return self.candidate.authorization(policy_for(self.task.config))

    def test_legacy_migration_and_altitude_evidence_are_conservative(self):
        self.assertEqual(policy_for({}), Policy.TELEPORT)
        self.assertEqual(policy_for({LEGACY_KEY: False}), Policy.TELEPORT)
        self.assertEqual(policy_for({LEGACY_KEY: True, POLICY_KEY: ''}), Policy.DEFER)
        self.assertEqual(policy_for({LEGACY_KEY: True, POLICY_KEY: 'teleport'}), Policy.TELEPORT)
        states = dict(altitude_ledger(self.route, self.records))
        self.assertEqual(states, dict(enumerate((ActionState.COMPLETED, ActionState.DISPATCHED_OR_UNKNOWN,
                                                ActionState.NOT_SENT, ActionState.NOT_SENT))))
        self.assertEqual(self.candidate.suppress_altitude, {0, 1})

    def test_only_one_queued_launch_and_nearby_policy_discloses_tp(self):
        view = self.runtime.snapshot()['recovery']
        self.assertEqual(view['execution'], 'teleport')
        self.assertEqual(view['waypoint'], 4)
        self.assertEqual(view['pending'], 1)
        launch = self.runtime.prepare_recovery(view['token'])
        self.assertTrue(self.runtime.start(recovery=launch))
        self.assertNotIn('recovery', self.runtime.snapshot())
        with self.assertRaises(RuntimeError):
            self.runtime.start(recovery=launch)
        self.queue.pop(0)()
        self.runner.start.assert_called_once()
        self.assertIs(self.task._patrol_recovery_launch, launch)
        self.runner.resume.assert_not_called()
        with self.assertRaises(ValueError):
            self.runtime.prepare_recovery(view['token'])

    def test_stop_cancels_queued_attempt_and_invalidates_token(self):
        token = self.token()
        self.runtime.start(recovery=self.runtime.prepare_recovery(token))
        self.runtime.stop()
        self.queue.pop(0)()
        self.runner.start.assert_not_called()
        with self.assertRaises(ValueError):
            self.runtime.prepare_recovery(token)

    def test_validation_is_repeated_after_queue_wait(self):
        launch = self.runtime.prepare_recovery(self.token())
        self.assertTrue(self.runtime.start(recovery=launch))
        self.route = PatrolRoute(self.route.route_id, 'edited', self.route.waypoints)
        with self.assertRaisesRegex(NavigationError, '已编辑'):
            self.queue.pop(0)()
        self.runner.start.assert_not_called()
        self.assertNotIn('recovery', self.runtime.snapshot())

    def test_policy_change_and_cleanup_failure_reject_old_token(self):
        token = self.token()
        self.task.config[POLICY_KEY] = 'defer'
        with self.assertRaises(ValueError):
            self.runtime.prepare_recovery(token)
        self.runner.cleanup_error = 'owned input release unconfirmed'
        self.assertNotIn('recovery', self.runtime.snapshot())
        with self.assertRaises(ValueError):
            self.runtime.prepare_recovery(self.token())

    def test_map_and_scale_identity_are_required(self):
        with self.assertRaises(NavigationError):
            self.candidate.validate(self.world, 2., self.route)
        with self.assertRaises(NavigationError):
            self.candidate.validate(WorldMap('another', self.world.boundary), 1., self.route)

    def test_api_never_coerces_recovery_to_ordinary_start(self):
        api = Api.__new__(Api)
        api.runtime = SimpleNamespace(start=Mock(), stop=Mock(), simulate=True)
        self.assertFalse(api.command('stop', recovery_token=self.token())['ok'])
        self.assertFalse(api.command('start', recovery_token=True)['ok'])
        api.runtime.start.assert_not_called()
        api.runtime.stop.assert_not_called()

    def test_only_whitelisted_stopped_type_with_released_keys_is_recoverable(self):
        runner = AutopilotPatrolRunner.__new__(AutopilotPatrolRunner)
        runner.task = object()
        runner.scheme_label = 'test'
        runner.act = SimpleNamespace(keys_released=lambda: True, cancelled=lambda: False)
        runner.passed = [{'point_id': 'p0', 'kind': 'skipped'}, {'point_id': 'p1', 'kind': 'bigmap_confirmed'},
                         {'point_id': 'corridor', 'kind': 'minimap_navigation_arrival',
                          'arrival_evidence': 'native_sift_ordered_cross_section'},
                         {'point_id': 'w1', 'kind': 'recorded_departure_action'}]
        runner.brain = SimpleNamespace(cursor=2)
        runner.counter = 4
        runner.auto_report = {'pipeline_stopped': True}
        command = Command(request='fail', route_failure=FailureCode.RECONFIRM_TIMEOUT)
        with patch('src.autopilot.runner.game_input_allowed', return_value=True):
            with self.assertRaises(RouteExecutionFailure) as caught:
                runner._request(command)
            self.assertEqual(caught.exception.confirmed, ('p1',))
            self.assertTrue(caught.exception.cleanup_confirmed())
            runner.auto_report['exit_interruption'] = 'focus'
            self.assertFalse(caught.exception.cleanup_confirmed())
        with patch('src.autopilot.runner.game_input_allowed', return_value=False):
            with self.assertRaises(NavigationError) as caught:
                runner._request(command)
            self.assertNotIsInstance(caught.exception, RouteExecutionFailure)

    def test_deferred_terminal_status_is_not_success(self):
        report = dict(status='configured route batch finished with deferred failures', finalized=True,
                      finished_at='2026-11-18T00:00:00Z', routes_completed=[{'route_id': '111', 'status': 'complete'}],
                      routes_failed=[{'route_id': '110', 'status': 'missing arrow'}])
        result = project_result(report, run_id='r', map_id='m', map_name='test', modified=0, route_ids=['110', '111'])
        self.assertEqual(result['outcome'], 'failure')
        self.assertIn('110', result['reason'])
