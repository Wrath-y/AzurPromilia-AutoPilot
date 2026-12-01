"""发现与定位共用原帧；仅内存替身，不触发真实输入。"""
from collections import deque
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock

from src.autopilot.localizer import Fix
from src.autopilot.runner import AutopilotPatrolRunner, _DiscoveryFixResult


class DiscoverySourceScheduleTests(unittest.TestCase):
    def fixture(self):
        runner = AutopilotPatrolRunner.__new__(AutopilotPatrolRunner)
        runner.clock = SimpleNamespace(perf_counter=lambda: 10.1)
        runner.units = 3.2768
        runner._refresh_endpoint = lambda now: (None, '')
        runner._discovery_fix_lock = threading.Lock()
        runner._discovery_fix_pending = None
        runner._discovery_fix_stamps = deque(maxlen=16)
        runner.pipeline = SimpleNamespace(fix=SimpleNamespace(take=lambda: None, submit=Mock(return_value=True)),
                                          report_lock=threading.RLock())
        journal = SimpleNamespace(shared_icon_epoch=3, report={}, accept_binding_fix=Mock())
        runner.task = SimpleNamespace(_discoveries=journal, _patrol_active_route_id='202')
        source = dict(frame_id='run:1', captured_at=10., route_id='202', icon_epoch=3)
        return runner, journal, source

    def test_discovery_request_cannot_take_navigation_worker_slot(self):
        runner, _, source = self.fixture()
        frame = object()
        runner._queue_discovery_fix(frame, 10., (4., 5.), source)
        self.assertIs(runner._discovery_fix_pending[0], frame)
        self.assertFalse(runner._submit_pending_discovery_fix(10.1))
        runner.pipeline.fix.submit.assert_not_called()
        self.assertIsNone(runner._discovery_fix_pending)
        runner._remember_discovery_fix(10.)
        runner._queue_discovery_fix(frame, 10., (4., 5.), source)
        self.assertIsNone(runner._discovery_fix_pending)

    def test_pending_keeps_only_latest_and_rejects_context_reset_or_stale(self):
        runner, journal, source = self.fixture()
        runner._queue_discovery_fix(object(), 10., (4., 5.), source)
        second = object()
        runner._queue_discovery_fix(second, 10.05, (4., 5.), dict(source, captured_at=10.05, frame_id='run:2'))
        self.assertIs(runner._discovery_fix_pending[0], second)
        journal.shared_icon_epoch += 1
        self.assertFalse(runner._submit_pending_discovery_fix(10.1))
        runner.pipeline.fix.submit.assert_not_called()
        journal.shared_icon_epoch = 3
        runner._queue_discovery_fix(object(), 10., (4., 5.), source)
        self.assertFalse(runner._submit_pending_discovery_fix(10.8))
        runner.pipeline.fix.submit.assert_not_called()

    def test_endpoint_budget_excludes_discovery_retry(self):
        runner, _, source = self.fixture()
        runner._queue_discovery_fix(object(), 10., (4., 5.), source)
        runner._refresh_endpoint = lambda now: (object(), '')
        self.assertFalse(runner._submit_pending_discovery_fix(10.1))
        runner.pipeline.fix.submit.assert_not_called()

    def test_discovery_result_cannot_fuse_into_navigation(self):
        runner, journal, source = self.fixture()
        runner.est = SimpleNamespace(observe_fix=Mock(side_effect=AssertionError('不得注入导航')))
        raw = Fix((4., 5.), 1., 10., accepted=True)
        self.assertTrue(runner._on_fix(_DiscoveryFixResult(raw, source)))
        journal.accept_binding_fix.assert_called_once_with(raw, report_lock=runner.pipeline.report_lock)
        runner.est.observe_fix.assert_not_called()
        bad = dict(source, frame_id='other', captured_at=9.)
        self.assertFalse(runner._on_fix(_DiscoveryFixResult(raw, bad)))
        self.assertEqual(journal.accept_binding_fix.call_count, 1)

    def test_discovery_sampling_does_not_advance_navigation_fix_cadence(self):
        runner, journal, source = self.fixture()
        runner.auto_report = {'stats': {'arrow_reads': 0, 'arrow_reasons': {}}}
        runner.reader = SimpleNamespace(read_frame=lambda frame: SimpleNamespace(accepted=False, reason='fixture'))
        runner.est = SimpleNamespace(pos=SimpleNamespace(state_at=lambda stamp: ([0., 0., 0., 0.],
            __import__('numpy').eye(4))), heading=SimpleNamespace(holding=False),
            state=lambda stamp: SimpleNamespace(position=(0., 0.), position_sigma=1.))
        runner.odometry = SimpleNamespace(update=lambda *a, **k: None)
        runner._timing = Mock()
        runner._fix_prior = lambda stamp: ((0., 0.), 10.)
        runner._last_fix_submit = 9.99
        runner._last_discovery_sample_stamp = 9.75
        journal.site_binding_enabled = True
        journal.shared_icon_tracking_enabled = True
        runner.task._special_frame_source = lambda frame, stamp: dict(source, captured_at=stamp)
        runner.pipeline.slow = SimpleNamespace(submit=Mock(return_value=True))
        runner.pipeline.fix.idle = True
        runner._submit_fix = Mock(return_value=True)
        frame = __import__('numpy').zeros((3, 3, 3), dtype='uint8')
        runner._perceive(frame, 10.)
        runner._submit_fix.assert_not_called()
        slow = runner.pipeline.slow.submit.call_args.args
        self.assertTrue(slow[-1]['discovery_sample'])
        runner.clock.perf_counter=lambda:10.25
        runner._perceive(frame,10.25)
        runner._submit_fix.assert_called_once()
        slow = runner.pipeline.slow.submit.call_args.args
        fix = runner._submit_fix.call_args.args
        self.assertIs(slow[1], fix[0])
        self.assertEqual(slow[2],fix[1])
        self.assertIn(10.25, runner._discovery_fix_stamps)

    def test_rejected_fix_keeps_reason_not_fake_coordinates(self):
        runner, journal, source = self.fixture()
        raw = Fix(None, float('inf'), 10., accepted=False, reason='query_mask_too_small')
        self.assertFalse(runner._on_fix(_DiscoveryFixResult(raw, source)))
        journal.accept_binding_fix.assert_called_once_with(raw, report_lock=runner.pipeline.report_lock)
        self.assertEqual(journal.report['discovery_fix_requests']['rejected'], {'query_mask_too_small': 1})


if __name__ == '__main__':
    unittest.main()
