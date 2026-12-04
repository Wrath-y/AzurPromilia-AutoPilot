"""空采样周期在正常控制循环中的起步、转镜头和续持边界。"""
from dataclasses import replace
import unittest
from unittest.mock import Mock

from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import Command
from src.map.wasd_navigation import NavigationError
from tests import test_aa_continuity as nav


class EmptyControlFrameTests(unittest.TestCase):
    def setUp(self):
        fixture = nav.AAContinuityTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        r = self.runner = fixture.runner
        r.brain.phase = 'align'
        self.stamp = 1.

        def perceive(_, stamp):
            self.stamp = stamp
            r._tick_arrow = ArrowReading(110., sigma_deg=3.)
            r.guard.update(stamp, 'world', 'airborne')

        self.edges = fixture.adapter_ticks(perceive)
        r.flight._watcher = Mock()
        r.est.state = lambda now: replace(
            fixture.state, t=now, position=(1., 0.), holding=r.est.heading.holding,
            velocity=(0., 0.), speed=0., hold_seconds=0., camera_yaw=0.,
            arrow_heading=110., arrow_captured_at=self.stamp, last_fix_at=self.stamp,
        )
        r.guard.update(self.stamp, 'world', 'airborne')

    def tick(self, now, *, empty):
        r = self.runner
        r.clock.t = now
        r._capture = lambda t: (None, None) if empty else (object(), t - .01)
        r._tick_control(now)

    def test_empty_frame_cannot_start_pivot_with_recent_arrow_or_fix(self):
        r = self.runner
        r.brain._aligned_since = 1.
        self.tick(1.25, empty=True)
        self.assertTrue(r.guard.fresh_positive())
        self.assertEqual(r.brain.phase, 'align')
        self.assertFalse(self.edges)
        self.tick(1.33, empty=False)
        self.assertEqual(r.brain.phase, 'pivot')
        self.assertEqual(self.edges, [('down', 'w', 1.33)])

    def test_empty_frame_only_renews_owned_forward_and_allows_release(self):
        r = self.runner
        r._decide = lambda *args: Command(hold=True, yaw_pixels=120)
        self.tick(1.05, empty=True)
        self.assertFalse(self.edges)
        r.task.active_and_send_mouse_delta.assert_not_called()
        self.tick(1.1, empty=False)
        self.assertEqual(self.edges, [('down', 'w', 1.1)])
        r.task.active_and_send_mouse_delta.reset_mock()
        r.guard.update(1.55, 'world', 'airborne')
        self.tick(1.56, empty=True)
        self.assertEqual(r.act.stats['refreshes'], 1)
        self.assertEqual(self.edges, [('down', 'w', 1.1)])
        r.task.active_and_send_mouse_delta.assert_not_called()
        r._decide = lambda *args: Command()
        self.tick(1.58, empty=True)
        self.assertEqual(self.edges[-1], ('up', 'w', 1.58))

    def test_capture_wait_counts_towards_release_and_abort(self):
        r = self.runner
        # 取帧调用开始时均未过限，完成时分别跨过松键及停止期限。
        del r._capture
        r.auto_report['stats'].update(frame_misses=0, miss_reasons={})
        r._last_frame_at = 1.
        r.scheme_label = 'AA'
        r._release = Mock()
        r.act = Mock(holding=True)
        r._frame_stamp = 1.
        r.task._first_capture = Mock(side_effect=NavigationError('截图缺失或为空'))

        def wait_for_frame():
            r.clock.t += .25

        r.task.next_frame = wait_for_frame
        r.clock.t = 1.4
        self.assertEqual(r._capture(r.clock.t), (None, None))
        r._release.assert_called_once_with(1.65, 'frame_miss')
        r.clock.t = 3.4
        with self.assertRaisesRegex(NavigationError, '安全停止'):
            r._capture(r.clock.t)
        self.assertEqual(r.auto_report['stats']['miss_reasons'], {'截图缺失或为空': 2})
