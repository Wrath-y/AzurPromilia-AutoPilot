"""镜头导航复制帧前冻结试验来源；仅使用内存世界与工作器替身。"""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from tests.test_autopilot_runtime import make_runner, wp


class PerceptionRunnerContextTests(unittest.TestCase):
    def setUp(self):
        self.runner, self.task, _, self.clock = make_runner(
            [wp('tp', 0, 0), wp('end', 200, 0)], heading_offset=0.,
            recorder_factory=lambda: None)
        self.runner._start((0., 0.), 1., (0., 0.))
        self.addCleanup(self.runner.pipeline.stop)
        self.task._first_out = Path('synthetic-run')
        self.task._special_capture = Mock()
        self.frame = np.zeros((8, 8, 3), np.uint8)
        self.stamp = self.clock.perf_counter()

    def test_existing_does_not_read_model_source_metadata(self):
        self.task.metadata_for_frame = Mock(side_effect=AssertionError('现有模式不读取新增元数据'))
        self.runner._perceive(self.frame, self.stamp)
        self.task.metadata_for_frame.assert_not_called()
        call = self.task._special_capture.call_args
        self.assertNotIn('source_context', call.kwargs)
        self.assertEqual(call.kwargs['frame_stamp'], self.stamp)

    def test_source_identity_is_read_from_original_before_copy(self):
        self.task._perception_trial = SimpleNamespace(epoch=7)
        def metadata(frame):
            self.assertIs(frame, self.frame)
            return SimpleNamespace(timestamp=self.stamp, sequence=29)
        self.task.metadata_for_frame = Mock(side_effect=metadata)
        self.runner._perceive(self.frame, self.stamp)
        call = self.task._special_capture.call_args
        self.assertIsNot(call.args[0], self.frame)
        self.assertTrue(np.array_equal(call.args[0], self.frame))
        self.assertEqual(call.kwargs['source_context'], dict(
            frame_id='synthetic-run:29', captured_at=self.stamp,
            run_id='synthetic-run', route_id='T1', epoch=7))
        self.assertFalse(call.kwargs['pose_verified'])
        self.assertEqual(call.kwargs['pose'], (0., 0.))

    def test_missing_or_mismatched_metadata_cannot_mint_frame_identity(self):
        self.task._perception_trial = SimpleNamespace(epoch=7)
        for metadata in (None, SimpleNamespace(timestamp=self.stamp-.2, sequence=29)):
            with self.subTest(metadata=metadata):
                self.task._special_capture.reset_mock()
                self.task.metadata_for_frame = Mock(return_value=metadata)
                self.runner.pipeline.slow.take()
                self.runner._perceive(self.frame, self.stamp)
                context = self.task._special_capture.call_args.kwargs['source_context']
                self.assertIsNone(context['frame_id'])
                self.assertEqual(context['captured_at'], self.stamp)

    def test_resume_resets_trial_before_new_source_can_be_used(self):
        trial = self.task._perception_trial = Mock()
        self.runner._resume()
        trial.reset.assert_called_once_with('T1', after=self.stamp, reason='navigation_resume')


if __name__ == '__main__':
    unittest.main()
