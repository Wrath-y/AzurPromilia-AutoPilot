"""备用可失败但不能改变旧结果；只用内存SIFT替身。"""
from dataclasses import replace
import unittest
from unittest import mock

import numpy as np

from src.autopilot.geometry import MinimapRoi
from tests.test_autopilot_icon_mask import background, frame_with_roi, localizer


class ScaleRetryIntegrationTests(unittest.TestCase):
    def test_legacy_accept_is_exact_and_never_calls_retry(self):
        frame = frame_with_roi(background())
        plain = localizer(icon_mask_enabled=True)
        guarded = localizer(icon_mask_enabled=True, scale_retry_mode='guarded')
        with mock.patch.object(guarded, '_scale_retry', side_effect=AssertionError('原接受不可重试')):
            a, b = plain.locate(frame, 1.), guarded.locate(frame, 1.)
        self.assertTrue(a.accepted)
        self.assertEqual(replace(a, elapsed=0), replace(b, elapsed=0))
        np.testing.assert_array_equal(plain._sift.calls[0][0], guarded._sift.calls[0][0])
        np.testing.assert_array_equal(plain._sift.calls[0][1], guarded._sift.calls[0][1])

    def test_retry_exception_returns_original_rejection(self):
        frame = frame_with_roi(background())
        plain = localizer(icon_mask_enabled=True)
        guarded = localizer(icon_mask_enabled=True, scale_retry_mode='guarded')
        plain._sift.points = guarded._sift.points = ()
        expected = plain.locate(frame, 1., prior=(128., 128.), search_radius=20.)
        with mock.patch.object(guarded, '_scale_retry', side_effect=RuntimeError('optional')):
            actual = guarded.locate(frame, 1., prior=(128., 128.), search_radius=20.)
        self.assertEqual(replace(expected, elapsed=0), replace(actual, elapsed=0))
        self.assertEqual(guarded.last_query_mask['scale_retry']['reason'], 'retry_error:RuntimeError')

    def test_profile_observation_error_does_not_drop_original_accept(self):
        loc = localizer(icon_mask_enabled=True, scale_retry_mode='guarded')
        frame = frame_with_roi(background())
        loc.locate(frame, 0.)
        with mock.patch.object(loc._scale_profile, 'observe', side_effect=RuntimeError('optional')):
            result = loc.locate(frame, 1.)
        self.assertTrue(result.accepted)
        self.assertFalse(loc._scale_profile._samples)

    def test_roi_identity_and_resume_explicit_reset(self):
        loc = localizer(icon_mask_enabled=True, scale_retry_mode='guarded')
        roi = MinimapRoi(background(), (83.5, 83.), 1.)
        loc.locate_roi(roi, 0.)
        first = loc._scale_profile
        loc.locate_roi(replace(roi, scale=2.), 1.)
        self.assertIsNot(first, loc._scale_profile)
        previous = loc._scale_profile
        loc.reset_scale_profile()
        self.assertIsNot(previous, loc._scale_profile)


if __name__ == '__main__':
    unittest.main()
