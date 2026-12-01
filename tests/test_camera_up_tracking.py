"""实际角点/LK/相似变换回归；合成锚来自实际 SIFT，不接任务运行时。"""

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_camera_up_localizer import ManualClock, angle_error, identity, render, terrain
from src.autopilot.camera_up.localizer import SiftCameraUpLocalizer
from src.autopilot.camera_up.tracking import BUDGET_SECONDS, MAX_STEPS, CameraUpTracker
from src.autopilot.localizer import CorridorImage


class CameraUpTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        cls.image = terrain()
        cls.corridor = CorridorImage(cls.image, 0.5, 100.0, 900.0)
        cls.anchor_identity = identity("anchor", 10.0)
        cls.anchor_frame, _ = render(cls.image, camera_yaw=359.0)
        cls.anchor_frame.setflags(write=False)
        cls.anchor = SiftCameraUpLocalizer(cls.corridor).locate(cls.anchor_frame, cls.anchor_identity)
        if not cls.anchor.accepted:
            raise AssertionError(cls.anchor.to_dict())

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.previous_threads)

    def anchored(self):
        clock = ManualClock()
        tracker = CameraUpTracker(self.corridor, clock=clock)
        result = tracker.update(self.anchor_frame, self.anchor_identity, absolute_fix=self.anchor)
        self.assertTrue(result.accepted, result.to_dict())
        return tracker, clock

    def assert_pose(self, result, position, yaw, tolerance=2.0):
        self.assertTrue(result.accepted, result.to_dict())
        self.assertLess(math.dist(result.position, self.corridor.to_world(*position)), tolerance)
        self.assertLess(angle_error(result.camera_yaw, yaw), 1.2)
        self.assertEqual(result.method, "relative_flow")
        self.assertEqual(result.reference_frame_id, "anchor")
        self.assertFalse(result.absolute_verified)
        self.assertGreaterEqual(result.inliers, 12)
        self.assertEqual(result.diagnostics["uncertainty_kind"], "geometry_estimate")
        self.assertTrue(result.diagnostics["compute_complete"])

    def test_small_rotations_cross_zero_and_translations_use_composed_transform(self):
        tracker, clock = self.anchored()
        previous_sigma = self.anchor.position_sigma
        cases = (((322.0, 319.0), 3.0), ((325.0, 316.0), 7.0),
                 ((323.0, 313.0), 11.0), ((320.0, 314.0), 7.0),
                 ((317.0, 317.0), 2.0), ((315.0, 319.0), 358.0))
        for index, (position, yaw) in enumerate(cases, 1):
            with self.subTest(step=index, yaw=yaw):
                frame, _ = render(self.image, position, yaw, arrow_yaw=25.0 + index * 18)
                original = frame.copy()
                frame.setflags(write=False)
                clock.value = 10.0 + index * 0.15
                result = tracker.update(frame, identity(f"flow-{index}", clock.value))
                self.assert_pose(result, position, yaw)
                self.assertGreater(result.position_sigma, previous_sigma)
                previous_sigma = result.position_sigma
                np.testing.assert_array_equal(frame, original)

    def test_pivot_does_not_drift_with_upright_icons_and_moving_arrow(self):
        tracker, clock = self.anchored()
        for index in range(1, 9):
            yaw = (359.0 + 4.0 * index) % 360.0
            frame, _ = render(self.image, camera_yaw=yaw, arrow_yaw=index * 41.0)
            clock.value = 10.0 + index * 0.15
            result = tracker.update(frame, identity(f"pivot-{index}", clock.value))
            self.assert_pose(result, (320, 320), yaw, tolerance=1.5)

    def test_context_change_discards_state_and_can_only_reanchor_same_source(self):
        for changes in ({"run_id": "other"}, {"route_id": "other"}, {"map_id": "other"}, {"epoch": 2}):
            with self.subTest(changes=changes):
                tracker, clock = self.anchored()
                frame, _ = render(self.image, camera_yaw=2)
                clock.value = 10.2
                new_identity = identity("other", 10.2, **changes)
                result = tracker.update(frame, new_identity)
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason, "context_changed")
                self.assertEqual(tracker.update(frame, identity("after", 10.3)).reason, "no_anchor")
                new_fix = replace(self.anchor, identity=replace(self.anchor_identity, **changes))
                result = tracker.update(self.anchor_frame, new_fix.identity, absolute_fix=new_fix)
                self.assertTrue(result.accepted, result.to_dict())

    def test_nonmonotonic_time_and_reused_frame_id_revoke_tracking(self):
        for stamp, frame_id in ((9.9, "new"), (10.0, "new"), (10.1, "anchor")):
            with self.subTest(stamp=stamp, frame_id=frame_id):
                tracker, clock = self.anchored()
                result = tracker.update(self.anchor_frame, identity(frame_id, stamp))
                self.assertEqual(result.reason, "non_monotonic_source")
                clock.value = 10.2
                self.assertEqual(tracker.update(self.anchor_frame, identity("next", 10.2)).reason, "no_anchor")

    def test_anchor_identity_hash_pose_and_relative_origin_are_checked(self):
        wrong_pixel = self.anchor_frame.copy()
        wrong_pixel[800, 1000] = 255  # ROI外改变也不是同一完整原帧。
        wrong_yaw = replace(self.anchor, camera_yaw=180.0)
        missing_hash = replace(self.anchor, diagnostics={"compute_complete": True})
        cases = ((self.anchor_frame, identity("mismatch"), self.anchor, "anchor_identity_mismatch"),
                 (wrong_pixel, self.anchor_identity, self.anchor, "anchor_source_mismatch"),
                 (self.anchor_frame, self.anchor_identity, missing_hash, "anchor_source_mismatch"),
                 (self.anchor_frame, self.anchor_identity, wrong_yaw, "anchor_geometry_mismatch"),
                 (self.anchor_frame, self.anchor_identity, replace(self.anchor, accepted=False), "anchor_not_absolute"),
                 (self.anchor_frame, self.anchor_identity,
                  replace(self.anchor, method="relative_flow", reference_frame_id="earlier"), "anchor_not_absolute"))
        for frame, source, anchor, reason in cases:
            with self.subTest(reason=reason):
                tracker = CameraUpTracker(self.corridor, clock=ManualClock())
                result = tracker.update(frame, source, absolute_fix=anchor)
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason, reason)
                self.assertEqual(tracker.update(self.anchor_frame, identity("next", 10.2)).reason, "no_anchor")

    def test_source_interval_and_host_pause_both_expire_without_reusing_pose(self):
        for source_time, host_time in ((11.0, 10.1), (10.2, 11.0)):
            with self.subTest(source_time=source_time, host_time=host_time):
                tracker, clock = self.anchored()
                clock.value = host_time
                result = tracker.update(self.anchor_frame, identity("late", source_time))
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason, "stale_interval")
                self.assertIsNone(result.matrix)
                self.assertEqual(tracker.update(self.anchor_frame, identity("later", 11.1)).reason, "no_anchor")

    def test_anchor_age_and_step_limit_bound_accepted_chain(self):
        tracker, clock = self.anchored()
        for index in range(1, 6):
            clock.value = 10.0 + 0.65 * index
            result = tracker.update(self.anchor_frame, identity(f"age-{index}", clock.value))
            if index < 5:
                self.assertTrue(result.accepted, result.to_dict())
            else:
                self.assertEqual(result.reason, "anchor_expired")
        tracker, clock = self.anchored()
        for index in range(1, MAX_STEPS + 2):
            clock.value = 10.0 + 0.05 * index
            result = tracker.update(self.anchor_frame, identity(f"step-{index}", clock.value))
            if index <= MAX_STEPS:
                self.assertTrue(result.accepted, result.to_dict())
            else:
                self.assertEqual(result.reason, "step_limit")
                self.assertIsNone(result.position)

    def test_blank_large_jump_and_large_rotation_fail_closed(self):
        for kind in ("blank", "translation", "rotation"):
            with self.subTest(kind=kind):
                tracker, clock = self.anchored()
                if kind == "blank":
                    frame = np.full_like(self.anchor_frame, 70)
                elif kind == "translation":
                    frame, _ = render(self.image, (365, 320), 359)
                else:
                    frame, _ = render(self.image, camera_yaw=90)
                clock.value = 10.2
                result = tracker.update(frame, identity("bad", 10.2))
                self.assertFalse(result.accepted, result.to_dict())
                self.assertEqual(tracker.update(self.anchor_frame, identity("recovered", 10.3)).reason, "no_anchor")

    def test_reset_and_compute_deadline_drop_anchor(self):
        tracker, clock = self.anchored()
        tracker.reset()
        self.assertEqual(tracker.update(self.anchor_frame, identity("reset", 10.2)).reason, "no_anchor")
        tracker, clock = self.anchored()
        clock.tick = BUDGET_SECONDS + 0.01
        result = tracker.update(self.anchor_frame, identity("deadline", 10.2))
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "incomplete")
        self.assertFalse(result.diagnostics["compute_complete"])
        clock.tick = 0.0
        self.assertEqual(tracker.update(self.anchor_frame, identity("after", 10.3)).reason, "no_anchor")


if __name__ == "__main__":
    unittest.main()
