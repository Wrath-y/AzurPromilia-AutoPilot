"""Regression tests for v82 flight-control fixes (PIVOT settled-arrow exit & frozen-minimap wall stuck)."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from src.autopilot.aa_brain import AABrain, PIVOT
from src.autopilot.brain import BrainConfig, CRUISE, Command, Waypoint
from src.autopilot.estimator import EstimatorConfig, HeadingFilter, NavState
from src.autopilot.geometry import angle_diff
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.runner import AutopilotPatrolRunner, _minimap_freeze_vec


def _make_state(
    *,
    t: float,
    camera_yaw: float,
    arrow_heading: float,
    hold_seconds: float,
    position=(0.0, 0.0),
) -> NavState:
    return NavState(
        t=t,
        position=position,
        velocity=(30.0, 0.0),
        position_sigma=2.0,
        speed=30.0,
        camera_yaw=camera_yaw,
        camera_sigma=5.0,
        character_heading=arrow_heading,
        character_sigma=3.0,
        turn_rate=0.0,
        speed_gain=1.0,
        pixels_per_degree=4.0,
        holding=True,
        last_fix_at=t,
        steady=True,
        hold_seconds=hold_seconds,
        turn_rate_samples=5,
        arrow_heading=arrow_heading,
        arrow_captured_at=t,
        arrow_sigma=3.0,
    )


def _make_fake_1080p_frame(terrain_patch: np.ndarray, *, center_noise_seed: int = 0) -> np.ndarray:
    """Place a 161x161 textured minimap patch at 1080p minimap ROI (x=64..225, y=43..204)."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    patch = terrain_patch.copy()
    rng = np.random.default_rng(center_noise_seed)
    patch[60:101, 60:101] = rng.integers(0, 255, size=(41, 41, 3), dtype=np.uint8)
    frame[43:204, 64:225] = patch
    return frame


def _make_stuck_runner():
    runner = AutopilotPatrolRunner.__new__(AutopilotPatrolRunner)
    runner.units = 3.28
    runner.speed = 30.0
    runner._raw_fixes = deque(maxlen=32)
    runner._vo_motion_buf = []
    runner._minimap_freeze_buf = deque(maxlen=48)
    runner.est = SimpleNamespace(heading=SimpleNamespace(hold_since=100.0))
    return runner


class TestV82FlightControlFixes(unittest.TestCase):
    def test_pivot_exits_on_settled_arrow_despite_camera_yaw_offset(self):
        wps = [
            Waypoint(x=0.0, y=0.0, radius=10.0),
            Waypoint(x=300.0, y=-60.0, radius=10.0),
        ]
        cfg = BrainConfig(units=3.28, cruise_speed=30.0)
        brain = AABrain(wps, cfg, GuidanceConfig(units=3.28))
        brain.cursor = 1
        brain.phase = PIVOT
        brain._phase_at = 10.0
        brain._current_frame_arrow_ok = True

        for idx, t in enumerate([11.00, 11.15, 11.30, 11.45]):
            st = _make_state(t=t, camera_yaw=324.8, arrow_heading=348.0 + 0.1 * idx, hold_seconds=1.0 + 0.15 * idx)
            cmd = Command()
            brain._pivot_tick(t, st, [], wps[1], 305.0, 0.15, cmd)
            if brain.phase == CRUISE:
                break

        self.assertEqual(brain.phase, CRUISE)
        pivot_end = [e for e in brain.events if e.get("event") == "pivot_end"]
        self.assertEqual(len(pivot_end), 1)
        self.assertEqual(pivot_end[0]["source"], "continuous_raw_arrow_settled")
        self.assertGreater(pivot_end[0]["camera_yaw_gap"], cfg.pivot_exit_gap_deg)

    def test_pivot_settled_arrow_still_stops_if_course_backwards(self):
        wps = [
            Waypoint(x=0.0, y=0.0, radius=10.0),
            Waypoint(x=300.0, y=0.0, radius=10.0),
        ]
        cfg = BrainConfig(units=3.28, cruise_speed=30.0)
        brain = AABrain(wps, cfg, GuidanceConfig(units=3.28))
        brain.cursor = 1
        brain.phase = PIVOT
        brain._phase_at = 10.0
        brain._current_frame_arrow_ok = True

        for t in [11.00, 11.15, 11.30, 11.45]:
            st = _make_state(t=t, camera_yaw=150.0, arrow_heading=170.0, hold_seconds=1.2)
            cmd = Command()
            brain._pivot_tick(t, st, [], wps[1], 300.0, 0.15, cmd)

        self.assertNotEqual(brain.phase, CRUISE)
        self.assertTrue(any(e.get("event") == "aa_pivot_off_course" for e in brain.events))

    def test_stuck_detects_frozen_minimap_when_sift_and_vo_empty(self):
        rng = np.random.default_rng(42)
        big_map = cv2.GaussianBlur(rng.integers(30, 220, size=(300, 300, 3), dtype=np.uint8), (5, 5), 1.5)
        frozen_patch = big_map[60:221, 60:221]

        runner = _make_stuck_runner()
        st = SimpleNamespace(holding=True, speed_gain=1.0)
        for i in range(15):
            t = 100.6 + i * 0.12
            frame = _make_fake_1080p_frame(frozen_patch, center_noise_seed=i + 1)
            vec = _minimap_freeze_vec(frame)
            self.assertIsNotNone(vec)
            runner._minimap_freeze_buf.append((t, vec))

        self.assertTrue(runner._stuck(102.3, st))

    def test_stuck_does_not_trigger_on_moving_minimap(self):
        rng = np.random.default_rng(42)
        big_map = cv2.GaussianBlur(rng.integers(30, 220, size=(300, 300, 3), dtype=np.uint8), (5, 5), 1.5)

        runner = _make_stuck_runner()
        st = SimpleNamespace(holding=True, speed_gain=1.0)
        for i in range(15):
            t = 100.6 + i * 0.12
            dx = i * 2
            patch = big_map[60:221, 40 + dx:201 + dx]
            frame = _make_fake_1080p_frame(patch, center_noise_seed=i + 1)
            vec = _minimap_freeze_vec(frame)
            self.assertIsNotNone(vec)
            runner._minimap_freeze_buf.append((t, vec))

        self.assertFalse(runner._stuck(102.3, st))

    def test_freeze_vec_ignores_blank_low_contrast_minimap(self):
        blank_patch = np.full((161, 161, 3), 120, dtype=np.uint8)
        frame = _make_fake_1080p_frame(blank_patch, center_noise_seed=7)
        self.assertIsNone(_minimap_freeze_vec(frame))

    def test_heading_filter_tracks_180_turn_opposite_to_predicted_direction(self):
        """006/007 regression: when ~180 deg turn goes CW instead of predicted CCW, track live arrow immediately."""
        hf = HeadingFilter(EstimatorConfig(units=3.28, speed=32.0, pixels_per_degree=15.0))
        hf.init_camera(51.3, 10.0)
        hf.observe_character(241.0, 2.5, 10.0, source="arrow")
        hf.set_holding(True, 10.0)

        # Replay real 006 CW arrow turn while camera_yaw=51.3 predicts CCW (241 -> 270 -> 300)
        seq = [
            (10.12, 235.8, 4.3),
            (10.16, 204.7, 6.0),
            (10.28, 182.7, 6.0),
            (10.40, 152.6, 8.0),
            (10.52, 132.7, 8.0),
            (10.70, 111.9, 2.5),
            (10.96, 98.1, 8.0),
        ]
        for t, h, sig in seq:
            hf.predict(t)
            hf.observe_character(h, sig, t, source="arrow")

        # Must track CW down to ~98 deg, NOT wander off to 340+ deg CCW
        self.assertLess(abs(angle_diff(hf.character, 98.1)), 20.0)

    def test_heading_filter_rejects_alternating_noise_during_turn(self):
        hf = HeadingFilter(EstimatorConfig(units=3.28, speed=32.0, pixels_per_degree=15.0))
        hf.init_camera(90.0, 5.0)
        hf.observe_character(90.0, 2.0, 10.0, source="arrow")
        hf.set_holding(True, 10.0)

        # Alternating +/-45 deg outlier jumps must NOT reset character
        for t, h in [(10.1, 200.0), (10.2, 245.0), (10.3, 200.0)]:
            hf.predict(t)
            hf.observe_character(h, 6.0, t, source="arrow")

        self.assertLess(abs(angle_diff(hf.character, 90.0)), 10.0)

    def test_odometry_accepts_precropped_minimap_roi(self):
        from src.autopilot.geometry import crop_minimap
        from src.autopilot.odometry import MinimapOdometry

        rng = np.random.default_rng(123)
        big = cv2.GaussianBlur(rng.integers(30, 220, size=(240, 240, 3), dtype=np.uint8), (5, 5), 1.2)
        f1 = _make_fake_1080p_frame(big[30:191, 30:191], center_noise_seed=1)
        f2 = _make_fake_1080p_frame(big[30:191, 34:195], center_noise_seed=2)  # shifted 4px
        roi1 = crop_minimap(f1, 80).image.copy()
        roi2 = crop_minimap(f2, 80).image.copy()

        odo_roi = MinimapOdometry(px_per_unit=1.0)
        self.assertIsNone(odo_roi.update(roi1, 1.0))
        res_roi = odo_roi.update(roi2, 1.5, moving_expected=True)

        odo_full = MinimapOdometry(px_per_unit=1.0)
        self.assertIsNone(odo_full.update(f1, 1.0))
        res_full = odo_full.update(f2, 1.5, moving_expected=True)

        self.assertIsNotNone(res_roi)
        self.assertIsNotNone(res_full)
        self.assertEqual(res_roi.accepted, res_full.accepted)
        self.assertAlmostEqual(res_roi.velocity[0], res_full.velocity[0], places=6)
        self.assertAlmostEqual(res_roi.velocity[1], res_full.velocity[1], places=6)


if __name__ == "__main__":
    unittest.main()
