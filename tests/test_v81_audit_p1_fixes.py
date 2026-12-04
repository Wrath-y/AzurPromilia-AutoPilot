import math
import unittest
from types import SimpleNamespace

from src.autopilot.aa_brain import AABrain
from src.autopilot.brain import CRUISE, PIVOT, BrainConfig, Command, Waypoint
from src.autopilot.estimator import NavState
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.terrain_altitude import MID_MIN_AGL, TerrainAltitudeLoop
from src.tasks.onetime.special_kibo_scan_task import SmoothAltitudeInterrupted, SpecialKiboScanTask


class _Pos:
    def __init__(self, x: float, y: float):
        self.x = float(x)
        self.y = float(y)

    def distance_to(self, other) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


class TestV81AuditP1Fixes(unittest.TestCase):
    # --- P1-1: trim_waypoint_seconds must never reverse sign, elongate, or skip to 0.0 ---
    def test_p1_1_trim_never_reverses_or_skips_explicit_descent(self):
        loop = TerrainAltitudeLoop(data_root=None, map_id=None)
        loop.enabled = True
        loop.est_z = 100.0 + MID_MIN_AGL - 1.0
        loop.ground_z = lambda xy: 100.0
        route = [
            {'x': 0.0, 'y': 0.0},
            {'x': 100.0, 'y': 0.0, 'ground_arrival': False},
        ]
        # Explicit -1.0s descent: previously reversed to +1.89s!
        out = loop.trim_waypoint_seconds(route, 0, -1.0, 'smooth', (0.0, 0.0))
        self.assertEqual(out, -1.0)
        self.assertTrue(any(ev.get('event') == 'trim_clearance_conflict' for ev in loop.events))

    def test_p1_1_trim_preserves_explicit_ascent_without_elongation(self):
        loop = TerrainAltitudeLoop(data_root=None, map_id=None)
        loop.enabled = True
        loop.est_z = 110.0
        loop.ground_z = lambda xy: 100.0
        route = [
            {'x': 0.0, 'y': 0.0},
            {'x': 100.0, 'y': 0.0, 'ground_arrival': False},
        ]
        out = loop.trim_waypoint_seconds(route, 0, 1.0, 'smooth', (0.0, 0.0))
        self.assertEqual(out, 1.0)

    # --- P1-2: PIVOT -> CRUISE must require current-frame arrow_ok ---
    def _make_pivot_brain(self):
        wps = [
            Waypoint(0.0, 0.0, 20.0, must_reach=False),
            Waypoint(300.0, 0.0, 20.0, must_reach=True, final=True),
        ]
        brain = AABrain(wps, BrainConfig(units=3.2768), GuidanceConfig())
        brain.cursor = 1
        brain._alignment_cursor = 1
        brain._alignment_origin = (0.0, 0.0)
        brain._set(PIVOT, 0.0)
        brain._pivot = (0.0, 0.0)
        brain._alignment_deadline = 10.0
        # Seed 3 prior recent arrows at 0.06, 0.18, 0.30 (heading 0 deg = East toward x=300)
        brain._turn_arrows.extend([(0.06, 0.0), (0.18, 0.0), (0.30, 0.0)])
        return brain

    def _make_state(self, *, t: float, arrow_ts: float, heading: float = 0.0, camera_yaw: float = 0.0):
        return NavState(
            t=t,
            position=(0.0, 0.0),
            velocity=(20.0, 0.0),
            position_sigma=1.0,
            speed=20.0,
            camera_yaw=camera_yaw,
            camera_sigma=1.0,
            character_heading=heading,
            character_sigma=1.0,
            turn_rate=90.0,
            speed_gain=1.0,
            pixels_per_degree=15.0,
            holding=True,
            last_fix_at=t,
            steady=True,
            hold_seconds=0.5,
            turn_rate_samples=3,
            arrow_heading=heading,
            arrow_captured_at=arrow_ts,
            arrow_sigma=2.0,
        )

    def test_p1_2_pivot_blocks_cruise_transition_on_rejected_arrow_frame(self):
        brain = self._make_pivot_brain()
        # Current tick is 0.45s, but arrow is stale from 0.30s and current frame arrow is rejected
        st = self._make_state(t=0.45, arrow_ts=0.30)
        brain._current_frame_arrow_ok = False
        cmd = Command()
        brain._pivot_tick(0.45, st, [], brain.route[1], 300.0, 0.05, cmd)
        self.assertEqual(brain.phase, PIVOT)
        self.assertEqual(cmd.yaw_pixels, 0)

    def test_p1_2_pivot_allows_cruise_transition_when_current_arrow_ok(self):
        brain = self._make_pivot_brain()
        st = self._make_state(t=0.45, arrow_ts=0.45)
        brain._current_frame_arrow_ok = True
        cmd = Command()
        brain._pivot_tick(0.45, st, [], brain.route[1], 300.0, 0.05, cmd)
        self.assertEqual(brain.phase, CRUISE)
        self.assertTrue(any(ev.get('event') == 'pivot_end' and ev.get('source') == 'continuous_raw_arrow' for ev in brain.events))

    # --- P1-3: _verify_tp_visual_after_smooth_recovery rejects stale prev_origin ---
    def _valid_tp_report(self, *, loading_visual_seen: bool = False):
        return {
            'teleport': {
                'target': {'name': '锚点A'},
                'arrival_visual_verified': True,
                'arrival_source': 'minimap_sift',
                'status': 'arrival marker verified',
                'landing_frame_id': 'frame_after_tp',
                'arrival_wait': {'loading_visual_seen': loading_visual_seen},
            }
        }

    def test_p1_3_rejects_stale_prev_origin_without_loading_visual(self):
        # prev_origin is 60s old (e.g. from previous route), 300m away, loading_visual_seen=False
        prev_origin = SimpleNamespace(
            position=_Pos(0.0, 0.0), verified=True, captured_at=100.0, frame_id='f_old',
        )
        cur_origin = SimpleNamespace(
            position=_Pos(1000.0, 0.0), verified=True, source='minimap_sift', frame_id='f_cur',
        )
        with self.assertRaises(SmoothAltitudeInterrupted):
            SpecialKiboScanTask._verify_tp_visual_after_smooth_recovery(
                cur_origin,
                self._valid_tp_report(loading_visual_seen=False),
                True,
                teleport={'name': '锚点A'},
                prev_origin=prev_origin,
                tp_started_at=160.0,
            )

    def test_p1_3_rejects_even_recent_prev_origin_without_loading_visual(self):
        # Even if prev_origin is only 5s old (<15s) and 30m away, without loading_visual_seen
        # we cannot trust a previous-route origin as proof that this TP click actually happened.
        prev_origin = SimpleNamespace(
            position=_Pos(0.0, 0.0), verified=True, captured_at=155.0, frame_id='f_before',
        )
        cur_origin = SimpleNamespace(
            position=_Pos(100.0, 0.0), verified=True, source='minimap_sift', frame_id='f_after',
        )
        with self.assertRaises(SmoothAltitudeInterrupted):
            SpecialKiboScanTask._verify_tp_visual_after_smooth_recovery(
                cur_origin,
                self._valid_tp_report(loading_visual_seen=False),
                True,
                teleport={'name': '锚点A'},
                prev_origin=prev_origin,
                tp_started_at=160.0,
            )

    def test_p1_3_accepts_loading_visual_seen_even_when_prev_origin_stale(self):
        prev_origin = SimpleNamespace(
            position=_Pos(0.0, 0.0), verified=True, captured_at=10.0, frame_id='f_old',
        )
        cur_origin = SimpleNamespace(
            position=_Pos(0.0, 0.0), verified=True, source='minimap_sift', frame_id='f_after',
        )
        SpecialKiboScanTask._verify_tp_visual_after_smooth_recovery(
            cur_origin,
            self._valid_tp_report(loading_visual_seen=True),
            True,
            teleport={'name': '锚点A'},
            prev_origin=prev_origin,
            tp_started_at=160.0,
        )


if __name__ == '__main__':
    unittest.main()
