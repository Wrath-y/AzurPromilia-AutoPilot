import math
import time
import unittest

import cv2
import numpy as np

from src.autopilot.geometry import MinimapRoi, ring_mask
from src.autopilot.localizer import CorridorImage, QUERY_HALF, QUERY_R_IN, QUERY_R_OUT, SiftCorridorLocalizer
from src.autopilot.spectral_localizer import spectral_locate


def _make_terrain_corridor(seed=42, side=512):
    rng = np.random.default_rng(seed)
    base = rng.normal(128.0, 26.0, (side, side, 3)).astype(np.float32)
    # Multi-scale smooth hills + ridges + shoreline-like features
    low = cv2.GaussianBlur(base, (0, 0), 11.0)
    mid = cv2.GaussianBlur(rng.normal(0.0, 22.0, (side, side, 3)).astype(np.float32), (0, 0), 3.2)
    img = np.clip(low + mid, 25, 225).astype(np.uint8)
    # Add distinct non-periodic landmarks (roads/rivers/cliffs)
    cv2.polylines(img, [np.array([[40, 90], [180, 140], [310, 260], [450, 210]], np.int32)], False, (175, 160, 130), 4)
    cv2.polylines(img, [np.array([[90, 420], [220, 310], [360, 350], [470, 440]], np.int32)], False, (95, 115, 140), 5)
    cv2.circle(img, (260, 250), 32, (150, 140, 110), 3)
    return CorridorImage(image=img, scale=1.0, ox=0.0, oy=float(side))


def _crop_roi(corridor: CorridorImage, cx: float, cy: float, *, brightness=0.0, contrast=1.0,
              add_icons=False, add_fog=False):
    side = 2 * QUERY_HALF + 1
    x0 = int(round(cx - QUERY_HALF - 0.5))
    y0 = int(round(cy - QUERY_HALF))
    patch = corridor.image[y0:y0 + side, x0:x0 + side].copy().astype(np.float32)
    patch = np.clip(patch * contrast + brightness, 0, 255).astype(np.uint8)
    if add_icons:
        # Arbitrary bright/colored HUD icons & quest markers (should be suppressed by Huber-IRLS)
        cv2.circle(patch, (int(QUERY_HALF + 44), int(QUERY_HALF - 20)), 9, (40, 225, 255), -1)
        cv2.rectangle(patch, (int(QUERY_HALF - 55), int(QUERY_HALF + 25)),
                      (int(QUERY_HALF - 38), int(QUERY_HALF + 42)), (250, 250, 250), -1)
        cv2.circle(patch, (int(QUERY_HALF + 10), int(QUERY_HALF + 50)), 8, (240, 60, 220), -1)
    if add_fog:
        # Dark flat fog wedge covering part of one side
        patch[10:70, 10:65] = 18
    roi = MinimapRoi(image=patch, center=(QUERY_HALF + 0.5, float(QUERY_HALF)), scale=1.0)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mask = ring_mask(side, (QUERY_HALF + 0.5, float(QUERY_HALF)), QUERY_R_IN, QUERY_R_OUT)
    return roi, gray, mask


class TestV82SpectralLocalizer(unittest.TestCase):
    def setUp(self):
        self.corridor = _make_terrain_corridor()
        self.loc = SiftCorridorLocalizer(self.corridor)

    def test_clean_accuracy_and_speed(self):
        true_u, true_v = 256.0, 256.0
        roi, gray, mask = _crop_roi(self.corridor, true_u, true_v)
        prior = self.corridor.to_world(true_u - 18.0, true_v + 12.0)
        t0 = time.perf_counter()
        fix = spectral_locate(self.loc, roi, gray, mask, 100.0, t0, prior, 45.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(fix)
        self.assertTrue(fix.accepted)
        self.assertEqual(fix.backend, 'spectral_dense')
        got_u, got_v = self.corridor.to_pixel(*fix.position)
        self.assertLess(math.hypot(got_u - true_u, got_v - true_v), 1.0)
        self.assertLess(dt_ms, 80.0)

    def test_brightness_contrast_icons_and_fog_robustness(self):
        true_u, true_v = 260.0, 252.0
        roi, gray, mask = _crop_roi(
            self.corridor, true_u, true_v,
            brightness=-28.0, contrast=0.72, add_icons=True, add_fog=True,
        )
        prior = self.corridor.to_world(true_u + 22.0, true_v - 16.0)
        fix = spectral_locate(self.loc, roi, gray, mask, 101.0, time.perf_counter(), prior, 50.0)
        self.assertIsNotNone(fix)
        self.assertTrue(fix.accepted)
        got_u, got_v = self.corridor.to_pixel(*fix.position)
        self.assertLess(math.hypot(got_u - true_u, got_v - true_v), 1.5)

    def test_directional_ellipse_relock_recovers_large_along_track_drift_and_rejects_lateral(self):
        true_u, true_v = 290.0, 256.0
        roi, gray, mask = _crop_roi(self.corridor, true_u, true_v)
        # Heading East (0 deg): +u is along-track, +v is lateral
        # 55px along-track drift -> inside elongated along-track axis (a_along = 1.15 * 60 = 69px)
        prior_along = self.corridor.to_world(true_u - 55.0, true_v)
        fix_ok = spectral_locate(
            self.loc, roi, gray, mask, 102.0, time.perf_counter(),
            prior_along, 60.0, heading_deg=0.0,
        )
        self.assertIsNotNone(fix_ok)
        self.assertTrue(fix_ok.accepted)
        got_u, got_v = self.corridor.to_pixel(*fix_ok.position)
        self.assertLess(math.hypot(got_u - true_u, got_v - true_v), 1.5)

        # Same 55px drift but purely perpendicular to East heading -> outside b_perp (0.65 * 60 = 39px)
        prior_perp = self.corridor.to_world(true_u, true_v - 55.0)
        fix_blocked = spectral_locate(
            self.loc, roi, gray, mask, 103.0, time.perf_counter(),
            prior_perp, 60.0, heading_deg=0.0,
        )
        self.assertIsNone(fix_blocked)

    def test_flat_or_periodic_texture_is_rejected_without_false_lock(self):
        side = 512
        # Periodic checkerboard-like texture -> ambiguous multi-peak -> must reject
        yy, xx = np.mgrid[:side, :side]
        pat = (128 + 30 * np.sin(xx * 2 * math.pi / 24.0) * np.sin(yy * 2 * math.pi / 24.0)).astype(np.uint8)
        corridor = CorridorImage(image=cv2.cvtColor(pat, cv2.COLOR_GRAY2BGR), scale=1.0, ox=0.0, oy=float(side))
        loc = SiftCorridorLocalizer(corridor)
        roi, gray, mask = _crop_roi(corridor, 256.0, 256.0)
        prior = corridor.to_world(250.0, 250.0)
        fix = spectral_locate(loc, roi, gray, mask, 104.0, time.perf_counter(), prior, 40.0)
        self.assertIsNone(fix)

    def test_wasd_perception_accepts_spectral_dense_backend(self):
        from src.autopilot.localizer import Fix
        from src.autopilot.wasd_perception import WasdBPerception, WasdFix
        from types import SimpleNamespace

        p = object.__new__(WasdBPerception)
        p.closed = False
        p.epoch = 1
        p.session_id = 's1'
        p.route_id = 'r1'
        p._last_consumed = -1.0
        p.max_age = 2.0
        p.consumed = 0
        p.accepted = 0
        p.last_fix = None
        p.last_reason = ''
        p.drops = {}
        p.reject = lambda r: p.drops.__setitem__(r, p.drops.get(r, 0) + 1)
        job = SimpleNamespace(epoch=1, session_id='s1', route_id='r1', captured_at=10.0, prior=(100.0, 100.0), search_radius=50.0)
        p._pending = job
        fix = Fix((105.0, 102.0), 3.0, 10.0, accepted=True, backend='spectral_dense', reason='spectral_fallback')
        p.worker = SimpleNamespace(take=lambda: WasdFix(job, fix))
        res = p.take(now=10.1)
        self.assertIsNotNone(res)
        self.assertEqual(p.accepted, 1)
        self.assertEqual(p.drops, {})


if __name__ == '__main__':
    unittest.main()