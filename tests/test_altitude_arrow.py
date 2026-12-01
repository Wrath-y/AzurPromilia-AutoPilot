"""升降窗口的同帧备用箭头；所有图像在内存合成，不依赖实录或游戏。"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.autopilot.arrow import ArrowReader, _CoreSprite


def terrain():
    bg = np.full((33, 33, 3), (75, 120, 80), np.uint8)
    cv2.line(bg, (0, 16), (32, 27), (109, 170, 195), 7)
    return bg


def sprite(reader, heading, dx=0):
    fg, a = reader.render(heading, .46, dx=dx, return_alpha=True)
    return (fg + terrain() * (1 - a[..., None])).clip(0, 255).astype(np.uint8)


class AltitudeArrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ArrowReader()
        cls.frame = np.zeros((1080, 1920, 3), np.uint8)

    def read(self, roi, stamp=2., boundary=1.):
        self.frame[107:140, 128:161] = roi
        return self.reader.read_altitude_frame(self.frame, captured_at=stamp, not_before=boundary)

    def test_tangent_overlays_only_on_explicit_request(self):
        for h in (0., 30., 90., 150., 270., 315.):
            roi = sprite(self.reader, h)
            with self.subTest(h=h):
                actual = self.read(roi)
                self.assertEqual(self.reader.read_frame(self.frame).reason, 'off_center')
                self.assertEqual(actual.to_dict()['source'], 'altitude_core_sprite')
                self.assertLess(abs((actual.heading-h+180) % 360 - 180), 3.)
                self.assertLessEqual(math.dist(actual.centroid, (16.5, 16)), 2.)
                self.assertGreaterEqual(actual.sigma_deg, 8.)

    def test_keep_primary_exactly_including_diagnostic_contract(self):
        for roi in (self.reader.render(90, .46), terrain(), np.zeros((33, 33, 3), np.uint8)):
            self.assertEqual(self.read(roi), self.reader.read_frame(self.frame))
            self.assertNotIn('source', self.reader.read_frame(self.frame).to_dict())

    def test_custom_nonbright_asset_cannot_use_default_sprite_as_substitute(self):
        self.read(sprite(self.reader, 90))
        with tempfile.TemporaryDirectory() as d:
            assets = Path(d)
            for name in ('arrow_sprite_bgr.png', 'arrow_sprite_alpha.png'):
                raw = (self.reader.asset_dir / name).read_bytes()
                if name == 'arrow_sprite_bgr.png':
                    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    raw = cv2.imencode('.png', (im * .72).astype(np.uint8))[1].tobytes()
                (assets / name).write_bytes(raw)
            reader = ArrowReader(asset_dir=assets)
            old = reader.read_frame(self.frame)
            self.assertEqual(old.reason, 'off_center')
            self.assertGreaterEqual(old.area_ratio, 1.25)
            self.assertEqual(reader.read_altitude_frame(self.frame, captured_at=2., not_before=1.), old)

    def test_stale_and_missing_frames_do_not_reuse_previous_read(self):
        roi = sprite(self.reader, 90.)
        self.assertTrue(self.read(roi).accepted)
        for stamp, boundary in ((1, 1), (0, 1), (float('nan'), 1), (2, float('-inf'))):
            result = self.read(roi, stamp, boundary)
            self.assertIsNone(result.heading)
            self.assertEqual(result.reason, 'stale_frame')
        self.assertIsNone(self.read(terrain()).heading)
        self.assertFalse(self.reader.read_altitude_frame(None, captured_at=2., not_before=1.).accepted)

    def test_even_direct_verifier_rejects_wrong_glyphs_and_ambiguous_orientations(self):
        matcher = _CoreSprite(self.reader)
        self.assertTrue(self.reader.prepare_follow_outline())
        for shape in ('disk', 'ring', 'triangle', 'chevron', 'partial', 'shifted', 'rival', 'no_glyph'):
            roi = terrain()
            gold = (95, 218, 255)
            if shape in ('disk', 'ring'):
                cv2.circle(roi, (16, 16), 6, gold, -1 if shape == 'disk' else 3, cv2.LINE_AA)
            elif shape in ('triangle', 'chevron'):
                pts = np.int32([[16, 6], [23, 22], [10, 22]])
                cv2.fillConvexPoly(roi, pts, gold, cv2.LINE_AA)
                if shape == 'chevron':
                    cv2.polylines(roi, [pts], True, (215, 237, 245), 2)
            elif shape == 'partial':
                roi[:16] = sprite(self.reader, 90)[:16]
            elif shape == 'no_glyph':
                roi = sprite(self.reader, 90)
                cv2.circle(roi, (16, 21), 4, gold, -1)
            elif shape == 'shifted':
                roi = sprite(self.reader, 180, dx=5.)
            else:
                roi = cv2.addWeighted(sprite(self.reader, 60), .5, sprite(self.reader, 120), .5, 0.)
            with self.subTest(shape=shape):
                self.assertIsNone(matcher.read(self.reader, roi))
                self.assertIsNone(matcher.read(self.reader, roi, min_score=.90))
                self.assertNotEqual(self.read(roi).source, 'altitude_core_sprite')
                self.assertFalse(self.reader.read_follow_outline(self.frame).accepted)
        self.frame[107:140,128:161] = terrain()
        self.assertFalse(self.reader.read_follow_outline(self.frame).accepted)


if __name__ == '__main__':
    unittest.main()
