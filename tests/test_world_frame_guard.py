"""固定HUD的亮背景误拒回归；只处理已保存小图/合成负例，不截图、不发输入。"""
from pathlib import Path
import unittest

import cv2
import numpy as np

from src.image.detection_assets import read_image
from src.image.world_frame_guard import check_world_hud, world_frame_allowed

ROOT = Path(__file__).resolve().parents[1]/'tests/fixtures/world_frame_guard'


class WorldFrameGuardTests(unittest.TestCase):
    def setUp(self):
        self.template = read_image(ROOT/'char_button.png')
        self.bbox = (2, 2, 23, 31)

    def test_saved_bright_backgrounds_keep_original_icon_structure(self):
        for name, old_score in (('world_bright_sky_new', .4748347104),
                                ('world_bright_sky_reference', .5086305141)):
            frame = read_image(ROOT/(name+'.png'))
            evidence = check_world_hud(frame, self.template, self.bbox)
            self.assertTrue(evidence.accepted)
            self.assertGreater(evidence.gray_score, .97)
            self.assertEqual(evidence.white_core_fraction, 1.)
            self.assertEqual(evidence.position, (2, 2))
            self.assertTrue(world_frame_allowed('world', 'ocr', 'ok', old_score, evidence))

    def test_real_map_and_panel_are_rejected_even_with_white_core(self):
        for name in ('bigmap_negative', 'teleport_panel_negative'):
            evidence = check_world_hud(read_image(ROOT/(name+'.png')), self.template, self.bbox)
            self.assertFalse(evidence.accepted)
            self.assertLess(evidence.gray_score, .2)
            self.assertFalse(world_frame_allowed('world', 'ocr', 'ok', .1, evidence))
        panel = check_world_hud(read_image(ROOT/'teleport_panel_negative.png'), self.template, self.bbox)
        self.assertEqual(panel.white_core_fraction, 1.)

    def test_dim_flat_and_erased_icon_are_not_rescued_by_correlation(self):
        frame = read_image(ROOT/'world_bright_sky_new.png')
        dim = (frame.astype(np.float32)*.5).astype(np.uint8)
        evidence = check_world_hud(dim, self.template, self.bbox)
        self.assertGreater(evidence.gray_score, .97)
        self.assertFalse(evidence.accepted)
        self.assertEqual(evidence.reason, 'white_core_missing')
        for value in (0, 128, 255):
            self.assertFalse(check_world_hud(np.full_like(frame, value), self.template, self.bbox).accepted)
        erased = frame.copy()
        erased[2:33, 2:25] = np.median(frame, axis=(0, 1)).astype(np.uint8)
        self.assertFalse(check_world_hud(erased, self.template, self.bbox).accepted)

    def test_no_full_screen_search_or_shifted_landmark(self):
        canvas = np.zeros((80, 100, 3), np.uint8)
        canvas[30:61, 60:83] = self.template
        self.assertFalse(check_world_hud(canvas, self.template, (2, 2, 23, 31)).accepted)
        self.assertTrue(check_world_hud(canvas, self.template, (60, 30, 23, 31)).accepted)

    def test_OCR_world_identity_stays_required_for_old_and_new_paths(self):
        good = check_world_hud(read_image(ROOT/'world_bright_sky_new.png'), self.template, self.bbox)
        for kind, source, call in (('bigmap', 'ocr', 'ok'), ('unknown', 'ocr', 'ok'),
                                   ('world', 'cache', 'ok'), ('world', 'pixel', 'ok'),
                                   ('world', 'ocr', 'failed')):
            for old in (.1, .99):
                self.assertFalse(world_frame_allowed(kind, source, call, old, good))
        bad = check_world_hud(np.zeros((35, 27, 3), np.uint8), self.template, self.bbox)
        self.assertTrue(world_frame_allowed('world', 'ocr', 'empty', .99, bad))
        self.assertFalse(world_frame_allowed('world', 'ocr', 'ok', None, bad))

    def test_all_allowed_positions_are_jointly_checked_before_selection(self):
        from src.image.world_frame_guard import _white
        frame = read_image(ROOT/'world_bright_sky_new.png')
        core = _white(self.template)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
        gray = np.rint(205.+.08*(gray+np.roll(gray, 1, axis=1))/2.).astype(np.uint8)
        frame = np.repeat(gray[:, :, None], 3, axis=2)
        response = cv2.matchTemplate(gray, cv2.cvtColor(self.template, cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED)
        best = tuple(int(v) for v in np.unravel_index(np.argmax(response), response.shape))
        other = next(tuple(int(v) for v in p) for p in np.argwhere(response >= .8) if tuple(p) != best)
        areas = []
        height, width = self.template.shape[:2]
        for y, x in (best, other):
            area = np.zeros(gray.shape, bool)
            area[y:y+height, x:x+width] = core
            areas.append(area)
        a, b = areas
        count = int(np.floor(core.sum()*.2))+1
        positions = np.concatenate((np.argwhere(a & ~b), np.argwhere(a & b)))[:count]
        for y, x in positions:
            frame[y, x, 0] = int(frame[y, x, 0])-55
            frame[y, x, 2] = int(frame[y, x, 2])+21
        np.testing.assert_array_equal(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), gray)
        evidence = check_world_hud(frame, self.template, self.bbox)
        self.assertTrue(evidence.accepted)
        self.assertEqual(evidence.position, (other[1], other[0]))

    def test_invalid_shapes_template_and_bbox_fail_closed(self):
        frame = read_image(ROOT/'world_bright_sky_new.png')
        for altered, template, bbox in ((None, self.template, self.bbox),
                                        (frame, None, self.bbox), (frame, self.template, None),
                                        (frame, self.template, (-1, 2, 23, 31)),
                                        (frame, self.template, (2., 2, 23, 31)),
                                        (frame, self.template, (2, 2, 24, 31)),
                                        (frame.astype(float), self.template, self.bbox)):
            self.assertFalse(check_world_hud(altered, template, bbox).accepted)


if __name__ == '__main__':
    unittest.main()
