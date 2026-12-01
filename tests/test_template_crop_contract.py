"""模板裁剪区与屏幕锚点分离合同：小图模板与旧整图格式等价可用。"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.core.template_matcher import TemplateMatcher


def write_json(path, data):
    import json
    path.write_text(json.dumps(data), encoding='utf-8')


class TemplateCropContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.assets = Path(self.temp.name) / 'assets'
        (self.assets / 'images').mkdir(parents=True)
        self.pattern = np.full((31, 23, 3), 200, dtype=np.uint8)
        self.pattern[5:12, 5:18] = 40

    def coco(self, annotations, images=None, categories=(dict(id=1, name='char_button'),)):
        write_json(self.assets / 'coco_annotations.json', dict(
            images=images if images is not None else [dict(id=1, file_name='images/char_button-1.png', width=23, height=31)],
            annotations=annotations, categories=list(categories)))
        return TemplateMatcher(assets_dir=str(self.assets))

    def draw(self, x, y):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[y:y + 31, x:x + 23] = self.pattern
        return frame

    def test_small_crop_file_uses_template_bbox_and_screen_anchor(self):
        cv2.imwrite(str(self.assets / 'images/char_button-1.png'), self.pattern)
        matcher = self.coco([dict(id=1, image_id=1, category_id=1, bbox=[1842, 32, 23, 31],
                                  template_bbox=[0, 0, 23, 31])])
        template, anchor = matcher.get_template('char_button')
        self.assertIsNotNone(template)
        self.assertEqual(template.shape[:2], (31, 23))
        self.assertEqual(anchor, (1842, 32, 23, 31))
        matches = matcher.find_feature(self.draw(1842, 32), 'char_button', threshold=0.9)
        self.assertEqual(len(matches), 1)
        self.assertEqual((matches[0].x, matches[0].y), (1842, 32))

    def test_legacy_full_frame_format_unchanged(self):
        frame = self.draw(1842, 32)
        cv2.imwrite(str(self.assets / 'images/full.png'), frame)
        matcher = self.coco([dict(id=1, image_id=1, category_id=1, bbox=[1842, 32, 23, 31])],
                            images=[dict(id=1, file_name='images/full.png', width=1920, height=1080)])
        template, anchor = matcher.get_template('char_button')
        self.assertEqual(template.shape[:2], (31, 23))
        self.assertEqual(anchor, (1842, 32, 23, 31))
        matches = matcher.find_feature(self.draw(1842, 32), 'char_button', threshold=0.9)
        self.assertEqual(matches[0].x, 1842)

    def test_invalid_or_out_of_range_template_bbox_rejected(self):
        cv2.imwrite(str(self.assets / 'images/char_button-1.png'), self.pattern)
        for bad in ([0, 0, 23], [0, 0, 23, 31, 1], [0, 0, -1, 31], [0, 0, True, 31], [0, 0, 100, 100]):
            with self.subTest(template_bbox=bad):
                matcher = self.coco([dict(id=1, image_id=1, category_id=1, bbox=[1842, 32, 23, 31],
                                          template_bbox=bad)])
                if bad == [0, 0, 100, 100]:
                    self.assertIsNone(matcher.get_template('char_button')[0])
                else:
                    self.assertIsNone(matcher.get_template('char_button')[0])
                    self.assertEqual(matcher.find_feature(self.draw(1842, 32), 'char_button'), [])


if __name__ == '__main__':
    unittest.main()
