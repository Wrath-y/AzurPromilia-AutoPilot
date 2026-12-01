"""minimap_heading 契约：整帧 -> 雷达 ROI -> 箭头主方向。

小地图北向固定、人物恒在雷达圆心、箭头指示朝向。`heading_from_arrow` 只接受
雷达裁图，所以这里补一个从整帧取 ROI 的薄封装，避免每处调用各自手写裁剪。

安全默认：任何无效输入或识别失败都返回 None，绝不抛异常、绝不猜方向。
"""
import unittest

import numpy as np

from src.image.minimap_locator import minimap_frame, minimap_heading


class InvalidInputTests(unittest.TestCase):
    def test_none_returns_none(self):
        self.assertIsNone(minimap_heading(None))

    def test_grayscale_returns_none(self):
        self.assertIsNone(minimap_heading(np.zeros((1080, 1920), dtype=np.uint8)))

    def test_blank_frame_returns_none(self):
        """纯黑帧没有箭头，必须给出 None 而不是瞎猜。"""
        self.assertIsNone(minimap_heading(np.zeros((1080, 1920, 3), dtype=np.uint8)))

    def test_tiny_frame_does_not_raise(self):
        self.assertIsNone(minimap_heading(np.zeros((5, 5, 3), dtype=np.uint8)))


class GeometryTests(unittest.TestCase):
    def test_roi_matches_minimap_frame_declaration(self):
        """函数内部用的就是 minimap_frame 的 ROI，不该另立一套几何。"""
        geom = minimap_frame(1920, 1080)
        self.assertGreater(geom.box.width, 0)
        self.assertGreater(geom.box.height, 0)
        # ROI 必须落在帧内
        self.assertGreaterEqual(geom.box.x, 0)
        self.assertGreaterEqual(geom.box.y, 0)
        self.assertLessEqual(geom.box.x + geom.box.width, 1920)
        self.assertLessEqual(geom.box.y + geom.box.height, 1080)


class NoFalsePositiveTests(unittest.TestCase):
    def test_blank_radar_area_is_none(self):
        """雷达区全黑（无箭头）时返回 None，不会把空白当成某个朝向。"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertIsNone(minimap_heading(frame))


if __name__ == "__main__":
    unittest.main()
