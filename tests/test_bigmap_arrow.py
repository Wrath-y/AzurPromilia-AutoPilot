"""大地图箭头定位契约：居中先验 + 轮廓形态。

背景（实机 2026-10-26，201 航线 TP 到"简易星脉"后首次开图）：

    同一帧有 2 个黄色候选
        area=627 48x47 fill=0.28 中心(960,540) 距屏幕中心 0.5px   <- 真箭头
        area=135 19x14 fill=0.51 中心(950,556) 距屏幕中心 18.6px  <- 黄土地污染块

    旧实现按"最大连通域"选了后者，方向识别 direction_margin 掉到 0.0125
    （历史正常帧 0.14~0.18），整轮巡航中止。

本模块改用两条本项目实机统计得到的先验：
    1. 大地图恒以玩家为中心 —— 274 条历史定位中 269 条（98.2%）箭头
       居中在 5px 内，仅 5 条例外且都是手动拖图帧。
    2. 真箭头是空心风筝形 —— fill（面积/包围盒）= 0.27~0.33；
       污染色块实心，fill=0.51。
"""
import unittest

import numpy as np

from src.image.bigmap_arrow import (ARROW_FILL_RANGE, CENTER_TOLERANCE_PX,
                                    SCREEN_CENTER, ArrowCandidate, find_arrow_candidates,
                                    pick_arrow)


def _frame():
    """1080p 全黑帧（黑色不在黄色掩膜范围内）。"""
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _draw_arrow(frame, cx, cy, *, w=24, h=20):
    """画一个接近真箭头的「空心风筝」形（边框只有 2px，fill≈0.3）。

    真箭头实测 fill 0.27~0.33：外圈是细亮边，内部透出地形。
    坐标取整后再回算中心，保证 bbox 中心精确落在 (cx, cy)。
    """
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    bgr = (60, 200, 250)          # BGR -> R=250 G=200 B=60，落在掩膜内
    t = 2                          # 边框厚度
    frame[y0:y0 + h, x0:x0 + t] = bgr
    frame[y0:y0 + h, x0 + w - t:x0 + w] = bgr
    frame[y0:y0 + t, x0:x0 + w] = bgr
    frame[y0 + h - t:y0 + h, x0:x0 + w] = bgr
    return frame


def _draw_blob(frame, cx, cy, *, w=19, h=14):
    """实心污染块（黄土地连成一片）。"""
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    frame[y0:y0 + h, x0:x0 + w] = (60, 200, 250)
    return frame


class CenterPriorTests(unittest.TestCase):
    def test_centered_hollow_arrow_wins(self):
        f = _frame()
        _draw_arrow(f, 960, 540)            # 真箭头：居中 + 空心
        _draw_blob(f, 1010, 600)            # 污染块：偏离 + 实心（拉开距离避免连通）
        best, reason = pick_arrow(f)
        self.assertIsNotNone(best)
        self.assertLessEqual(best.distance, 2.0)
        self.assertIn("centered", reason)

    def test_off_center_solid_blob_is_not_selected(self):
        f = _frame()
        _draw_blob(f, 1010, 600)
        best, _reason = pick_arrow(f)
        self.assertIsNone(best, "偏离中心的实心块不应被选中")

    def test_no_candidates_returns_none(self):
        best, reason = pick_arrow(_frame())
        self.assertIsNone(best)
        self.assertIn("no arrow-shaped", reason)

    def test_screen_center_constant(self):
        self.assertEqual(SCREEN_CENTER, (960.0, 540.0))
        self.assertGreaterEqual(CENTER_TOLERANCE_PX, 5.0)


class CandidateShapeTests(unittest.TestCase):
    def test_hollow_arrow_fill_in_range(self):
        f = _frame()
        _draw_arrow(f, 960, 540)
        cands = find_arrow_candidates(f)
        self.assertTrue(cands)
        c = cands[0]
        self.assertGreaterEqual(c.fill, ARROW_FILL_RANGE[0])
        self.assertLessEqual(c.fill, ARROW_FILL_RANGE[1])

    def test_solid_blob_fill_exceeds_arrow_range(self):
        f = _frame()
        _draw_blob(f, 960, 540)
        cands = find_arrow_candidates(f)
        self.assertTrue(cands)
        self.assertGreater(cands[0].fill, ARROW_FILL_RANGE[1])

    def test_candidates_sorted_by_distance(self):
        f = _frame()
        _draw_arrow(f, 960, 540)
        _draw_arrow(f, 1000, 600)
        cands = find_arrow_candidates(f)
        self.assertGreaterEqual(len(cands), 2)
        dists = [c.distance for c in cands]
        self.assertEqual(dists, sorted(dists))


class InvalidInputTests(unittest.TestCase):
    def test_none_frame(self):
        self.assertEqual(find_arrow_candidates(None), [])
        self.assertIsNone(pick_arrow(None)[0])

    def test_grayscale_frame(self):
        gray = np.zeros((1080, 1920), dtype=np.uint8)
        self.assertEqual(find_arrow_candidates(gray), [])

    def test_too_small_frame(self):
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertEqual(find_arrow_candidates(tiny), [])


if __name__ == "__main__":
    unittest.main()
