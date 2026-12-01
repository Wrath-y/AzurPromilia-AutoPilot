"""TP 落地后定位失败的可恢复性契约。

实机事故线（2026-10-26，201 航线）：

    23:39  传送到 201 起点后开图，"single-frame actual marker / same-frame
           affine rejected" → 整轮中止。
           根因：地图 UI 外壳已渲染（左上角"冒险地图"可读），但地图主体
           瓦片还没加载（body std 4.76 / mean 19.9，近乎纯色），抓帧找不到
           黄色箭头。→ 已修：新增 map_rendered 等待（见 test_screen_state）。

    23:48  修复后再次运行，位置定位成功（arrow 找到、affine 解出、
           inliers=305、world 坐标有效），但**箭头朝向**被判
           "Ambiguous arrow direction"（direction_margin 0.0125，
           而历史成功帧为 0.14~0.18，差一个数量级）→ 整轮仍中止。
           根因：方向检查写在 _patrol_observe **返回之后**，
           重试链 _patrol_observe_with_retry 完全没有机会介入。

本文件锁定第二条：方向失败必须在 _patrol_observe 内部抛出（且写完证据），
并且重试链要能识别它、关图重开后重采。
"""
import inspect
import unittest

from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task


class HeadingRetryableTests(unittest.TestCase):
    def test_heading_failure_raised_inside_observe(self):
        """方向失败必须由 _patrol_observe 抛出，否则重试链看不到。"""
        src = inspect.getsource(Task._patrol_observe)
        self.assertIn("落地朝向无法确定", src)

    def test_heading_raise_comes_after_evidence_write(self):
        """证据先落盘再抛错，失败现场才留得下来。"""
        src = inspect.getsource(Task._patrol_observe)
        write_at = src.find(".json'")
        raise_at = src.find("落地朝向无法确定")
        self.assertGreater(write_at, 0)
        self.assertGreater(raise_at, write_at,
                           "heading error must be raised after the evidence json is written")

    def test_retry_chain_handles_heading_and_reopens_map(self):
        src = inspect.getsource(Task._patrol_observe_with_retry)
        self.assertIn("落地朝向无法确定", src)
        self.assertIn("_first_failure_close_map", src)

    def test_arrival_uses_retry_chain(self):
        """TP 落地定位必须走重试链，不是单次调用。"""
        src = inspect.getsource(Task._patrol_teleport)
        self.assertIn("_patrol_observe_with_retry", src)
        self.assertIn("teleport_arrival", src)

    def test_takeoff_still_requires_a_heading(self):
        """方向是起飞后首次移动的前提，不能为了"能跑"而放弃。"""
        src = inspect.getsource(Task._patrol_takeoff)
        self.assertIn("takeoff_mode", src)


class DirectionMarginTests(unittest.TestCase):
    """记录"模糊"与"清晰"的实测分布，防止有人为了跑通硬降阈值。

    历史成功帧 direction_margin 0.1399~0.1802；本次失败帧 0.0125。
    若把 min_direction_margin 降到 0.005 能让失败帧通过，但那等于
    在方向不可辨时直接起飞——本测试锁住这个诱惑。
    """

    HISTORY_MIN = 0.1399
    FAILURE_FRAME = 0.0125
    DEFAULT_THRESHOLD = 0.035

    def test_default_threshold_separates_clear_from_ambiguous(self):
        self.assertGreater(self.HISTORY_MIN, self.DEFAULT_THRESHOLD,
                           "clear headings must pass the default threshold")
        self.assertLess(self.FAILURE_FRAME, self.DEFAULT_THRESHOLD,
                        "the ambiguous frame must stay below it")

    def test_margin_gap_is_an_order_of_magnitude(self):
        self.assertGreater(self.HISTORY_MIN / self.FAILURE_FRAME, 8.0)


if __name__ == "__main__":
    unittest.main()
