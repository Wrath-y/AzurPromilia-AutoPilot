"""TP 落地朝向解析契约：写死 > 缓存 > 小地图 > 大地图。

## 背景

同一传送点的落地朝向在游戏里是**固定的**（传送到「简易星脉」永远是同一
朝向）。所以测一次就该写死复用，不必每次落地都开大地图识别箭头。

但游戏改版可能改朝向，所以必须保留兜底：

1. 配置写死（0 识别开销）
2. 历史实测缓存（上次跑通记下的）
3. 小地图现场识别 —— 北向固定、箭头恒在雷达圆心；海上纯蓝时**坐标**
   配准失败，但**箭头是叠加 UI**，与底图纹理无关，朝向仍可能读到
4. 大地图现场识别（最后防线，需要开图 + 箭头裁图匹配成功）

任何一层异常都不影响后续层，绝不让朝向解析拖垮任务。
"""
import unittest

from src.map.arrival_heading_policy import (SOURCE_BIGMAP, SOURCE_CACHE,
                                            SOURCE_DEFAULT, SOURCE_MINIMAP,
                                            SOURCE_PINNED, normalize_heading,
                                            pinned_heading,
                                            resolve_arrival_heading)


class NormalizeTests(unittest.TestCase):
    def test_wraps_to_0_360(self):
        self.assertEqual(normalize_heading(0), 0.0)
        self.assertEqual(normalize_heading(360), 0.0)
        self.assertEqual(normalize_heading(-90), 270.0)
        self.assertEqual(normalize_heading(450), 90.0)

    def test_rejects_bad_values(self):
        for bad in (None, True, False, "abc", float("nan"), float("inf")):
            self.assertIsNone(normalize_heading(bad), bad)


class PinnedTests(unittest.TestCase):
    TABLE = {"felis": {"160.3,-83.2": 260.0}}

    def test_hit_returns_value(self):
        self.assertEqual(pinned_heading(self.TABLE, "felis", (160.3, -83.2)), 260.0)

    def test_missing_map_or_point(self):
        self.assertIsNone(pinned_heading(self.TABLE, "sprout_valley", (160.3, -83.2)))
        self.assertIsNone(pinned_heading(self.TABLE, "felis", (1.0, 2.0)))

    def test_empty_or_bad_table(self):
        for bad in (None, {}, {"felis": "notadict"}, []):
            self.assertIsNone(pinned_heading(bad, "felis", (160.3, -83.2)), bad)

    def test_coordinate_key_format_is_stable(self):
        """坐标键用 %.9g，避免浮点表示差异导致失配。"""
        table = {"felis": {"160.3,-83.2": 15.0}}
        self.assertEqual(pinned_heading(table, "felis", (160.30000001, -83.2)), 15.0)


class PriorityTests(unittest.TestCase):
    def test_pinned_wins_over_everything(self):
        calls = []
        r = resolve_arrival_heading(
            overrides={"felis": {"1,2": 42.0}}, map_id="felis", tp_xy=(1, 2),
            cached=99.0,
            minimap_probe=lambda: calls.append("mm") or 11.0,
            bigmap_probe=lambda: calls.append("bm") or 22.0)
        self.assertEqual(r.heading, 42.0)
        self.assertEqual(r.source, SOURCE_PINNED)
        self.assertEqual(calls, [], "写死命中后不应再调用任何现场识别")

    def test_cache_second(self):
        calls = []
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=99.0,
            minimap_probe=lambda: calls.append("mm") or 11.0,
            bigmap_probe=lambda: calls.append("bm") or 22.0)
        self.assertEqual(r.heading, 99.0)
        self.assertEqual(r.source, SOURCE_CACHE)
        self.assertEqual(calls, [])

    def test_minimap_third(self):
        calls = []
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=lambda: calls.append("mm") or 11.0,
            bigmap_probe=lambda: calls.append("bm") or 22.0)
        self.assertEqual(r.heading, 11.0)
        self.assertEqual(r.source, SOURCE_MINIMAP)
        self.assertEqual(calls, ["mm"], "小地图成功后不应再开大地图")

    def test_bigmap_last(self):
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=lambda: None,
            bigmap_probe=lambda: 22.0)
        self.assertEqual(r.heading, 22.0)
        self.assertEqual(r.source, SOURCE_BIGMAP)

    def test_all_fail(self):
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=lambda: None, bigmap_probe=lambda: None)
        self.assertIsNone(r.heading)
        self.assertFalse(r.resolved)
        self.assertEqual(r.source, SOURCE_DEFAULT)


class FaultIsolationTests(unittest.TestCase):
    def test_minimap_exception_falls_through_to_bigmap(self):
        def boom():
            raise RuntimeError("minimap frame unavailable")
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=boom, bigmap_probe=lambda: 22.0)
        self.assertEqual(r.heading, 22.0)
        self.assertEqual(r.source, SOURCE_BIGMAP)

    def test_bigmap_exception_returns_unresolved(self):
        def boom():
            raise RuntimeError("map open failed")
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=lambda: None, bigmap_probe=boom)
        self.assertFalse(r.resolved)

    def test_missing_probes(self):
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=None, bigmap_probe=None)
        self.assertFalse(r.resolved)

    def test_probe_returning_nan_is_skipped(self):
        r = resolve_arrival_heading(
            overrides={}, map_id="felis", tp_xy=(1, 2), cached=None,
            minimap_probe=lambda: float("nan"), bigmap_probe=lambda: 22.0)
        self.assertEqual(r.heading, 22.0)


if __name__ == "__main__":
    unittest.main()
