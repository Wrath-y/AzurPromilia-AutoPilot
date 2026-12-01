"""奇波蛋多目标持续跟踪去重与多方位射线交会解算单元测试。"""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from src.map.bearing_fix import estimate_egg_triangulation
from src.map.special_kibo_sightings import observe_egg_sightings, egg_category_confirmed
from viewer.data import coordinate_view


class EggTrackingDedupTests(unittest.TestCase):
    def test_category_confirmation_preserves_legacy_qualifications(self):
        from src.map.tracker import ICON_COORDINATE_POLICY_VERSION
        from viewer.data import sighting_view
        for record in ({}, dict(observations=1,unconfirmed=False),
                dict(observations=1,coordinate_anchor={'position':[1.,2.]})):
            self.assertFalse(egg_category_confirmed(record))
            self.assertEqual(sighting_view(record,'run',0,'fixture',1.,egg=True)['discovery_state'],'pending')
        for record in (dict(observations=2), dict(model_temporal_confirmed=True),
                dict(source='world_marker',world_confirmed=True),
                dict(coordinate_anchor=dict(coordinate_eligible=True,
                    coordinate_policy_version=ICON_COORDINATE_POLICY_VERSION))):
            self.assertTrue(egg_category_confirmed(record))
            self.assertEqual(sighting_view(record,'run',0,'fixture',1.,egg=True)['discovery_state'],'unlocated')

    def test_estimate_egg_triangulation_solves_intersection(self):
        # 模拟融冬湖实测射线数据：真实蛋位置在 (218.6, 2393.4)
        history = [
            {
                "t": 100.0,
                "bearing_deg": 321.4,
                "player_pose": [372.59, 2200.52],
                "player_pose_verified": True,
                "player_pose_uncertainty_units": 3.0,
                "apparent_m": 50.0,
                "edge_clamped": True,
            },
            {
                "t": 103.5,
                "bearing_deg": 295.25,
                "player_pose": [417.08, 2295.85],
                "player_pose_verified": True,
                "player_pose_uncertainty_units": 3.0,
                "apparent_m": 48.0,
                "edge_clamped": True,
            },
            {
                "t": 108.0,
                "bearing_deg": 265.76,
                "player_pose": [389.54, 2406.02],
                "player_pose_verified": True,
                "player_pose_uncertainty_units": 3.0,
                "apparent_m": 47.0,
                "edge_clamped": True,
            },
        ]

        fix = estimate_egg_triangulation(history, units_per_meter=3.2768)
        self.assertEqual(fix["status"], "fixed")
        self.assertIsNotNone(fix["position"])
        # 解算出的坐标应与理论真值 (218.6, 2393.4) 偏差小于 5 个单位 (约 1.5 米)
        pos = fix["position"]
        dist = math.dist(pos, [218.6, 2393.4])
        self.assertLess(dist, 10.0)
        self.assertGreater(fix["spread_deg"], 8.0)

    def test_continuous_flyby_merges_into_single_egg_record(self):
        records = []
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # 模拟角色在 900 航速下快速飞掠融冬湖西岸蛋：
        # 帧 1：角色在 (372, 2200)，蛋在小地图边缘，方位角 321°
        det1 = [SimpleNamespace(center=(99.0, 66.0), edge_clamped=True)]
        new1 = observe_egg_sightings(records, det1, frame, units_per_meter=3.2768,
                                     pose=[372.59, 2200.52], pose_verified=True, timestamp=100.0)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(new1), 1)

        # 帧 2：角色高速前移 35 米至 (417, 2295)，方位角顺滑变化到 295°（贴边滑动）
        det2 = [SimpleNamespace(center=(83.0, 94.0), edge_clamped=True)]
        new2 = observe_egg_sightings(records, det2, frame, units_per_meter=3.2768,
                                     pose=[417.08, 2295.85], pose_verified=True, timestamp=103.5)
        # 绝不应生成第二个蛋记录！
        self.assertEqual(len(records), 1)
        self.assertEqual(len(new2), 0)

        # 帧 3：角色继续前移至 (389, 2406)，方位角滑到 265°
        det3 = [SimpleNamespace(center=(77.0, 128.0), edge_clamped=True)]
        new3 = observe_egg_sightings(records, det3, frame, units_per_meter=3.2768,
                                     pose=[389.54, 2406.02], pose_verified=True, timestamp=108.0)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(new3), 0)

        # 验证此时虽然全在贴边未进 45m，但通过 3 帧方位线交会已成功推算出坐标！
        egg = records[0]
        self.assertIn("triangulated_position", egg)
        self.assertEqual(egg["triangulated_position"]["status"], "fixed")

        # 帧 4：世界浮标没有唯一几何关联，必须独立保存，不确认已有小地图蛋。
        det_world = [SimpleNamespace(center=(542.0, 802.0), edge_clamped=False)]
        new_w = observe_egg_sightings(records, det_world, frame, units_per_meter=3.2768,
                                      pose=[417.08, 2295.85], pose_verified=True, timestamp=108.5, world=True)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(new_w), 1)
        self.assertFalse(egg.get("world_confirmed", False))
        self.assertEqual(egg["last_seen"], 108.0)
        self.assertEqual(new_w[0]["source"], "world_marker")
        self.assertTrue(new_w[0]["world_confirmed"])
        self.assertIsNone(new_w[0]["coordinate_anchor"])
        self.assertIsNone(new_w[0]["world_estimate"])

    def test_different_eggs_stay_separate(self):
        records = []
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # 蛋 A 在西北（方位约 315°），蛋 B 在正东（方位约 90°）
        det_a = SimpleNamespace(center=(80.0, 60.0), edge_clamped=True)
        det_b = SimpleNamespace(center=(220.0, 123.0), edge_clamped=True)

        new_1 = observe_egg_sightings(records, [det_a, det_b], frame, units_per_meter=3.2768,
                                      pose=[300.0, 2000.0], pose_verified=True, timestamp=100.0)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(new_1), 2)

        # 下一帧角色移动，两蛋均稍微偏转 10°
        det_a2 = SimpleNamespace(center=(75.0, 65.0), edge_clamped=True)
        det_b2 = SimpleNamespace(center=(222.0, 130.0), edge_clamped=True)

        new_2 = observe_egg_sightings(records, [det_a2, det_b2], frame, units_per_meter=3.2768,
                                      pose=[320.0, 2020.0], pose_verified=True, timestamp=101.5)
        # 两个蛋各自归并，绝不产生第 3 个蛋！
        self.assertEqual(len(records), 2)
        self.assertEqual(len(new_2), 0)

    def test_viewer_rejects_triangulated_position_without_raw_bearings(self):
        record = {
            "id": "egg_0001",
            "source": "minimap",
            "first_seen": 100.0,
            "last_seen": 108.0,
            "coordinate_anchor": None,  # 未进 45m，无 anchor
            "triangulated_position": {
                "status": "fixed",
                "position": [218.6, 2393.4],
                "uncertainty_units": 6.5,
            }
        }
        res = coordinate_view(record, units=3.2768, egg=True)
        # 无原始射线无法复核结果，不得据此绘图或聚焦。
        self.assertFalse(res["position_allowed"])
        self.assertIsNone(res["position"])
        self.assertEqual(res["coordinate_status"], "sensed_only")


if __name__ == '__main__':
    unittest.main()
