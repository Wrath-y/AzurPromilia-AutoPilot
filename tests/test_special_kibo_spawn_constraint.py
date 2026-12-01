"""《蓝色星原：旅谣》特殊奇波刷新点强约束与奇波蛋多帧确认门控测试。"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np

from src.image.minimap_special_icon import MinimapIconObservation
from src.map.discovery_journal import DiscoveryJournal
from src.map.special_kibo_sightings import SpecialKiboSightings, observe_egg_sightings
from viewer.data import coordinate_view, sighting_view


class SpecialKiboSpawnConstraintTests(unittest.TestCase):
    def setUp(self):
        self.spawns = [
            ("spawn_01", (100.0, 200.0)),
            ("spawn_02", (300.0, 400.0)),
        ]
        self.units = 3.2768
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def test_special_kibo_without_matching_spawn_is_suppressed(self):
        """当检测到的特殊奇波附近无任何已知奇波刷新点时，不予建档或分配坐标锚点。"""
        store = SpecialKiboSightings.__new__(SpecialKiboSightings)
        store.units = self.units
        store.radius_m = 60.0
        store.records = []
        store.last_seen = {}
        store._pending_evidence = {}
        # 候选刷新点在 (100, 200) 和 (300, 400)
        store.candidates = [("spawn_01", (100.0, 200.0)), ("spawn_02", (300.0, 400.0))]

        # 玩家位于 (1000.0, 1000.0)，距离所有刷新点均超过 800 米
        # 小地图中心偏离 10 像素处出现一个 occluded 误报
        obs = MinimapIconObservation(
            center=(155.0, 125.0),
            pixel_offset=(10.0, 1.0),
            bearing_deg=90.0,
            edge_clamped=False,
            confidence=0.45,
            mode="occluded"
        )

        new_ids = store.observe([obs], self.frame, pose=(1000.0, 1000.0), pose_error=3.0,
                                pose_verified=True, timestamp=100.0, world_visible=True,
                                confirmed=False, persist=False)

        # 验证：完全无匹配刷新点时，新检测被直接跳过，records 保持为空
        self.assertEqual(len(new_ids), 0)
        self.assertEqual(len(store.records), 0)

    def test_special_kibo_near_spawn_snaps_to_spawn_site(self):
        """当检测到的特殊奇波在刷新点附近时，坐标严格吸附到该刷新点。"""
        store = SpecialKiboSightings.__new__(SpecialKiboSightings)
        store.units = self.units
        store.radius_m = 60.0
        store.records = []
        store.last_seen = {}
        store._pending_evidence = {}
        store.candidates = [("spawn_01", (100.0, 200.0))]

        # 玩家在 (95.0, 200.0)，距离 spawn_01 仅 5 个单位 (约 1.5 米)
        obs = MinimapIconObservation(
            center=(145.0, 124.0),
            pixel_offset=(0.0, 0.0),
            bearing_deg=0.0,
            edge_clamped=False,
            confidence=0.85,
            mode="clear"
        )

        new_ids = store.observe([obs], self.frame, pose=(95.0, 200.0), pose_error=3.0,
                                pose_verified=True, timestamp=100.0, world_visible=True,
                                confirmed=False, persist=False)

        self.assertEqual(len(new_ids), 1)
        self.assertEqual(len(store.records), 1)
        record = store.records[0]
        anchor = record.get("coordinate_anchor")
        self.assertIsNotNone(anchor)
        # 坐标必须严格吸附到 spawn_01 的已知刷新点坐标 (100.0, 200.0)
        self.assertEqual(anchor["position"], [100.0, 200.0])

    def test_unusable_pose_retains_sensed_evidence_without_spawn_association(self):
        obs = MinimapIconObservation(center=(174.5, 123.), pixel_offset=(30., 0.),
            bearing_deg=90., edge_clamped=False, confidence=.85, mode='clear')
        for pose, error, verified in ((None, None, False), ((1000., 1000.), 3., False),
                                      ((1000., 1000.), None, True), ((1000., 1000.), 50., True)):
            with self.subTest(pose=pose, error=error, verified=verified):
                store = SpecialKiboSightings.__new__(SpecialKiboSightings)
                store.units, store.radius_m = self.units, 60.
                store.records, store.last_seen, store._pending_evidence = [], {}, {}
                store.candidates = self.spawns
                ids = store.observe([obs], self.frame, pose=pose, pose_error=error,
                    pose_verified=verified, timestamp=100., world_visible=True, persist=False)
                self.assertEqual(len(ids), 1)
                record = store.records[0]
                self.assertEqual(record['candidate_spawns'], [])
                self.assertEqual(record['candidate_status'], 'sensed_only')
                self.assertIsNone(record['coordinate_anchor'])
                self.assertIsNone(record['estimated_world'])
                self.assertIn(ids[0], store._pending_evidence)

    def test_discovery_journal_does_not_notify_when_no_matching_spawns(self):
        """DiscoveryJournal 在特殊奇波无匹配刷新点时不弹窗通知。"""
        store = SpecialKiboSightings.__new__(SpecialKiboSightings)
        store.units = self.units
        store.candidates = [("spawn_01", (100.0, 200.0))]
        store.records = [
            {
                "id": "icon_0001",
                "candidate_spawns": [],
                "coordinate_anchor": None,
                "bearing_fix": {"snap": {"status": "none"}},
            }
        ]
        store._pending_evidence = {}
        store.path = "sightings.json"
        store.flush = lambda: None
        log_mock = MagicMock()
        journal = DiscoveryJournal.__new__(DiscoveryJournal)
        journal.sightings = store
        journal._unnotified_ids = ["icon_0001"]
        journal.snapshots = MagicMock()
        journal.snapshots.flush.return_value = True
        journal.egg_path = None
        journal.report = {}
        journal._egg_dirty = False
        journal._displayed_count = 0
        journal._show_count = lambda *a: None
        journal._log = log_mock
        journal._ocr_confirm_last = 0.
        journal._clock = SimpleNamespace(perf_counter=lambda: 100.0)
        journal._pending = []

        journal.flush()

        # 验证：没有触发 notify=True 的报警
        for call in log_mock.call_args_list:
            args, kwargs = call
            self.assertFalse(kwargs.get("notify", False), msg="未匹配刷新点的特殊奇波不应触发弹窗通知")


class EggMultiFrameConfirmationTests(unittest.TestCase):
    def test_egg_single_frame_does_not_notify_until_second_observation(self):
        """奇波蛋在单帧检测时不播报通知，连续出现第 2 帧及以上才正式确认并通知。"""
        log_mock = MagicMock()
        journal = DiscoveryJournal.__new__(DiscoveryJournal)
        journal.eggs = []
        journal._egg_dirty = False
        journal._egg_pending_evidence = []
        journal._egg_notify_last = 0.
        journal._egg_notified_ids = set()
        journal.units = 3.2768
        journal.radius_m = 60.0
        journal._clock = SimpleNamespace(time=lambda: 100.0)
        journal._log = log_mock

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        detection = [((120.0, 190.0), 120, 45)]

        # 第 1 帧检测到奇波蛋
        journal.record_eggs(detection, frame, world=False, pose=(50.0, -1900.0), pose_error=5.0, timestamp=100.0)
        self.assertEqual(len(journal.eggs), 1)
        self.assertEqual(journal.eggs[0]["observations"], 1)
        # 第 1 帧不应发出弹窗通知
        self.assertEqual(log_mock.call_count, 0)

        # 第 2 帧再次检测到同一只奇波蛋
        detection_2 = [((122.0, 191.0), 120, 45)]
        journal._clock = SimpleNamespace(time=lambda: 100.5)
        journal.record_eggs(detection_2, frame, world=False, pose=(52.0, -1910.0), pose_error=5.0, timestamp=100.5)
        self.assertEqual(len(journal.eggs), 1)
        self.assertEqual(journal.eggs[0]["observations"], 2)
        # 第 2 帧已确认，必须发出弹窗通知
        self.assertEqual(log_mock.call_count, 1)
        self.assertTrue(log_mock.call_args[1].get("notify", False))
        self.assertIn("奇波蛋发现", log_mock.call_args[0][0])


if __name__ == '__main__':
    unittest.main()
