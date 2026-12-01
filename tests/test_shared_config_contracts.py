"""共享配置、按键和 HSV 的消费者合同；所有文件均为临时用户数据。"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core import global_config_store as store
from src.core.config import ConfigOption
from src.interaction.key_config import DEFAULT_COMMON_KEYS, KeyConfigManager
from src.image.hsv_config import HSVRange


class SharedConfigContracts(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.a = self.root / "用户甲"
        self.b = self.root / "用户乙"
        self.a.mkdir()
        self.b.mkdir()
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)

    def seed(self, root, name, data):
        path = root / "configs" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

    def test_separate_roots_read_and_write_only_their_physical_file(self):
        first = self.seed(self.a, store.KEY_CONFIG_NAME, {"Jump Key": "j", "unknown": 17})
        second = self.seed(self.b, store.KEY_CONFIG_NAME, {"Jump Key": "k"})
        before = second.read_bytes()
        a = store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.a)
        b = store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.b)
        self.assertIsNot(a, b)
        self.assertEqual(KeyConfigManager(a).resolve_key("space"), "j")
        self.assertEqual(KeyConfigManager(b).resolve_key("space"), "k")
        a["Jump Key"] = "p"
        self.assertEqual(json.loads(first.read_text(encoding="utf-8")), {"Jump Key": "p", "unknown": 17})
        self.assertEqual(second.read_bytes(), before)
        self.assertFalse((self.root / "configs").exists())

    def test_cwd_explicit_case_and_relative_aliases_share_config(self):
        config = store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.a)
        os.chdir(self.a)
        self.assertIs(store.get_global_config(store.KEY_CONFIG_NAME), config)
        self.assertIs(store.get_global_config(store.KEY_CONFIG_NAME, data_root="."), config)
        self.assertIs(store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.b / ".." / self.a.name), config)
        if os.name == "nt":
            self.assertIs(store.get_global_config(store.KEY_CONFIG_NAME, data_root=str(self.a).upper()), config)

    def test_first_reads_and_visible_metadata_do_not_create_files(self):
        visible = store.get_all_visible_configs(data_root=self.a)
        self.assertEqual([name for name, _, _ in visible], sorted([
            store.KEY_CONFIG_NAME, store.ENSURE_MAIN_ONCE_ACTION_SLEEP_NAME]))
        for name, config, option in visible:
            self.assertIs(config, store.get_global_config(name, data_root=self.a))
            self.assertEqual(option.name, name)
            self.assertIsNone(option.icon)
        self.assertEqual(store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.a), {})
        delay = store.get_global_config(store.ENSURE_MAIN_ONCE_ACTION_SLEEP_NAME, data_root=self.a)
        self.assertEqual(delay["SingleActionWithDelay"], 1.5)
        self.assertEqual(list(self.a.iterdir()), [])

    def test_visible_metadata_uses_cwd_and_excludes_private_options(self):
        private = ConfigOption("_private", {"test": 1})
        os.chdir(self.a)
        with patch.object(store, "GLOBAL_CONFIG_OPTIONS", [*store.GLOBAL_CONFIG_OPTIONS, private]):
            visible = store.get_all_visible_configs()
        self.assertNotIn("_private", [name for name, _, _ in visible])
        self.assertTrue(all(Path(config.file_path).parent == self.a / "configs" for _, config, _ in visible))
        self.assertEqual(list(self.a.iterdir()), [])

    def test_key_lookup_only_searches_loaded_configs_in_same_root(self):
        with self.assertRaises(RuntimeError):
            store.get_global_config("SingleActionWithDelay", data_root=self.a)
        loaded = store.get_global_config(store.ENSURE_MAIN_ONCE_ACTION_SLEEP_NAME, data_root=self.a)
        self.assertIs(store.get_global_config("SingleActionWithDelay", data_root=self.a), loaded)
        with self.assertRaises(RuntimeError):
            store.get_global_config("SingleActionWithDelay", data_root=self.b)
        with self.assertRaises(RuntimeError):
            store.get_global_config("unknown", data_root=self.a)

    def test_parallel_first_reads_reuse_same_instance(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            configs = list(pool.map(lambda _: store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.a), range(18)))
        self.assertTrue(all(config is configs[0] for config in configs))
        self.assertEqual(list(self.a.iterdir()), [])

    def test_malformed_user_config_keeps_original_bytes(self):
        path = self.seed(self.a, store.KEY_CONFIG_NAME, {})
        path.write_text("{broken", encoding="utf-8")
        before = path.read_bytes()
        config = store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.a)
        self.assertTrue(config.load_error)
        self.assertEqual(config, {})
        self.assertEqual(KeyConfigManager(config).resolve_key("space"), "space")
        with self.assertRaises(OSError):
            config["Jump Key"] = "j"
        self.assertEqual(config, {})
        self.assertEqual(path.read_bytes(), before)

    def test_hotkey_defaults_are_not_persisted_on_user_edit(self):
        config = store.get_global_config(store.KEY_CONFIG_NAME, data_root=self.a)
        config["Map Key"] = "tab"
        path = self.a / "configs" / f"{store.KEY_CONFIG_NAME}.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"Map Key": "tab"})
        self.assertEqual(KeyConfigManager(config).resolve_key("f"), "f")
        self.assertEqual(KeyConfigManager(config).resolve_key("m"), "tab")
        self.assertEqual(DEFAULT_COMMON_KEYS["Jump Key"], "space")

    def test_key_mapping_retains_unknowns_and_live_empty_mapping(self):
        data = {}
        manager = KeyConfigManager(data)
        self.assertEqual(manager.resolve_key("f"), "f")
        data.update({"Interact Key": "g", "unknown": "x"})
        self.assertEqual(manager.resolve_key("f"), "g")
        self.assertEqual(manager.resolve_key("unknown"), "unknown")
        self.assertEqual(manager.resolve_key("f", "unknown"), "f")
        self.assertEqual(manager.resolve_key("F"), "F")
        self.assertEqual(data, {"Interact Key": "g", "unknown": "x"})
        self.assertEqual(KeyConfigManager().resolve_key("space"), "space")

    def test_white_enum_preserves_thresholds_and_world_mask(self):
        import numpy as np
        from src.image.world_frame_guard import _white
        self.assertIs(HSVRange["WHITE"], HSVRange.WHITE)
        self.assertEqual(HSVRange.WHITE.value, (((0, 0, 200), (180, 50, 255)),))
        self.assertEqual(list(HSVRange.WHITE), [((0, 0, 200), (180, 50, 255))])
        frame = np.array([[[199, 199, 199], [200, 200, 200], [255, 255, 255], [0, 255, 0]]], dtype=np.uint8)
        expected = np.array([[False, True, True, False]])
        np.testing.assert_array_equal(_white(frame), expected)


if __name__ == "__main__":
    unittest.main()
