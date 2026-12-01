"""配置迁移合同：仅临时目录，不读取或改写用户配置。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.core import config_migration as migration
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class ConfigMigrationContracts(unittest.TestCase):
    def test_key_migration_preserves_old_value_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'SpecialKiboScanTask.json'
            original = {'_巡航航线选择': ['201', '202'], '自定义字段': {'保留': True}}
            path.write_text(json.dumps(original, ensure_ascii=False), encoding='utf-8')
            migration.migrate_config_file_keys('SpecialKiboScanTask', SpecialKiboScanTask.config_key_migrations,
                                               directory=directory)
            value = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(value['_巡航航线选择'], original['_巡航航线选择'])
            self.assertEqual(value['巡航航线'], original['_巡航航线选择'])
            self.assertEqual(value['自定义字段'], original['自定义字段'])
            with patch.object(migration, 'write_json_file') as write:
                migration.migrate_config_file_keys('SpecialKiboScanTask', SpecialKiboScanTask.config_key_migrations,
                                                   directory=directory)
                write.assert_not_called()

    def test_existing_new_key_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Task.json'
            value = {'旧键': ['旧值'], '新键': ['新值']}
            path.write_text(json.dumps(value), encoding='utf-8')
            with patch.object(migration, 'write_json_file') as write:
                migration.migrate_config_file_keys('Task', {'旧键': '新键'}, directory=directory)
                write.assert_not_called()
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), value)

    def test_registered_value_migrations_are_idempotent(self):
        value = {'运行模式': '短程全流程巡航', '扫描方式': '旧扫描方式', '自定义字段': 7}
        transforms = SpecialKiboScanTask.config_value_migrations
        migrated, changed = migration.apply_value_migrations(value, transforms)
        self.assertTrue(changed)
        self.assertEqual(migrated['运行模式'], '录制模式')
        self.assertEqual(migrated['扫描方式'], '航点位巡航')
        self.assertEqual(migrated['自定义字段'], 7)
        before = dict(migrated)
        repeated, changed = migration.apply_value_migrations(migrated, transforms)
        self.assertFalse(changed)
        self.assertEqual(repeated, before)

    def test_retained_bool_merge_only_adds_missing_selection(self):
        transform = migration.merge_bool_options({'选项甲': '旧甲', '选项乙': '旧乙'})
        value = {'旧甲': True, '旧乙': False}
        migrated, changed = migration.apply_value_migrations(value, {'多选': transform})
        self.assertTrue(changed)
        self.assertEqual(migrated, {'旧甲': True, '旧乙': False, '多选': ['选项甲']})
        self.assertFalse(migration.apply_value_migrations(migrated, {'多选': transform})[1])

    def test_missing_and_non_object_config_do_not_write(self):
        with tempfile.TemporaryDirectory() as directory:
            for content in (None, '[]'):
                with self.subTest(content=content):
                    path = Path(directory) / 'Task.json'
                    if content is not None:
                        path.write_text(content, encoding='utf-8')
                    with patch.object(migration, 'write_json_file') as write:
                        migration.migrate_config_file_keys('Task', {'旧键': '新键'}, directory=directory)
                        migration.migrate_config_values('Task', {'多选': migration.merge_bool_options({'甲': '旧甲'})},
                                                        directory=directory)
                        write.assert_not_called()


if __name__ == '__main__':
    unittest.main()
