"""G10：制品清单与隔离目录夹具；仅内存HTTP/临时目录，不启动EXE或真实输入。"""
from __future__ import annotations

import builtins
import hashlib
import sys
from types import SimpleNamespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from tools import check_desktop_artifact as artifact
from tools.desktop_fixture import seed_fixture, snapshot_tree, verify_fixture


class ArtifactContracts(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bundle = self.root / 'dist/SPECIAL-Kibo-Scan'
        self.manifest = self.root / 'artifact-manifest.json'
        self.manifest_data = {'schema': 1, 'commercial_status': 'unapproved', 'files': []}
        for name in ['SPECIAL-Kibo-Scan.exe', 'SPECIAL-Kibo-Scan-Admin.exe', '_internal/frontend/dist/index.html']:
            self.add_file(name)
        self.save_manifest()
        self.levels = self.enterContext(patch.object(artifact, 'manifest_level', side_effect=lambda path:
            'requireAdministrator' if path.name.endswith('-Admin.exe') else 'asInvoker'))

    def save_manifest(self):
        self.manifest.write_text(json.dumps(self.manifest_data), encoding='utf-8')

    def add_file(self, name, content=b'fixture'):
        path = self.bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        self.manifest_data['files'].append({'path': name, 'size': len(content),
            'sha256': hashlib.sha256(content).hexdigest()})

    def inspect(self):
        return artifact.inspect_bundle(self.bundle, self.manifest, legacy=True)

    def test_exact_bundle_passes_and_admin_is_only_inspected(self):
        report = self.inspect()
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['files'], 3)
        self.assertEqual(self.levels.call_count, 2)

    def test_old_bundle_is_not_accepted_as_current_apap(self):
        report = artifact.inspect_bundle(self.bundle, self.manifest)
        self.assertFalse(report['ok'])
        self.assertEqual(report['product'], 'Autopilot-AzurPromilia')
        self.assertFalse(self.inspect()['current_product'])

    def test_apap_bundle_uses_new_executable_names(self):
        for item in self.manifest_data['files'][:2]:
            old = item['path']
            item['path'] = old.replace('SPECIAL-Kibo-Scan', 'Autopilot-AzurPromilia')
            (self.bundle / old).rename(self.bundle / item['path'])
        self.save_manifest()
        report = artifact.inspect_bundle(self.bundle, self.manifest)
        self.assertTrue(report['ok'], report)
        self.assertTrue(report['current_product'])
        self.assertEqual(set(report['levels']), {'Autopilot-AzurPromilia.exe', 'Autopilot-AzurPromilia-Admin.exe'})

    def test_frozen_baseline_and_dependency_notices_are_preserved(self):
        for relative in ('_internal/special_kibo_outputs/patrol_routes_baseline.json',
                         '_internal/LICENSES/python/certifi/LICENSE',
                         '_internal/LICENSES/python/httpcore/licenses/LICENSE.md',
                         '_internal/LICENSES/python/httpx/licenses/LICENSE.md'):
            self.add_file(relative)
        self.save_manifest()
        self.assertTrue(self.inspect()['ok'])
        self.add_file('_internal/special_kibo_outputs/patrol_routes.json')
        self.save_manifest()
        self.assertFalse(self.inspect()['ok'])

    def test_manifested_qt_runtime_is_rejected(self):
        self.add_file('_internal/PySide6/QtCore.pyd')
        self.save_manifest()
        self.assertFalse(self.inspect()['ok'])

    def test_unlisted_file_is_not_silently_accepted(self):
        (self.bundle / 'extra.dat').write_bytes(b'extra')
        self.assertFalse(self.inspect()['ok'])

    def test_missing_modified_or_size_mismatched_file_fails(self):
        target = self.bundle / 'SPECIAL-Kibo-Scan.exe'
        target.write_bytes(b'modified')
        self.assertFalse(self.inspect()['ok'])
        target.unlink()
        self.assertFalse(self.inspect()['ok'])

    def test_internal_user_data_is_banned_even_when_manifested(self):
        for relative in ['_internal/assets/map/private.json', '_internal/configs/user.json', 'checkpoints/run.json']:
            with self.subTest(relative=relative):
                self.add_file(relative)
                self.save_manifest()
                self.assertFalse(self.inspect()['ok'])
                (self.bundle / relative).unlink()
                self.manifest_data['files'].pop()

    def test_duplicate_or_traversal_entry_is_rejected(self):
        self.manifest_data['files'].append(dict(self.manifest_data['files'][0]))
        self.save_manifest()
        self.assertFalse(self.inspect()['ok'])
        self.manifest_data['files'][-1]['path'] = self.manifest_data['files'][0]['path'].lower()
        self.save_manifest()
        self.assertFalse(self.inspect()['ok'])
        self.manifest_data['files'][-1]['path'] = '../escape'
        self.save_manifest()
        self.assertFalse(self.inspect()['ok'])
        for relative in ['../secret', '/absolute', 'C:/secret', 'nested\\secret']:
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                artifact.local_path(self.bundle, relative)

    def test_engineering_artifact_cannot_claim_commercial_approval(self):
        self.manifest_data['commercial_status'] = 'approved'
        self.save_manifest()
        self.assertFalse(self.inspect()['ok'])

    def test_source_fingerprints_detect_stale_staging_or_workspace(self):
        project = self.root / 'project'
        for root in [project, self.root / 'staging']:
            root.mkdir(parents=True)
            (root / 'app_desktop.py').write_bytes(b'current')
        self.manifest_data['source_files'] = [{'path': 'app_desktop.py', 'size': 7,
            'sha256': hashlib.sha256(b'current').hexdigest()}]
        self.save_manifest()
        self.assertTrue(artifact.inspect_sources(self.root, project, legacy=True)['ok'])
        (project / 'app_desktop.py').write_bytes(b'stale')
        self.assertFalse(artifact.inspect_sources(self.root, project, legacy=True)['ok'])
        (project / 'app_desktop.py').write_bytes(b'current')
        (self.root / 'staging/app_desktop.py').write_bytes(b'stale')
        self.assertFalse(artifact.inspect_sources(self.root, project, legacy=True)['ok'])

    def test_source_fingerprints_must_cover_every_staged_input(self):
        stage = self.root / 'staging'
        stage.mkdir()
        (stage / 'missing.py').write_bytes(b'untracked')
        (stage / 'present.py').write_bytes(b'tracked')
        (self.root / 'present.py').write_bytes(b'tracked')
        self.manifest_data['source_files'] = [{'path': 'present.py', 'size': 7,
            'sha256': hashlib.sha256(b'tracked').hexdigest()}]
        self.save_manifest()
        report = artifact.inspect_sources(self.root, self.root)
        self.assertFalse(report['ok'])
        self.assertTrue(any('不完整' in failure for failure in report['failures']))

    def test_missing_source_fingerprints_require_rebuild(self):
        self.assertFalse(artifact.inspect_sources(self.root, self.root)['ok'])


class FrozenFixtureContracts(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fixtures = [(self.root / '用户甲', '甲', 21), (self.root / '用户乙', '乙', 42),
                         (self.root / '_internal', '错误资源', 999)]
        self.fixture_data = [seed_fixture(*entry) for entry in self.fixtures]

    def test_fixture_refuses_overwrite_and_snapshot_includes_directories(self):
        root, label, marker = self.fixtures[0]
        before = snapshot_tree(root)
        with self.assertRaises(ValueError):
            seed_fixture(root, label, marker)
        self.assertEqual(snapshot_tree(root), before)
        (root / 'empty').mkdir()
        self.assertNotEqual(snapshot_tree(root), before)

    def test_fixture_checks_real_metadata_and_readonly_business_data_per_root(self):
        before = snapshot_tree(self.root)
        for index in (0, 1):
            root, _label, _marker = self.fixtures[index]
            runtime = MockRuntime(root)
            self.addCleanup(runtime.shutdown)
            app = create_app(runtime, root, token='fixture-token')
            with TestClient(app, base_url='http://127.0.0.1') as client:
                self.assertTrue(app.state.api._meta_ready.wait(15))

                def get_json(path):
                    response = client.get(path)
                    self.assertEqual(response.status_code, 200)
                    return response.json()

                def post_json(path, body):
                    response = client.post(path, json=body, headers={'X-Kibo-Token': 'fixture-token'})
                    self.assertEqual(response.status_code, 200)
                    return response.json()

                report = verify_fixture(get_json, lambda path: client.get(path).content,
                                        post_json, self.fixture_data[index])
                self.assertTrue(report['ok'])
                self.assertEqual(report['checks'], 16)
                self.assertEqual(client.post('/api/config', json={}).status_code, 401)
                self.assertEqual(client.get('/api/health', headers={'Host': 'evil.example'}).status_code, 403)
                with self.assertRaises(AssertionError):
                    verify_fixture(get_json, lambda path: client.get(path).content,
                                   post_json, self.fixture_data[1 - index])
        self.assertEqual(snapshot_tree(self.root), before)

    def test_metadata_construction_never_imports_qt_or_legacy_icons(self):
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name == 'src.icons' or name.startswith(('PySide6', 'skibo.ui')):
                raise AssertionError('元数据不得载入旧Qt界面')
            return original(name, *args, **kwargs)

        # 清除关键导入缓存；否则其他用例已载入Qt会掩盖冻结进程首次导入的缺陷。
        with patch.dict(sys.modules), patch('builtins.__import__', side_effect=guarded):
            for name in ('src.tasks.onetime.special_kibo_scan_task', 'src.core.base_game_task',
                         'src.core.global_config_store'):
                sys.modules.pop(name, None)
            from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
            task = SpecialKiboScanTask(metadata_only=True, data_root=self.fixtures[0][0])
            task.after_init()
            self.assertIsNone(task.icon)
            self.assertIsNone(task._interaction)
            self.assertIsNone(task._capture)
            self.assertEqual(task.config['飞行速度(单位)'], 21)

    def test_nonmetadata_constructor_has_no_ui_dependency(self):
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        task = SpecialKiboScanTask(data_root=self.fixtures[0][0])
        self.assertIsNone(task.icon)
        self.assertIsNone(task._interaction)
        self.assertIsNone(task._capture)

    def test_visible_config_options_do_not_load_ui_icons(self):
        from src.core import global_config_store
        with patch.object(global_config_store.key_config_option, 'icon', None):
            visible = global_config_store.get_all_visible_configs()
            option = next(option for name, _config, option in visible if name == 'Game Hotkey Config')
            self.assertIsNone(option.icon)
