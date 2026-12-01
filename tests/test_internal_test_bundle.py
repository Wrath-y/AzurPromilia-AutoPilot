"""内部测试组包安全边界的合成端到端测试。"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import prepare_internal_test_bundle as bundler
from tools.prepare_internal_test_bundle import prepare


class InternalTestBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.bundle = self.root / 'bundle'
        self.sidecar = self.root / 'sidecar'
        self.output = self.root / 'out' / 'copy'
        (self.bundle / '_internal/resources').mkdir(parents=True)
        (self.sidecar / 'resources/bundles/map').mkdir(parents=True)
        (self.bundle / 'Autopilot-AzurPromilia.exe').write_bytes(b'EXE')
        self.raw = b'synthetic-map'
        self.resource = self.sidecar / 'resources/bundles/map/felis.json'
        self.resource.write_bytes(self.raw)
        digest = hashlib.sha256(self.raw).hexdigest()
        self.catalog = {
            'schema': 1, 'version': 'internal-local-v2', 'download_hosts': [],
            'packages': [{
                'id': 'internal-map', 'label': '合成地图（本机测试）', 'version': 'v2',
                'kind': 'map', 'required': True, 'source_url': '本机来源清单',
                'license_note': '合成测试；未批准公开再分发',
                'files': [{'path': 'assets/map/felis.json', 'size': len(self.raw),
                           'sha256': digest, 'bundled_path': 'resources/bundles/map/felis.json'}],
            }],
            'notice': '仅本机测试',
        }
        self.manifest = {
            'redistribution': 'not_approved',
            'files': [{'path': 'assets/map/felis.json', 'size': len(self.raw),
                       'sha256': digest, 'origin': 'project_generated',
                       'evidence': '合成测试资源，不是游戏素材'}],
        }
        self._write_inputs()

    def _write_inputs(self):
        (self.sidecar / 'resources').mkdir(exist_ok=True)
        (self.sidecar / 'resources/setup-catalog.json').write_text(
            json.dumps(self.catalog, ensure_ascii=False), encoding='utf-8')
        (self.sidecar / 'internal-resource-manifest.json').write_text(
            json.dumps(self.manifest, ensure_ascii=False), encoding='utf-8')

    def run_prepare(self, output=None):
        return prepare(self.bundle, self.sidecar, output or self.output)

    def assert_no_output(self, output=None):
        self.assertFalse((output or self.output).exists())

    def test_success_copies_verified_exe_catalog_manifest_and_bundle(self):
        result = self.run_prepare()
        self.assertEqual(result['redistribution'], 'not_approved')
        self.assertEqual((self.output / 'Autopilot-AzurPromilia.exe').read_bytes(), b'EXE')
        self.assertEqual((self.output / '_internal/resources/setup-catalog.json').read_bytes(),
                         (self.sidecar / 'resources/setup-catalog.json').read_bytes())
        self.assertEqual((self.output / '_internal/internal-resource-manifest.json').read_bytes(),
                         (self.sidecar / 'internal-resource-manifest.json').read_bytes())
        self.assertEqual((self.output / '_internal/resources/bundles/map/felis.json').read_bytes(), self.raw)
        self.assertNotIn('resources/bundles/map/felis.json',
                         {p.relative_to(self.output).as_posix() for p in self.output.rglob('*')
                          if p.is_file() and not p.is_symlink()})
        rows = json.loads((self.output / 'internal-test-manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(rows['redistribution'], 'not_approved')
        indexed = {row['path']: row for row in rows['files']}
        self.assertIn('_internal/internal-resource-manifest.json', indexed)
        self.assertEqual(len(indexed), result['files'])
        for relative, row in indexed.items():
            raw = (self.output / relative).read_bytes()
            self.assertEqual(row['size'], len(raw))
            self.assertEqual(row['sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual((self.bundle / 'Autopilot-AzurPromilia.exe').read_bytes(), b'EXE')
        self.assertFalse((self.bundle / '_internal/internal-resource-manifest.json').exists())
        self.assertEqual(self.resource.read_bytes(), self.raw)

    def test_empty_repository_catalog_accepts_source_homepage(self):
        catalog = self.bundle / '_internal/resources/setup-catalog.json'
        catalog.write_text(json.dumps({
            'schema': 1, 'version': 'internal-setup-v1',
            'source_url': 'https://example.com/', 'download_hosts': [], 'packages': [],
        }), encoding='utf-8')
        self.assertEqual(self.run_prepare()['redistribution'], 'not_approved')

    def test_user_launchers_are_local_and_real_requires_preflight_and_confirmation(self):
        self.run_prepare()
        script = (self.output / '2-启动巡航.cmd').read_text(encoding='utf-8')
        self.assertLess(script.index('--preflight'), script.index('choice /C YN'))
        self.assertLess(script.index('choice /C YN'), script.index('--real'))
        self.assertIn('-Verb RunAs', script)
        self.assertIn('if errorlevel 1', script)
        self.assertNotIn('ExecutionPolicy', script)
        setup = (self.output / '1-准备运行资源.cmd').read_text(encoding='utf-8')
        self.assertIn('--prepare-local-resources', setup)
        self.assertNotIn('--real', setup)
        self.assertNotIn('--real', (self.output / '3-启动演示.cmd').read_text(encoding='utf-8'))

    def test_catalog_and_manifest_mismatch_fails_before_output(self):
        self.manifest['files'][0]['evidence'] = 'origin/evidence must survive unchanged'
        self.manifest['files'][0]['size'] += 1
        self._write_inputs()
        with self.assertRaisesRegex(ValueError, 'catalog与来源清单'):
            self.run_prepare()
        self.assert_no_output()

    def test_manifest_origin_and_evidence_are_preserved_byte_for_byte(self):
        self.manifest['files'][0]['origin'] = 'user_capture'
        self.manifest['files'][0]['evidence'] = '原样 evidence: synthetic capture / v1'
        self._write_inputs()
        self.run_prepare()
        self.assertEqual((self.output / '_internal/internal-resource-manifest.json').read_bytes(),
                         (self.sidecar / 'internal-resource-manifest.json').read_bytes())

    def test_duplicate_manifest_entry_is_rejected_without_output(self):
        self.manifest['files'].append(dict(self.manifest['files'][0]))
        self._write_inputs()
        with self.assertRaisesRegex(ValueError, '来源清单资源重复'):
            self.run_prepare()
        self.assert_no_output()

    def test_extra_bundle_file_and_missing_bundle_file_are_rejected(self):
        extra = self.sidecar / 'resources/bundles/map/extra.bin'
        extra.write_bytes(b'extra')
        with self.assertRaisesRegex(ValueError, 'bundles有缺项或多余内容'):
            self.run_prepare()
        self.assert_no_output()
        extra.unlink()
        self.resource.unlink()
        with self.assertRaisesRegex(ValueError, 'bundles有缺项或多余内容'):
            self.run_prepare(output=self.root / 'out/missing')
        self.assert_no_output(self.root / 'out/missing')

    def test_remote_entry_and_nonempty_download_hosts_are_rejected(self):
        self.catalog['download_hosts'] = ['example.com']
        self._write_inputs()
        with self.assertRaisesRegex(ValueError, '远程入口'):
            self.run_prepare()
        self.assert_no_output()

    def test_symlink_at_each_bundle_level_is_rejected(self):
        link = self.sidecar / 'resources/bundles/link'
        try:
            link.symlink_to(self.sidecar / 'resources/bundles/map', target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('当前环境不支持创建符号链接')
        with self.assertRaisesRegex(ValueError, '链接'):
            self.run_prepare()
        self.assert_no_output()

    def test_symlink_in_bundle_input_is_rejected_before_copy(self):
        link = self.bundle / 'nested-link'
        target = self.root / 'outside.txt'
        target.write_bytes(b'outside')
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest('当前环境不支持创建符号链接')
        with self.assertRaisesRegex(ValueError, '链接'):
            self.run_prepare()
        self.assert_no_output()

    def test_existing_output_and_nested_output_are_rejected(self):
        self.output.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, '已存在'):
            self.run_prepare()
        nested = self.bundle / 'nested-output'
        with self.assertRaisesRegex(ValueError, '嵌套'):
            self.run_prepare(output=nested)

    def test_strict_hash_and_size_are_checked_before_output(self):
        self.resource.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '哈希'):
            self.run_prepare()
        self.assert_no_output()
    def test_invalid_path_metadata_duplicates_and_missing_manifest_fail_closed(self):
        good_catalog, good_manifest = copy.deepcopy(self.catalog), copy.deepcopy(self.manifest)
        cases = [
            ('path', '../escape.json'), ('path', 'assets\\map\\felis.json'),
            ('path', 'assets/map/CON.json'), ('path', 'assets/map/a.json:stream'),
            ('path', 'assets/map/a\x00.json'), ('size', True), ('sha256', 'A' * 64),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                self.catalog = copy.deepcopy(good_catalog)
                self.catalog['packages'][0]['files'][0][field] = value
                self._write_inputs()
                with self.assertRaises(ValueError):
                    self.run_prepare()
                self.assert_no_output()
        self.catalog = copy.deepcopy(good_catalog)
        entry = self.catalog['packages'][0]['files'][0]
        self.catalog['packages'][0]['files'].append(dict(entry))
        self._write_inputs()
        with self.assertRaisesRegex(ValueError, '重复'):
            self.run_prepare()
        self.catalog = good_catalog
        self.manifest = dict(good_manifest, redistribution='approved')
        self._write_inputs()
        with self.assertRaisesRegex(ValueError, 'not_approved'):
            self.run_prepare()
        (self.sidecar / 'internal-resource-manifest.json').unlink()
        with self.assertRaises(ValueError):
            self.run_prepare()
        self.assert_no_output()

    def test_file_url_entry_is_rejected(self):
        self.catalog['packages'][0]['files'][0]['url'] = 'https://example.com/fixture'
        self._write_inputs()
        with self.assertRaisesRegex(ValueError, '本地'):
            self.run_prepare()
        self.assert_no_output()

    def test_source_root_parent_and_output_parent_symlinks_are_rejected(self):
        link = self.root / 'alias'
        try:
            link.symlink_to(self.root, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('当前环境不支持创建符号链接')
        for bundle, sidecar, output in (
                (link / 'bundle', self.sidecar, self.output),
                (self.bundle, link / 'sidecar', self.output),
                (self.bundle, self.sidecar, link / 'new-output')):
            with self.subTest(bundle=bundle, sidecar=sidecar, output=output):
                with self.assertRaisesRegex(ValueError, '链接'):
                    prepare(bundle, sidecar, output)
                self.assert_no_output(output)

    def test_reparse_attribute_is_rejected_before_resolve(self):
        original = Path.lstat
        def marked(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if path == self.sidecar:
                return SimpleNamespace(st_mode=info.st_mode,
                                       st_file_attributes=0x400)
            return info
        with patch.object(Path, 'lstat', marked), patch.object(
                Path, 'resolve', side_effect=AssertionError('链接检查之前禁止resolve')):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                self.run_prepare()
        self.assert_no_output()

    def test_copy_rechecks_verified_file_identity_and_removes_partial_output(self):
        original = bundler._copy
        def changed(checked, target):
            if checked.path == self.resource:
                self.resource.write_bytes(b'changed')
            return original(checked, target)
        with patch.object(bundler, '_copy', side_effect=changed):
            with self.assertRaisesRegex(ValueError, '身份发生变化'):
                self.run_prepare()
        self.assert_no_output()


if __name__ == '__main__':
    unittest.main()
