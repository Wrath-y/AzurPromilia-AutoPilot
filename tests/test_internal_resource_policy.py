"""资源侧包只消费逐文件来源清单，不回收历史目录。"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.prepare_internal_resources import prepare


class InternalResourcePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.models = self.root / 'models'
        self.source.mkdir()
        self.models.mkdir()
        self.output = self.root / 'output'

    def entry(self, relative='assets/map/felis.png', raw=b'synthetic-map', origin='user_capture'):
        root, name = (self.models, relative[10:]) if relative.startswith('local-ocr/') else (self.source, relative)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return dict(path=relative, size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                    origin=origin, evidence='合成测试资源，不是游戏素材')

    def run_manifest(self, entries, output=None):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps(dict(schema=1, files=entries)), encoding='utf-8')
        return prepare(self.source, self.models, output or self.output, manifest=manifest)

    def test_missing_manifest_does_not_create_output(self):
        with self.assertRaisesRegex(ValueError, '来源清单'):
            prepare(self.source, self.models, self.output)
        self.assertFalse(self.output.exists())

    def test_explicit_map_and_ocr_only_no_directory_collection(self):
        entries = [self.entry(), self.entry('local-ocr/det/det.onnx', b'synthetic-ocr', 'third_party_ocr')]
        self.entry('assets/images/1.png', b'unwanted')
        catalog = self.run_manifest(entries)
        paths = {item['path'] for package in catalog['packages'] for item in package['files']}
        self.assertEqual(paths, {item['path'] for item in entries})
        self.assertEqual(len(catalog['packages']), 2)
        self.assertTrue(all(package['source_url'] == '本机来源清单' for package in catalog['packages']))

    def test_old_atlas_and_unlisted_paths_fail_before_output(self):
        for relative in ('assets/images/1.png', 'assets/map/special_kibo_world_source.png',
                         'assets/lang/home.txt', 'assets/map/special_kibo_alpha_source.png'):
            with self.subTest(path=relative):
                with self.assertRaisesRegex(ValueError, '白名单'):
                    self.run_manifest([self.entry(relative)])
                self.assertFalse(self.output.exists())

    def test_new_template_format_requires_explicit_capture_origin(self):
        entries = [self.entry('assets/coco_annotations.json', b'{"images":[],"annotations":[],"categories":[]}',
                              'project_generated'),
                   self.entry('assets/images/char_button-1.png', b'crop', 'user_capture')]
        catalog = self.run_manifest(entries)
        templates = next(package for package in catalog['packages'] if package['kind'] == 'templates')
        self.assertEqual({item['path'] for item in templates['files']},
                         {'assets/coco_annotations.json', 'assets/images/char_button-1.png'})
        self.assertTrue(templates['required'])
        with self.assertRaisesRegex(ValueError, '捕获或重建'):
            self.run_manifest([self.entry('assets/images/char_button-1.png', b'crop', 'map_website')],
                              output=self.root / 'output-negative')

    def test_hash_mismatch_and_duplicate_fail_before_output(self):
        item = self.entry()
        for entries in ([dict(item, sha256='0' * 64)], [item, item]):
            with self.assertRaises(ValueError):
                self.run_manifest(entries)
            self.assertFalse(self.output.exists())

    def test_invalid_paths_and_source_metadata_fail_closed(self):
        item = self.entry()
        changes = [dict(path='../map.png'), dict(path='assets\\map\\felis.png'),
                   dict(size=True), dict(origin='unknown'), dict(evidence=''), dict(extra='unknown')]
        for change in changes:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.run_manifest([dict(item, **change)])
                self.assertFalse(self.output.exists())

    def test_website_label_requires_explicit_website_origin(self):
        catalog = self.run_manifest([self.entry(origin='map_website')])
        self.assertEqual(catalog['packages'][0]['source_url'], 'https://ap-map.csxylic.com/')


if __name__ == '__main__':
    unittest.main()
