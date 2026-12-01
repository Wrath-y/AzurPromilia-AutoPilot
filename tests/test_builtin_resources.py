"""随包通用资源部署只触及临时目录，地图和配置不自动写入。"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from skibo.builtin_resources import ensure_builtin_resources


class BuiltinResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.bundle = self.base/'bundle'
        self.resources = self.bundle/'_internal'
        self.resources.mkdir(parents=True)
        self.root = self.base/'data'
        self.root.mkdir()
        self.name = 'local-ocr/ppocrv5_dict.txt'
        source = self.bundle/self.name
        source.parent.mkdir()
        source.write_bytes(b'dictionary')
        self.manifest = self.resources/'builtin-resource-manifest.json'
        self.manifest.write_text(json.dumps({'redistribution':'not_approved','files':[
            {'path':self.name,'size':10,'sha256':hashlib.sha256(b'dictionary').hexdigest(),
             'origin':'third_party_ocr','evidence':'synthetic test'}]}),encoding='utf-8')

    def test_default_root_verifies_without_copy_and_custom_root_is_idempotent(self):
        self.assertEqual(ensure_builtin_resources(self.bundle,self.resources)['copied'],0)
        self.assertEqual(ensure_builtin_resources(self.root,self.resources)['copied'],1)
        self.assertEqual((self.root/self.name).read_bytes(),b'dictionary')
        self.assertEqual(ensure_builtin_resources(self.root,self.resources)['copied'],0)
        self.assertFalse((self.root/'configs').exists())
        self.assertFalse((self.root/'assets/map/felis.png').exists())

    def test_same_path_hashes_once_each_launch_without_skipping_verification(self):
        original = hashlib.sha256
        with patch('skibo.builtin_resources.hashlib.sha256', wraps=original) as digest:
            self.assertEqual(ensure_builtin_resources(self.bundle, self.resources)['copied'], 0)
            self.assertEqual(digest.call_count, 1)
            self.assertEqual(ensure_builtin_resources(self.bundle, self.resources)['copied'], 0)
            self.assertEqual(digest.call_count, 2)
            (self.bundle/self.name).write_bytes(b'X'*10)
            with self.assertRaisesRegex(ValueError, '校验失败'):
                ensure_builtin_resources(self.bundle, self.resources)
            self.assertEqual(digest.call_count, 3)

    def test_distinct_existing_file_still_gets_its_own_hash(self):
        ensure_builtin_resources(self.root, self.resources)
        with patch('skibo.builtin_resources.hashlib.sha256', wraps=hashlib.sha256) as digest:
            ensure_builtin_resources(self.root, self.resources)
            self.assertEqual(digest.call_count, 2)
        (self.root/self.name).write_bytes(b'X'*10)
        with self.assertRaisesRegex(ValueError, '已有不同版本'):
            ensure_builtin_resources(self.root, self.resources)

    def test_install_reuses_verified_digest(self):
        with patch('skibo.builtin_resources.hashlib.sha256', wraps=hashlib.sha256) as digest:
            self.assertEqual(ensure_builtin_resources(self.root, self.resources)['copied'], 1)
            self.assertEqual(digest.call_count, 1)

    def test_conflict_remains_unchanged(self):
        target=self.root/self.name;target.parent.mkdir();target.write_bytes(b'user version')
        with self.assertRaisesRegex(ValueError,'已有不同版本'):
            ensure_builtin_resources(self.root,self.resources)
        self.assertEqual(target.read_bytes(),b'user version')

    def test_changed_source_is_rejected_before_copy(self):
        (self.bundle/self.name).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'校验失败'):
            ensure_builtin_resources(self.root,self.resources)
        self.assertFalse((self.root/self.name).exists())

    def test_map_or_escaping_target_is_rejected(self):
        data=json.loads(self.manifest.read_text(encoding='utf-8'))
        for name in ('assets/map/felis.png','../outside.txt'):
            data['files'][0]['path']=name
            self.manifest.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaises(ValueError):
                ensure_builtin_resources(self.root,self.resources)
            self.assertEqual(list(self.root.iterdir()),[])


if __name__=='__main__':
    unittest.main()
