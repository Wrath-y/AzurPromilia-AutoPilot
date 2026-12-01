"""开发副本仅复制显式源码范围，私有数据与资源分离。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.export_development_copy import export_copy, verify_copy


class DevelopmentCopyTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'source'
        self.root.mkdir()
        (self.root/'src').mkdir()
        (self.root/'src/main.py').write_text('VALUE = 1\n',encoding='utf-8')
        (self.root/'pyproject.toml').write_text('[project]\nname="fixture"\n',encoding='utf-8')
        self.target=Path(self.temp.name)/'copy'

    def test_copy_is_exact_and_private_runtime_data_never_enters(self):
        for folder in ('configs','logs','out','frontend/node_modules'):
            path=self.root/folder
            path.mkdir(parents=True)
            (path/'token.txt').write_text('must not read',encoding='utf-8')
        result=export_copy(self.root,self.target)
        self.assertTrue(result['ok'])
        self.assertEqual((self.target/'src/main.py').read_text(),'VALUE = 1\n')
        for folder in ('configs','logs','out','frontend/node_modules'):
            self.assertFalse((self.target/folder).exists())
        self.assertTrue(result.pop('source_files_unchanged'))
        self.assertEqual(verify_copy(self.target),result)

    def test_private_resources_have_separate_location_and_no_release_approval(self):
        (self.root/'assets/map').mkdir(parents=True)
        (self.root/'assets/map/fixture.json').write_text('{}',encoding='utf-8')
        export_copy(self.root,self.target,private_resources=True)
        self.assertFalse((self.target/'assets').exists())
        self.assertTrue((self.target/'private-resources/assets/map/fixture.json').exists())
        manifest=json.loads((self.target/'development-manifest.json').read_text())
        self.assertEqual(manifest['redistribution'],'not_approved')

    def test_existing_or_nested_target_refused(self):
        self.target.mkdir()
        (self.target/'keep.txt').write_text('keep')
        with self.assertRaises(ValueError):export_copy(self.root,self.target)
        self.assertEqual((self.target/'keep.txt').read_text(),'keep')
        with self.assertRaises(ValueError):export_copy(self.root,self.root/'nested')

    def test_credential_in_source_stops_before_target_creation(self):
        (self.root/'src/token.txt').write_text('must not copy')
        with self.assertRaises(ValueError):export_copy(self.root,self.target)
        self.assertFalse(self.target.exists())

    def test_tampered_or_extra_file_fails_verification(self):
        export_copy(self.root,self.target)
        (self.target/'extra.txt').write_text('unexpected')
        with self.assertRaises(ValueError):verify_copy(self.target)
        (self.target/'extra.txt').unlink()
        (self.target/'src/main.py').write_text('changed')
        with self.assertRaises(ValueError):verify_copy(self.target)

    def test_manifest_path_escape_refused(self):
        export_copy(self.root,self.target)
        path=self.target/'development-manifest.json'
        manifest=json.loads(path.read_text())
        manifest['files'][0]['path']='../outside'
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):verify_copy(self.target)


if __name__=='__main__':unittest.main()
