"""上传候选仅创建新目录，不复制私有数据或改变许可证。"""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.audit_public_source import REQUIRED_FILES, inspect
from tools.prepare_public_source import prepare


class PublicSourcePrepareTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=(Path(self.temp.name)/'dev').resolve();self.root.mkdir()
        (self.root/'src').mkdir()
        (self.root/'src/main.py').write_text('VALUE = 1\n')
        (self.root/'app_desktop.py').write_text('def main(): return 0\n')
        for relative in REQUIRED_FILES:
            path=self.root/relative;path.parent.mkdir(parents=True)
            path.write_bytes(b'{"fixture": true}\r\n')
        self.target=Path(self.temp.name)/'public'
        self.report=self.root/'out/report.json'

    def test_private_resources_excluded_and_report_stays_outside_candidate(self):
        (self.root/'private-resources').mkdir()
        (self.root/'private-resources/token.txt').write_text('private')
        (self.root/'frontend/public').mkdir(parents=True)
        (self.root/'frontend/public/game.png').write_bytes(b'private')
        result=prepare(self.root,self.target,self.report)
        self.assertTrue((self.target/'src/main.py').exists())
        self.assertTrue((self.target/'app_desktop.py').exists())
        self.assertFalse((self.target/'private-resources').exists())
        self.assertFalse((self.target/'frontend/public/game.png').exists())
        self.assertFalse((self.target/'report.json').exists())
        self.assertFalse(result['uploaded'])
        self.assertFalse(result['git_created'])

    def test_exact_required_files_copied_without_adjacent_data_or_svg(self):
        for directory in ('resources','special_kibo_outputs'):
            (self.root/directory/'private.json').write_bytes(b'private')
            (self.root/directory/'nested').mkdir()
            (self.root/directory/'nested/private.json').write_bytes(b'private')
        (self.root/'frontend/public').mkdir(parents=True)
        svg=self.root/'frontend/public/favicon.svg';svg.write_bytes(b'<svg>old</svg>')
        audit=inspect(self.root)
        result=prepare(self.root,self.target,self.report)
        self.assertEqual(result['files'],audit['files'])
        for row in audit['files']:
            raw=(self.target/row['path']).read_bytes()
            self.assertEqual(raw,(self.root/row['path']).read_bytes())
            self.assertEqual(len(raw),row['bytes'])
            self.assertEqual(hashlib.sha256(raw).hexdigest(),row['sha256'])
        self.assertEqual(sorted(p.relative_to(self.target).as_posix() for p in self.target.rglob('*') if p.is_file()),
                         sorted(row['path'] for row in audit['files']))
        self.assertIn('frontend/public/favicon.svg',result['omitted_resources'])
        self.assertEqual(svg.read_bytes(),b'<svg>old</svg>')

    def test_missing_required_files_do_not_create_candidate_or_report(self):
        for relative in REQUIRED_FILES:
            path=self.root/relative;raw=path.read_bytes();path.unlink()
            with self.subTest(path=relative), self.assertRaises(ValueError):
                prepare(self.root,self.target,self.report)
            self.assertFalse(self.target.exists());self.assertFalse(self.report.exists())
            path.write_bytes(raw)

    def test_required_file_or_parent_reparse_does_not_create_output(self):
        original=Path.lstat
        for relative in REQUIRED_FILES:
            for bad in (self.root/relative,(self.root/relative).parent):
                def lstat(path,*args,**kwargs):
                    result=original(path,*args,**kwargs)
                    if path==bad:return SimpleNamespace(st_mode=result.st_mode,st_file_attributes=0x400)
                    return result
                with self.subTest(path=str(bad)),patch.object(Path,'lstat',lstat):
                    with self.assertRaises(ValueError):prepare(self.root,self.target,self.report)
                self.assertFalse(self.target.exists());self.assertFalse(self.report.exists())

    def test_link_escape_blocks_before_output_creation(self):
        outside=Path(self.temp.name)/'outside';outside.mkdir()
        (outside/'setup-catalog.json').write_bytes(b'{}')
        (self.root/REQUIRED_FILES[0]).unlink();(self.root/'resources').rmdir()
        try:(self.root/'resources').symlink_to(outside,target_is_directory=True)
        except OSError as exc:self.skipTest('当前环境不允许创建符号链接: '+str(exc))
        with self.assertRaises(ValueError):prepare(self.root,self.target,self.report)
        self.assertFalse(self.target.exists());self.assertFalse(self.report.exists())

    def test_changed_source_hash_is_rejected(self):
        audit=inspect(self.root)
        (self.root/'src/main.py').write_text('VALUE = 2\n')
        with patch('tools.prepare_public_source.inspect',return_value=audit):
            with self.assertRaises(RuntimeError):prepare(self.root,self.target,self.report)
        self.assertFalse(self.report.exists())

    def test_existing_target_and_project_nested_target_refused(self):
        self.target.mkdir();(self.target/'keep').write_text('keep')
        with self.assertRaises(ValueError):prepare(self.root,self.target,self.report)
        with self.assertRaises(ValueError):prepare(self.root,self.root/'nested',self.report)
        self.assertEqual((self.target/'keep').read_text(),'keep')

    def test_suspect_file_blocks_before_output_creation(self):
        (self.root/'src/token.txt').write_text('private')
        with self.assertRaises(ValueError):prepare(self.root,self.target,self.report)
        self.assertFalse(self.target.exists())


if __name__=='__main__':unittest.main()
