"""公开范围审查只读且不读取凭据文件，不执行被审查源码。"""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.audit_public_source import REQUIRED_FILES, inspect


class PublicSourceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=(Path(self.temp.name)/'dev').resolve();self.root.mkdir()
        for relative in REQUIRED_FILES:
            path=self.root/relative;path.parent.mkdir(parents=True)
            path.write_bytes(b'{"fixture": true}\n')

    def extra_files(self,result):
        return [row for row in result['files'] if row['path'] not in REQUIRED_FILES]

    def test_private_data_and_images_are_not_candidates(self):
        root=self.root
        (root/'src').mkdir()
        (root/'src/main.py').write_text('VALUE = 1\n',encoding='utf-8')
        (root/'private-resources').mkdir()
        (root/'private-resources/token.txt').write_text('private')
        (root/'tests/fixtures').mkdir(parents=True)
        (root/'tests/fixtures/game.png').write_bytes(b'private image')
        (root/'frontend/public').mkdir(parents=True)
        svg=root/'frontend/public/favicon.svg';svg.write_bytes(b'<svg>old</svg>')
        (root/'frontend/public/other.SVG').write_bytes(b'<svg/>')
        for directory in ('resources','special_kibo_outputs'):
            (root/directory/'private.json').write_bytes(b'private')
            (root/directory/'nested').mkdir()
            (root/directory/'nested/private.json').write_bytes(b'private')
        before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
        result=inspect(root)
        self.assertEqual([r['path'] for r in self.extra_files(result)],['src/main.py'])
        for relative in REQUIRED_FILES:
            row=next(r for r in result['files'] if r['path']==relative)
            raw=(root/relative).read_bytes()
            self.assertEqual((row['bytes'],row['sha256']),(len(raw),hashlib.sha256(raw).hexdigest()))
        self.assertIn('tests/fixtures/game.png',result['omitted_resources'])
        self.assertIn('frontend/public/favicon.svg',result['omitted_resources'])
        self.assertIn('frontend/public/other.SVG',result['omitted_resources'])
        self.assertEqual(before,{p:p.read_bytes() for p in root.rglob('*') if p.is_file()})
        self.assertFalse(result['release_ready'])
        self.assertFalse(result['uploaded'])

    def test_missing_required_file_refused(self):
        for relative in REQUIRED_FILES:
            path=self.root/relative;raw=path.read_bytes();path.unlink()
            with self.subTest(path=relative), self.assertRaisesRegex(ValueError,relative):
                inspect(self.root)
            path.write_bytes(raw)

    def test_required_file_and_parent_reparse_refused(self):
        original=Path.lstat
        for relative in REQUIRED_FILES:
            for bad in (self.root/relative,(self.root/relative).parent):
                def lstat(path,*args,**kwargs):
                    result=original(path,*args,**kwargs)
                    if path==bad:
                        return SimpleNamespace(st_mode=result.st_mode,st_file_attributes=0x400)
                    return result
                with self.subTest(path=str(bad)), patch.object(Path,'lstat',lstat):
                    with self.assertRaises(ValueError):inspect(self.root)

    def test_credential_filename_is_reported_without_reading(self):
        (self.root/'src').mkdir()
        (self.root/'src/token.txt').write_bytes(b'\xff\xfe')
        result=inspect(self.root)
        self.assertEqual(self.extra_files(result),[])
        self.assertEqual(result['findings'],[dict(path='src/token.txt',kind='credential_filename_not_read')])

    def test_secret_content_reports_location_without_value(self):
        (self.root/'src').mkdir()
        fake='gh'+'p_'+'Z'*40
        (self.root/'src/fixture.py').write_text('TOKEN = '+repr(fake),encoding='utf-8')
        result=inspect(self.root)
        self.assertEqual(result['findings'],[dict(path='src/fixture.py',line=1,kind='provider_token')])
        self.assertNotIn(fake,str(result['findings']))

    def test_required_file_uses_sensitive_content_gate(self):
        fake='gh'+'p_'+'Z'*40
        (self.root/REQUIRED_FILES[0]).write_text('{"token": "'+fake+'"}',encoding='utf-8')
        result=inspect(self.root)
        self.assertEqual(result['findings'],[dict(path=REQUIRED_FILES[0],line=1,kind='provider_token')])
        self.assertNotIn(fake,str(result['findings']))

    def test_third_party_notice_original_encoding_is_preserved(self):
        (self.root/'LICENSES').mkdir()
        (self.root/'LICENSES/notice.txt').write_bytes(b'\xffOriginal copyright')
        result=inspect(self.root)
        self.assertEqual(result['findings'],[])
        self.assertEqual(self.extra_files(result)[0]['path'],'LICENSES/notice.txt')
        self.assertIn('scope',self.extra_files(result)[0])


if __name__=='__main__':unittest.main()
