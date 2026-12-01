"""G6：地图整批校验、版本确认与回滚；全部使用临时目录和合成图片。"""
import base64
import copy
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from PIL import Image
from src.map.map_upload import prepare_map_upload, commit_map_upload, safe_name
from src.map.map_data import load_maps

class MapUploads(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.document = {'name':'合成地图', 'world_size':[300,200], 'base_image':'base.png',
                         'boundary':[[-100,-60],[100,-60],[100,60],[-100,60]]}

    def file(self, name, data):
        return {'name':name,'content':base64.b64encode(data).decode()}

    def files(self, document=None, color=(10,50,80)):
        buffer=io.BytesIO()
        Image.new('RGB',(12,8),color).save(buffer,'PNG')
        return [self.file('map.json',json.dumps(self.document if document is None else document).encode()),self.file('base.png',buffer.getvalue())]

    def snapshot(self):
        return {p.relative_to(self.root).as_posix():(p.read_bytes(),p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}

    def commit(self, files, replace=False):
        plan=prepare_map_upload(self.root,files)
        return commit_map_upload(plan,replace=replace,expected_revision=plan['revision'])

    def test_preview_and_idempotent_import(self):
        plan=prepare_map_upload(self.root,self.files())
        self.assertEqual(list(self.root.iterdir()),[])
        self.assertEqual(plan['preview']['planned_maps'][0]['image_size'],(12,8))
        self.assertEqual(set(commit_map_upload(plan,expected_revision=plan['revision'])),{'map.json','base.png'})
        self.assertEqual(load_maps(self.root/'assets/map')[0].name,'合成地图')
        before=self.snapshot()
        self.assertEqual(self.commit(self.files()),[])
        self.assertEqual(self.snapshot(),before)

    def test_invalid_batch_has_no_partial_writes(self):
        self.commit(self.files())
        before=self.snapshot()
        cases=[self.files()+[self.file('broken.json',b'{broken')],
               [self.file('map.json',json.dumps({**self.document,'base_image':'missing.png'}).encode())],
               self.files(document={**self.document,'world_size':[100,100]}),
               self.files(document={**self.document,'world_size':[True,200]}),
               [self.file('map.json',b'{"name":"x","world_size":[NaN,1]}')],
               [self.file('base.png',b'not-an-image')],
               [self.file('unrelated.png',b'not-an-image')]]
        for files in cases:
            with self.subTest(files=[f['name'] for f in files]),self.assertRaises(ValueError):prepare_map_upload(self.root,files)
            self.assertEqual(self.snapshot(),before)

    def test_paths_and_names_are_bounded(self):
        for name in ['../x.json','/x.json','C:/x.json','..\\x.png','CON.png','a//b.png','a/./b.png','bad:stream.png','a.','a\x00.png']:
            with self.subTest(name=name),self.assertRaises(ValueError):safe_name(name)
        self.assertEqual(safe_name('底图/base.png'),'底图/base.png')
        with self.assertRaises(ValueError):prepare_map_upload(self.root,self.files()+[self.files()[1]])
        with self.assertRaises(ValueError):prepare_map_upload(self.root,[self.file('patrol_species.json',b'{}')])
        self.assertEqual(list(self.root.iterdir()),[])

    def test_subdirectory_reference_and_image_only_update(self):
        files=self.files(document={**self.document,'base_image':'images/base.png'})
        self.commit(files)
        self.assertTrue((self.root/'assets/map/images/base.png').is_file())
        self.assertFalse((self.root/'assets/map/base.png').exists())
        image=self.files(color=(90,80,70))[1]
        plan=prepare_map_upload(self.root,[image])
        self.assertEqual(plan['preview']['conflicts'],['images/base.png'])
        self.assertEqual(commit_map_upload(plan,replace=True,expected_revision=plan['revision']),['images/base.png'])

    def test_replace_requires_explicit_confirmation_and_fresh_version(self):
        self.commit(self.files())
        files=self.files(color=(80,50,40))
        plan=prepare_map_upload(self.root,files)
        before=self.snapshot()
        with self.assertRaises(ValueError):commit_map_upload(plan,expected_revision=plan['revision'])
        self.assertEqual(self.snapshot(),before)
        (self.root/'assets/map/base.png').write_bytes(b'external change')
        with self.assertRaises(ValueError):commit_map_upload(plan,replace=True,expected_revision=plan['revision'])

    def test_failed_publish_rolls_back_content_and_timestamps(self):
        self.commit(self.files())
        files=self.files(document={**self.document,'name':'修改名称'},color=(90,80,70))
        plan=prepare_map_upload(self.root,files)
        before=self.snapshot()
        replace=os.replace
        calls=0
        def fail_second(source,target):
            nonlocal calls
            calls+=1
            if calls==2:raise OSError('模拟原子替换失败')
            return replace(source,target)
        with patch('src.map.map_upload.os.replace',side_effect=fail_second),self.assertRaises(OSError):
            commit_map_upload(plan,replace=True,expected_revision=plan['revision'])
        self.assertEqual(self.snapshot(),before)

    def test_duplicate_map_names_and_limits(self):
        self.commit(self.files())
        files=self.files();files[0]={**files[0],'name':'another.json'}
        with self.assertRaises(ValueError):prepare_map_upload(self.root,files)
        with patch('src.map.map_upload.MAX_MAP_BATCH',10),self.assertRaises(ValueError):prepare_map_upload(self.root,self.files())
        with patch('src.map.map_upload.MAX_MAP_FILE',10),self.assertRaises(ValueError):prepare_map_upload(self.root,self.files())
        with self.assertRaises(ValueError):prepare_map_upload(self.root,self.files()*9)

    def test_wrong_image_type_and_no_inferred_coordinate_system(self):
        files=self.files();files[1]['name']='base.jpg'
        document={**self.document,'base_image':'base.jpg'}
        files[0]=self.file('map.json',json.dumps(document).encode())
        with self.assertRaises(ValueError):prepare_map_upload(self.root,files)
        document=copy.deepcopy(self.document);document.pop('world_size')
        with self.assertRaises(ValueError):prepare_map_upload(self.root,self.files(document))

    def test_ambiguous_names_and_excessive_geometry_are_rejected(self):
        self.commit(self.files())
        document={**self.document,'name':'map'}
        files=self.files(document);files[0]['name']='another.json'
        with self.assertRaises(ValueError):prepare_map_upload(self.root,files)
        document={**self.document,'boundary':[[index,0] for index in range(2049)]}
        with self.assertRaisesRegex(ValueError,'2048'):prepare_map_upload(self.root,self.files(document))

    def test_same_basename_does_not_replace_unrelated_map_image(self):
        self.commit(self.files(document={**self.document,'base_image':'one/base.png'}))
        second=self.files(document={**self.document,'name':'第二张图','base_image':'two/base.png'},color=(80,50,40))
        second[0]['name']='second.json'
        self.commit(second)
        before=self.snapshot()
        with self.assertRaisesRegex(ValueError,'多个子目录'):
            prepare_map_upload(self.root,[self.files(color=(5,10,15))[1]])
        self.assertEqual(self.snapshot(),before)
        self.commit(self.files(document={**self.document,'base_image':'one/base.png'},color=(5,10,15)),replace=True)
        after=self.snapshot()
        self.assertEqual(after['assets/map/two/base.png'],before['assets/map/two/base.png'])
        self.assertNotEqual(after['assets/map/one/base.png'],before['assets/map/one/base.png'])
