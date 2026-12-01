"""通用资源直接随包；仅地图catalog保留远程入口。"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.prepare_runtime_bundle import prepare


class RuntimeBundleTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name).resolve()
        self.bundle=self.root/'base';self.sidecar=self.root/'sidecar';self.output=self.root/'output'
        required=['Autopilot-AzurPromilia.exe','APAP-实机.exe','_internal/assets/brand/apap.ico',
                  '_internal/frontend/dist/apap-icon.png','_internal/frontend/dist/apap.ico']
        for name in required:
            p=self.bundle/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
        p=self.bundle/'_internal/resources/setup-catalog.json';p.parent.mkdir(parents=True)
        p.write_text(json.dumps({'schema':1,'packages':[{'id':'map-felis'},{'id':'map-sprout-valley'}]}),encoding='utf-8')
        files=[];sources=[]
        for name in ('assets/map/felis.json','assets/map/felis.png','assets/map/felis_display.png','local-ocr/det/det.onnx'):
            raw=b'fixture';source='resources/bundles/'+name;p=self.sidecar/source
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            row=dict(path=name,size=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            files.append(dict(row,bundled_path=source));sources.append(dict(row,origin='project_generated',evidence='synthetic fixture'))
        p=self.sidecar/'resources/setup-catalog.json'
        p.write_text(json.dumps({'schema':1,'download_hosts':[],'packages':[{
            'id':'local','label':'合成','version':'v1','kind':'map','required':True,
            'source_url':'synthetic','license_note':'synthetic','files':files}]}),encoding='utf-8')
        (self.sidecar/'internal-resource-manifest.json').write_text(json.dumps({'redistribution':'not_approved','files':sources}),encoding='utf-8')

    def test_builtin_copy_omits_both_map_images_and_keeps_provenance(self):
        result=prepare(self.bundle,self.sidecar,self.output)
        self.assertEqual(result['builtin_files'],2)
        self.assertFalse((self.output/'assets/map/felis.png').exists())
        self.assertFalse((self.output/'assets/map/felis_display.png').exists())
        self.assertTrue((self.output/'assets/map/felis.json').is_file())
        self.assertTrue((self.output/'local-ocr/det/det.onnx').is_file())
        self.assertFalse((self.output/'configs').exists())
        self.assertFalse((self.output/'_internal/resources/bundles').exists())
        data=json.loads((self.output/'_internal/builtin-resource-manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(data['redistribution'],'not_approved')
        self.assertTrue(all(row['evidence']=='synthetic fixture' for row in data['files']))

    def test_missing_brand_refuses_before_output(self):
        (self.bundle/'_internal/assets/brand/apap.ico').unlink()
        with self.assertRaisesRegex(ValueError,'品牌'):
            prepare(self.bundle,self.sidecar,self.output)
        self.assertFalse(self.output.exists())

    def test_changed_sidecar_refuses_without_output(self):
        (self.sidecar/'resources/bundles/local-ocr/det/det.onnx').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'哈希'):
            prepare(self.bundle,self.sidecar,self.output)
        self.assertFalse(self.output.exists())


if __name__=='__main__':
    unittest.main()
