"""G35仅读合成临时文件/进程内HTTP，不导入截图、OCR或输入模块。"""
from __future__ import annotations
import builtins
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from skibo.runtime_identity import RuntimeIdentity, make_build_info, valid_build_info, input_digest
from tools.frontend_ui_fixture import seed_ui_fixture, create_ui_app
from tools.desktop_fixture import snapshot_tree
from tools.check_desktop_artifact import inspect_sources


class RuntimeIdentityContracts(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.resources=self.root/'程序资源';self.resources.mkdir()
        self.data=self.root/'用户数据';self.data.mkdir()
        self.models=self.root/'私有模型';self.models.mkdir()
        self.frontend=self.resources/'frontend/dist';self.frontend.mkdir(parents=True)
        (self.frontend/'index.html').write_text('<div id="root"></div>',encoding='utf-8')
        (self.resources/'pyproject.toml').write_text('[project]\nversion="2.0.0"',encoding='utf-8')
    def entries(self):
        return [{'path':'app_desktop.py','sha256':'a'*64},
                {'path':'frontend/dist/index.html','sha256':hashlib.sha256((self.frontend/'index.html').read_bytes()).hexdigest()}]
    def info(self):
        return make_build_info('2.0.0',self.entries(),'2026-10-26T12:00:00+08:00')
    def write_info(self,info):
        (self.resources/'build-info.json').write_text(json.dumps(info),encoding='utf-8')
    def inspect(self,identity=None,readonly=True):
        identity=identity or RuntimeIdentity(self.resources,frozen=False,executable=self.root/'python.exe')
        with patch('skibo.live_setup.default_model_dir',return_value=self.models):
            return identity.inspect(self.data,simulate=True,readonly=readonly,frontend_dir=self.frontend)
    def test_build_id_uses_actual_hashes_and_utc_not_user_path_or_filename(self):
        info=self.info()
        self.assertTrue(valid_build_info(info))
        self.assertEqual(info['built_at'],'2026-10-26T04:00:00Z')
        self.assertTrue(info['build_id'].startswith('20261026T040000Z-'))
        self.assertEqual(input_digest(self.entries()), input_digest(list(reversed(self.entries()))))
        changed=self.entries();changed[0]['sha256']='b'*64
        self.assertNotEqual(info['build_id'],make_build_info('2.0.0',changed,info['built_at'])['build_id'])
        for field in ('inputs_digest','frontend_digest'):self.assertEqual(len(info[field]),64)
    def test_invalid_or_missing_frozen_metadata_does_not_claim_source_or_known_build(self):
        missing=RuntimeIdentity(self.resources,frozen=True)
        self.assertEqual(missing.summary()['metadata_status'],'missing')
        self.assertIsNone(missing.summary()['build_id'])
        for value in ({}, {'schema':1}, {'build_id':'secret-path'}, [1,2]):
            self.write_info(value)
            identity=RuntimeIdentity(self.resources,frozen=True)
            self.assertEqual(identity.summary()['metadata_status'],'invalid')
            self.assertIsNone(identity.summary()['build_id'])
    def test_metadata_validation_rejects_forged_approval_time_hash_and_version(self):
        for key,value in [('commercial_status','approved'),('built_at','2026-10-25T04:00:00Z'),
                          ('inputs_digest','f'*64),('app_version','D:/secret'),('input_count',True)]:
            bad=self.info();bad[key]=value
            self.assertFalse(valid_build_info(bad),key)
    def test_source_ignores_stray_build_file_and_reports_source_version(self):
        self.write_info(self.info())
        build=self.inspect()['build']
        self.assertEqual(build['kind'],'source');self.assertEqual(build['metadata_status'],'source')
        self.assertEqual(build['app_version'],'2.0.0');self.assertIsNone(build['build_id'])
    def test_alpha_package_version_build_and_public_display(self):
        from skibo.runtime_identity import display_version
        info = make_build_info('0.1.0a1', self.entries(), '2026-11-17T04:00:00Z')
        self.assertTrue(valid_build_info(info))
        self.assertEqual(info['app_version'], '0.1.0a1')
        self.write_info(info)
        self.assertEqual(RuntimeIdentity(self.resources, frozen=True).summary()['app_version'], '0.1.0 alpha')
        (self.resources / 'pyproject.toml').write_text('[project]\nversion="0.1.0a1"', encoding='utf-8')
        self.assertEqual(RuntimeIdentity(self.resources, frozen=False).summary()['app_version'], '0.1.0 alpha')
        self.assertEqual(display_version('2.0.0'), '2.0.0')
        for version in ('0.1.0a1', '0.1.0b2', '0.1.0rc1', '0.1.0-alpha.1', '2.0.0'):
            self.assertTrue(valid_build_info(make_build_info(version, self.entries())))
        for version in ('0.1.0a', '0.1.0 alpha', 'D:/secret', '', True):
            with self.assertRaises(ValueError):
                make_build_info(version, self.entries())
        project = Path(__file__).resolve().parents[1]
        import tomllib
        metadata = tomllib.loads((project / 'pyproject.toml').read_text(encoding='utf-8'))
        lock = tomllib.loads((project / 'uv.lock').read_text(encoding='utf-8'))
        self.assertEqual(metadata['project']['version'], '0.1.0a1')
        self.assertEqual(next(row['version'] for row in lock['package']
                              if row['name'] == metadata['project']['name']), '0.1.0a1')

    def test_frozen_frontend_hash_detects_changed_file(self):
        self.write_info(self.info());identity=RuntimeIdentity(self.resources,frozen=True)
        self.assertTrue(self.inspect(identity)['frontend_matches_build'])
        (self.frontend/'index.html').write_text('tampered',encoding='utf-8')
        self.assertFalse(self.inspect(identity)['frontend_matches_build'])
    def test_resources_follow_selected_data_root_and_only_check_file_size(self):
        (self.resources/'assets/map').mkdir(parents=True)
        (self.resources/'assets/map/special_kibo_core8_source.png').write_bytes(b'decoy')
        for relative in ('det/det.onnx','rec/rec.onnx','ppocrv5_dict.txt'):
            path=self.models/relative;path.parent.mkdir(exist_ok=True);path.write_bytes(b'not-a-model')
        (self.models/'rec/rec.onnx').write_bytes(b'')
        before=snapshot_tree(self.root)
        result=self.inspect();rows={row['key']:row for row in result['resources']}
        self.assertEqual(rows['special_icon']['status'],'missing')
        self.assertEqual(rows['model:det/det.onnx']['status'],'present')
        self.assertEqual(rows['model:rec/rec.onnx']['status'],'empty')
        self.assertTrue(result['no_game_io']);self.assertEqual(snapshot_tree(self.root),before)
    def test_redacted_summary_never_contains_paths_environment_token_or_config(self):
        (self.data/'configs').mkdir();(self.data/'configs/SpecialKiboScanTask.json').write_text('{"account":"PRIVATE_ACCOUNT"}',encoding='utf-8')
        with patch.dict('os.environ',{'KIBO_TOKEN':'PRIVATE_TOKEN','SECRET':'PRIVATE_SECRET'}):result=self.inspect()
        text=result['redacted_summary']
        for secret in (str(self.root),'用户数据','私有模型','PRIVATE_ACCOUNT','PRIVATE_TOKEN','PRIVATE_SECRET','configs/SpecialKiboScanTask.json'):
            self.assertNotIn(secret,text)
        self.assertEqual(result['paths']['data_root'],str(self.data.resolve()))
    def test_inspector_does_not_import_or_initialize_heavy_game_modules(self):
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0] in ('cv2','numpy','onnxocr','openvino','pynput','windows_capture') or name.startswith(('src.tasks','skibo.engine')):
                raise AssertionError('禁止诊断导入游戏模块：'+name)
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded):result=self.inspect()
        self.assertEqual(result['runtime']['mode'],'demo')
    def test_environment_http_requires_token_even_for_reads_and_never_writes(self):
        seed_ui_fixture(self.data)
        app,runtime=create_ui_app(self.data,token='identity',readonly=True,static_dir=self.frontend)
        self.addCleanup(runtime.shutdown);app.state.api.identity=RuntimeIdentity(self.resources,frozen=False)
        before=snapshot_tree(self.root)
        with patch('skibo.live_setup.default_model_dir',return_value=self.models), TestClient(app,base_url='http://127.0.0.1') as client:
            for method,path in [('get','/api/environment'),('head','/api/environment'),('get','/api/environment/')]:
                response=getattr(client,method)(path)
                self.assertEqual(response.status_code,401)
            self.assertEqual(client.get('/api/environment',headers={'X-Kibo-Token':'wrong'}).status_code,401)
            self.assertEqual(client.get('/api/environment',headers={'X-Kibo-Token':'identity','Host':'evil.example'}).status_code,403)
            response=client.get('/api/environment',headers={'X-Kibo-Token':'identity'})
            self.assertEqual(response.status_code,200);self.assertEqual(response.headers['cache-control'],'no-store')
            self.assertTrue(response.json()['runtime']['readonly'])
            health=client.get('/api/health').json();self.assertIn('build',health)
            self.assertNotIn(str(self.root),json.dumps(health))
        self.assertEqual(snapshot_tree(self.root),before)
    def test_artifact_identity_matches_manifest_staging_and_embedded_file(self):
        build=self.root/'build';project=self.root/'source'
        stage=build/'staging';stage.mkdir(parents=True);project.mkdir()
        from tools.build_desktop import REQUIRED_INPUTS
        content = {value: b'content' for value in REQUIRED_INPUTS}
        content['pyproject.toml'] = b'[project]\nversion="0.1.0a1"\n'
        content['release-policy.json'] = b'{"files":[]}'
        digest = hashlib.sha256(b'content').hexdigest()
        content['assets/brand/apap-source.json'] = json.dumps({'redistribution':'not_approved',
            'files':[{'path':'assets/brand/apap.ico','sha256':digest}]}).encode()
        for directory in (stage, project):
            for value, raw in content.items():
                path = directory / value; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
        sources=[{'path':value,'size':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
                 for value,raw in sorted(content.items())]
        info=make_build_info('0.1.0a1',sources,'2026-10-26T04:00:00Z')
        text=json.dumps(info)
        embedded=build/'dist/Autopilot-AzurPromilia/_internal';embedded.mkdir(parents=True)
        frontend=embedded/'frontend/dist/index.html';frontend.parent.mkdir(parents=True);frontend.write_bytes(b'content')
        for path in (build/'build-info.json',embedded/'build-info.json'):path.write_text(text,encoding='utf-8')
        payload={'source_files':sources,'build_info':info,'build_info_sha256':hashlib.sha256(text.encode()).hexdigest()}
        (build/'artifact-manifest.json').write_text(json.dumps(payload),encoding='utf-8')
        inspected = inspect_sources(build,project,local_brand=True)
        self.assertTrue(inspected['ok'], inspected['failures'])
        changed=copy.deepcopy(info);changed['inputs_digest']='d'*64
        (embedded/'build-info.json').write_text(json.dumps(changed),encoding='utf-8')
        self.assertFalse(inspect_sources(build,project,local_brand=True)['ok'])

    def test_extra_metadata_cannot_override_runtime_kind_or_leak_paths(self):
        info=self.info();info.update(kind=str(self.root),metadata_status='approved',token='secret')
        self.write_info(info)
        value=self.inspect(RuntimeIdentity(self.resources,frozen=True))
        self.assertEqual(value['build']['kind'],'frozen')
        self.assertEqual(value['build']['metadata_status'],'available')
        self.assertNotIn(str(self.root),value['redacted_summary'])
        self.assertNotIn('secret',value['redacted_summary'])
        self.assertTrue(value['checked_at'].endswith('Z'))
