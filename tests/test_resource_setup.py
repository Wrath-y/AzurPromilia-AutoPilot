"""资源准备只在临时目录，禁止网络和真实游戏输入。"""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from skibo.resource_setup import ResourceSetup,safe_path


class ResourceSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.root=self.base/'data';self.root.mkdir()
        self.resources=self.base/'program';(self.resources/'resources/bundles').mkdir(parents=True)
        self.raw=b'{"fixture":true}'
        (self.resources/'resources/bundles/map.json').write_bytes(self.raw)
        self.catalog=dict(schema=1,download_hosts=[],packages=[dict(id='map',label='测试地图',version='v1',kind='map',required=True,
            source_url='本机测试资源',license_note='合成测试',files=[dict(path='assets/map/fixture.json',size=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest(),bundled_path='resources/bundles/map.json')])])
        self.write_catalog()

    def write_catalog(self):
        (self.resources/'resources/setup-catalog.json').write_text(json.dumps(self.catalog),encoding='utf-8')

    def service(self,**kwargs):
        service=ResourceSetup(self.root,self.resources,**kwargs)
        self.addCleanup(service.close)
        return service

    def test_status_is_readonly_and_never_downloads_or_writes(self):
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('no network')):
            result=self.service().status()
        self.assertTrue(result['readonly'])
        self.assertEqual(result['catalog_status'],'ready')
        self.assertEqual(list(self.root.iterdir()),[])

    def test_bundled_resource_validates_and_installs_without_network(self):
        service=self.service(readonly=False)
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('no network')):
            service.start(['map']);service._thread.join(5.)
        self.assertFalse(service._thread.is_alive())
        self.assertEqual(service.status()['status'],'completed')
        self.assertEqual((self.root/'assets/map/fixture.json').read_bytes(),self.raw)
        self.assertTrue(service.status()['packages'][0]['installed'])

    def test_status_poll_never_hashes_files_and_replacement_revokes_verification(self):
        service=self.service(readonly=False)
        service.start(['map']);service._thread.join(5.)
        with patch.object(service,'_matches',side_effect=AssertionError('poll must not hash')):
            self.assertTrue(service.status()['packages'][0]['installed'])
        path=self.root/'assets/map/fixture.json'
        path.write_bytes(b'changed')
        self.assertFalse(service.status()['packages'][0]['installed'])

    def test_existing_different_resource_is_never_overwritten(self):
        path=self.root/'assets/map/fixture.json';path.parent.mkdir(parents=True);path.write_bytes(b'keep')
        service=self.service(readonly=False)
        service.start(['map']);service._thread.join(5.)
        self.assertEqual(service.status()['status'],'failed')
        self.assertEqual(path.read_bytes(),b'keep')

    def test_hash_failure_installs_nothing(self):
        (self.resources/'resources/bundles/map.json').write_bytes(b'bad')
        service=self.service(readonly=False);service.start(['map']);service._thread.join(5.)
        self.assertEqual(service.status()['status'],'failed')
        self.assertFalse((self.root/'assets/map/fixture.json').exists())

    def test_readonly_busy_unknown_and_duplicate_selections_rejected(self):
        with self.assertRaises(PermissionError):self.service().start(['map'])
        with self.assertRaises(ValueError):self.service(readonly=False,is_busy=lambda:True).start(['map'])
        for ids in ([],['other'],['map','map']):
            with self.assertRaises(ValueError):self.service(readonly=False).start(ids)

    def test_paths_and_code_destinations_rejected(self):
        for relative in ('../outside','/abs','assets/map/../bad','assets/map/CON.json','assets\\map\\bad','assets/map/x.json:stream'):
            with self.assertRaises(ValueError):safe_path(self.root,relative)
        self.catalog['packages'][0]['files'][0]['path']='configs/user.json';self.write_catalog()
        self.assertEqual(self.service().status()['catalog_status'],'invalid')

    def test_empty_catalog_is_configuration_required_not_fake_ready(self):
        self.catalog['packages']=[];self.write_catalog()
        self.assertEqual(self.service().status()['catalog_status'],'configuration_required')

    def test_cancel_during_verification_installs_nothing_and_can_retry(self):
        service=self.service(readonly=False)
        entered,release=threading.Event(),threading.Event()
        self.addCleanup(release.set)
        original=service._matches
        def delayed(path,entry):
            entered.set()
            if not release.wait(3.):raise RuntimeError('测试等待超时')
            return original(path,entry)
        # 已存在的同内容文件走校验分支，取消不能删除用户已有文件。
        path=self.root/'assets/map/fixture.json'
        path.parent.mkdir(parents=True);path.write_bytes(self.raw)
        with patch.object(service,'_matches',side_effect=delayed):
            service.start(['map'])
            self.assertTrue(entered.wait(2.))
            self.assertEqual(service.cancel()['status'],'cancelling')
            release.set();service._thread.join(5.)
        self.assertFalse(service._thread.is_alive())
        self.assertEqual(service.status()['status'],'idle')
        self.assertEqual(path.read_bytes(),self.raw)
        service.start(['map']);service._thread.join(5.)
        self.assertEqual(service.status()['status'],'completed')

    def test_restart_requires_worker_hash_verification_of_existing_files(self):
        first=self.service(readonly=False)
        first.start(['map']);first._thread.join(5.)
        self.assertEqual(first.status()['status'],'completed')
        self.assertTrue(first.close())
        restarted=self.service(readonly=False)
        self.assertFalse(restarted.status()['packages'][0]['installed'])
        restarted.start(['map']);restarted._thread.join(5.)
        self.assertEqual(restarted.status()['status'],'completed')
        self.assertTrue(restarted.status()['packages'][0]['installed'])
        self.assertEqual((self.root/'assets/map/fixture.json').read_bytes(),self.raw)

    def test_explicit_file_kind_preserves_legacy_bundled_contract(self):
        self.catalog['packages'][0]['files'][0]['kind']='file';self.write_catalog()
        service=self.service(readonly=False)
        self.assertEqual(service.local_package_ids(),['map'])
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('no network')):
            service.start(['map']);service._thread.join(5.)
        result=service.status()
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['progress']['bytes'],len(self.raw))
        self.assertEqual(result['progress']['total'],len(self.raw))
        self.assertEqual(result['progress']['packages']['map']['bytes'],len(self.raw))

    def test_legacy_remote_file_entry_still_uses_verified_https_source(self):
        entry=self.catalog['packages'][0]['files'][0]
        del entry['bundled_path']
        entry['url']='https://files.example/map.json'
        self.catalog['download_hosts']=['files.example'];self.write_catalog()
        service=self.service(readonly=False)
        response=io.BytesIO(self.raw)
        response.geturl=lambda:entry['url']
        with patch('socket.getaddrinfo',return_value=[(2,1,6,'',('8.8.8.8',443))]), \
                patch('urllib.request.OpenerDirector.open',return_value=response) as opened:
            service.start(['map']);service._thread.join(5.)
        self.assertEqual(service.status()['status'],'completed')
        self.assertEqual((self.root/entry['path']).read_bytes(),self.raw)
        opened.assert_called_once()
        self.assertEqual(opened.call_args.args[0].full_url,entry['url'])
        self.assertEqual(opened.call_args.kwargs['timeout'],15)

    def test_unknown_file_kind_and_implicit_recipe_rejected(self):
        entry=self.catalog['packages'][0]['files'][0]
        entry['kind']='other';self.write_catalog()
        self.assertEqual(self.service().status()['catalog_status'],'invalid')
        del entry['kind'];entry['tiles']={};self.write_catalog()
        self.assertEqual(self.service().status()['catalog_status'],'invalid')

    def test_malformed_catalog_shapes_fail_closed(self):
        for raw in ([],dict(schema=1,packages=[None]),dict(schema=1,packages=[dict(
                id='map',version='v1',kind='map',files=[None])])):
            self.catalog=raw;self.write_catalog()
            self.assertEqual(self.service().status()['catalog_status'],'invalid')

    def test_https_host_and_private_address_checks(self):
        service=self.service()
        service._hosts={'example.com'}
        for url in ('http://example.com/a','https://other.example/a','https://u:p@example.com/a','https://example.com:444/a'):
            with self.assertRaises(ValueError):service._url(url,resolve=False)
        with patch('socket.getaddrinfo',return_value=[(2,1,6,'',('127.0.0.1',443))]):
            with self.assertRaises(ValueError):service._url('https://example.com/a')


if __name__=='__main__':unittest.main()
