"""资源准备入口保鉴权、只读与巡航互斥，不创建真实输入。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from fastapi.testclient import TestClient
from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime


class ResourceSetupApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.runtime=MockRuntime(self.root)
        self.addCleanup(self.runtime.shutdown)
        self.app=create_app(self.runtime,self.root,token='fixture',readonly=True)
        self.api=self.app.state.api
        self.api.warmup_async=lambda:None
        self.headers={'X-Kibo-Token':'fixture'}

    def test_status_protected_and_no_store_without_creating_runtime(self):
        status=dict(status='idle',packages=[],readonly=True)
        self.api._resource_setup=SimpleNamespace(status=lambda:status,close=lambda **kwargs:True)
        with TestClient(self.app,base_url='http://127.0.0.1') as client:
            self.assertEqual(client.get('/api/setup/resources').status_code,401)
            result=client.get('/api/setup/resources',headers=self.headers)
            self.assertEqual(result.status_code,200)
            self.assertEqual(result.headers['cache-control'],'no-store')
            self.assertEqual(client.get('/api/setup/resources',headers={**self.headers,'Host':'evil.example'}).status_code,403)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_start_body_and_busy_context_cannot_trigger_installer(self):
        service=SimpleNamespace(start=Mock(return_value={'status':'running'}),cancel=Mock(return_value={'status':'cancelling'}),close=lambda **kwargs:True)
        self.api._resource_setup=service
        with TestClient(self.app,base_url='http://127.0.0.1') as client:
            self.assertEqual(client.post('/api/setup/resources/start',json={'package_ids':['map']}).status_code,401)
            self.assertEqual(client.post('/api/setup/resources/start',headers=self.headers,json={'package_ids':[]}).status_code,400)
            self.assertEqual(client.post('/api/setup/resources/start',headers=self.headers,json={'package_ids':[1]}).status_code,422)
            with patch.object(self.runtime,'snapshot',return_value={'paused':True}):
                self.assertEqual(client.post('/api/setup/resources/start',headers=self.headers,json={'package_ids':['map']}).status_code,400)
            service.start.assert_not_called()
            self.assertEqual(client.post('/api/setup/resources/cancel',headers=self.headers).status_code,200)
            service.cancel.assert_called_once()

    def test_resource_job_blocks_new_start_but_not_stop(self):
        self.api._resource_setup=SimpleNamespace(status=lambda:{'status':'running'},close=lambda **kwargs:True)
        self.runtime.start=Mock()
        result=self.api.command('start')
        self.assertFalse(result['ok'])
        self.assertIn('资源',result['error'])
        self.runtime.start.assert_not_called()
        self.assertTrue(self.api.command('stop')['ok'])


if __name__=='__main__':unittest.main()
