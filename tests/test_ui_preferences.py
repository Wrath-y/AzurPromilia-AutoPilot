"""独立界面偏好的临时目录合同；不读取旧用户数据或连接游戏。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.ui_preferences import PreferencesError, UiPreferences, mark_route_started


class PreferencesTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = UiPreferences(self.root)

    def test_read_is_independent_and_does_not_create_seed(self):
        self.assertEqual(self.store.read(), dict(last_map_id='sprout_valley', last_routes={},
                         persistent_coordinates=False, persistent_scan=False, persistent_auto_refresh=False))
        self.assertEqual(list(self.root.iterdir()), [])
        prefs = self.store.patch({'last_map_id': 'forest', 'persistent_coordinates': True})
        self.assertTrue(prefs['persistent_coordinates'])
        self.assertEqual(UiPreferences(self.root).read(), prefs)
        self.assertEqual(self.store.path, self.root/'config/ui_preferences.json')
        prefs['last_routes']['forest'] = 'mutated'
        self.assertEqual(self.store.read()['last_routes'], {})

    def test_actual_events_merge_per_map_without_changing_browsed_map(self):
        self.store.patch({'last_map_id': 'felis', 'persistent_coordinates': True})
        mark_route_started(self.root, 'forest', '206', 'run-one')
        mark_route_started(self.root, 'sprout_valley', 'r-abc12345', 'run-two')
        result = self.store.read()
        self.assertEqual(result['last_map_id'], 'felis')
        self.assertEqual(result['last_routes'], {'forest': {'route_id': '206', 'run_id': 'run-one'},
                                               'sprout_valley': {'route_id': 'r-abc12345', 'run_id': 'run-two'}})
        self.assertTrue(result['persistent_coordinates'])
        with patch('skibo.ui_preferences.os.replace', side_effect=AssertionError('重复事件不能写盘')):
            self.assertEqual(mark_route_started(self.root, 'sprout_valley', 'r-abc12345', 'run-two'), result)

    def test_concurrent_ui_write_and_route_events_do_not_lose_other_fields(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [pool.submit(mark_route_started, self.root, f'map{i}', f'r{i}', f'run-{i}') for i in range(20)]
            writes += [pool.submit(self.store.patch, {'persistent_coordinates': True}) for _ in range(10)]
            for result in writes:
                result.result()
        self.assertEqual(len(self.store.read()['last_routes']), 20)
        self.assertTrue(self.store.read()['persistent_coordinates'])

    def test_readonly_override_merges_new_actual_events_without_persisting_patch(self):
        readonly = UiPreferences(self.root, readonly=True)
        readonly.patch({'persistent_coordinates': True})
        self.assertEqual(list(self.root.iterdir()), [])
        mark_route_started(self.root, 'forest', '206', 'run')
        before = readonly.path.read_bytes()
        self.assertTrue(readonly.read()['persistent_coordinates'])
        self.assertEqual(readonly.read()['last_routes']['forest']['route_id'], '206')
        self.assertFalse(UiPreferences(self.root).read()['persistent_coordinates'])
        self.assertEqual(readonly.path.read_bytes(), before)

    def test_readonly_actual_mock_event_is_retained_in_memory_without_disk(self):
        readonly = UiPreferences(self.root, readonly=True)
        readonly.mark_route_started('forest', '206', 'mock-run')
        self.assertEqual(readonly.read()['last_routes'], {'forest': {'route_id': '206', 'run_id': 'mock-run'}})
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(UiPreferences(self.root).read()['last_routes'], {})

    def test_corrupt_files_are_never_replaced_by_get_post_or_actual_event(self):
        self.store.path.parent.mkdir()
        for raw in (b'{bad', b'[]', b'{"last_routes":[]}', b'{"persistent_coordinates":0}',
                    b'{"last_routes":{"forest":{"route_id":"206"}}}', b'\xff',
                    json.dumps({'persistent_coordinates': 'false'}).encode()):
            with self.subTest(raw=raw):
                self.store.path.write_bytes(raw)
                for fn in (self.store.read, lambda: self.store.patch({'persistent_coordinates': True}),
                           lambda: mark_route_started(self.root, 'forest', '206', 'run')):
                    with self.assertRaises(PreferencesError):
                        fn()
                    self.assertEqual(self.store.path.read_bytes(), raw)

    def test_replace_failure_preserves_previous_file_and_removes_temp(self):
        self.store.patch({'persistent_coordinates': False})
        before = self.store.path.read_bytes()
        with patch('skibo.ui_preferences.os.replace', side_effect=OSError('fixture')):
            with self.assertRaises(PreferencesError):
                self.store.patch({'persistent_coordinates': True})
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(list(self.store.path.parent.iterdir()), [self.store.path])

    def test_patch_cannot_forge_actual_route_or_accept_wrong_types(self):
        for patch_value in ({'last_routes': {}}, {'persistent_coordinates': 1}, {'last_map_id': '../x'},
                            {'persistent_coordinates': None}, {'unknown': True}):
            with self.subTest(value=patch_value), self.assertRaises(PreferencesError):
                self.store.patch(patch_value)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_http_token_host_readonly_and_invalid_payloads(self):
        runtime = SimpleNamespace(simulate=True, snapshot=Mock(return_value={}))
        app = create_app(runtime, self.root, token='test', readonly=True)
        api = app.state.api
        api.warmup_async = lambda: None
        headers = {'X-Kibo-Token': 'test'}
        with TestClient(app, base_url='http://127.0.0.1') as client:
            url = '/api/ui-preferences'
            reply = client.get(url)
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.headers['cache-control'], 'no-store')
            self.assertEqual(reply.json()['preferences']['last_map_id'], 'sprout_valley')
            self.assertEqual(client.post(url, json={'persistent_coordinates': True}).status_code, 401)
            self.assertEqual(client.get(url, headers={'Host': 'foreign.invalid'}).status_code, 403)
            self.assertEqual(client.post(url, headers=headers, json={'persistent_coordinates': 'false'}).status_code, 400)
            self.assertEqual(client.post(url, headers=headers, json={'last_routes': {}}).status_code, 400)
            result = client.post(url, headers=headers, json={'persistent_coordinates': True, 'last_map_id': 'forest'}).json()
            self.assertTrue(result['ok']); self.assertTrue(result['readonly'])
            self.assertEqual(client.get(url).json()['preferences'], result['preferences'])
            self.assertEqual(list(self.root.iterdir()), [])
