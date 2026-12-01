"""发现识别 UI/API 合同：仅临时目录与替身，不加载模型、不截图、不发输入。"""
from __future__ import annotations

import builtins
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import MAP_EXPLORATION_CONFIG_KEY, SCHEME_CONFIG_KEY, SCHEME_DEFAULT, SCHEME_LEGACY, SCHEME_AA
from src.perception.selection import MODE_KEY, MODEL_KEY, EXISTING, SHADOW, EGG_TRIAL, POLICY


TOKEN = 'perception-contract-token'
HEADERS = {'X-Kibo-Token': TOKEN}
REFERENCE = 'synthetic-egg-v1'
FINGERPRINT = 'a' * 64
ROW = {
    'id': REFERENCE, 'label': '合成开发模型', 'model_id': 'synthetic-egg', 'version': '1',
    'manifest_sha256': 'b' * 64, 'usable': True, 'reason': 'development_only',
    'development': True, 'backend': 'openvino', 'device': 'CPU', 'policy_version': POLICY['version'],
}


class PerceptionApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='kibo-perception-api-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runtime = MockRuntime(self.root)
        self.addCleanup(self.runtime.shutdown)
        self.app = create_app(self.runtime, self.root, token=TOKEN, readonly=True)
        self.api = self.app.state.api
        defaults = {
            '地图': 'test', SCHEME_CONFIG_KEY: SCHEME_DEFAULT,
            MAP_EXPLORATION_CONFIG_KEY: {'test': {'choice': 'high', 'mask': False}},
            MODE_KEY: EXISTING, MODEL_KEY: '',
        }
        self.task = SimpleNamespace(default_config=copy.deepcopy(defaults), config=copy.deepcopy(defaults))
        self.api._meta_task = self.task
        self.api._meta_ready.set()
        self.api._resolve_task_map = lambda value: ('test', SimpleNamespace(name='test'))
        self.api.config_schema = Mock(return_value={'ready': True, 'categories': []})
        self.runtime.start = Mock(return_value=True)
        # 不进入 lifespan，路由测试不能触发任务预热或事件线程。
        self.client = TestClient(self.app, base_url='http://127.0.0.1')
        self.addCleanup(self.client.close)

    def trial(self, mode=EGG_TRIAL):
        self.task.config.update({MODE_KEY: mode, MODEL_KEY: REFERENCE})
        return {
            'mode': mode, 'model_ref': REFERENCE, 'fingerprint': FINGERPRINT,
            'model_path': str(self.root / 'models' / 'perception' / REFERENCE / 'manifest.json'),
            'model_identity': {'private_path': str(self.root)}, 'policy': copy.deepcopy(POLICY),
        }

    def test_model_get_requires_token_and_host_and_never_caches(self):
        for method in ('GET', 'HEAD'):
            for path in ('/api/perception/models', '/api/perception/models/'):
                response = self.client.request(method, path)
                self.assertEqual(response.status_code, 401)
        forbidden = self.client.get('/api/perception/models', headers={**HEADERS, 'Host': 'foreign.invalid'})
        self.assertEqual(forbidden.status_code, 403)
        response = self.client.get('/api/perception/models', headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertEqual(response.json()['models'], [])
        self.assertEqual(response.json()['selected']['mode'], EXISTING)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_model_get_is_only_metadata_and_does_not_initialize_runtime(self):
        imported = builtins.__import__
        forbidden = ('openvino', 'numpy', 'cv2', 'pynput', 'src.capture', 'src.interaction', 'src.image',
                     'src.tasks.onetime', 'src.inference.runtime', 'src.inference.openvino_runtime')

        def guarded(name, *args, **kwargs):
            self.assertFalse(any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden), name)
            return imported(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=guarded):
            response = self.client.get('/api/perception/models', headers=HEADERS)
        self.assertTrue(response.json()['ok'])
        self.runtime.start.assert_not_called()
        self.assertIsNone(self.runtime.runner)
        self.assertIsNone(self.runtime.task)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_public_payload_projects_only_metadata_and_sanitizes_errors(self):
        snapshot = self.trial()
        private_row = {**ROW, 'model_path': snapshot['model_path'], 'model_identity': snapshot['model_identity']}
        with patch('src.inference.local_models.list_models', return_value=[private_row]), \
                patch('src.inference.local_models.resolve_selection', return_value=snapshot):
            response = self.client.get('/api/perception/models', headers=HEADERS)
        body = response.json()
        self.assertEqual(set(body['models'][0]), set(ROW))
        self.assertEqual(set(body['selected']), {'mode', 'model_ref', 'fingerprint', 'ready', 'reason'})
        self.assertEqual(body['selected']['fingerprint'], FINGERPRINT)
        self.assertNotIn('model_path', response.text)
        self.assertNotIn('private_path', response.text)
        with patch('src.inference.local_models.list_models', return_value=[ROW]), \
                patch('src.inference.local_models.resolve_selection', side_effect=OSError(str(self.root / 'private.bin'))):
            body = self.client.get('/api/perception/models', headers=HEADERS).json()
        self.assertTrue(body['ok'])
        self.assertFalse(body['selected']['ready'])
        self.assertIsNone(body['selected']['fingerprint'])
        self.assertNotIn(str(self.root), body['selected']['reason'])

    def test_exact_mode_and_reference_validation_and_empty_reset(self):
        before = copy.deepcopy(self.task.config)
        for value in (None, True, 1, [], {}, 'existing ', '现有识别', 'trial'):
            self.assertFalse(self.api.config_set(MODE_KEY, value)['ok'], repr(value))
        for value in (None, True, 1, [], {}):
            self.assertFalse(self.api.config_set(MODEL_KEY, value)['ok'], repr(value))
        with patch('src.inference.local_models.list_models', return_value=[ROW]):
            for value in ('unknown', REFERENCE.upper(), '../' + REFERENCE, str(self.root / 'manifest.json')):
                self.assertFalse(self.api.config_set(MODEL_KEY, value)['ok'], value)
            self.assertTrue(self.api.config_set(MODEL_KEY, REFERENCE)['ok'])
            for value in (EXISTING, SHADOW, EGG_TRIAL):
                self.assertTrue(self.api.config_set(MODE_KEY, value)['ok'])
        self.assertEqual(self.task.config, before, 'readonly仅改会话覆盖，不修改用户配置')
        with patch('src.inference.local_models.list_models', side_effect=AssertionError('清空不读取目录')):
            self.assertTrue(self.api.config_reset(MODEL_KEY)['ok'])
            self.assertTrue(self.api.config_reset(MODE_KEY)['ok'])
        current = self.api._current_config(self.task, self.task.default_config)
        self.assertEqual(current[MODEL_KEY], '')
        self.assertEqual(current[MODE_KEY], EXISTING)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_preparing_locks_all_config_writes_and_resets(self):
        idle = self.runtime.snapshot()
        before = copy.deepcopy(self.task.config)
        with patch.object(self.runtime, 'snapshot', return_value={**idle, 'preparing': True}):
            for key, value in ((MODE_KEY, SHADOW), (MODEL_KEY, REFERENCE), ('地图', 'other')):
                self.assertFalse(self.api.config_set(key, value)['ok'])
                self.assertFalse(self.api.config_reset(key)['ok'])
            self.assertFalse(self.api.config_reset()['ok'])
            self.assertFalse(self.api.command('start')['ok'])
        self.assertEqual(self.task.config, before)
        self.assertEqual(self.api._override, {})
        self.runtime.start.assert_not_called()

    def test_existing_and_missing_mode_never_import_model_helper_on_start(self):
        imported = builtins.__import__

        def guarded(name, *args, **kwargs):
            self.assertFalse(name.startswith('src.inference'), name)
            return imported(name, *args, **kwargs)

        for missing in (False, True):
            if missing:
                self.task.default_config.pop(MODE_KEY)
                self.task.config.pop(MODE_KEY)
            self.task.config[MODEL_KEY] = 'previous-model-now-missing'
            with patch('builtins.__import__', side_effect=guarded):
                self.assertTrue(self.api.command('start')['ok'])
        self.assertEqual(self.runtime.start.call_count, 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_aa_is_explicit_and_gates_apply_before_model_lookup_or_queue(self):
        self.assertTrue(self.api.config_set(SCHEME_CONFIG_KEY, SCHEME_AA)['ok'])
        self.assertEqual(self.task.config[SCHEME_CONFIG_KEY],SCHEME_DEFAULT)
        self.api._override.clear()
        base=dict(self.task.config, **{SCHEME_CONFIG_KEY:SCHEME_AA,'巡航控制方式':'转镜头 + W（实验）',
            '后台运行（实验）':False,'B大角两阶段转向':False,'B预测偏航恢复':False,'校准策略':'仅小地图'})
        self.task.config=base
        with patch('src.inference.local_models.resolve_selection',side_effect=AssertionError('existing不读模型')):
            self.assertTrue(self.api.command('start')['ok'])
        self.runtime.start.reset_mock()
        for change in ({'巡航控制方式':'固定镜头 WASD'},{'后台运行（实验）':True},
                       {'B大角两阶段转向':True},{'B预测偏航恢复':True},{'校准策略':'仅大地图'}):
            self.task.config=dict(base,**change,**{MODE_KEY:SHADOW,MODEL_KEY:REFERENCE})
            with patch('src.inference.local_models.resolve_selection',side_effect=AssertionError('不兼容不读模型')):
                self.assertFalse(self.api.command('start')['ok'])
        self.runtime.start.assert_not_called()
        self.task.config=dict(base)
        snapshot=self.trial(SHADOW)
        with patch('src.inference.local_models.resolve_selection',return_value=snapshot):
            self.assertTrue(self.api.command('start',expected_perception=FINGERPRINT)['ok'])
        self.runtime.start.assert_called_once()

    def test_absent_model_rejects_only_trial_and_never_starts(self):
        for mode in (SHADOW, EGG_TRIAL):
            self.trial(mode)
            result = self.api.command('start')
            self.assertFalse(result['ok'])
            self.assertIn('模型', result['error'])
        self.runtime.start.assert_not_called()
        self.task.config[MODE_KEY] = EXISTING
        self.assertTrue(self.api.command('start')['ok'])

    def test_stale_fingerprint_and_legacy_navigation_reject_before_queue(self):
        snapshot = self.trial()
        with patch('src.inference.local_models.resolve_selection', return_value=snapshot):
            self.assertFalse(self.api.command('start', expected_perception='c' * 64)['ok'])
            self.assertFalse(self.api.command('start', expected_perception=123)['ok'])
        self.task.config[SCHEME_CONFIG_KEY] = SCHEME_LEGACY
        with patch('src.inference.local_models.resolve_selection', side_effect=AssertionError('旧版导航不读模型')):
            self.assertFalse(self.api.command('start', expected_perception=FINGERPRINT)['ok'])
        self.runtime.start.assert_not_called()

    def test_snapshot_is_frozen_and_expensive_work_does_not_hold_api_lock(self):
        snapshot = self.trial()
        captured = {}

        def resolve(root, current, *, verify):
            self.assertFalse(self.api._lock._is_owned())
            self.assertTrue(verify)
            return snapshot

        def start(*, guard=None, perception_snapshot=None):
            self.assertFalse(self.api._lock._is_owned())
            captured.update(guard=guard, snapshot=perception_snapshot)
            return guard()

        self.runtime.start = start
        with patch('src.inference.local_models.resolve_selection', side_effect=resolve):
            self.assertTrue(self.api.command('start', expected_perception=FINGERPRINT)['ok'])
        self.assertEqual(captured['snapshot'], snapshot)
        self.assertTrue(captured['guard']())
        self.task.config[MODEL_KEY] = 'other-model'
        self.assertFalse(captured['guard']())
        self.task.config[MODEL_KEY] = REFERENCE
        self.assertFalse(captured['guard'](), '已观察到变化后恢复原值也不能继续旧请求')

    def test_config_change_during_hash_and_cancel_guard_reject(self):
        snapshot = self.trial()

        def resolve(*args, **kwargs):
            self.task.config[MODEL_KEY] = 'other-model'
            return snapshot

        with patch('src.inference.local_models.resolve_selection', side_effect=resolve):
            self.assertFalse(self.api.command('start', expected_perception=FINGERPRINT)['ok'])
        self.assertFalse(self.api.command('start', allowed=lambda: False)['ok'])
        self.runtime.start.assert_not_called()

    def test_missing_api_root_does_not_mask_default_gate_errors(self):
        del self.api.root  # 兼容只装配命令所需字段的 Api.__new__ 替身。
        self.assertEqual(self.api._perception_reason(ValueError('原门控拒绝')), '原门控拒绝')
        self.assertNotIn('C:\\private', self.api._perception_reason(OSError('C:\\private\\model.bin')))
        self.runtime.simulate = False
        self.runtime.task = self.task
        self.api.gates = Mock(return_value={'rows': [{'ok': True, 'text': '通过'}]})
        names = ('validate_detection_assets', 'validate_patrol_resolution', '_patrol_validate_scheme')
        for name in names:
            setattr(self.task, name, Mock())
        for name in names:
            with self.subTest(gate=name), patch.object(self.task, name, side_effect=ValueError('原门控拒绝：C:\\assets\\missing.png')):
                result = self.api.command('start')
                self.assertFalse(result['ok'])
                self.assertEqual(result['error'], 'ValueError: 原门控拒绝：C:\\assets\\missing.png')
        self.runtime.start.assert_not_called()

    def test_active_start_preserves_asset_resolution_checks_before_rejection(self):
        self.trial()
        self.runtime.simulate = False
        self.runtime.task = self.task
        self.task.validate_detection_assets = Mock()
        self.task.validate_patrol_resolution = Mock()
        self.task._patrol_validate_scheme = Mock()
        idle = self.runtime.snapshot()
        with patch('src.inference.local_models.resolve_selection', side_effect=AssertionError('重复启动不读取模型')):
            for running in (True, False):
                with patch.object(self.runtime, 'snapshot', return_value={**idle, 'running': running, 'enabled': True}):
                    result = self.api.command('start')
                    self.assertFalse(result['ok'])
                    self.assertIn('已启动', result['error'])
        self.assertEqual(self.task.validate_detection_assets.call_count, 2)
        self.assertEqual(self.task.validate_patrol_resolution.call_count, 2)
        self.task._patrol_validate_scheme.assert_not_called()
        self.runtime.start.assert_not_called()

    def test_command_body_keeps_old_action_calls_and_checks_expected_type(self):
        snapshot = self.trial()
        with patch('src.inference.local_models.resolve_selection', return_value=snapshot):
            response = self.client.post('/api/engine/start', headers=HEADERS,
                                        json={'expected_perception': FINGERPRINT})
            self.assertEqual(response.status_code, 200)
            response = self.client.post('/api/engine/start', headers=HEADERS,
                                        json={'expected_perception': 'c' * 64})
            self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.post('/api/engine/start', headers=HEADERS,
                                         json={'expected_perception': 123}).status_code, 422)
        self.task.config[MODE_KEY] = EXISTING
        self.assertEqual(self.client.post('/api/engine/start', headers=HEADERS).status_code, 200)
        self.assertEqual(self.client.post('/api/engine/stop', headers=HEADERS, json={}).status_code, 200)


if __name__ == '__main__':
    unittest.main()
