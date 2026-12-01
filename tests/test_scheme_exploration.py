"""方案显示迁移与每地图探索偏好：仅替身、临时配置，不初始化真实输入。"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import (
    BACKGROUND_CONFIG_KEY, HUD_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY,
    MAP_EXPLORATION_CONFIG_KEY, MINIMAP_MASK_CONFIG_KEY, SCHEME_A, SCHEME_B, SCHEME_C,
    SCHEME_CONFIG_KEY, SCHEME_AA, SCHEME_DEFAULT, SCHEME_LEGACY, SCHEME_RESERVED,
    SCHEME_LABEL_VERSION, config_label, scheme_id, scheme_label, scheme_letter,
)
from src.core.config import Config


class SchemeExplorationContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runtime = MockRuntime(self.root)
        self.addCleanup(self.runtime.shutdown)
        self.defaults = {
            '地图': '甲地图', SCHEME_CONFIG_KEY: SCHEME_DEFAULT,
            LEGACY_SCHEME_CONFIG_KEY: False, MAP_EXPLORATION_CONFIG_KEY: {},
            MINIMAP_MASK_CONFIG_KEY: False, HUD_CONFIG_KEY: False,
            BACKGROUND_CONFIG_KEY: False, '巡航控制方式': '固定镜头 WASD',
        }
        self.config = Config(str(self.root / 'task.json'), self.defaults)
        self.task = SimpleNamespace(default_config=self.defaults, config=self.config,
                                    config_type={}, config_description={})
        self.api = Api(self.runtime, self.root, readonly=False)
        self.install(self.api)

    def install(self, api):
        api._meta_task = self.task
        api._meta_ready.set()
        api._viewer = SimpleNamespace(maps={
            'map-a': SimpleNamespace(name='甲地图'), 'map-b': SimpleNamespace(name='乙地图')},
            _map_names={'map-a': ('甲地图',), 'map-b': ('乙地图',)})

    def current(self):
        return self.api._current_config(self.task, self.defaults)

    def test_raw_values_stay_compatible_and_display_ids_are_explicit(self):
        self.assertEqual(SCHEME_A, '现行方案 A（稳定）')
        self.assertEqual(SCHEME_B, '全新方案 B Autopilot（实验）')
        self.assertEqual(SCHEME_C, '方案 C Autopilot+LoFTR（需 NVIDIA CUDA，预留）')
        for raw, letter, identity in ((SCHEME_B, 'A', 'autopilot_sift'),
                                      (SCHEME_C, 'B', 'autopilot_loftr'), (SCHEME_A, 'C', 'legacy')):
            self.assertEqual(scheme_letter(raw), letter)
            self.assertEqual(scheme_id(raw), identity)
            self.assertNotIn('方案', scheme_label(raw))
        self.assertEqual(SCHEME_DEFAULT, SCHEME_B)
        self.assertEqual(SCHEME_LABEL_VERSION, 2)
        self.assertEqual(scheme_label(SCHEME_DEFAULT), '基准导航')
        self.assertEqual(scheme_label(SCHEME_AA), '推荐导航')
        self.assertEqual(scheme_label(SCHEME_LEGACY), '已停用导航')
        self.assertEqual(scheme_label(SCHEME_RESERVED), '预留导航')
        self.assertEqual(config_label('A大角快速转向'), '旧导航大角快速转向')
        self.assertEqual(config_label('B实测航迹镜头纠正'), '实测航迹镜头纠正')

    def test_legacy_selection_and_new_start_are_rejected_for_both_toggle_values(self):
        dict.__setitem__(self.config, SCHEME_CONFIG_KEY, SCHEME_LEGACY)
        schema = self.api.config_schema()
        items = {item['key']: item for category in schema['categories'] for item in category['items']}
        self.assertEqual(items[SCHEME_CONFIG_KEY]['value'], SCHEME_LEGACY)
        self.assertEqual(items[SCHEME_CONFIG_KEY]['option_labels'][SCHEME_LEGACY], '已停用导航')
        for enabled in (False, True):
            dict.__setitem__(self.config, LEGACY_SCHEME_CONFIG_KEY, enabled)
            before = copy.deepcopy(dict(self.config))
            with patch.object(self.config, 'save', wraps=self.config.save) as save:
                selected = self.api.config_set(SCHEME_CONFIG_KEY, SCHEME_LEGACY)
                with patch.object(self.runtime, 'start') as start:
                    started = self.api.command('start')
                start.assert_not_called()
                save.assert_not_called()
            for result in (selected, started):
                self.assertFalse(result['ok'])
                self.assertIn('旧导航已停止支持，请选择推荐导航', result['error'])
            self.assertEqual(dict(self.config), before)
        self.assertFalse(self.api.config_set(SCHEME_CONFIG_KEY, SCHEME_RESERVED)['ok'])
        self.assertTrue(self.api.config_set(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)['ok'])
        self.assertTrue(self.api.config_set(SCHEME_CONFIG_KEY, SCHEME_AA)['ok'])

    def test_task_default_values_match_legal_runtime_limits(self):
        path = Path(__file__).resolve().parents[1] / 'src/tasks/onetime/special_kibo_scan_task.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        defaults = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Attribute) and target.attr == 'default_config'
                                for target in node.targets))
        values = {(key.id if isinstance(key, ast.Name) else ast.literal_eval(key)): value
                  for key, value in zip(defaults.keys, defaults.values)}
        self.assertEqual(values['SCHEME_CONFIG_KEY'].id, 'SCHEME_AA')
        self.assertEqual(values['巡航控制方式'].id, 'PATROL_CONTROL_CAMERA')
        for key, expected in {'CAMERA_COURSE_CONFIG_KEY': True, 'HUD_CONFIG_KEY': True,
                              '巡航测试按键时长(秒)': 2.0, '小地图可信分数': 0.2,
                              '小地图警戒分数': 0.2, '飞行速度(单位)': 907,
                              '起飞方式': '双击空格', '冲刺加速': True,
                              '冲刺时长(秒)': 1.5, '冲刺冷却(秒)': 8.0,
                              '失败截图调试': True}.items():
            self.assertEqual(ast.literal_eval(values[key]), expected, key)
        validator = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                         and node.name == '_patrol_validate_scheme')
        source = ast.get_source_segment(path.read_text(encoding='utf-8'), validator)
        namespace = {'SCHEME_CONFIG_KEY': SCHEME_CONFIG_KEY, 'SCHEME_DEFAULT': SCHEME_DEFAULT,
                     'SCHEME_LEGACY': SCHEME_LEGACY, 'SCHEME_RESERVED': SCHEME_RESERVED,
                     'NavigationError': ValueError}
        exec(source, namespace)
        for enabled in (False, True):
            fake = SimpleNamespace(config={SCHEME_CONFIG_KEY: SCHEME_LEGACY,
                                           LEGACY_SCHEME_CONFIG_KEY: enabled})
            with self.assertRaisesRegex(ValueError, '旧导航已停止支持，请选择推荐导航'):
                namespace['_patrol_validate_scheme'](fake)

    def test_first_choice_saves_mask_and_preference_in_one_update(self):
        self.assertIsNone(self.api.map_exploration('map-a')['preference'])
        with patch.object(self.config, 'save', wraps=self.config.save) as save:
            result = self.api.map_exploration('map-a', choice='low')
            self.assertTrue(result['ok'])
            self.assertEqual(save.call_count, 1)
        self.assertEqual(result['preference'], {'choice': 'low', 'mask': True})
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], True)
        reloaded = Config(str(self.root / 'task.json'), self.defaults)
        self.assertEqual(reloaded[MAP_EXPLORATION_CONFIG_KEY], {'map-a': {'choice': 'low', 'mask': True}})
        self.assertIs(reloaded[MINIMAP_MASK_CONFIG_KEY], True)

    def test_first_start_does_not_read_or_write_exploration_or_migrate_mask(self):
        for mask in (False, True):
            with self.subTest(mask=mask):
                dict.__setitem__(self.config, MINIMAP_MASK_CONFIG_KEY, mask)
                before = copy.deepcopy(dict(self.config))
                with patch.object(self.runtime, 'start', return_value=True) as start, \
                        patch.object(self.api, '_exploration_preference') as preference, \
                        patch.object(self.config, 'save') as save:
                    self.assertEqual(self.api.command('start'), {'ok': True, 'action': 'start'})
                    start.assert_called_once_with()
                    preference.assert_not_called()
                    save.assert_not_called()
                self.assertEqual(dict(self.config), before)
                self.assertFalse((self.root / 'task.json').exists())

    def test_map_switch_defaults_to_unmasked_and_restores_each_saved_mask(self):
        self.assertTrue(self.api.map_exploration('map-a', choice='low')['ok'])
        self.assertTrue(self.api.config_set('地图', '乙地图')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], False)
        self.assertIsNone(self.api.map_exploration('map-b')['preference'])
        self.assertTrue(self.api.config_set(MINIMAP_MASK_CONFIG_KEY, True)['ok'])
        self.assertTrue(self.api.config_set('地图', '甲地图')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], True)
        # 修改甲图掩膜不重套旧答案，也不影响乙图只有掩膜的记录。
        self.assertTrue(self.api.config_set(MINIMAP_MASK_CONFIG_KEY, False)['ok'])
        self.assertEqual(self.api.map_exploration('map-a')['preference'], {'choice': 'low', 'mask': False})
        self.assertTrue(self.api.config_set('地图', '乙地图')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], True)
        self.assertEqual(self.api.map_exploration('map-b')['preference'], {'choice': None, 'mask': True})
        # 改名后按同一稳定 ID 返回甲图，恢复手动保存的关闭状态。
        self.api._viewer.maps['map-a'].name = '甲地图新名'
        self.api._viewer._map_names['map-a'] = ('甲地图', '甲地图新名')
        self.assertTrue(self.api.config_set('地图', 'map-a')['ok'])
        self.assertEqual(self.config['地图'], '甲地图新名')
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], False)

    def test_legacy_scalar_is_preserved_on_same_map_then_saved_atomically_on_leaving(self):
        path = self.root / 'task.json'
        self.config[MINIMAP_MASK_CONFIG_KEY] = True
        self.assertTrue(self.api.config_set('地图', 'map-a')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], True)
        self.assertEqual(self.config[MAP_EXPLORATION_CONFIG_KEY], {})
        before = copy.deepcopy(dict(self.config))
        saved = path.read_bytes()
        with patch.object(self.config, 'save', side_effect=OSError('模拟保存失败')) as save:
            self.assertFalse(self.api.config_set('地图', '乙地图')['ok'])
            save.assert_called_once_with()
        self.assertEqual(dict(self.config), before)
        self.assertEqual(path.read_bytes(), saved)
        with patch.object(self.config, 'save', wraps=self.config.save) as save:
            self.assertTrue(self.api.config_set('地图', '乙地图')['ok'])
            save.assert_called_once_with()
        reloaded = Config(str(path), self.defaults)
        self.assertEqual(reloaded['地图'], '乙地图')
        self.assertIs(reloaded[MINIMAP_MASK_CONFIG_KEY], False)
        self.assertEqual(reloaded[MAP_EXPLORATION_CONFIG_KEY], {'map-a': {'choice': None, 'mask': True}})
        self.assertTrue(self.api.config_set('地图', '甲地图')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], True)

    def test_manual_mask_before_answer_is_not_a_confirmed_exploration_choice(self):
        self.assertTrue(self.api.config_set(MINIMAP_MASK_CONFIG_KEY, False)['ok'])
        self.assertEqual(self.api.map_exploration('map-a')['preference'], {'choice': None, 'mask': False})
        result = self.api.map_exploration('map-a', choice='low')
        self.assertEqual(result['preference'], {'choice': 'low', 'mask': True})
        # 明确回答后手动关闭，迟到/重复探索度答案不能覆盖它。
        self.assertTrue(self.api.map_exploration('map-a', mask=False)['ok'])
        self.assertEqual(self.api.map_exploration('map-a', choice='high')['preference'], {'choice': 'low', 'mask': False})

    def test_failed_save_rolls_back_both_fields(self):
        before = copy.deepcopy(dict(self.config))
        with patch.object(self.config, 'save', side_effect=OSError('模拟保存失败')):
            result = self.api.map_exploration('map-a', choice='low')
        self.assertFalse(result['ok'])
        self.assertEqual(dict(self.config), before)
        self.assertFalse((self.root / 'task.json').exists())

    def test_mask_reset_updates_only_current_map_and_preserves_existing_choice(self):
        self.assertTrue(self.api.config_set(MINIMAP_MASK_CONFIG_KEY, True)['ok'])
        self.assertTrue(self.api.config_set('地图', '乙地图')['ok'])
        self.assertTrue(self.api.map_exploration('map-b', choice='low')['ok'])
        with patch.object(self.config, 'save', wraps=self.config.save) as save:
            self.assertTrue(self.api.config_reset(MINIMAP_MASK_CONFIG_KEY)['ok'])
            save.assert_called_once_with()
        reloaded = Config(str(self.root / 'task.json'), self.defaults)
        self.assertIs(reloaded[MINIMAP_MASK_CONFIG_KEY], False)
        self.assertEqual(reloaded[MAP_EXPLORATION_CONFIG_KEY], {
            'map-a': {'choice': None, 'mask': True}, 'map-b': {'choice': 'low', 'mask': False},
        })
        self.assertTrue(self.api.config_set('地图', '甲地图')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], True)
        self.assertTrue(self.api.config_set('地图', '乙地图')['ok'])
        self.assertIs(self.config[MINIMAP_MASK_CONFIG_KEY], False)

    def test_readonly_map_switch_and_mask_reset_use_only_session_override(self):
        self.api.readonly = True
        dict.__setitem__(self.config, MINIMAP_MASK_CONFIG_KEY, True)
        before = copy.deepcopy(dict(self.config))
        self.assertTrue(self.api.config_set('地图', '乙地图')['readonly'])
        self.assertIs(self.current()[MINIMAP_MASK_CONFIG_KEY], False)
        self.assertIsNone(self.api.map_exploration('map-b')['preference'])
        self.assertTrue(self.api.config_set(MINIMAP_MASK_CONFIG_KEY, True)['readonly'])
        self.assertTrue(self.api.config_reset(MINIMAP_MASK_CONFIG_KEY)['ok'])
        self.assertIs(self.current()[MINIMAP_MASK_CONFIG_KEY], False)
        self.assertEqual(self.api.map_exploration('map-b')['preference'], {'choice': None, 'mask': False})
        self.assertTrue(self.api.config_set('地图', '甲地图')['ok'])
        self.assertIs(self.current()[MINIMAP_MASK_CONFIG_KEY], True)
        self.assertEqual(self.api.map_exploration('map-a')['preference'], {'choice': None, 'mask': True})
        self.assertEqual(dict(self.config), before)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_active_or_wrong_task_map_rejects_writes(self):
        dict.__setitem__(self.config, MINIMAP_MASK_CONFIG_KEY, True)
        before = copy.deepcopy(dict(self.config))
        self.assertFalse(self.api.map_exploration('map-b', choice='high')['ok'])
        for active in ('enabled', 'running', 'paused', 'preparing'):
            with self.subTest(active=active), \
                    patch.object(self.runtime, 'snapshot', return_value={active: True}), \
                    patch.object(self.config, 'save') as save:
                self.assertFalse(self.api.map_exploration('map-a', choice='high')['ok'])
                self.assertFalse(self.api.config_set(MINIMAP_MASK_CONFIG_KEY, False)['ok'])
                self.assertFalse(self.api.config_reset(MINIMAP_MASK_CONFIG_KEY)['ok'])
                self.assertFalse(self.api.config_set('地图', '乙地图')['ok'])
                save.assert_not_called()
        self.assertEqual(dict(self.config), before)

    def test_config_write_rechecks_task_state_inside_lock(self):
        dict.__setitem__(self.config, MINIMAP_MASK_CONFIG_KEY, True)
        before = copy.deepcopy(dict(self.config))
        for key, value in (('地图', '乙地图'), (MINIMAP_MASK_CONFIG_KEY, False)):
            with self.subTest(key=key), \
                    patch.object(self.runtime, 'snapshot', side_effect=[{}, {'preparing': True}]), \
                    patch.object(self.config, 'save') as save:
                self.assertFalse(self.api.config_set(key, value)['ok'])
                save.assert_not_called()
            self.assertEqual(dict(self.config), before)

    def test_invalid_choice_mask_and_direct_dictionary_write_are_rejected(self):
        for choice in ('', 'cancel', 'HIGH', 1, True, {}):
            self.assertFalse(self.api.map_exploration('map-a', choice=choice)['ok'])
        for mask in (0, 1, 'true', [], {}):
            self.assertFalse(self.api.map_exploration('map-a', mask=mask)['ok'])
        self.assertFalse(self.api.config_set(MAP_EXPLORATION_CONFIG_KEY, {})['ok'])
        self.assertFalse(self.api.map_exploration('map-a', choice='high', mask=True)['ok'])
        self.assertFalse(self.api.config_set(LEGACY_SCHEME_CONFIG_KEY, 'true')['ok'])

    def test_background_camera_combination_is_rejected_without_changing_config(self):
        self.assertTrue(self.api.config_set(BACKGROUND_CONFIG_KEY, True)['ok'])
        self.assertFalse(self.api.config_set('巡航控制方式', '转镜头 + W（实验）')['ok'])
        self.assertEqual(self.config['巡航控制方式'], '固定镜头 WASD')
        self.assertTrue(self.api.config_set(BACKGROUND_CONFIG_KEY, False)['ok'])
        self.assertTrue(self.api.config_set('巡航控制方式', '转镜头 + W（实验）')['ok'])
        self.assertFalse(self.api.config_set(BACKGROUND_CONFIG_KEY, True)['ok'])

    def test_routes_keep_token_host_and_strict_bool_validation(self):
        app = create_app(self.runtime, self.root, token='exploration-test', readonly=False)
        self.install(app.state.api)
        with patch.object(app.state.api, 'warmup_async'), TestClient(app, base_url='http://127.0.0.1') as client:
            path = '/api/maps/map-a/exploration'
            headers = {'X-Kibo-Token': 'exploration-test'}
            self.assertIsNone(client.get(path).json()['preference'])
            self.assertEqual(client.post(path, json={'choice': 'high'}).status_code, 401)
            self.assertEqual(client.post(path, json={'mask': 1}, headers=headers).status_code, 422)
            self.assertEqual(client.post(path, json={}, headers=headers).status_code, 422)
            self.assertEqual(client.get(path, headers={'Host': 'evil.example'}).status_code, 403)
            result = client.post(path, json={'choice': 'high'}, headers=headers).json()
            self.assertEqual(result['preference'], {'choice': 'high', 'mask': False})
            self.assertFalse(client.post('/api/maps/map-b/exploration', json={'choice': 'low'}, headers=headers).json()['ok'])


if __name__ == '__main__':
    unittest.main()
