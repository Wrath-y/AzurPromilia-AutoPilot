"""一次性录制跟飞 HTTP 与任务交接；只用合成数据和替身，不执行游戏任务。"""
import json
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from skibo.engine import EngineRuntime
from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import BACKGROUND_CONFIG_KEY
from src.map.map_data import MapRegistry
from src.map.patrol_routes import validate_route
from src.map.recorded_route_edit import preview_edit
from src.tasks.recorded_follow import follow_config_digest, route_digest


MID, RID = 'selected', 'recorded-test'
HEADERS = {'X-Kibo-Token': 'test'}
START = '/api/engine/start'


def recorded():
    samples = [dict(t=i / 4, x=max(0, i - 3) * 2, y=0, phase='air', segment=1, heading=0)
               for i in range(13)]
    intervals = [dict(id=key, key=key, start=start, end=end, segment=1, phase='air')
                 for key, start, end in [('W', .75, 3), ('Space', 1, 1.5)]]
    track = dict(version=1, origin_policy='stable_v1', duration=3, reference_speed=907,
                 samples=samples, intervals=intervals, turns=[], issues=[], turn_source='raw_relative')
    points = [dict(id=f'w{i}', x=samples[i]['x'], y=0, track_t=samples[i]['t']) for i in (0, 5, 8, 12)]
    del points[0]['track_t']
    points[0]['departure_ref'] = dict(map_id=MID, kind='teleport', x=0, y=0)
    return dict(id=RID, name='测试录制', follow_mode='recorded_path', input_track=track, waypoints=points)


class RecordedFollowApiTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        maps = self.root / 'assets/map'
        maps.mkdir(parents=True)
        for mid in (MID, 'browsed'):
            (maps / f'{mid}.json').write_text(json.dumps(dict(name=f'地图{mid}',
                boundary=[[-100, -100], [100, -100], [100, 100], [-100, 100]],
                teleports=[dict(name='测试传送点', x=0, y=0)])), encoding='utf-8')
        self.store = self.root / 'special_kibo_outputs/patrol_routes.json'
        self.store.parent.mkdir()
        self.save(recorded())
        self.config = {'地图': f'地图{MID}', '运行模式': '全地图巡航', '扫描方式': '航点位巡航',
                       '米↔单位换算': 1, '飞行速度(单位)': 907, '_起飞方式已确认': True, '巡航航线': [RID]}
        self.task = SimpleNamespace(default_config=self.config.copy(), config=self.config, storage_root=self.root,
                                    _registry=MapRegistry(maps), enabled=False, paused=False, info={})
        self.world = self.task._registry.get(self.config['地图'])
        self.runtime = EngineRuntime(self.root)
        self.runtime.task = self.task
        self.runner = SimpleNamespace(start=Mock(return_value=True), resume=Mock(), stop=Mock(return_value=True),
                                      _lock=threading.RLock())
        self.runtime.runner = self.runner
        self.actions = []
        self.runtime._run_action = Mock(side_effect=self.enqueue)
        self.client = self.client_for(self.runtime)
        self.image = self.enterContext(patch('skibo.live_setup.navigation_image_shape', return_value=(24, 24)))

    def enqueue(self, name, callback):
        self.actions.append(callback)
        return True

    def client_for(self, runtime):
        app = create_app(runtime, self.root, token=HEADERS['X-Kibo-Token'])
        self.api = app.state.api
        self.api._meta_task = self.task
        self.api.gates = Mock(return_value={'rows': []})
        # 不进入 lifespan：不跑初始化、真实监听或预热线程。
        client = TestClient(app, base_url='http://127.0.0.1')
        self.addCleanup(client.close)
        return client

    def save(self, route):
        # 激活项故意不是手飞路线，确保专用启动不隐式改激活项或选择整批。
        rows = {'ordinary': dict(id='ordinary', name='普通航线',
                                 waypoints=[dict(id='a', x=0, y=0), dict(id='b', x=15, y=0)])}
        if route is not None:
            rows[RID] = route
        self.store.write_text(json.dumps(dict(schema_version=1, maps={MID: dict(
            active_route_id='ordinary', routes=rows)})), encoding='utf-8')

    def preflight(self, mid=MID, rid=RID, *, headers=HEADERS, **extra):
        return self.client.post(f'/api/maps/{mid}/routes/recorded-follow-preflight', headers=headers,
                                json=dict(route_id=rid, **extra))

    def launch_body(self, **extra):
        response = self.preflight(**extra)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertEqual(set(data), {'ok', 'mode', 'map_id', 'route_id', 'route_fingerprint',
                                     'launch_token', 'expires_in_seconds'})
        self.assertTrue(data['ok'])
        self.assertEqual(data['mode'], 'recorded_follow')
        self.assertGreater(data['expires_in_seconds'], 0)
        self.assertLessEqual(data['expires_in_seconds'], 60)
        return {k: data[k] for k in ('mode', 'map_id', 'route_id', 'launch_token')}, data['route_fingerprint']

    def start(self, body=None, client=None):
        return (client or self.client).post(START, headers=HEADERS, json=body)

    def reject(self, response, reason):
        self.assertEqual(response.status_code, 400, response.text)
        self.assertFalse(response.json()['ok'])
        self.assertIn(reason, response.json()['error'])

    def test_saved_route_only_atomic_single_use_and_native_handoff(self):
        before_store, before_config = self.store.read_bytes(), deepcopy(self.config)
        body, digest = self.launch_body()
        self.assertEqual(digest, route_digest(validate_route(recorded(), self.world)))
        self.assertFalse(self.actions)
        self.assertEqual(self.start(body).status_code, 200)
        self.assertFalse(hasattr(self.task, '_recorded_follow_once'))  # 只在运行器交接时写一次。
        self.reject(self.start(body), '已用过')
        self.assertEqual(len(self.actions), 1)
        self.actions.pop()()
        self.runner.start.assert_called_once_with()
        self.assertEqual(self.task._recorded_follow_once, dict(map_id=MID, route_id=RID, route_fingerprint=digest,
                                                              config_fingerprint=follow_config_digest(self.config)))
        self.assertEqual(self.store.read_bytes(), before_store)
        self.assertEqual(self.config, before_config)
        self.assertEqual(self.start().status_code, 200)
        self.actions.pop()()
        self.assertIsNone(self.task._recorded_follow_once)

    def test_worker_rechecks_full_configuration_and_does_not_refocus(self):
        from src.map.wasd_navigation import NavigationError
        from src.tasks.onetime import special_kibo_scan_task as patrol

        for changed in (True, False):
            with self.subTest(changed=changed):
                body, _ = self.launch_body()
                self.assertEqual(self.start(body).status_code, 200)
                def worker():
                    if changed:
                        self.config['巡航失败后继续'] = True
                    self.task.executor = SimpleNamespace(paused=False, exit_event=threading.Event(),
                                                         interaction=SimpleNamespace(hwnd=71))
                    self.task.enabled = True
                    self.task._capture = self.task._foreground_capture = None
                    self.task.info_set = self.task.info.__setitem__
                    self.task._recorded_follow_handoff = lambda request: patrol.SpecialKiboScanTask._recorded_follow_handoff(self.task, request)
                    self.task._recorded_follow_source = lambda request: patrol.SpecialKiboScanTask._recorded_follow_source(self.task, request)
                    self.task._validated_recorded_follow_source = lambda request: patrol.SpecialKiboScanTask._validated_recorded_follow_source(self.task, request)
                    self.task.validate_patrol_resolution = Mock(return_value={'hwnd':71})
                    focus = Mock(return_value=False)
                    pin = (71, 23, 1.)
                    expected = '运行条件已变化' if changed else '不会抢回焦点'
                    try:
                        with (patch.object(patrol,'game_input_allowed',focus),
                              patch('src.tasks.recorded_follow.wait_for_foreground',
                                    side_effect=lambda **options: (options['revalidate'](), pin)[1]) as wait,
                              patch('skibo.gates.game_gate',return_value={'resolution_ok':True}),
                              self.assertRaisesRegex(NavigationError,expected)):
                            patrol.SpecialKiboScanTask._run_short_patrol(self.task,full_map=True)
                        if changed:
                            wait.assert_not_called()
                            focus.assert_not_called()
                        else:
                            self.assertTrue(self.task._patrol_no_refocus)
                            wait.assert_called_once()
                            focus.assert_called_once_with(self.task)
                            self.assertEqual(self.task._recorded_follow_window, pin)
                    finally:
                        self.task.enabled = False
                        self.task._recorded_follow_window = None
                    self.assertIsNone(self.task._recorded_follow_once)
                    return True
                self.runner.start.side_effect = worker
                self.actions.pop()()

    def test_preflight_auth_schema_and_source_rejections(self):
        self.assertEqual(self.preflight(headers={}).status_code, 401)
        self.assertEqual(self.preflight(route=recorded()).status_code, 422)
        self.reject(self.preflight(mid='browsed'), '执行地图')
        self.reject(self.preflight(rid='draft'), '已保存')
        self.reject(self.preflight(rid='ordinary'), '缺少完整录制')
        self.config[BACKGROUND_CONFIG_KEY] = True
        self.reject(self.preflight(), '前台')
        self.config[BACKGROUND_CONFIG_KEY] = False
        self.config['扫描方式'] = '奇波点位巡航'
        self.reject(self.preflight(), '航点位巡航')
        self.config['扫描方式'] = '航点位巡航'
        self.task.paused = True
        self.reject(self.preflight(), '结束当前巡航')
        self.runner.start.assert_not_called()

    def test_patrol_selection_requires_exactly_one_matching_saved_recording(self):
        self.assertEqual(self.preflight(use_patrol_selection='true').status_code, 422)
        for selection in ([], ['ordinary'], [RID, 'ordinary'], [RID, RID]):
            with self.subTest(selection=selection):
                self.config['巡航航线'] = selection
                self.reject(self.preflight(use_patrol_selection=True), '只勾选')
        self.config['巡航航线'] = ['ordinary']
        self.reject(self.preflight(rid='ordinary', use_patrol_selection=True), '缺少完整录制')
        self.assertEqual(self.preflight().status_code, 200)  # 旧的显式调用不依赖巡航勾选。
        self.assertFalse(self.actions)

    def test_patrol_selection_change_invalidates_start_and_queued_handoff(self):
        for queued in (False, True):
            with self.subTest(queued=queued):
                self.config['巡航航线'] = [RID]
                body, _ = self.launch_body(use_patrol_selection=True)
                if queued:
                    self.assertEqual(self.start(body).status_code, 200)
                self.config['巡航航线'].append('ordinary')
                if queued:
                    self.actions.pop()()
                    self.assertFalse(self.runtime.snapshot()['preparing'])
                else:
                    self.reject(self.start(body), '配置已变化')
                self.reject(self.start(body), '已用过')
                self.assertFalse(self.actions)
                self.runner.start.assert_not_called()

    def test_saved_standard_edit_is_prepared(self):
        route = validate_route(recorded(), self.world).to_dict()
        candidate = deepcopy(route)
        candidate['waypoints'].pop(2)
        a, b = candidate['waypoints'][1:3]
        candidate['recorded_edit'] = dict(version=1, source_digest='', spans=[dict(id='smooth', start_id=a['id'],
            end_id=b['id'], start_t=a['track_t'], end_t=b['track_t'], net_vertical_seconds=0)])
        edited = preview_edit(route, candidate, world_map=self.world)['route']
        self.save(edited)
        _, digest = self.launch_body()
        self.assertEqual(digest, route_digest(validate_route(edited, self.world)))
        self.runner.start.assert_not_called()

    def test_expiry_stop_mismatch_and_configuration_changes_fail_closed(self):
        body, _ = self.launch_body()
        with patch('skibo.server.api.time.monotonic', return_value=self.api._recorded_follow_launch.expires_at):
            self.reject(self.start(body), '失效')
        body, _ = self.launch_body()
        self.reject(self.start(dict(body, route_id='ordinary')), '不匹配')
        self.reject(self.start(body), '已用过')
        body, _ = self.launch_body()
        self.runtime.stop()
        self.reject(self.start(body), '失效')
        self.actions.clear()
        body, _ = self.launch_body()
        self.config['飞行速度(单位)'] = 900
        self.reject(self.start(body), '配置已变化')
        self.assertFalse(self.actions)

    def test_route_edits_and_deletion_are_detected_before_and_after_queue(self):
        body, _ = self.launch_body()
        self.save(dict(recorded(), name='修改已保存路线'))
        self.reject(self.start(body), '航线已变化')
        body, _ = self.launch_body()
        self.assertEqual(self.start(body).status_code, 200)
        self.save(None)
        self.actions.pop()()
        self.runner.start.assert_not_called()
        self.assertFalse(self.runtime.snapshot()['preparing'])
        self.assertIsNone(getattr(self.task, '_recorded_follow_once', None))

    def test_queued_configuration_and_map_changes_cancel_handoff(self):
        for change, restore in (
            (lambda: self.config.update({'米↔单位换算': 2}), lambda: self.config.update({'米↔单位换算': 1})),
            (lambda: setattr(self.api, 'map_revision', self.api.map_revision + 1), lambda: None),
        ):
            body, _ = self.launch_body()
            self.assertEqual(self.start(body).status_code, 200)
            change()
            self.actions.pop()()
            restore()
            self.runner.start.assert_not_called()
            self.assertFalse(self.runtime.snapshot()['preparing'])
        body, _ = self.launch_body()
        self.config['地图'] = '地图browsed'
        self.reject(self.start(body), '配置已变化')
        self.runner.start.assert_not_called()

    def test_mixed_recovery_partial_requests_and_pause_never_fall_back(self):
        body, _ = self.launch_body()
        self.reject(self.start(dict(body, recovery_token='0' * 64)), '不能与失败恢复混用')
        self.assertEqual(self.start({'mode': 'recorded_follow'}).status_code, 422)
        self.reject(self.start(dict(body, mode='all')), '独立')
        self.reject(self.client.post('/api/engine/pause', headers=HEADERS, json=body), '独立')
        self.task.paused = self.task.enabled = True
        self.reject(self.start(body), '结束当前巡航')
        self.runner.resume.assert_not_called()
        self.assertFalse(self.actions)

    def test_runner_rejection_clears_handoff_and_mock_never_executes_route(self):
        body, _ = self.launch_body()
        self.runner.start.side_effect = RuntimeError('fixture refuses')
        self.assertEqual(self.start(body).status_code, 200)
        with self.assertRaisesRegex(RuntimeError, 'fixture refuses'):
            self.actions.pop()()
        self.assertIsNone(self.task._recorded_follow_once)
        runtime = MockRuntime(self.root)
        self.addCleanup(runtime.stop)
        self.client = self.client_for(runtime)
        body, _ = self.launch_body()
        result = self.start(body)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIn('不会执行', result.json()['snapshot']['info']['演示说明'])
        self.assertTrue(result.json()['snapshot']['running'])
        self.assertIsNone(self.task._recorded_follow_once)
