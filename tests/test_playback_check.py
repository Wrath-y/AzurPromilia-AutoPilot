"""复飞检查的进程内 HTTP 契约；只在临时目录准备数据，不启动任务或输入通道。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime


HEADERS = {'X-Kibo-Token': 'playback-check-test'}
MID = 'sprout_valley'
URL = f'/api/maps/{MID}/routes/playback-check'
AIR, GROUND = '飞行速度(单位)', '地面速度(单位)'
DEP = dict(map_id=MID, kind='teleport', x=0, y=0)
V21 = Path(os.environ.get('SKIBO_V21_DATA', Path(__file__).resolve().parents[1] /
                          'out/handflight-launch-21-local-20261120/ready/data'))


def ordinary():
    return dict(id='104', name='104', waypoints=[dict(id='wp', x=0, y=0, departure_ref=dict(DEP)),
                                                  dict(id='w1', x=10, y=0)])


def recorded():
    def action(key, start, end):
        return dict(id=f'k{int(start*10)}', key=key, start=start, end=end, phase='air', segment=1)
    # 原点 t=.25（首帧还在漂移）；Space 跨两个分离的 W 区间，松键间隙不算重合。
    samples = [dict(t=i/4, x=9 if not i else max(0, i-7), y=0, phase='air', heading=20, segment=1)
               for i in range(13)]
    track = dict(version=1, origin_policy='stable_v1', samples=samples, duration=3,
                 reference_speed=907, turns=[], issues=[], turn_source='raw_relative',
                 intervals=[action('Space', 1.25, 2.75), action('W', 1.75, 2), action('W', 2.5, 3)])
    return dict(ordinary(), id='rec-0123456789ab-all', input_track=track)


class PlaybackCheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.map_file = self.root / f'assets/map/{MID}.json'
        self.map_file.parent.mkdir(parents=True)
        self.map_data = dict(name='测试地图', boundary=[[-20,-20],[20,-20],[20,20],[-20,20]],
                             teleports=[dict(name='本图传送点', x=0, y=0)])
        self.map_file.write_text(json.dumps(self.map_data), encoding='utf-8')
        self.store = self.root / 'special_kibo_outputs/patrol_routes.json'
        self.store.parent.mkdir()
        self.store.write_text(json.dumps({'schema_version': 1, 'maps': {MID: {
            'active_route_id': '104', 'routes': {'104': ordinary()}}}}), encoding='utf-8')
        self.cfg = {AIR: 907, GROUND: 0, '米↔单位换算': 1}
        rt = MockRuntime(self.root)
        self.app = create_app(rt, self.root, token=HEADERS['X-Kibo-Token'], readonly=True)
        self.api = self.app.state.api
        self.api._meta_task = SimpleNamespace(config=self.cfg, default_config=self.cfg.copy())
        # 不跑 lifespan 的真实元数据预热；HTTP 仍经过实际 Host、令牌和请求校验。
        self.client = TestClient(self.app, base_url='http://127.0.0.1')
        self.addCleanup(self.client.close)
        for obj, hook in ((rt, 'start'), (rt, 'boot_async'), (self.api, 'command'), (self.api, 'warmup_async')):
            self.enterContext(patch.object(obj, hook, side_effect=AssertionError(hook)))

    def disk(self):
        return {str(p.relative_to(self.root)): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in self.root.rglob('*')}

    def check(self, route, **request):
        before = self.disk()
        res = self.client.post(URL, headers=HEADERS, json=dict(route=route, **request))
        self.assertEqual(self.disk(), before)
        self.assertEqual(res.status_code, 200, res.text)
        r = res.json()
        self.assertTrue(r['ok'])
        self.assertIsInstance(r['map_revision'], str)
        self.assertEqual(r['valid'], not r['issues'])
        self.assertTrue(all(isinstance(s, str) and s for s in r['issues']))
        return r

    def rejected(self, route, why):
        r = self.check(route)
        self.assertFalse(r['valid'])
        self.assertIn(why, '；'.join(r['issues']))
        self.assertIsNone(r['first_input'])
        self.assertIsNone(r['duration'])
        return r

    def test_old_and_ordinary_routes_have_no_invented_keys(self):
        for route, mode in [(ordinary(), 'waypoint'), (dict(ordinary(), id='rec-0123456789ab-all'), 'recorded_path'),
                            (dict(ordinary(), follow_mode='recorded_path'), 'recorded_path')]:
            r = self.check(route)
            self.assertTrue(r['valid'], r)
            self.assertEqual((r['mode'], r['departure']), (mode, '本图传送点'))
            self.assertIsNone(r['first_input'])
            self.assertIsNone(r['duration'])
            self.assertIn('不代表', r['notice'])

    def test_compiled_first_key_not_source_time_and_sum_of_w_intersections(self):
        route = recorded()
        r = self.check(route)
        self.assertTrue(r['valid'], r)
        self.assertEqual((r['mode'], r['duration']), ('input_track', 2.75))
        self.assertEqual(r['first_input'], dict(key='Space', at=1, duration=1.5, w_overlap=.5))
        self.assertIsNone(r['ground_speed'])  # 未标定地速不阻断纯空中平移。
        route['input_track']['turns'] = [dict(t=1.1, dx=2, dy=0, segment=1)]
        self.assertEqual(self.check(route)['first_input'], r['first_input'])  # 转向不是键。

    def test_first_w_tie_and_recompilation_at_current_speeds(self):
        route = recorded()
        track = route['input_track']
        track['intervals'] = [dict(track['intervals'][1], start=1.75, end=2.75)]
        # 相邻的持 W 区间合并，速度变化后的实际执行时长不是原始按键时长。
        track['intervals'].append(dict(track['intervals'][0], start=2.75, end=3., id='next'))
        for phase, setting in [('air', AIR), ('ground', GROUND)]:
            for row in track['samples'] + track['intervals']:
                row['phase'] = phase
            track['ground_reference_speed'] = 907
            self.api._override = {setting: 907}
            old = self.check(route)
            self.assertEqual(old['first_input'], dict(key='W', at=1.5, duration=1.25, w_overlap=0))
            res = self.client.post('/api/config', json=dict(key=setting, value=1814), headers=HEADERS)
            self.assertTrue(res.json()['ok'], res.text)
            new = self.check(route)
            self.assertEqual(new['map_revision'], old['map_revision'])
            self.assertEqual(new['air_speed' if phase == 'air' else 'ground_speed'], 1814)
            self.assertEqual(new['first_input'], dict(key='W', at=1.5, duration=.625, w_overlap=0))
            self.assertEqual(new['duration'], 2.125)
            for value in (None, False, 0, -1, '907', 10000, float('nan'), float('inf')):
                with self.subTest(phase=phase, speed=value):
                    self.api._override = {setting: value}
                    self.assertIsNone(self.rejected(route, '速度')['air_speed' if phase == 'air' else 'ground_speed'])
        for order in (False, True):
            route = recorded()
            keys = route['input_track']['intervals'][:2]
            keys[1]['start'] = keys[0]['start']
            route['input_track']['intervals'] = keys[::-1] if order else keys
            first = self.check(route)['first_input']
            self.assertEqual((first['key'], first['w_overlap']), ('W', 0) if order else ('Space', .75))

    def test_effective_config_uses_metadata_then_current_then_override(self):
        route = recorded()
        task = self.api._meta_task
        task.config.clear()
        self.assertEqual(self.check(route)['air_speed'], 907)  # 实际元数据默认值
        task.config[AIR] = 908
        self.assertEqual(self.rejected(route, '变速')['air_speed'], 908)
        self.api._override[AIR] = 907
        self.assertTrue(self.check(route)['valid'])
        task.config['后台运行（实验）'] = True
        self.rejected(route, '仅支持前台')
        self.assertTrue(self.check(ordinary())['valid'])
        self.api._override.clear()
        task.config.clear()
        del task.default_config[AIR]
        self.assertIsNone(self.rejected(route, '速度')['air_speed'])
        del task.default_config['米↔单位换算']
        self.rejected(ordinary(), '换算')

    def test_confirmation_bound_to_track_id_and_catalog(self):
        route = recorded()
        reply = self.client.post(URL.replace('playback-check', 'confirm-ground-space'), headers=HEADERS, json={'route': route})
        self.assertEqual(reply.status_code, 200, reply.text)
        route.update(departure_input='ground_space_confirmed', departure_input_digest=reply.json()['digest'])
        self.assertTrue(self.check(route)['ground_space_confirmed'])
        self.api.readonly = False  # 即使服务可写，也不能保存、重签或清除活动航线。
        self.rejected(dict(route, id='other'), '失效')
        route['input_track']['intervals'][0]['end'] -= .1
        self.rejected(route, '失效')
        old = self.check(ordinary())
        self.map_data['teleports'] = []
        self.map_file.write_text(json.dumps(self.map_data), encoding='utf-8')
        rev = self.client.post('/api/maps/reload', headers=HEADERS).json()['map_revision']
        self.assertNotEqual(rev, old['map_revision'])
        self.assertEqual(self.rejected(ordinary(), '目录')['map_revision'], rev)
        self.rejected(dict(ordinary(), waypoints=[dict(id='a', x=0, y=0), dict(id='b', x=1, y=1)]), '没有')

    def test_rejections_do_not_require_storage_or_activate_fallbacks(self):
        self.api.readonly = False
        route = recorded()
        track = route['input_track']
        self.rejected(dict(route, input_track=None), '输入轨')
        self.rejected(dict(route, id=[]), 'ID')
        self.rejected(dict(route, input_track=dict(track, samples=[])), '实测')
        self.rejected(dict(route, input_track=dict(track, issues=['定位缺口'])), '缺口')
        self.rejected(dict(route, input_track=dict(track, intervals=[])), '按键')
        self.rejected(dict(route, input_track=dict(track, reference_speed=None)), '参考速度')
        # 最后一个源样本越界时航点仍合法；几何检查必须也传给时间线编译器。
        track['samples'][-1]['x'] = 25
        self.rejected(route, '边界')
        for field, text in [('recording_gap_before', '缺口'), ('x', '越过')]:
            row = ordinary(); row['waypoints'][-1][field] = True if field != 'x' else 25
            self.rejected(row, text)
        row = ordinary(); row['waypoints'][-1]['landing_seconds'] = 10**400
        self.rejected(row, '范围')
        self.api._meta_task = None
        self.rejected(ordinary(), '配置未就绪')

    def test_http_guard_and_bad_body(self):
        before = self.disk()
        self.assertEqual(self.client.post(URL, json={'route': ordinary()}).status_code, 401)
        self.assertEqual(self.client.post(URL, headers={**HEADERS, 'host':'outside.invalid'}, json={}).status_code, 403)
        self.assertEqual(self.client.post(URL.replace(MID,'unknown'), headers=HEADERS, json={'route': ordinary()}).status_code, 404)
        for body in ({}, {'route': None}, {'route': ordinary(), 'activate': True}, {'route': ordinary(), 'air_speed': 999}):
            self.assertEqual(self.client.post(URL, headers=HEADERS, json=body).status_code, 422)
        self.assertEqual(self.disk(), before)

    @unittest.skipUnless((V21 / 'special_kibo_outputs/patrol_routes.json').is_file(), '可指定 SKIBO_V21_DATA 测实录 104 三种路线')
    def test_v21_actual_three_104_routes(self):
        # 只从本机 v21 提取 JSON，不加载包内代码，不在原目录运行任何服务。
        source = V21 / 'special_kibo_outputs/patrol_routes.json'
        original = source.read_bytes(), source.stat().st_mtime_ns
        self.store.write_bytes(original[0])
        self.map_file.write_bytes((V21 / f'assets/map/{MID}.json').read_bytes())
        routes = json.loads(original[0])['maps'][MID]['routes']
        for rid, mode in [('rec-05843aad51af-all', 'input_track'), ('rec-99a6c519b849-all', 'recorded_path'), ('104', 'waypoint')]:
            route = routes[rid]
            r = self.check(route)
            self.assertTrue(r['valid'], r)
            self.assertEqual((r['mode'], r['departure']), (mode, '简易星脉'))  # 当版地图目录名，不是航点标签。
            if mode == 'input_track':
                self.assertTrue(r['ground_space_confirmed'])
                self.assertEqual(r['first_input']['key'], 'Space')
                self.assertAlmostEqual(r['first_input']['at'], 2.7333222)
                self.assertAlmostEqual(r['first_input']['duration'], 4.9233339)
                self.assertAlmostEqual(r['first_input']['w_overlap'], 4.1476512)
                self.assertAlmostEqual(r['duration'], 70.4592691)
                self.api._override = {AIR: 908}
                self.rejected(route, '速度不同')
                self.api._override.clear()
            else:
                self.assertFalse(r['ground_space_confirmed'])
                self.assertIsNone(r['first_input'])
                self.assertIsNone(r['duration'])
        self.assertEqual((source.read_bytes(), source.stat().st_mtime_ns), original)


if __name__ == '__main__':
    unittest.main()
