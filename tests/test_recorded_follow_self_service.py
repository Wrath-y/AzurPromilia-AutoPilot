"""从已停录制到保存并单次跟飞；只用临时数据和内存设备。"""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from skibo.recording import _Session
from skibo.server.playback import saved_recorded_follow_route
from src.tasks.input_track_policy import RECORDED_DEFAULT
from src.tasks.input_track_replay import Observation, Owner
from src.tasks.recorded_follow import follow, prepare_route, route_digest
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock
from tools.desktop_fixture import snapshot_tree
from tools.frontend_ui_fixture import create_ui_app, seed_ui_fixture


MID = 'island'
ROUTES = f'/api/maps/{MID}/routes'
STORE = 'special_kibo_outputs/patrol_routes.json'
INPUTS = (('W', .625, 5.625), ('Space', 1.25, 2.), ('Ctrl', 3., 3.5), ('S', 5.75, 5.875))
SPEED = 6.  # 仅用于合成世界坐标，不等同于面板速度。


def stopped_recording(world, config):
    session = _Session(MID, '长按空格', world, reference_speed=config['飞行速度(单位)'],
                       units_per_meter=config['米↔单位换算'])
    trace = session.trace
    trace.origin = 0.
    # 先取得稳定空中原点，再连续前进；小幅定位抖动只由常规预览平滑处理。
    for i in range(99):
        t = i / 16
        x = SPEED * max(0., min(t, INPUTS[0][2]) - INPUTS[0][1])
        y = .55 * (-1)**i if 1. <= t < 5.5 else 0.
        trace.frame(t, (x, y), 0., 'airborne')
        trace.keys(t, {key for key, start, end in INPUTS if start <= t < end})
        trace.turns([(t, 0, 6)] if t == 2.5 else [])
    trace.finish(6.25)
    session.done.set()
    return session


class MemoryObserver:
    def __init__(self, clock, device, origin):
        self.clock, self.device = clock, device
        self.x, self.y = origin
        self.frame = 0

    def observe(self):
        self.clock.now = round(self.clock() + .05, 8)
        if 'W' in self.device.held:
            self.x += SPEED * .05
        self.frame += 1
        return Observation(self.clock(), (self.x, self.y), .05, 'air', 0., self.clock(),
                           source='input_track_sift', frame_id=self.frame, token=('memory',))

    def accept(self, fix):
        pass

    def publish(self, fix, elapsed):
        pass


class RecordedFollowSelfServiceTests(unittest.TestCase):
    def test_stopped_recording_default_smooth_save_and_follow(self):
        self.exercise()

    def test_vertical_preview_saved_and_executed_without_rewriting_recording(self):
        self.exercise(edit_vertical=True)

    def exercise(self, *, edit_vertical=False):
        root = Path(self.enterContext(TemporaryDirectory()))
        seed_ui_fixture(root)
        app, runtime = create_ui_app(root, token='check', readonly=False, static_dir=root / 'none')
        self.addCleanup(runtime.shutdown)
        # ASGI 进程内调用，不启用应用 lifespan 或启动监听。
        client = TestClient(app, base_url='http://127.0.0.1', headers={'X-Kibo-Token': 'check'})
        self.addCleanup(client.close)
        api = app.state.api
        world = api._vd().maps[MID]
        config = dict(api._meta_task.config)
        session = stopped_recording(world, config)
        api._recording.session = session
        trace = session.trace
        source = deepcopy((trace.points, trace.intervals, trace.raw_turns))
        before = snapshot_tree(root)
        store = root / STORE
        original_store = json.loads(store.read_bytes())

        def post(url, body):
            response = client.post(url, json=body)
            self.assertEqual(response.status_code, 200, response.text[:500])
            result = response.json()
            self.assertTrue(result['ok'], result)
            return result

        preflight = f'{ROUTES}/recorded-follow-preflight'
        request = {'route_id': trace.route_id}
        draft = {'session_id': trace.id}
        raw = post('/api/recording/draft', dict(draft, smoothing=0))['route']
        smooth = post('/api/recording/draft', draft)['route']
        self.assertEqual(smooth, post('/api/recording/draft', dict(draft, smoothing=50))['route'])
        self.assertEqual(smooth['id'], trace.route_id)
        self.assertNotIn('recorded_edit', smooth)
        self.assertLess(len(smooth['waypoints']), len(raw['waypoints']))
        self.assertEqual(smooth['waypoints'][0]['departure_ref']['kind'], 'teleport')
        track = smooth['input_track']
        self.assertEqual(track, raw['input_track'])
        self.assertEqual(track['issues'], [])
        self.assertEqual(track['samples'], [dict(p, phase='air') for p in source[0]])
        self.assertEqual([(i['key'], i['start'], i['end']) for i in track['intervals']], list(INPUTS))
        self.assertEqual(track['turns'], [dict(t=2.5, dx=0, dy=6, segment=1)])
        self.assertEqual(client.post(preflight, json=request).status_code, 400)
        self.assertEqual(snapshot_tree(root), before)

        expected_actions = INPUTS[1:3]
        if edit_vertical:
            path = f'{ROUTES}/recorded-vertical-preview'
            ctrl = next(a for a in track['intervals'] if a['key'] == 'Ctrl')
            space = next(a for a in track['intervals'] if a['key'] == 'Space')
            invalid = dict(route=smooth, source_id=ctrl['id'], start=1.5, seconds=.60)
            self.assertEqual(client.post(path, json=invalid).status_code, 400)
            self.assertEqual(client.post(path, json=dict(invalid, source_id=space['id'], start=1.25)).status_code, 400)
            self.assertEqual(client.post(path, json=dict(invalid, start='3.25')).status_code, 422)
            edited = post(path, dict(invalid, start=3.25, seconds=.625))['route']
            self.assertEqual(edited['waypoints'], smooth['waypoints'])
            self.assertEqual(edited['input_track'], track)
            reset = post(path, dict(route=edited, source_id=ctrl['id'], start=None, seconds=None))['route']
            self.assertEqual(reset, smooth)
            self.assertEqual(snapshot_tree(root), before)
            post(ROUTES, {'route':smooth})
            old = post(preflight, request)
            stale = {key:old[key] for key in ('mode','map_id','route_id','launch_token')}
            smooth = edited
            expected_actions = INPUTS[1:2]+(('Ctrl',3.25,3.875),)
        post(ROUTES, {'route': smooth})
        if edit_vertical:
            self.assertEqual(client.post('/api/engine/start', json=stale).status_code, 400)
            exported = client.get(f'{ROUTES}/{trace.route_id}/export').json()
            self.assertEqual(exported['schema_version'], 3)
            self.assertEqual(exported['route'], smooth)
            from src.map.patrol_routes import RouteError, parse_route_document
            self.assertEqual(parse_route_document(exported,MID,world), smooth)
            with self.assertRaisesRegex(RouteError,'schema_version 3'):
                parse_route_document(dict(exported,schema_version=2),MID,world)
            broken = deepcopy(smooth)
            broken['recorded_vertical']['source_digest'] = '0'*64
            self.assertEqual(client.post(ROUTES,json={'route':broken}).status_code,400)
        saved_tree = snapshot_tree(root)
        # 保存可生成基线和走廊缓存，但不能改写其他已有文件。
        self.assertEqual({p: saved_tree[p] for p in before if p != STORE},
                         {p: v for p, v in before.items() if p != STORE})
        document = json.loads(store.read_bytes())
        self.assertEqual(document['maps'][MID]['routes'].pop(trace.route_id), smooth)
        self.assertEqual(document, original_store)  # 原线路、激活项和其他地图均不变。

        launch = post(preflight, request)
        body = {key: launch[key] for key in ('mode', 'map_id', 'route_id', 'launch_token')}
        self.assertEqual((body['mode'], body['map_id'], body['route_id']), ('recorded_follow', MID, trace.route_id))
        self.assertFalse(runtime.snapshot()['running'])
        start = '/api/engine/start'
        snapshot = post(start, body)['snapshot']
        self.assertTrue(snapshot['running'])
        self.assertIn('不会执行所选航线', snapshot['info']['演示说明'])
        duplicate = client.post(start, json=body)
        self.assertEqual(duplicate.status_code, 400, duplicate.text)
        self.assertIn('已用过', duplicate.json()['error'])
        runtime.stop()

        stored = saved_recorded_follow_route(world, store, trace.route_id)
        self.assertEqual(stored, smooth)
        self.assertEqual(launch['route_fingerprint'], route_digest(stored))
        plan = prepare_route(stored, world, config)
        self.assertTrue(any(xy != (p['x'], p['y']) for xy, p in zip(plan.geometry, plan.timeline.samples)))
        clock, device = Clock(), MemoryIO()
        observer = MemoryObserver(clock, device, plan.geometry[0])
        owner = Owner(device, lambda: True, 30., clock=clock, policy=RECORDED_DEFAULT)
        first = Observation(clock(), plan.geometry[0], .05, 'air', 0., clock(),
                            source='input_track_sift', frame_id=0, token=('memory',))
        report = {}
        result = follow(plan, owner, observer, first, units=config['米↔单位换算'], report=report,
                        clock=clock, wait=clock.wait, watch=False)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual([e for e in device.events if e[0] != 'turn'], [
            ('down', 'W'), ('down', 'Space'), ('up', 'Space'), ('down', 'Ctrl'), ('up', 'Ctrl'),
            ('up', 'W'), ('down', 'S'), ('up', 'S'),
        ])
        self.assertTrue(report['brake_confirmed'])
        self.assertFalse(report['raw_mouse_replayed'])
        self.assertNotIn(('turn', (0, 6)), device.events)
        for action, (key, start_at, end_at) in zip(report['vertical_actions'], expected_actions, strict=True):
            self.assertEqual(action['key'], key)
            self.assertAlmostEqual(action['source_at'], start_at-plan.timeline.source_start)
            self.assertTrue(action['released'])
            self.assertAlmostEqual(action['held_seconds'], end_at - start_at, delta=.05)
        if edit_vertical:
            original_ctrl = next(e for e in plan.timeline.edges if e.kind=='down' and e.value=='Ctrl')
            self.assertAlmostEqual(original_ctrl.at, 3.-plan.timeline.source_start)
            self.assertAlmostEqual(original_ctrl.until-original_ctrl.at, .5)
            edited_report = report['vertical_actions'][1]
            self.assertTrue(edited_report['recorded_vertical_edited'])
            self.assertEqual((edited_report['original_track_at'],edited_report['trigger_track_at']),(3.,3.25))
        self.assertFalse(device.held)
        self.assertFalse(owner.held)
        self.assertEqual((trace.points, trace.intervals, trace.raw_turns), source)
        self.assertEqual(snapshot_tree(root), saved_tree)
