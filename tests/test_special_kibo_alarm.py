"""临时数据根与假播放器：不启动应用、游戏或真实声音输出。"""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.parse import quote

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.special_kibo_alarm import AlarmError, ConfirmedSightingGate, SpecialKiboAlarm, validate_mp3
from src.map.discovery_journal import DiscoverySnapshot
from tests.test_site_binding_viewer import binding_record
from viewer.data import ViewerData, kibo_cycle_start

# 两帧的结构夹具，不交给系统播放。实际 dudu 文件另外核对。
MP3 = (bytes.fromhex('ff fb 90 64') + bytes(413)) * 2
STATE = {'running': True, 'enabled': True}
NOW = 1_800_000_000.


class SpecialKiboAlarmTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.runtime = SimpleNamespace(simulate=True, snapshot=Mock(return_value={}))
        self.u = '/api/special-kibo-alarm'
        self.headers = {'X-Kibo-Token': 'dev'}

    def make_app(self, *, readonly=False):
        app = create_app(self.runtime, self.root, token='dev', readonly=readonly)
        self.addCleanup(app.state.api.special_kibo_alarm.close)
        return app

    def test_default_opt_in_custom_and_reopen_through_http(self):
        client = TestClient(self.make_app(), base_url='http://127.0.0.1')
        self.assertEqual(client.get(self.u).status_code, 401)
        self.assertFalse(client.get(self.u, headers=self.headers).json()['enabled'])
        self.assertEqual(list(self.root.iterdir()), [])
        saved = client.post(self.u, headers=self.headers, json={'enabled': True}).json()
        self.assertTrue(saved['enabled'])
        h = {**self.headers, 'X-Alarm-Filename': quote('自选提醒.MP3')}
        custom = client.post(self.u + '/sound', headers=h, content=MP3).json()
        self.assertEqual(custom['filename'], '自选提醒.MP3')
        self.assertTrue(custom['enabled'])
        restarted = TestClient(self.make_app(), base_url='http://127.0.0.1')
        self.assertEqual(restarted.get(self.u, headers=self.headers).json(), custom)
        default = restarted.delete(self.u + '/sound', headers=self.headers).json()
        self.assertTrue(default['enabled'])
        self.assertIsNone(default['filename'])
        self.assertEqual(default['default_name'], 'dudu.mp3')

    def test_invalid_busy_and_readonly_never_replace_settings(self):
        client = TestClient(self.make_app(), base_url='http://localhost')
        self.assertTrue(client.post(self.u, headers=self.headers, json={'enabled': True}).json()['ok'])
        path = self.root / 'config/special_kibo_alarm.json'
        before = path.read_bytes()
        for name, clip in (('bad.mp3', b'fake sound'), ('../../dudu.mp3', MP3), ('bad.wav', MP3)):
            with self.subTest(name=name):
                response = client.post(self.u + '/sound', headers={**self.headers, 'X-Alarm-Filename': quote(name)}, content=clip)
                self.assertFalse(response.json()['ok'])
                self.assertEqual(path.read_bytes(), before)
        invalid_bool = client.post(self.u, headers=self.headers, json={'enabled': 'false'})
        self.assertEqual(invalid_bool.status_code, 422)
        self.runtime.snapshot.return_value = STATE
        self.assertFalse(client.post(self.u, headers=self.headers, json={'enabled': False}).json()['ok'])
        readonly = TestClient(self.make_app(readonly=True), base_url='http://localhost')
        self.assertFalse(readonly.delete(self.u + '/sound', headers=self.headers).json()['ok'])
        self.assertEqual(path.read_bytes(), before)

    def test_restart_plays_owned_clip_and_close_blocks_queue(self):
        clock = Mock(return_value=NOW)
        complete = threading.Event()
        played = []
        def player(path):
            played.append(path.read_bytes())
            complete.set()
        store = SpecialKiboAlarm(self.root, self.root, clock=clock, player=player)
        self.addCleanup(store.close)
        self.assertIsNone(store.armed_at())
        store.set_enabled(True)
        store.set_sound('test.mp3', MP3)
        reopened = SpecialKiboAlarm(self.root, self.root, clock=clock, player=player)
        self.addCleanup(reopened.close)
        with patch('skibo.special_kibo_alarm.sys.platform', 'win32'):
            reopened.notify(reopened.armed_at())
            self.assertTrue(complete.wait(2.))
            reopened.close()
            reopened.notify(NOW)
        self.assertEqual(played, [MP3])

    def fixture(self, record):
        viewer = ViewerData(self.root, create_baseline=False)
        viewer.maps['fixture'] = SimpleNamespace(name='fixture')
        viewer._map_names['fixture'] = ('fixture',)
        snapshot = DiscoverySnapshot(run_id='run', route_id='route', map_id='fixture', published_at=NOW+2,
            sightings_path=str(self.root/'checkpoints/short_full_patrol/run/special_icons/sightings.json'),
            eggs_path=None, sightings=((0, json.dumps(record).encode()),), eggs=(), sightings_total=1,
            eggs_total=0, units_per_meter=1., record_limit=256, kind_byte_limit=2*1024*1024)
        return viewer, snapshot

    def test_actual_viewer_and_real_owner_promote_once_simulate_does_not(self):
        record = binding_record(label='special', run='run', route='route', time=NOW+1)
        viewer, snapshot = self.fixture(record)
        app = self.make_app()
        api = app.state.api
        api._viewer = viewer
        api.special_kibo_alarm = Mock(armed_at=Mock(return_value=NOW))
        self.runtime.task = SimpleNamespace(enabled=True, _first_report={}, _first_out=Path('run'),
            _patrol_active_route_id='route', _discoveries=SimpleNamespace(map_id='fixture'))
        current = self.runtime.task._discoveries
        current.live_snapshot = replace(snapshot, sightings=((0, json.dumps(dict(record, suspected=True)).encode()),))
        with patch('skibo.server.api.time.time', return_value=NOW+3):
            api.poll_special_kibo_alarm(STATE)
            api.special_kibo_alarm.notify.assert_not_called()
            self.runtime.simulate = False   # 当前任务只有无 IO 的合成 owner。
            api.poll_special_kibo_alarm(STATE)
            api.special_kibo_alarm.notify.assert_not_called()
            current.live_snapshot = snapshot
            api.poll_special_kibo_alarm(STATE)
            api.special_kibo_alarm.notify.assert_called_once_with(NOW)
            current.live_snapshot = replace(snapshot, published_at=NOW+2.5)
            api.poll_special_kibo_alarm(STATE)
            api.special_kibo_alarm.notify.assert_called_once()
        self.assertFalse(Path(snapshot.sightings_path).exists())

    def test_confirmed_only_no_history_weak_egg_unknown_or_second_member_notification(self):
        record = binding_record(label='special', run='run', route='route', time=NOW+1)
        viewer, snapshot = self.fixture(record)
        payload = viewer.all_sightings('fixture', snapshot=snapshot)
        self.assertEqual(len(payload['groups']), 1)
        self.assertTrue(payload['groups'][0]['position_allowed'])
        cycle = kibo_cycle_start(NOW)
        for overrides in ({'suspected': True}, {'boss_suspect': {'id': 'boss'}},
                          {'position_allowed': False}, {'classification': 'egg'},
                          {'classification': 'unknown_flashing'}, {'cycle_start': cycle-86400}):
            with self.subTest(overrides=overrides):
                group = dict(payload['groups'][0], **overrides)
                self.assertFalse(ConfirmedSightingGate().receive(snapshot, dict(payload, groups=[group]), {},
                    cycle=cycle, armed_at=NOW))
        group = payload['groups'][0]
        reviews = {f"sightings:{group['group_id']}": {'status': 'captured'}}
        self.assertFalse(ConfirmedSightingGate().receive(snapshot, payload, reviews, cycle=cycle, armed_at=NOW))
        self.assertFalse(ConfirmedSightingGate().receive(snapshot, payload, {}, cycle=cycle, armed_at=NOW+1.1))
        archived = [dict(payload['sightings'][0], source_provenance={'storage': 'disk'})]
        self.assertFalse(ConfirmedSightingGate().receive(snapshot, dict(payload, sightings=archived), {},
            cycle=cycle, armed_at=NOW))
        gate = ConfirmedSightingGate()
        self.assertTrue(gate.receive(snapshot, payload, {}, cycle=cycle, armed_at=NOW))
        self.assertFalse(gate.receive(snapshot, dict(payload, groups=[dict(group, group_id='new representative')]), {},
            cycle=cycle, armed_at=NOW))

    def test_reject_non_mp3_structure(self):
        validate_mp3('valid.mp3', MP3)
        with self.assertRaises(AlarmError):
            validate_mp3('invalid.mp3', MP3[:25])


if __name__ == '__main__':
    unittest.main()
