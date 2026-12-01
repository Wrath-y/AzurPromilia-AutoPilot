"""整场预览与旧分段请求的约束；测试期间不构造观测器或连接输入。"""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from pydantic import ValidationError

from skibo.recording import RecordingService
from skibo.recording_observer import RecordingError
from skibo.server.app import RecordingDraftBody
from src.map.patrol_routes import RouteError, validate_route


class PreviewContractTests(unittest.TestCase):
    def setUp(self):
        self.service = RecordingService(object())
        self.trace = Mock(id='session')
        self.trace.full_draft.side_effect = lambda world, smoothing: dict(strength=smoothing)
        self.session = SimpleNamespace(trace=self.trace, world=object(), done=threading.Event(),
                                       previews={}, preview_lock=threading.Lock())
        self.service.session = self.session

    def test_full_recording_default_is_cached_and_old_segment_remains_explicit(self):
        with self.assertRaises(RecordingError):
            self.service.draft('session')
        self.session.done.set()
        for value in (None, 0, 100, 50):
            self.assertEqual(self.service.draft('session', smoothing=value), dict(strength=50 if value is None else value))
        self.assertEqual(self.trace.full_draft.call_count, 3)
        self.service.draft('session', 2)
        self.trace.draft.assert_called_once_with(2, self.session.world)
        for i in range(10):
            self.service.draft('session', smoothing=i)
        self.assertLessEqual(len(self.session.previews), 4)

    def test_stale_session_rejected_after_slow_preview(self):
        self.session.done.set()
        def replace_session(*args, **kw):
            self.service.session = None
            return dict(ok=True)
        self.trace.full_draft.side_effect = replace_session
        with self.assertRaises(RecordingError):
            self.service.draft('session', smoothing=85)

    def test_typed_smoothing_and_segment_are_mutually_exclusive(self):
        for args in (dict(smoothing=True), dict(smoothing=101), dict(smoothing=-1), dict(smoothing=.5),
                     dict(smoothing='50'), dict(smoothing=0, segment=1), dict(segment=0)):
            with self.subTest(args=args), self.assertRaises(ValidationError):
                RecordingDraftBody(session_id='s', **args)

    def test_thousand_point_three_segment_http_preview_then_save_and_reopen(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from fastapi.testclient import TestClient
        from skibo.recording import _Session
        from tools.frontend_ui_fixture import create_ui_app, seed_ui_fixture
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_ui_fixture(root)
            app, runtime = create_ui_app(root, token='check', readonly=False, static_dir=root/'none')
            self.addCleanup(runtime.shutdown)
            with TestClient(app, base_url='http://127.0.0.1') as client:
                api = app.state.api
                session = _Session('forest', '长按空格', api._vd().maps['forest'])
                tr = session.trace
                tr.points = [dict(x=-210+i*.25, y=.55*(-1)**i, t=i*.10, segment=1+i//400,
                                  heading=0.) for i in range(1200)]
                tr.phases = {s:[((s-1)*40.,'airborne')] for s in (1,2,3)}
                tr.intervals = [(2, ('Space',), 51., 51.5, True), (2, ('Ctrl',), 51.5, 52.5, True),
                                (3, ('Shift','D'), 103., 104.25, True)]
                tr.finish(tr.origin+120.); session.done.set()
                api._recording.session = session
                hdr = {'X-Kibo-Token':'check'}
                store = root/'special_kibo_outputs/patrol_routes.json'
                untouched = store.read_bytes()
                def preview(strength):
                    response = client.post('/api/recording/draft', headers=hdr,
                                           json=dict(session_id=tr.id, smoothing=strength))
                    self.assertEqual(response.status_code, 200, response.text[:400])
                    return response.json()
                result = preview(50)
                self.assertEqual(result['stats']['samples'], 1200)
                self.assertEqual(len(result['gap_edges']), 2)
                self.assertLess(result['stats']['waypoints'], 40)
                points = result['route']['waypoints']
                self.assertEqual(len(points), result['stats']['waypoints'])
                self.assertFalse(any(p['altitude_seconds'] or p.get('sprint_intervals') for p in points))
                track = result['route']['input_track']
                self.assertEqual([(a['key'], a['end']-a['start']) for a in track['intervals']],
                                 [('Space', .5), ('Ctrl', 1.), ('Shift', 1.25)])
                preview(80)
                self.assertEqual(preview(50), result)
                self.assertEqual(store.read_bytes(), untouched)
                url = '/api/maps/forest/routes'
                self.assertTrue(client.post(url, headers=hdr, json={'route':result['route']}).json()['ok'])
                again = client.get(url+'/'+result['route']['id']+'/export').json()['route']
                self.assertEqual(again, result['route'])

    def test_shift_metadata_validation_and_empty_legacy_equivalence(self):
        route = dict(id='r', waypoints=[dict(id='a', x=0, y=0), dict(id='b', x=10, y=10)])
        old = validate_route(route).to_dict()
        pt = route['waypoints'][0]
        pt['sprint_intervals'] = []
        self.assertEqual(validate_route(route).to_dict(), old)
        good = dict(offset_seconds=0., duration_seconds=.1, keys=['W', 'D'])
        for bad in (None, {}, [None], [good | {'offset_seconds': True}], [good | {'offset_seconds': -1}],
                    [good | {'duration_seconds': 0}], [good | {'keys':['Shift']}], [good | {'keys':['W','W']}],
                    [good | {'duration_seconds': float('nan')}], [good | {'keys':[{}]}], [good]*4097):
            pt['sprint_intervals'] = bad
            with self.assertRaises(RouteError) as error:
                validate_route(route)
            self.assertEqual(error.exception.issues[0]['waypoint_id'], 'a')
        pt['sprint_intervals'] = [good]
        self.assertEqual(validate_route(route).to_dict()['waypoints'][0]['sprint_intervals'], [good])
