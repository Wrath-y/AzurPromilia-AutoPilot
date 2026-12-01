"""上一轮终态投影：仅临时合成报告，不加载游戏、不写真实用户目录。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from skibo.server.app import create_app
from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from viewer.data import ViewerData
from viewer.result import project_result


class PatrolLastResultTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write('assets/map/alpha.json', {'name': '合成地图', 'world_size': [100, 100],
                   'boundary': [[-50, -50], [50, -50], [50, 50], [-50, 50]]})
        self.viewer = ViewerData(self.root, create_baseline=False)

    def write(self, path, data):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data), encoding='utf-8')
        return target

    def seed(self, rid='done', **updates):
        return self.write(f'checkpoints/short_full_patrol/{rid}/summary.json', {
            'map_id': 'alpha', 'status': 'full map configured routes complete',
            'finalized': True, 'finished_at': '2026-11-04T12:00:00+00:00',
            'elapsed_seconds': 35, 'route_source': {'kind': 'full_map', 'route_ids': ['201']}, **updates})

    def result(self):
        return self.viewer.last_result('alpha')['result']

    def bytes(self):
        return {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}

    def test_success_and_finished_time_not_file_modification_order(self):
        self.seed('new', finished_at='2026-11-04T13:00:00+00:00')
        older = self.seed('old')
        os.utime(older, (2_000_000_000, 2_000_000_000))
        result = self.result()
        self.assertEqual((result['run_id'], result['outcome'], result['route_ids']), ('new', 'success', ['201']))
        self.assertEqual(result['elapsed_seconds'], 35)
        self.assertNotIn('_order', result)

    def test_failure_skipped_route_skipped_waypoint_and_bounded_never_green(self):
        for updates, expected in [
            ({'status': 'NavigationError: 201 无法定位'}, 'failure'),
            ({'status': 'failed'}, 'failure'),
            ({'skipped_routes': [{'route_id': '206', 'reason': '不可达'}]}, 'failure'),
            ({'skipped': [{'reason': '缺失航点'}]}, 'failure'),
            ({'routes_completed': [{'route_id': '201', 'status': 'complete',
                                    'passed': [{'kind': 'skipped', 'reason': '必达点失败'}]}]}, 'failure'),
            ({'routes_completed': [{'route_id': '206', 'status': 'bounded pulse budget reached'}]}, 'bounded'),
            ({'routes_completed': [{'route_id': '206', 'status': 'stuck; cannot recover'}]}, 'failure'),
            ({'status': 'bounded ordered route complete'}, 'bounded'),
            ({'status': 'NavigationError: 巡航总时长预算用尽'}, 'bounded'),
            ({'status': 'stopped'}, 'stopped'),
            ({'status': 'NavigationError: 巡航已暂停/停止；重新开始即可继续今天未完成的点位'}, 'stopped'),
            ({'status': 'new unrecognized terminal'}, 'unknown'),
        ]:
            with self.subTest(updates=updates):
                self.seed(**updates)
                self.assertEqual(self.result()['outcome'], expected)

    def test_recorded_follow_terminal_reason_and_empty_waypoint_receipts(self):
        source = dict(kind='recorded_follow', route_ids=['recorded'])
        follow = dict(route_id='recorded', mode='recorded_follow', status='complete', progress_m=60.)
        self.seed(route_source=source, routes_completed=[dict(route_id='recorded', status='complete', passed=[])],
                  input_track_runs=[follow])
        self.assertEqual(self.result()['outcome'], 'success')
        self.seed(route_source=source, status='ReplayDenied: 跟飞已停止',
                  input_track_runs=[dict(follow, status='rejected', reason='缺少新鲜位置', release_error='Ctrl')])
        result = self.result()
        self.assertEqual(result['outcome'], 'failure')
        self.assertEqual(result['status'], 'ReplayDenied: 跟飞已停止')
        self.assertIn('缺少新鲜位置', result['reason'])
        self.assertIn('松键未确认: Ctrl', result['reason'])

    def test_setup_running_paused_and_incomplete_marker_do_not_replace(self):
        self.seed()
        for status in ('setup', 'running', 'paused', 'complete', 'route 0 done: complete'):
            self.seed('current', status=status, finalized=False, finished_at=None)
            self.assertEqual(self.result()['run_id'], 'done')
        self.seed('current', status='running', finalized=True, finished_at=None)
        self.assertEqual(self.result()['run_id'], 'done')

    def test_legacy_only_exact_terminal_and_no_fabricated_finish(self):
        for status, expected in [('complete', 'unknown'), ('stopped', 'stopped'),
                                 ('bounded ordered route complete', 'bounded'),
                                 ('NavigationError: failure', 'failure')]:
            value = project_result({'status': status}, run_id='old', map_id='alpha', map_name='合成地图',
                                   modified=1, route_ids=[])
            self.assertEqual(value['outcome'], expected)
            self.assertTrue(value['legacy'])
            self.assertIsNone(value['finished_at'])
        for status in ('setup', 'paused', 'route 0 done: complete', 'unrecognized', ''):
            self.assertIsNone(project_result({'status': status}, run_id='x', map_id='alpha',
                                            map_name='合成地图', modified=1, route_ids=[]))

    def test_archive_has_no_effect_and_reopen_reads_same_report(self):
        self.seed()
        before = self.result()
        self.viewer.archive_runs('alpha', 'archive', ['done'])
        self.assertEqual(self.viewer.report_index('alpha')['runs'], [])
        self.assertEqual(self.result(), before)
        self.assertEqual(ViewerData(self.root, create_baseline=False).last_result('alpha')['result'], before)

    def test_api_readonly_zero_writes_and_mock_not_fabricated(self):
        runtime = MockRuntime()
        api = Api(runtime, self.root, readonly=True)
        before = self.bytes()
        self.assertIsNone(api.last_result('alpha')['result'])
        self.assertEqual(before, self.bytes())
        self.seed()
        before = self.bytes()
        app = create_app(runtime, self.root, token='test', readonly=True)
        with TestClient(app, base_url='http://127.0.0.1') as client, patch.object(ViewerData, 'state', side_effect=AssertionError('full viewer read')):
            for _ in range(2):
                response = client.get('/api/maps/alpha/last-result', headers={'X-Kibo-Token': 'test'})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers['cache-control'], 'no-store')
                self.assertEqual(response.json()['result']['outcome'], 'success')
        self.assertEqual(before, self.bytes())
        self.assertEqual(list(self.root.rglob('*.tmp')), [])

    def test_cache_reuses_parsed_report_and_tracks_atomic_change(self):
        self.seed()
        self.result()
        parses = self.viewer.json_cache.info()['parses']
        self.result()
        self.assertEqual(self.viewer.json_cache.info()['parses'], parses)
        self.seed(status='NavigationError: failure')
        self.assertEqual(self.result()['outcome'], 'failure')


if __name__ == '__main__':
    unittest.main()
