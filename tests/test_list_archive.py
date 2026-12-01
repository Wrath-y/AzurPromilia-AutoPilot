"""清空仅修改索引；双地图与所有证据均来自临时合成数据。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from skibo.server.app import create_app
from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from src.core.file_util import atomic_write_json
from viewer.data import ViewerData


class ListArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for mid in ('alpha', 'beta'):
            self.write(f'assets/map/{mid}.json', {'name': mid, 'world_size': [4096, 4096],
                       'boundary': [[-2000, -2000], [2000, -2000], [2000, 2000], [-2000, 2000]]})
            self.seed(mid, mid)
        self.write('special_kibo_outputs/daily_patrol.json', {'days': {}})
        self.write('configs/SpecialKiboScanTask.json', {'米↔单位换算': 1})
        self.viewer = ViewerData(self.root, create_baseline=False)
        self.runtime = MockRuntime()
        self.api = Api(self.runtime, self.root, readonly=False)
        self.api._viewer = self.viewer

    def write(self, name, data):
        path = self.root / name
        atomic_write_json(path, data)
        return path

    def seed(self, rid, mid):
        base = f'checkpoints/short_full_patrol/{rid}'
        self.write(base + '/summary.json', {'map_id': mid, 'status': 'stopped',
                   'trajectory': [{'kind': 'verified', 'x': 1, 'y': 2}]})
        self.write(base + '/special_icons/sightings.json', {'map_id': mid, 'sightings': [
            {'id': 'special', 'first_seen': 1, 'last_seen': 2}]})
        self.write(base + '/eggs.json', {'map_id': mid, 'eggs': [
            {'id': 'egg', 'first_seen': 1, 'last_seen': 2}]})
        screenshot = self.root / base / 'evidence.png'
        screenshot.write_bytes(b'synthetic image bytes')

    def bytes(self):
        return {p.relative_to(self.root).as_posix(): p.read_bytes()
                for p in self.root.rglob('*') if p.is_file()}

    def test_archive_restore_preserves_every_original_byte_and_discovery(self):
        before = self.bytes()
        response = self.api.archive_runs('alpha', 'archive', ['alpha', 'alpha'])
        self.assertTrue(response['ok'])
        self.assertEqual(response['changed'], 1)
        self.assertEqual(self.viewer.state('alpha')['runs'], [])
        self.assertEqual(self.viewer.state('alpha')['trajectory'], [])
        self.assertEqual(self.viewer.state('alpha', 'alpha')['run_id'], 'alpha')
        self.assertTrue(self.viewer.state('alpha', 'alpha')['run_archived'])
        self.assertEqual(len(self.viewer.state('beta')['runs']), 1)
        self.assertEqual(self.viewer.all_sightings('alpha')['active_count'], 1)
        self.assertEqual(self.viewer.all_eggs('alpha')['active_count'], 1)
        reopened = ViewerData(self.root, create_baseline=False)
        self.assertEqual(len(reopened.report_index('alpha')['archived_runs']), 1)
        self.assertEqual(self.api.archive_runs('alpha', 'restore', ['alpha'])['changed'], 1)
        self.assertEqual(self.viewer.state('alpha')['run_id'], 'alpha')
        for name, raw in before.items():
            self.assertEqual((self.root / name).read_bytes(), raw, name)
        self.assertEqual(set(self.bytes()) - set(before), {'special_kibo_outputs/viewer_archives.json'})

    def test_full_preview_over_200_and_new_reports_not_swallowed(self):
        for i in range(205):
            self.write(f'checkpoints/short_full_patrol/a{i}/summary.json', {'map_id': 'alpha'})
        preview = self.api.report_index('alpha')
        ids = [r['id'] for r in preview['runs']]
        self.assertEqual(len(ids), 206)
        self.seed('new', 'alpha')
        self.assertEqual(self.api.archive_runs('alpha', 'archive', ids)['changed'], 206)
        self.assertEqual([r['id'] for r in self.viewer.state('alpha')['runs']], ['new'])
        self.assertEqual(self.viewer.state('alpha', 'a0')['run_id'], 'a0')
        self.assertEqual(self.viewer.state('beta')['run_id'], 'beta')

    def test_explicit_ids_only_and_cross_map_rejected_without_writes(self):
        before = self.bytes()
        for ids in (None, [], ['beta'], ['../beta'], ['missing'], ['alpha', 'beta']):
            for action in ('archive', 'restore'):
                self.assertFalse(self.api.archive_runs('alpha', action, ids)['ok'])
        self.assertEqual(before, self.bytes())
        self.assertFalse(self.api.archive_runs('missing', 'archive', ['alpha'])['ok'])

    def test_readonly_and_active_and_failed_snapshot_zero_writes(self):
        before = self.bytes()
        for readonly, state in [(True, {}), (False, {'enabled': True}),
                                (False, {'running': True}), (False, {'paused': True}),
                                (False, None), (False, {})]:
            self.api.readonly = readonly
            snapshot = {'enabled': False, 'running': False, 'paused': False} | (state or {})
            if state == {} and not readonly:
                snapshot = {}
            context = patch.object(self.runtime, 'snapshot', side_effect=OSError('failed')) if state is None else \
                patch.object(self.runtime, 'snapshot', return_value=snapshot)
            with context:
                self.assertFalse(self.api.archive_runs('alpha', 'archive', ['alpha'])['ok'])
                self.assertFalse(self.api.dismiss('alpha', 'sightings', 'dismiss', ['alpha:0:special'])['ok'])
            self.assertEqual(before, self.bytes())

    def test_archive_failure_rolls_back_memory_and_disk_then_retry(self):
        before = self.bytes()
        with patch('viewer.archive.atomic_write_json', side_effect=OSError('disk full')):
            result = self.api.archive_runs('alpha', 'archive', ['alpha'])
        self.assertFalse(result['ok'])
        self.assertIn('disk full', result['error'])
        self.assertEqual(before, self.bytes())
        self.assertEqual(self.viewer.report_index('alpha')['archived_runs'], [])
        self.assertTrue(self.api.archive_runs('alpha', 'archive', ['alpha'])['ok'])
        hidden = self.bytes()
        with patch('viewer.archive.atomic_write_json', side_effect=OSError('disk full')):
            self.assertFalse(self.api.archive_runs('alpha', 'restore', ['alpha'])['ok'])
        self.assertEqual(hidden, self.bytes())
        self.assertEqual(len(self.viewer.report_index('alpha')['archived_runs']), 1)
        self.assertTrue(self.api.archive_runs('alpha', 'restore', ['alpha'])['ok'])

    def test_dismiss_kinds_independent_exact_counts_and_failed_second_request(self):
        before = self.bytes()
        sight = self.viewer.all_sightings('alpha')['sightings'][0]['ref']
        egg = self.viewer.all_eggs('alpha')['records'][0]['ref']
        self.assertEqual(self.api.dismiss('alpha', 'sightings', 'dismiss', [sight, sight])['changed'], 1)
        self.assertEqual(self.api.dismiss('alpha', 'sightings', 'dismiss', [sight])['changed'], 0)
        self.assertEqual(self.viewer.all_eggs('alpha')['active_count'], 1)
        with patch('viewer.data.atomic_write_json', side_effect=OSError('disk full')):
            self.assertFalse(self.api.dismiss('alpha', 'eggs', 'dismiss', [egg])['ok'])
        self.assertEqual(self.viewer.all_eggs('alpha')['active_count'], 1)
        self.assertEqual(self.viewer.all_sightings('alpha')['active_count'], 0)
        self.assertEqual(self.viewer.all_sightings('beta')['active_count'], 1)
        self.assertEqual(self.api.dismiss('alpha', 'sightings', 'restore', [sight])['changed'], 1)
        self.assertEqual(self.viewer.all_sightings('alpha')['active_count'], 1)
        for name, raw in before.items():
            self.assertEqual((self.root / name).read_bytes(), raw)
        self.assertEqual(set(self.bytes()) - set(before), {'special_kibo_outputs/viewer_dismissals.json'})

    def test_archive_concurrent_instances_keep_both_maps(self):
        other = ViewerData(self.root, create_baseline=False)
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(v.archive_runs, mid, 'archive', [mid])
                    for v, mid in [(self.viewer, 'alpha'), (other, 'beta')]]
            self.assertEqual([j.result()['changed'] for j in jobs], [1, 1])
        self.assertEqual(len(self.viewer.report_index('alpha')['archived_runs']), 1)
        self.assertEqual(len(self.viewer.report_index('beta')['archived_runs']), 1)

    def test_real_atomic_replace_failure_leaves_index_and_no_temp_files(self):
        self.assertTrue(self.api.archive_runs('alpha', 'archive', ['alpha'])['ok'])
        before = self.bytes()
        with patch('src.core.file_util.os.replace', side_effect=OSError('replace denied')):
            self.assertFalse(self.api.archive_runs('alpha', 'restore', ['alpha'])['ok'])
        self.assertEqual(before, self.bytes())
        self.assertEqual(list(self.root.rglob('*.tmp')), [])
        self.assertEqual(len(self.viewer.report_index('alpha')['archived_runs']), 1)

    def test_index_path_link_or_junction_rejected(self):
        # 跨平台合成目录链接探测结果，不在测试环境要求创建Windows链接权限。
        original = Path.is_symlink
        def linked(path):
            return path == self.root / 'special_kibo_outputs' or original(path)
        before = self.bytes()
        with patch.object(Path, 'is_symlink', linked):
            self.assertFalse(self.api.archive_runs('alpha', 'archive', ['alpha'])['ok'])
            self.assertFalse(self.api.dismiss('alpha', 'sightings', 'dismiss', ['alpha:0:special'])['ok'])
        self.assertEqual(before, self.bytes())

    def test_bad_index_not_overwritten(self):
        path = self.root / 'special_kibo_outputs/viewer_archives.json'
        path.write_text('{broken', encoding='utf-8')
        before = self.bytes()
        self.assertFalse(self.api.archive_runs('alpha', 'archive', ['alpha'])['ok'])
        self.assertEqual(before, self.bytes())

    def test_http_token_host_validation_and_archived_explicit_read(self):
        app = create_app(self.runtime, self.root, token='test', readonly=False)
        app.state.api._viewer = self.viewer
        client = TestClient(app, base_url='http://127.0.0.1')
        url = '/api/maps/alpha/reports/archive'
        body = {'action': 'archive', 'ids': ['alpha']}
        self.assertEqual(client.post(url, json=body).status_code, 401)
        headers = {'X-Kibo-Token': 'test'}
        self.assertEqual(client.post(url, json=body, headers=headers | {'host': 'evil.local'}).status_code, 403)
        self.assertEqual(client.post(url, json={'action': 'archive'}, headers=headers).status_code, 422)
        self.assertEqual(client.get('/api/maps/alpha/reports').json()['runs'][0]['id'], 'alpha')
        self.assertTrue(client.post(url, json=body, headers=headers).json()['ok'])
        self.assertEqual(client.get('/api/maps/alpha/viewer').json()['state']['runs'], [])
        explicit = client.get('/api/maps/alpha/viewer?run=alpha').json()['state']
        self.assertTrue(explicit['run_archived'])
        self.assertEqual(explicit['trajectory'][0]['x'], 1)
        self.assertFalse(client.get('/api/maps/beta/viewer?run=alpha').json()['ok'])


if __name__ == '__main__':
    unittest.main()
