"""P1只读试验发现与图片边界；全部使用合成临时目录，不启动服务/推理/游戏。"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from viewer.cache import JsonFileCache
from viewer.data import ViewerData
from viewer.trial_discoveries import (
    MAX_IMAGE_BYTES, MAX_IMAGE_HEADER, _image_dimensions, evidence_image, image_descriptor, trial_discoveries,
)


def png_header(width=220, height=220):
    return b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + struct.pack('>II', width, height) + b'\x08\x02\x00\x00\x00' + b'\x00' * 4


def jpeg_header(width=1920, height=1080):
    return b'\xff\xd8\xff\xc0\x00\x0b\x08' + struct.pack('>HH', height, width) + b'\x01\x01\x11\x00\xff\xd9'


PNG = png_header()
TOKEN = 'trial-discoveries-test-token'
HEADERS = {'X-Kibo-Token': TOKEN}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def event(frame, track=1, **changes):
    row = {'event': 'comparison', 'frame_id': f'run:{frame}', 'observation_time': 1000 + frame,
           'route_id': '202', 'epoch': 1, 'status': 'complete',
           'candidates': [{'track_id': track, 'accepted': True, 'temporal_status': 'confirmed',
                           'score': .98, 'bbox': [40, 20, 20, 20], 'provider_secret': '/private/path'}]}
    row.update(changes)
    return row


class TrialDiscoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='kibo-trial-discoveries-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / 'checkpoints/short_full_patrol'
        self.cache = JsonFileCache()

    def seed(self, events, run='run-a', report=None):
        directory = self.base / run
        write_json(directory / 'summary.json', report if report is not None else {'map_id': 'island'})
        write_json(directory / 'perception_trial/summary.json', {
            'mode': 'shadow', 'status': 'closed', 'events': events,
            'provider': {'events': ['private'] * 5}, 'private_path': str(self.root),
        })
        return directory

    def read(self, mid='island'):
        return trial_discoveries(self.root, self.cache, mid, (mid,))

    def tracks(self, mid='island'):
        return [track for run in self.read(mid)['runs'] for track in run['tracks']]

    def image(self, descriptor, kind='trial', run='run-a', mid='island'):
        return evidence_image(self.root, self.cache, mid, (mid,), run, kind, descriptor['id'])

    def test_historical_counts_whitelist_and_no_world_position(self):
        rows = [event(385), event(388), event(442, 6, epoch=37), event(444, 6, epoch=37),
                event(449, 6, epoch=37), event(451, 6, epoch=37)]
        for index in (0, 2):
            rows[index]['candidates'][0]['temporal_status'] = 'pending'
        self.seed(rows)
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        tracks = {track['track_id']: track for track in self.tracks()}
        self.assertEqual((tracks[1]['confirmed_count'], tracks[1]['observation_count']), (1, 2))
        self.assertEqual((tracks[6]['confirmed_count'], tracks[6]['observation_count']), (3, 4))
        for track in tracks.values():
            self.assertIsNone(track['position'])
            self.assertFalse(track['human_verified'])
            self.assertFalse(track['score_calibrated'])
        text = json.dumps(self.read())
        for secret in ('provider', 'private_path', 'raw_record', 'bbox', str(self.root)):
            self.assertNotIn(secret, text)
        self.assertEqual(before, {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_confirmation_requires_all_three_gates_and_unique_frames(self):
        rows = [event(1), event(1), event(2, status='timeout'), event(3), event(4), event(5, track=99)]
        rows[3]['candidates'][0]['accepted'] = False
        rows[4]['candidates'][0]['temporal_status'] = 'discarded_job'
        rows[5]['candidates'][0]['temporal_status'] = 'pending'
        self.seed(rows)
        tracks = self.tracks()
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]['confirmed_count'], 1)
        self.assertEqual(tracks[0]['observation_count'], 4)

    def test_grouping_isolates_run_map_route_epoch_and_track(self):
        self.seed([event(1), event(2, epoch=2), event(3, route_id='203'), event(4, track=2),
                   event(5, map_id='other'), event(6, run_id='foreign')])
        self.seed([event(1)], run='run-b')
        self.assertEqual(len(self.tracks()), 5)
        self.assertEqual(len(self.tracks('other')), 1)
        self.seed([event(1)], run='ambiguous', report={'observations': [
            {'measurement': {'context': {'map_id': 'island'}}},
            {'measurement': {'context': {'map_id': 'other'}}},
        ]})
        self.assertFalse(any(t['run_id'] == 'ambiguous' for t in self.tracks()))

    def test_projection_reuses_version_cache_without_mutating_parsed_data(self):
        directory = self.seed([event(1)])
        self.read()
        parsed = self.cache.info()['parses']
        value = self.read()
        self.assertEqual(self.cache.info()['parses'], parsed)
        value['runs'][0]['tracks'][0]['observations'][0]['score'] = -1
        self.assertEqual(self.tracks()[0]['observations'][0]['score'], .98)
        write_json(directory / 'perception_trial/summary.json', {'events': [event(3), event(4)]})
        self.assertEqual(self.tracks()[0]['confirmed_count'], 2)
        self.assertGreater(self.cache.info()['parses'], parsed)

    def test_bounded_recent_reports_tracks_frames_and_no_out_search(self):
        for index in range(10):
            directory = self.seed([event(frame, track=track) for track in range(12) for frame in range(12)],
                                  run=f'run-{index}')
            os.utime(directory / 'summary.json', ns=(1_000_000_000 + index, 1_000_000_000 + index))
        write_json(self.root / 'out/foreign/checkpoints/short_full_patrol/new/summary.json', {'map_id': 'island'})
        payload = self.read()
        self.assertLessEqual(len(payload['runs']), 8)
        tracks = [track for run in payload['runs'] for track in run['tracks']]
        self.assertEqual(len(tracks), 64)
        self.assertTrue(all(len(track['observations']) <= 8 for track in tracks))
        self.assertTrue(payload['truncated'])
        self.assertTrue(all(run['run_id'] not in ('run-0', 'run-1', 'new') for run in payload['runs']))

    def test_bad_json_missing_summary_and_oversized_json_are_bounded(self):
        directory = self.seed([event(1)])
        summary = directory / 'perception_trial/summary.json'
        summary.write_text('{broken', encoding='utf-8')
        self.assertEqual(self.read()['unavailable_runs'], 1)
        with summary.open('wb') as handle:
            handle.truncate(32 * 1024 * 1024 + 1)
        self.assertEqual(self.read()['unavailable_runs'], 1)
        summary.unlink()
        self.assertEqual(self.read()['runs'], [])

    def test_exact_event_binding_missing_image_and_new_evidence_metadata(self):
        first = event(1, evidence='difference-001.png', evidence_kind='confirmation', evidence_crop=[34, 13, 220, 220])
        directory = self.seed([first, event(2)])
        (directory / 'perception_trial/difference-001.png').write_bytes(PNG)
        observations = {row['event_index']: row for row in self.tracks()[0]['observations']}
        self.assertEqual(observations[0]['evidence_kind'], 'confirmation')
        self.assertEqual(observations[0]['evidence_crop'], [34, 13, 220, 220])
        self.assertEqual(observations[1]['image']['status'], 'missing')
        self.assertEqual(self.image(observations[0]['image']), (PNG, 'image/png'))
        self.seed([copy.deepcopy(first)], run='run-b')
        with self.assertRaises(ValueError):
            self.image(observations[0]['image'], run='run-b')
        with self.assertRaises(ValueError):
            self.image(observations[0]['image'], mid='other')
        first['frame_id'] = 'run:replaced'
        write_json(directory / 'perception_trial/summary.json', {'events': [first]})
        with self.assertRaises(ValueError):
            self.image(observations[0]['image'])

    def test_formal_egg_image_is_exact_member_first_frame_and_cannot_take_a_path(self):
        directory = self.seed([])
        row = {'id': 'egg_0001', 'run_id': 'run-a', 'map_id': 'island', 'first_seen': 1000,
               'image': 'egg_evidence/egg_0001.jpg', 'latest_observation': {'bbox': [999, 999, 1, 1]}}
        write_json(directory / 'eggs.json', {'map_id': 'island', 'eggs': [row]})
        path = directory / row['image']
        path.parent.mkdir()
        path.write_bytes(jpeg_header())
        descriptor = image_descriptor(self.root, 'island', 'run-a', 'egg', 0, row)
        self.assertEqual(self.image(descriptor, 'egg')[1], 'image/jpeg')
        for bad in ('../summary.json', str(path), 'egg_evidence/../../secret.png', 'egg_evidence/file.svg', 'egg_evidence/file.png:secret'):
            self.assertEqual(image_descriptor(self.root, 'island', 'run-a', 'egg', 0, {**row, 'image': bad})['status'], 'unavailable')
        for bad in ('../a', str(path), '0-bad'):
            with self.assertRaises(ValueError):
                evidence_image(self.root, self.cache, 'island', ('island',), 'run-a', 'egg', bad)
        row['id'] = 'replaced-member'
        write_json(directory / 'eggs.json', {'eggs': [row]})
        with self.assertRaises(ValueError):
            self.image(descriptor, 'egg')

    def test_image_size_format_deletion_and_symlink_or_junction_rejection(self):
        row = event(1, evidence='difference-001.png')
        directory = self.seed([row])
        path = directory / 'perception_trial/difference-001.png'
        path.write_bytes(PNG)
        descriptor = image_descriptor(self.root, 'island', 'run-a', 'trial', 0, row)
        path.write_bytes(b'not-png')
        with self.assertRaises(ValueError):
            self.image(descriptor)
        with path.open('wb') as handle:
            handle.truncate(MAX_IMAGE_BYTES + 1)
        self.assertEqual(image_descriptor(self.root, 'island', 'run-a', 'trial', 0, row)['status'], 'unavailable')
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.image(descriptor)
        path.write_bytes(PNG)
        original = Path.lstat

        for mode, attributes in ((0o40755, 0x400), (0o120777, 0)):
            def linked(target, *args, **kwargs):
                if target == path.parent:
                    return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
                return original(target, *args, **kwargs)

            with patch.object(Path, 'lstat', linked):
                self.assertEqual(image_descriptor(self.root, 'island', 'run-a', 'trial', 0, row)['status'], 'unavailable')
                with self.assertRaises(ValueError):
                    self.image(descriptor)

    def test_model_policy_projection_is_whitelisted_and_unknown_is_explicit(self):
        directory = self.seed([event(1)])
        summary = directory / 'perception_trial/summary.json'
        write_json(summary, {'events': [event(1)], 'model': {
            'model_id': 'synthetic-egg', 'version': '1.0', 'manifest_sha256': 'a' * 64,
            'artifacts': [{'path': '/private/model'}], 'policy_version': 'old-policy'},
            'policy': {'version': 'new-policy', 'private': 'secret'}})
        run = self.read()['runs'][0]
        self.assertEqual(run['model'], {'model_id': 'synthetic-egg', 'version': '1.0', 'manifest_sha256': 'a' * 64})
        self.assertEqual(run['policy_version'], 'new-policy')
        self.assertNotIn('private', json.dumps(run))
        write_json(summary, {'events': [event(1)], 'model': {'model_id': '/private/path', 'manifest_sha256': 'bad'}})
        run = self.read()['runs'][0]
        self.assertEqual(run['model'], {'model_id': None, 'version': None, 'manifest_sha256': None})
        self.assertIsNone(run['policy_version'])

    def test_image_headers_bound_dimensions_and_jpeg_header_scan(self):
        self.assertEqual(_image_dimensions(PNG, True), (220, 220))
        self.assertEqual(_image_dimensions(jpeg_header(), False), (1920, 1080))
        for width, height in ((1921, 1080), (1920, 1081), (0, 10), (10, 0), (65535, 65535)):
            for data, png in ((png_header(width, height), True), (jpeg_header(width, height), False)):
                with self.assertRaises(ValueError):
                    _image_dimensions(data, png)
        for data, png in ((PNG[:24], True), (b'\xff\xd8\xff\xe0\x00\x01', False),
                          (b'\xff\xd8\xff\xda\x00\x02', False),
                          (b'\xff\xd8\xff\xe0\xff\xff' + b'\x00' * MAX_IMAGE_HEADER + jpeg_header()[2:], False)):
            with self.assertRaises(ValueError):
                _image_dimensions(data, png)
        directory = self.seed([event(1, evidence='difference-001.png')])
        path = directory / 'perception_trial/difference-001.png'
        path.write_bytes(png_header(65535, 65535))
        descriptor = self.tracks()[0]['observations'][0]['image']
        with self.assertRaises(ValueError):
            self.image(descriptor)

    def test_opened_file_ctime_difference_is_allowed_but_mtime_change_is_not(self):
        directory = self.seed([event(1, evidence='difference-001.png')])
        path = directory / 'perception_trial/difference-001.png'
        path.write_bytes(PNG)
        descriptor = self.tracks()[0]['observations'][0]['image']
        before = path.stat()
        opened = SimpleNamespace(**{key: getattr(before, key) for key in (
            'st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_dev', 'st_ino')})
        opened.st_ctime_ns += 1_000_000_000
        with patch('viewer.trial_discoveries.os.fstat', return_value=opened):
            self.assertEqual(self.image(descriptor), (PNG, 'image/png'))
        opened.st_mtime_ns += 1
        with patch('viewer.trial_discoveries.os.fstat', return_value=opened):
            with self.assertRaises(ValueError):
                self.image(descriptor)

    def test_api_token_host_no_store_and_viewer_thin_entry(self):
        directory = self.seed([event(1, evidence='difference-001.png')])
        (directory / 'perception_trial/difference-001.png').write_bytes(PNG)
        viewer = object.__new__(ViewerData)
        viewer.root, viewer.json_cache = self.root, self.cache
        viewer.maps, viewer._map_names = {'island': object()}, {'island': ('island',)}
        runtime = MockRuntime(self.root)
        self.addCleanup(runtime.shutdown)
        app = create_app(runtime, self.root, token=TOKEN, readonly=True)
        app.state.api._viewer = viewer
        client = TestClient(app, base_url='http://127.0.0.1')
        self.addCleanup(client.close)
        summary = '/api/maps/island/trial-discoveries'
        descriptor = self.tracks()[0]['observations'][0]['image']
        image = f'/api/maps/island/discovery-images/run-a/trial/{descriptor["id"]}'
        for path in (summary, image):
            for method in ('GET', 'HEAD'):
                for suffix in ('', '/'):
                    self.assertEqual(client.request(method, path + suffix).status_code, 401)
            self.assertEqual(client.get(path, headers={**HEADERS, 'Host': 'foreign.invalid'}).status_code, 403)
            response = client.get(path, headers=HEADERS)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers['cache-control'], 'no-store')
        response = client.get(image, headers=HEADERS)
        self.assertEqual(response.content, PNG)
        self.assertEqual(response.headers['x-content-type-options'], 'nosniff')
        self.assertEqual(client.get('/api/maps/unknown/trial-discoveries', headers=HEADERS).status_code, 404)
        self.assertIsNone(runtime.runner)
        self.assertIsNone(runtime.task)


if __name__ == '__main__':
    unittest.main()
