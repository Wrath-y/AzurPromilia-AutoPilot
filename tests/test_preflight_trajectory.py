"""起飞前轨迹过滤：仅临时合成报告，不启动游戏或改写用户数据。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from viewer.data import ViewerData


class PreflightTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write('assets/map/alpha.json', {
            'name': '合成地图', 'world_size': [2000, 2000],
            'boundary': [[-1000, -1000], [1000, -1000], [1000, 1000], [-1000, 1000]],
        })
        self.viewer = ViewerData(self.root, create_baseline=False)

    def write(self, path, data):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        return target

    def seed(self, rid='run', **updates):
        return self.write(f'checkpoints/short_full_patrol/{rid}/summary.json', {
            'map_id': 'alpha', 'status': 'running', **updates,
        })

    def frame(self, stem, rid='run', **updates):
        return self.write(f'checkpoints/short_full_patrol/{rid}/{stem}.json', {
            'world': [20, 30], 'marker': {'verified': True},
            'capture_timestamp': 123.5, **updates,
        })

    @staticmethod
    def observation(label, **updates):
        return {'label': label, 'measurement': {
            'position': [20, 30], 'verified': True, 'captured_at': 123.5,
        }, **updates}

    @staticmethod
    def point(label, **updates):
        return {'label': label, 'x': 20, 'y': 30, 'kind': 'verified',
                'capture_timestamp': 123.5, **updates}

    def trajectory(self, rid='run'):
        return self.viewer.state('alpha', rid)['trajectory']

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in self.root.rglob('*') if p.is_file()}

    def test_explicit_trajectory_filters_preflight_and_preserves_valid_points(self):
        normal = [self.point('teleport_arrival', segment_id=4),
                  self.point('midflight', segment_id=4, source='minimap'),
                  self.point('prediction', kind='estimated', segment_id=4),
                  self.point('old_verified')]
        self.seed(trajectory=[
            self.point('setup_fix', stage='preflight'),
            self.point('diagnostic_fix', trajectory_eligible=False),
            self.point('ground_origin'), self.point('ground_origin_2'), *normal,
        ])
        actual = self.trajectory()
        expected = [*normal[:-1], {**normal[-1], 'segment_id': 0}]
        self.assertEqual([{key: point[key] for key in original} for point, original in zip(actual, expected)], expected)
        self.assertEqual(len(actual), len(expected))
        self.assertEqual([point['seq'] for point in actual], [5, 6, 7, 8])
        self.assertTrue(all(point['map_id'] == 'alpha' and point['run_id'] == 'run' for point in actual))
        self.assertEqual(actual[1]['source'], 'minimap')

    def test_observation_fallback_filters_preflight_and_keeps_segment_boundaries(self):
        self.seed(observations=[
            self.observation('setup_fix', stage='preflight'),
            self.observation('diagnostic_fix', trajectory_eligible=False),
            self.observation('ground_origin'), self.observation('ground_origin_0'),
            self.observation('teleport_arrival'), self.observation('midflight'),
            self.observation('rejected', measurement={'position': [1, 2], 'verified': False}),
            self.observation('recovered'),
        ])
        self.assertEqual(self.trajectory(), [
            self.point('teleport_arrival', segment_id=1),
            self.point('midflight', segment_id=1),
            self.point('recovered', segment_id=2),
        ])

    def test_sidecar_fallback_filters_metadata_and_exact_evidence_stems(self):
        self.seed(trajectory=[], observations=[])
        self.frame('setup_fix', stage='preflight')
        self.frame('diagnostic_fix', trajectory_eligible=False)
        self.frame('ground_origin')
        self.frame('ground_origin_12')
        self.frame('renamed_fix', label='ground_origin_3')
        self.frame('midflight')
        self.frame('unverified', marker={'verified': False})
        self.assertEqual(self.trajectory(), [self.point('midflight', segment_id='midflight')])

    def test_only_preflight_empty_trajectory_does_not_invent_points(self):
        self.seed(trajectory=[], observations=[
            self.observation('setup_fix', stage='preflight'),
            self.observation('diagnostic_fix', trajectory_eligible=False),
            self.observation('ground_origin_0'),
        ])
        self.frame('setup_fix', stage='preflight')
        self.frame('diagnostic_fix', trajectory_eligible=False)
        self.frame('ground_origin_0')
        self.assertEqual(self.trajectory(), [])

    def test_filtered_explicit_trajectory_does_not_fall_back(self):
        self.seed(trajectory=[self.point('setup_fix', stage='preflight')],
                  observations=[self.observation('otherwise_valid_observation')])
        self.frame('otherwise_valid_frame')
        self.assertEqual(self.trajectory(), [])

    def test_post_teleport_origins_are_kept_in_all_three_paths(self):
        labels = ['cached_preascent_origin', 'teleport_arrival', 'midflight']
        for source in ('trajectory', 'observations', 'sidecars'):
            with self.subTest(source=source):
                if source == 'sidecars':
                    self.seed(source, trajectory=[])
                    for label in labels:
                        self.frame(label, source)
                else:
                    factory = self.point if source == 'trajectory' else self.observation
                    self.seed(source, **{source: [factory(label) for label in labels]})
                self.assertCountEqual([p['label'] for p in self.trajectory(source)], labels)

    def test_legacy_retry_labels_are_exact_in_all_three_paths(self):
        excluded = ['ground_origin', 'ground_origin_0', 'ground_origin_27', 'ground_origin_001']
        retained = ['origin', 'cached_preascent_origin', 'ground_originated', 'ground_origin_',
                    'ground_origin_retry', 'ground_origin_-1', 'ground_origin_1_extra',
                    'ground_origin_1.0', 'prefix_ground_origin', 'prefix_ground_origin_2']
        for source in ('trajectory', 'observations', 'sidecars'):
            with self.subTest(source=source):
                if source == 'sidecars':
                    self.seed(source)
                    for label in [*excluded, *retained]:
                        self.frame(label, source)
                else:
                    factory = self.point if source == 'trajectory' else self.observation
                    self.seed(source, **{source: [factory(label) for label in [*excluded, *retained]]})
                self.assertCountEqual([p['label'] for p in self.trajectory(source)], retained)

    def test_only_explicit_false_and_preflight_stage_exclude_normal_labels(self):
        normal = [self.point('unknown_eligibility', trajectory_eligible=None),
                  self.point('numeric_zero', trajectory_eligible=0),
                  self.point('eligible', trajectory_eligible=True, stage='flying'),
                  self.point('unknown_stage', stage='preflight_check')]
        self.seed(trajectory=normal)
        actual = self.trajectory()
        expected = [{**point, 'segment_id': 0} for point in normal]
        self.assertEqual(len(actual), len(expected))
        self.assertEqual([{key: point[key] for key in original} for point, original in zip(actual, expected)], expected)
        self.assertEqual([point['seq'] for point in actual], [1, 2, 3, 4])

    def test_history_projection_preserves_report_sidecar_and_progress_bytes(self):
        for source in ('trajectory', 'observations', 'sidecars'):
            if source == 'sidecars':
                self.seed(source, trajectory=[], observations=[])
            else:
                factory = self.point if source == 'trajectory' else self.observation
                self.seed(source, **{source: [factory('ground_origin_0'), factory('midflight')]})
            self.frame('ground_origin_0', source)
            self.frame('midflight', source)
            (self.root / f'checkpoints/short_full_patrol/{source}/ground_origin_0.png').write_bytes(
                b'unchanged diagnostic source')
        self.write('special_kibo_outputs/daily_patrol.json', {'days': {}})
        self.write('configs/SpecialKiboScanTask.json', {'米↔单位换算': 3.2768})
        before = self.snapshot()
        directories = {str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_dir()}
        for _ in range(2):
            for source in ('trajectory', 'observations', 'sidecars'):
                state = self.viewer.state('alpha', source)
                self.assertEqual([p['label'] for p in state['trajectory']], ['midflight'])
                self.assertEqual(state['visited'], {})
                self.assertEqual(state['sightings'], [])
        fresh = ViewerData(self.root, create_baseline=False)
        self.assertEqual([p['label'] for p in fresh.state('alpha', 'trajectory')['trajectory']], ['midflight'])
        self.assertEqual(before, self.snapshot())
        self.assertEqual(directories, {str(p.relative_to(self.root))
                                       for p in self.root.rglob('*') if p.is_dir()})


if __name__ == '__main__':
    unittest.main()
