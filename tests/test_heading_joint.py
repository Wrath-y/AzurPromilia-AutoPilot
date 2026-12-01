"""真实拒识回放与同位置三层联合竞争；候选角只作回归值，不是独立角度真值。"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import unittest

import cv2
import numpy as np

from src.image.character_heading import CharacterHeading, SilhouetteHeading
from src.image.detection_assets import read_image
from src.image.heading_kernel import PackedCandidates
from tests.test_character_heading import reference

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT/'tests/fixtures/heading_joint'


class JointHeadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = SilhouetteHeading(reference())

    def test_saved_rejections_recover_from_same_frame_pose_not_prediction(self):
        manifest = json.loads((FIXTURES/'provenance.json').read_text(encoding='utf-8'))
        for item in manifest['samples']:
            with self.subTest(file=item['file']):
                crop = read_image(FIXTURES/item['file'])
                self.assertIsNone(item['old_result']['heading'])
                with patch.object(self.matcher, '_joint_pose', return_value=None):
                    self.assertIsNone(self.matcher.match(crop).heading)
                result = self.matcher.match(crop)
                self.assertIsNotNone(result.heading)
                self.assertEqual(result.method, 'joint_pose_silhouette')
                self.assertGreaterEqual(result.uncertainty_deg, 17.)
                evidence = result.diagnostics['joint_pose']
                self.assertTrue(evidence['accepted'])
                self.assertGreaterEqual(evidence['score'], self.matcher.min_score)
                self.assertGreaterEqual(evidence['direction_margin'], self.matcher.min_margin)
                for layer in result.diagnostics['layers'].values():
                    self.assertLessEqual(abs((result.heading-layer['candidate_heading']+180.)%360.-180.), 10.)
                self.assertEqual(result.diagnostics['layers']['v235']['failed_gate'], 'direction_margin')

    def joint(self, surfaces, *, changed=None, joint_center=(32., 32.)):
        def result(heading, accepted=True, reason=None):
            return CharacterHeading(heading if accepted else None, .85, .04 if accepted else .01,
                                    (32., 32.), diagnostics={'candidate_heading': heading, 'failed_gate': reason})
        dim, high, full = result(250.), result(250., False, 'direction_margin'), result(250.)
        if changed:
            dim, high, full = changed(dim, high, full)
        masks = [np.zeros((65, 65), np.float32) for _ in range(3)]
        iterator = iter(surfaces)
        kernel = SimpleNamespace(responses=lambda mask: next(iterator), reduce=lambda values: PackedCandidates(
            np.asarray(values), np.array([250., 70.]), np.array([joint_center, [32., 32.]]), np.array([False, False])))
        with patch.dict(self.matcher._packed_regions, {((65, 65), 4.): kernel}):
            return self.matcher._joint_pose(masks, [dim, high], full, center_tolerance=4., source='mini')

    def test_independent_good_peaks_cannot_be_spliced_across_positions(self):
        evidence = self.joint([np.array([.9, .2]), np.array([.2, .9]), np.array([.9, .2])])
        self.assertFalse(evidence['accepted'])
        self.assertLess(evidence['score'], .78)

    def test_shared_opposite_direction_competitor_still_rejects(self):
        evidence = self.joint([np.array([.85, .84])]*3)
        self.assertFalse(evidence['accepted'])
        self.assertLess(evidence['direction_margin'], .025)

    def test_fallback_requires_original_strong_layers_and_only_margin_failure(self):
        from dataclasses import replace
        cases = [lambda d,h,f: (replace(d, heading=None),h,f),
                 lambda d,h,f: (d,h,replace(f, heading=None)),
                 lambda d,h,f: (d,replace(h, diagnostics={'candidate_heading':250.,'failed_gate':'score'}),f),
                 lambda d,h,f: (d,replace(h, score=.77),f),
                 lambda d,h,f: (d,h,replace(f, heading=90.)),
                 lambda d,h,f: (d,replace(h, center=(37.,32.)),f)]
        for change in cases:
            self.assertIsNone(self.joint([], changed=change))

    def test_all_layer_centers_and_joint_center_must_agree(self):
        from dataclasses import replace
        opposed = lambda d,h,f: (d, replace(h, center=(30.,32.)), replace(f, center=(34.,32.)))
        self.assertIsNone(self.joint([], changed=opposed))
        evidence = self.joint([np.array([.85, .7])]*3, joint_center=(35.,32.))
        self.assertFalse(evidence['accepted'])

    def test_occluded_and_offcenter_live_arrow_remain_rejected(self):
        for path in FIXTURES.glob('*.png'):
            crop = read_image(path)
            shifted = np.roll(crop, 14, axis=1)
            covered = crop.copy()
            covered[19:46, 19:46] = (60, 160, 70)
            for altered in (shifted, covered):
                with self.subTest(file=path.name):
                    self.assertIsNone(self.matcher.match(altered).heading)

    def test_main_dual_highlight_and_no_arrow_paths_stay_unchanged(self):
        for name in ('201_yellow_130', '207_green_110', '201_yellow_removed'):
            crop = read_image(ROOT/'tests/fixtures/character_heading'/(name+'.png'))
            actual = self.matcher.match(crop)
            with patch.object(self.matcher, '_joint_pose', return_value=None):
                baseline = self.matcher.match(crop)
            self.assertEqual(actual.heading, baseline.heading)
            self.assertEqual(actual.method, baseline.method)
            self.assertEqual(actual.score, baseline.score)
            self.assertEqual(actual.direction_margin, baseline.direction_margin)


if __name__ == '__main__':
    unittest.main()
