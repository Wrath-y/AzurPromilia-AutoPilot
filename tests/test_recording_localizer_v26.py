"""录制专用尺度几何：合成独立帧、竞争/退化反例和无输入的原始PNG台架。"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from src.autopilot.localizer import CorridorImage, Fix
from src.map.recording_localizer import RecordingSiftLocalizer, geometry_probe

ROOT = Path(__file__).resolve().parents[1]


def correspondences(scale=1.073, angle=0., offset=(200., 300.), count=36, seed=42):
    rng = np.random.default_rng(seed)
    q = rng.uniform(15., 150., (count, 2))
    theta = math.radians(angle)
    matrix = scale*np.array(((math.cos(theta), -math.sin(theta)), (math.sin(theta), math.cos(theta))))
    return q, q@matrix.T+np.asarray(offset)


def localizer():
    return RecordingSiftLocalizer(CorridorImage(np.zeros((384, 384, 3), dtype=np.uint8), 1., 0., 0.))


class GeometryTests(unittest.TestCase):
    def probe(self, q, t):
        # 测量逻辑反例不以机器速度裁决，实时预算另作显式counterexample。
        return geometry_probe(q, t, (83.5, 83.), max_seconds=.1)

    def test_scale_and_rotation_have_spatial_holdout_and_do_not_need_route_or_fixed_multiplier(self):
        for scale, rotation in ((.96, -.4), (1., 0.), (1.073, .1), (1.11, .8)):
            q, t = correspondences(scale, rotation)
            before = q.copy(), t.copy()
            result = self.probe(q, t)
            self.assertTrue(result['accepted'], result)
            self.assertAlmostEqual(result['scale'], scale)
            self.assertAlmostEqual(result['rotation_deg'], rotation)
            self.assertEqual(len(result['held_out_rms_px']), 4)
            np.testing.assert_array_equal(q, before[0]); np.testing.assert_array_equal(t, before[1])

    def test_duplicate_locations_and_degenerate_support_are_not_independent_votes(self):
        q, t = correspondences(count=10)
        result = self.probe(np.repeat(q, 4, axis=0), np.repeat(t, 4, axis=0))
        self.assertFalse(result['accepted'])
        q = np.c_[np.linspace(20, 145, 30), np.ones(30)*80]
        self.assertFalse(self.probe(q, q+200)['accepted'])

    def test_material_competitor_wrong_scale_rotation_and_few_votes_are_rejected(self):
        q, t = correspondences()
        for data in ((q[:8], t[:8]), (q, q*1.18+200), (q, -q+200)):
            self.assertFalse(self.probe(*data)['accepted'])
        q2, t2 = correspondences(offset=(240., 320.), seed=991)
        result = self.probe(np.r_[q, q2], np.r_[t, t2])
        self.assertFalse(result['accepted'], result)

    def test_fixed_unsampled_competing_support_is_conservatively_counted(self):
        rng=np.random.default_rng(0)
        angles=rng.uniform(0,2*np.pi,36);radii=rng.uniform(32,80,36)
        q=np.c_[83.5+radii*np.cos(angles),83.+radii*np.sin(angles)]
        q=q[np.argsort(q[:,0])]
        t=1.07*q
        t[[0,3,5,7,8,11,12,13,14,15,17,24,28,30]]+=(12.,0.)
        self.assertFalse(self.probe(q,t)['accepted'])

    def test_wrapper_over_budget_probe_never_contributes_to_later_scale_profile(self):
        matcher=localizer();q,t=correspondences(offset=(100.,100.))
        roi=type('Roi',(),{'center':(83.5,83.)})()
        good=self.probe(q,t)
        def raw(roi,stamp,started,**kwargs):
            kwargs['calibration_sink'].append((q,t))
            return Fix((190.,-190.),7.,stamp,accepted=True)
        with patch.object(matcher,'_locate_legacy_roi',side_effect=raw), patch(
                'src.map.recording_localizer.geometry_probe',return_value=good), patch(
                'src.map.recording_localizer.time.perf_counter',side_effect=[0.,.01,1.]):
            fix=matcher._locate_roi(roi,10.,0.,prior=(190.,-190.),search_radius=180.)
        self.assertFalse(fix.accepted)
        self.assertEqual(len(matcher._geometry_samples),0)
        self.assertEqual(matcher.geometry['reason'],'geometry_budget')

    def test_probe_runtime_budget_never_publishes_an_overdue_candidate(self):
        q, t = correspondences()
        with patch('src.map.recording_localizer.time.perf_counter', side_effect=[0.]+[1.]*100):
            result = geometry_probe(q, t, (83.5, 83.))
        self.assertFalse(result['accepted']); self.assertEqual(result['reason'], 'geometry_budget')

    def test_prior_independent_scale_frames_required_and_raw_sigma_never_reduced(self):
        matcher = localizer()
        q, t = correspondences(offset=(100., 100.))
        roi = type('Roi', (), {'center': (83.5, 83.)})()
        legacy = Fix((190., -190.), 7., 0., accepted=True)
        def raw(roi, stamp, started, **kwargs):
            kwargs['calibration_sink'].append((q.copy(), t.copy()))
            return replace(legacy, captured_at=stamp)
        with patch.object(matcher, '_locate_legacy_roi', side_effect=raw), patch('src.map.recording_localizer.time.perf_counter', return_value=0.):
            fixes = [matcher._locate_roi(roi, stamp, 0., prior=(190., -190.), search_radius=180.)
                     for stamp in (10., 10.08, 10.16, 10.24)]
            self.assertFalse(any(f.accepted for f in fixes[:3]))
            self.assertTrue(fixes[3].accepted, matcher.geometry)
            self.assertGreaterEqual(fixes[3].sigma, legacy.sigma)
            self.assertEqual(fixes[3].captured_at, 10.24)
            repeated = matcher._locate_roi(roi, 10.24, 0., prior=(190., -190.), search_radius=180.)
            self.assertFalse(repeated.accepted)
            expired = matcher._locate_roi(roi, 13., 0., prior=(190., -190.), search_radius=180.)
            self.assertFalse(expired.accepted)

    def test_rendered_minimap_sequence_uses_actual_sift_with_scale_and_unrelated_frame_rejects(self):
        import cv2
        rng=np.random.default_rng(451)
        base=rng.integers(0,256,(480,480,3),dtype=np.uint8)
        matcher=RecordingSiftLocalizer(CorridorImage(base,1.,-240.,240.))
        u,v=np.meshgrid(np.arange(167,dtype=np.float32),np.arange(167,dtype=np.float32))
        prior=(0.,0.)
        accepted=[]
        for i in range(9):
            cx,cy=235.+i*.6,242.+i*.2
            roi=cv2.remap(base,(cx+1.073*(u-83.5)).astype(np.float32),
                          (cy+1.073*(v-83.)).astype(np.float32),cv2.INTER_LINEAR)
            frame=np.zeros((1080,1920,3),dtype=np.uint8)
            frame[40:207,61:228]=roi
            # 单帧几何计算不以繁忙测试机速度裁决；预算拒绝单独验证。
            with patch('src.map.recording_localizer.time.perf_counter',return_value=10.+i*.08):
                fix=matcher.locate(frame,10.+i*.08,prior=prior,search_radius=180.)
            if fix.accepted:
                expected=matcher.corridor.to_world(cx,cy)
                self.assertLess(math.dist(fix.position,expected),1.5)
                prior=fix.position;accepted.append(fix)
        self.assertGreaterEqual(len(accepted),4,matcher.geometry)
        unrelated=np.zeros((1080,1920,3),dtype=np.uint8)
        bad=matcher.locate(unrelated,10.8,prior=prior,search_radius=180.)
        self.assertFalse(bad.accepted)
        self.assertEqual(bad.captured_at,10.8)

    def test_scale_change_or_new_instance_cannot_borrow_previous_profile(self):
        matcher = localizer(); q, t = correspondences(offset=(100., 100.))
        for stamp in (10., 10.08, 10.16):
            matcher._geometry_samples.append((stamp, 1.073, 0.))
        matcher._geometry_stamp = 10.16
        roi = type('Roi', (), {'center': (83.5, 83.)})()
        other_q, other_t = correspondences(scale=.97, offset=(100., 100.))
        def raw(roi, stamp, started, **kwargs):
            kwargs['calibration_sink'].append((other_q, other_t))
            return Fix((190., -190.), 7., stamp, accepted=True)
        with patch.object(matcher, '_locate_legacy_roi', side_effect=raw):
            self.assertFalse(matcher._locate_roi(roi, 10.24, 0., prior=(190., -190.), search_radius=180.).accepted)
        self.assertIsNone(localizer()._profile(10.24))


class RealPngTests(unittest.TestCase):
    def test_four_original_frame_geometry_support_without_claiming_temporal_publication(self):
        import cv2
        from src.autopilot.geometry import MINIMAP_RADIUS_PX, crop_minimap
        code_data = ROOT/'out/recorded-reference-25-local-20261120/ready/data'
        base = cv2.imdecode(np.fromfile(str(code_data/'assets/map/sprout_valley.png'), dtype=np.uint8), cv2.IMREAD_COLOR)
        matcher = RecordingSiftLocalizer(CorridorImage.recording_grid(base, MINIMAP_RADIUS_PX/(60.*3.2768)))
        del base
        source = (('recorded-reference-25-local-20261120', '6e5102c01d344f9781b4852ed841011a'),
                  ('flight-observe-24-local-20261120', 'a06e811bdc6e4222af49609cab6b1a41'),
                  ('recorded-origin-20-local-20261120', '5a8c60c2dd3a46ab8b20f3b43f8ffb62'),
                  ('recorded-origin-20-local-20261120', '7fc77fd328634dfbba13ee5b9bfcc39b'))
        for edition, run_id in source:
            summary_path = ROOT/'out'/edition/'ready/data/checkpoints/short_full_patrol'/run_id/'summary.json'
            blob = summary_path.read_bytes(); summary = json.loads(blob)
            debug = summary['failure_debug'][0]
            png = Path(debug['output_dir'])/'latest_capture.png'
            image = cv2.imdecode(np.fromfile(str(png), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), debug['frames']['latest_capture']['sha256'])
            replay = summary['input_track_runs'][0]
            rejection = replay.get('pose_gate', {}).get('first_rejection')
            if rejection:
                prior, expected, stamp = rejection['last_accepted']['xy'], rejection.get('raw_expected_xy', rejection['expected_xy']), rejection['measured']['stamp']
                sigma, limit = rejection['measured']['sigma'], 8.*3.2768
            else:
                prior = tuple(summary['trajectory'][0][k] for k in ('x','y'))
                expected, stamp = replay['recorded_origin_xy'], debug['frames']['latest_capture']['captured_at']
                legacy = matcher._locate_legacy_roi(crop_minimap(image,83),stamp,0.,prior=prior,search_radius=180.)
                sigma, limit = legacy.sigma, 6.*3.2768
            sink = []
            matcher._locate_legacy_roi(crop_minimap(image, 83), stamp, 0., prior=prior,
                                      search_radius=180., calibration_sink=sink)
            self.assertEqual(len(sink), 1)
            q, t = sink[0]
            prior_px = matcher.corridor.to_pixel(*prior)
            votes = t-(q-(83.5,83.))
            keep = np.linalg.norm(votes-prior_px,axis=1) <= 180.*matcher.corridor.scale+3.
            result = geometry_probe(q[keep], t[keep], (83.5, 83.), max_seconds=.1)
            self.assertTrue(result['accepted'], (run_id, result))
            xy = matcher.corridor.to_world(*result['center'])
            floor = (1.5+2*result['residual_rms_px']/math.sqrt(result['inliers'])+6/result['inliers'])/matcher.corridor.scale
            self.assertLess(math.dist(xy, expected)+max(sigma, floor), limit)
            self.assertEqual(summary_path.read_bytes(), blob)
            # 每个run只一张图；不以重复静图提供三次独立源帧，不能证明实机profile完成。
            self.assertIsNone(matcher._profile(stamp))


if __name__ == '__main__':
    unittest.main()
