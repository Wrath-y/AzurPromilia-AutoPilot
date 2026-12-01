"""已校准录制定位的持续发布；拒识帧不续位置租期，档案验证不是新的定位帧。"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from src.autopilot.localizer import CorridorImage, Fix
from src.map.recording_localizer import RecordingSiftLocalizer, fixed_geometry, geometry_probe
from tests.test_recording_localizer_v26 import correspondences, localizer

ROOT = Path(__file__).resolve().parents[1]
RUNS = ('99320116a8c04d6bb104efd1560df3bd', '46eeda982a904ed5b877cbfeaeda531f')


def input_mock(matcher, points):
    def read(roi, stamp, started, **kwargs):
        q, t = points()
        kwargs['calibration_sink'].append((q.copy(), t.copy()))
        return Fix((190., -190.), 7., stamp, accepted=True)
    return patch.object(matcher, '_locate_legacy_roi', side_effect=read)


def publish_frame(matcher, stamp):
    roi = type('Roi', (), {'center':(83.5, 83.)})()
    return matcher._locate_roi(roi, stamp, 0., prior=(190., -190.), search_radius=180.)


class SteadyGeometryTests(unittest.TestCase):
    def test_fixed_model_requires_same_frame_support_not_a_position_or_plan(self):
        q, t = correspondences(offset=(100.,100.))
        raw = q.copy(), t.copy()
        good = fixed_geometry(q, t, (83.5,83.), np.eye(2)*1.073, max_seconds=.1)
        self.assertTrue(good['accepted'], good)
        self.assertLess(good['residual_rms_px'],1e-8)
        for matrix in (np.eye(2)*1.03, np.array(((1.,.2),(.1,1.))), np.full((2,2),np.nan)):
            self.assertFalse(fixed_geometry(q,t,(83.5,83.),matrix,max_seconds=.1)['accepted'])
        self.assertFalse(fixed_geometry(q[:8],t[:8],(83.5,83.),np.eye(2)*1.073,max_seconds=.1)['accepted'])
        np.testing.assert_array_equal(q,raw[0]);np.testing.assert_array_equal(t,raw[1])

    def test_two_current_translation_models_and_duplicates_are_not_a_validated_position(self):
        q,t=correspondences(offset=(100.,100.))
        t[18:]+=(12.,0.)
        self.assertFalse(fixed_geometry(q,t,(83.5,83.),np.eye(2)*1.073,max_seconds=.1)['accepted'])
        q,t=correspondences(count=10)
        self.assertFalse(fixed_geometry(np.repeat(q,4,0),np.repeat(t,4,0),(83.5,83.),
                                       np.eye(2)*1.073,max_seconds=.1)['accepted'])

    def test_overlap_competitor_is_not_hidden_by_unassigned_vote_bound(self):
        grid=np.array([(x,y) for y in range(10,161,15) for x in range(10,161,15)],float)
        rng=np.random.default_rng(918)
        q=grid[rng.choice(len(grid),90,replace=False)]
        dx=np.array([0.]*50+[4.6]*21+[2.3]*19);rng.shuffle(dx)
        matrix=np.eye(2)*1.072
        t=q@matrix.T+[2400.,1600.]+np.column_stack((dx,np.zeros(90)))
        result=fixed_geometry(q,t,(83.5,83.),matrix,max_seconds=.1)
        self.assertFalse(result['accepted'],result)
        self.assertEqual(result['reason'],'competing_or_weak_geometry')
        self.assertGreaterEqual(result['second'],40)

    def test_low_translation_rms_does_not_hide_actual_scale_change(self):
        q,t=correspondences(scale=1.078,count=96,offset=(100.,100.))
        result=fixed_geometry(q,t,(83.5,83.),np.eye(2)*1.072,max_seconds=.1)
        self.assertFalse(result['accepted'],result)
        self.assertEqual(result['reason'],'profile_current_geometry_disagreement')

    def test_steady_path_does_not_run_wide_probe_or_change_frozen_scale(self):
        matcher=localizer();data=[correspondences(offset=(100.,100.))]
        with input_mock(matcher,lambda:data[0]), patch('src.map.recording_localizer.time.perf_counter',return_value=0.):
            self.assertFalse(any(publish_frame(matcher,t).accepted for t in (10.,10.08,10.16)))
            with patch('src.map.recording_localizer.geometry_probe',side_effect=AssertionError('不应重新建立宽尺度')):
                first=publish_frame(matcher,10.24)
                self.assertTrue(first.accepted,matcher.geometry)
                original=matcher._active_profile['matrix'].copy()
                for i in range(1,42):
                    stamp=10.24+i*.08
                    fix=publish_frame(matcher,stamp)
                    self.assertTrue(fix.accepted,matcher.geometry)
                    self.assertEqual(fix.captured_at,stamp)
                    self.assertGreaterEqual(fix.sigma,7.)
                np.testing.assert_array_equal(matcher._active_profile['matrix'],original)
                self.assertEqual(matcher._active_profile['last_stamp'],10.16)
                self.assertGreater(matcher._active_profile['validated_at'],13.)
                self.assertGreater(matcher._active_profile['validations'],40)

    def test_scale_drift_restarts_independent_calibration_and_bad_frames_cannot_refresh(self):
        matcher=localizer();data=[correspondences(offset=(100.,100.))]
        with input_mock(matcher,lambda:data[0]), patch('src.map.recording_localizer.time.perf_counter',return_value=0.):
            for t in (10.,10.08,10.16,10.24):publish_frame(matcher,t)
            self.assertIsNotNone(matcher._active_profile)
            data[0]=correspondences(scale=1.08,offset=(100.,100.))
            self.assertFalse(publish_frame(matcher,10.32).accepted)
            self.assertIsNone(matcher._active_profile)
            self.assertEqual(len(matcher._geometry_samples),0)
            for t in (10.4,10.48,10.56):self.assertFalse(publish_frame(matcher,t).accepted)
            self.assertTrue(publish_frame(matcher,10.64).accepted,matcher.geometry)
            last=matcher._active_profile['validated_at']
            data[0]=correspondences(count=8,offset=(100.,100.))
            self.assertFalse(publish_frame(matcher,10.72).accepted)
            self.assertEqual(matcher._active_profile['validated_at'],last)
            self.assertIsNone(matcher._profile(last+2.01))

    def test_follow_profile_recheck_needs_new_support_and_never_renews_the_old_stamp(self):
        stable = correspondences(scale=1.073,count=96,offset=(100.,100.))
        changed = correspondences(scale=1.080,count=96,offset=(100.,100.))
        for case in ('disabled','same_scale','changed','expired'):
            with self.subTest(case=case):
                matcher = localizer()
                matcher.follow_profile_retry = case != 'disabled'
                data = [stable]
                with input_mock(matcher,lambda:data[0]), patch('src.map.recording_localizer.time.perf_counter',return_value=0.):
                    for stamp in (10.,10.08,10.16):
                        self.assertFalse(publish_frame(matcher,stamp).accepted)
                    start = publish_frame(matcher,10.24)
                    self.assertTrue(start.accepted)
                    profile = matcher._active_profile
                    matrix = profile['matrix'].copy()
                    data[0] = changed
                    self.assertFalse(publish_frame(matcher,10.32).accepted)
                    self.assertEqual(matcher.geometry['reason'],'profile_current_geometry_disagreement')
                    self.assertIsNone(matcher._active_profile)
                    data[0] = stable
                    self.assertFalse(publish_frame(matcher,10.32).accepted)  # 冲突帧不可重放。
                    data[0] = tuple(points[:8] for points in stable)
                    self.assertFalse(publish_frame(matcher,10.36).accepted)
                    self.assertEqual(profile['validated_at'],10.24)
                    self.assertIsNone(matcher._active_profile)
                    data[0] = changed if case=='changed' else (stable[0],stable[1]+(1.,-2.))
                    self.assertFalse(publish_frame(matcher,10.36).accepted)
                    stamp = 10.60 if case=='expired' else 10.40
                    fix = publish_frame(matcher,stamp)
                    self.assertEqual(fix.accepted,case=='same_scale',matcher.geometry)
                    if case == 'same_scale':
                        self.assertEqual(matcher.geometry['profile_retry'],'confirmed')
                        self.assertEqual(fix.captured_at,stamp)
                        self.assertEqual(matcher._active_profile['validated_at'],stamp)
                        np.testing.assert_array_equal(matcher._active_profile['matrix'],matrix)
                        np.testing.assert_allclose(fix.position,np.asarray(start.position)+(1.,2.))
                    else:
                        self.assertIsNone(matcher._active_profile)
                    if case == 'changed':
                        self.assertEqual(matcher.geometry['profile_retry'],'invalidated')
                        for stamp in (10.48,10.56):
                            self.assertFalse(publish_frame(matcher,stamp).accepted)
                        self.assertTrue(publish_frame(matcher,10.64).accepted)
                        self.assertAlmostEqual(matcher._active_profile['matrix'][0,0],1.080)

    def test_steady_over_budget_never_updates_validation_or_reuses_old_frame(self):
        matcher=localizer();q,t=correspondences(offset=(100.,100.))
        with input_mock(matcher,lambda:(q,t)),patch('src.map.recording_localizer.time.perf_counter',return_value=0.):
            for stamp in (10.,10.08,10.16,10.24):publish_frame(matcher,stamp)
        before=matcher._active_profile.copy()
        fixed=fixed_geometry(q,t,(83.5,83.),before['matrix'],max_seconds=.1)
        with input_mock(matcher,lambda:(q,t)),patch('src.map.recording_localizer.fixed_geometry',return_value=fixed),patch(
                'src.map.recording_localizer.time.perf_counter',side_effect=[0.,.01,1.]):
            self.assertFalse(publish_frame(matcher,10.32).accepted)
        self.assertEqual(matcher._active_profile['validated_at'],before['validated_at'])
        with input_mock(matcher,lambda:(q,t)):
            self.assertFalse(publish_frame(matcher,10.32).accepted)

    def test_follow_budget_only_accepts_fully_validated_fixed_geometry(self):
        matcher = localizer()
        q,t = correspondences(offset=(100.,100.))
        module = 'src.map.recording_localizer'
        with input_mock(matcher,lambda:(q,t)), patch(module+'.time.perf_counter',return_value=0.):
            for stamp in (10.,10.08,10.16,10.24):
                publish_frame(matcher,stamp)
        fixed = fixed_geometry(q,t,(83.5,83.),matcher._active_profile['matrix'],max_seconds=.1)
        self.assertTrue(fixed['accepted'])
        with input_mock(matcher,lambda:(q,t)), patch(module+'.fixed_geometry',return_value=fixed) as geometry:
            with patch(module+'.time.perf_counter',side_effect=[0.,.055]):
                self.assertFalse(publish_frame(matcher,10.32).accepted)
            geometry.assert_not_called()  # 25 ms 已耗尽，不能再给求解器一份新预算。
            matcher.fixed_geometry_seconds = .060
            with patch(module+'.time.perf_counter',side_effect=[0.,.010,.055,.055]):
                self.assertTrue(publish_frame(matcher,10.40).accepted)
            self.assertAlmostEqual(geometry.call_args.kwargs['max_seconds'],.050)
            with patch(module+'.time.perf_counter',side_effect=[0.,.061]):
                self.assertFalse(publish_frame(matcher,10.48).accepted)
            self.assertEqual(geometry.call_count,1)
            geometry.return_value = dict(accepted=False,reason='competing_or_weak_geometry')
            with patch(module+'.time.perf_counter',return_value=0.):
                self.assertFalse(publish_frame(matcher,10.56).accepted)
            self.assertEqual(matcher._active_profile['validated_at'],10.40)

    def test_actual_sift_sequence_revalidates_frozen_profile_beyond_initial_age(self):
        import cv2
        rng=np.random.default_rng(611)
        base=rng.integers(0,256,(480,480,3),dtype=np.uint8)
        matcher=RecordingSiftLocalizer(CorridorImage(base,1.,-240.,240.))
        u,v=np.meshgrid(np.arange(167,dtype=np.float32),np.arange(167,dtype=np.float32))
        prior=(0.,0.);passed=[]
        for i in range(48):
            cx,cy=235.+i*.12,242.+i*.04
            roi=cv2.remap(base,(cx+1.073*(u-83.5)).astype(np.float32),
                          (cy+1.073*(v-83.)).astype(np.float32),cv2.INTER_LINEAR)
            frame=np.zeros((1080,1920,3),dtype=np.uint8);frame[40:207,61:228]=roi
            with patch('src.map.recording_localizer.time.perf_counter',return_value=10.+i*.08):
                fix=matcher.locate(frame,10.+i*.08,prior=prior,search_radius=180.)
            if fix.accepted:
                self.assertLess(math.dist(fix.position,matcher.corridor.to_world(cx,cy)),1.5)
                prior=fix.position;passed.append(i)
        self.assertGreaterEqual(len(passed),36,matcher.geometry)
        self.assertGreater(matcher._active_profile['validated_at']-matcher._active_profile['last_stamp'],2.)
        self.assertGreater(matcher._active_profile['validations'],30)

    def test_first_space_after_stationary_prefix_is_sent_at_original_schedule_with_memory_io(self):
        import time
        from types import SimpleNamespace as NS
        from tests.test_input_timeline_replay import IO, action
        from src.map.input_timeline import compile_timeline
        from src.tasks import input_track_replay as rt
        matcher=localizer();q,t=correspondences(offset=(100.,100.))
        xy=(189.5955,-189.059)
        raw=dict(version=1,reference_speed=907,duration=3.1,turn_source='raw_relative',issues=[],
            samples=[dict(t=v,x=xy[0],y=xy[1],phase='air',heading=0.,segment=1) for v in (0.,1.,2.,2.733,2.9,3.1)],
            intervals=[action('Space',2.733,2.98),action('W',2.85,3.05)],
            turns=[dict(t=2.9,dx=1,dy=0,segment=1),dict(t=2.9,dx=0,dy=-1,segment=1)])
        plan=compile_timeline(raw,[],air_speed=907)
        io,report=IO(),{}
        started=time.perf_counter()
        first=None
        with input_mock(matcher,lambda:(q,t)):
            for offset in (-.32,-.24,-.16,-.08):
                first=publish_frame(matcher,started+offset)
            self.assertTrue(first.accepted,matcher.geometry)
            # 全部为合成对应点和内存许可；实际生产play与dispatch_edges不替换。
            sequence=[0]
            def observe(**_):
                time.sleep(.012)
                stamp=time.perf_counter();sequence[0]+=1
                fix=publish_frame(matcher,stamp)
                return rt.Observation(stamp,fix.position,fix.sigma,'air',0.,stamp,
                    source='input_track_sift',frame_seq=sequence[0],token=('mock',)) if fix.accepted else None
            first_stamp=time.perf_counter()
            seed=rt.Observation(first_stamp,xy,7.,'air',0.,first_stamp,
                                source='input_track_sift',frame_seq=0,token=('mock',))
            result=rt.play(plan,rt.Owner(io,lambda:True,first_stamp+6.),
                           NS(observe=observe,publish=lambda *_:None),seed,units=3.2768,report=report)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(io.events,[(e.kind,e.value) for e in plan.edges])
        self.assertEqual(report['dispatch_diagnostics']['processed'],len(plan.edges))
        self.assertEqual(io.held,set())

    def test_heldout_outlier_removal_is_one_pass_and_original_votes_remain_competition(self):
        q,t=correspondences(count=40,offset=(100.,100.))
        bad=t.copy();bad[::5]+=(0.,4.)
        result=fixed_geometry(q,bad,(83.5,83.),np.eye(2)*1.073,max_seconds=.1)
        if result['accepted']:
            self.assertGreaterEqual(result['second'],8)
            self.assertGreaterEqual(result['inliers'],2*result['second']+2)
        self.assertTrue(not result['accepted'] or len(result['trimmed_indices'])<=2)


class ActualV26FrameTests(unittest.TestCase):
    def test_current_two_failure_pngs_pass_calibration_and_fixed_checks_without_faking_three_live_frames(self):
        import cv2
        from src.autopilot.geometry import MINIMAP_RADIUS_PX,crop_minimap
        data=ROOT/'out/recorded-geometry-26-local-20261121/ready/data'
        base=cv2.imdecode(np.fromfile(str(data/'assets/map/sprout_valley.png'),dtype=np.uint8),cv2.IMREAD_COLOR)
        matcher=RecordingSiftLocalizer(CorridorImage.recording_grid(base,MINIMAP_RADIUS_PX/(60.*3.2768)))
        del base
        for rid in RUNS:
            sp=data/'checkpoints/short_full_patrol'/rid/'summary.json';blob=sp.read_bytes();s=json.loads(blob)
            replay=s['input_track_runs'][0];debug=s['failure_debug'][0]
            im=cv2.imdecode(np.fromfile(str(Path(debug['output_dir'])/'latest_capture.png'),dtype=np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(hashlib.sha256(im.tobytes()).hexdigest(),debug['frames']['latest_capture']['sha256'])
            prior=tuple(s['trajectory'][-1][k] for k in ('x','y'))
            stamp=replay['observer']['last']['stamp'];roi=crop_minimap(im,83);sink=[]
            raw=matcher._locate_legacy_roi(roi,stamp,0.,prior=prior,search_radius=180.,calibration_sink=sink)
            q,t=sink[0];p=matcher.corridor.to_pixel(*prior)
            keep=np.linalg.norm(t-(q-roi.center)-p,axis=1)<=180.*matcher.corridor.scale+3.
            q,t=q[keep],t[keep]
            wide=geometry_probe(q,t,roi.center,max_seconds=.1)
            self.assertTrue(wide['accepted'],wide)
            self.assertEqual(len(wide['trimmed_indices']),1)
            self.assertEqual(wide['unique_matches']-wide['inliers'],wide['second'])
            # 仅离线测试跨图像几何的固定模型，不声称该单张图建立了三个实时建档帧。
            fixed=fixed_geometry(q,t,roi.center,np.eye(2)*1.073,max_seconds=.1)
            self.assertTrue(fixed['accepted'],fixed)
            xy=matcher.corridor.to_world(*fixed['center'])
            sigma=max(raw.sigma,(1.5+2*fixed['residual_rms_px']/math.sqrt(fixed['inliers'])+6/fixed['inliers'])/matcher.corridor.scale)
            self.assertLess(math.dist(xy,replay['recorded_origin_xy'])+sigma,6.*3.2768)
            self.assertIsNone(matcher._profile(stamp))
            self.assertEqual(sp.read_bytes(),blob)


if __name__=='__main__':unittest.main()
