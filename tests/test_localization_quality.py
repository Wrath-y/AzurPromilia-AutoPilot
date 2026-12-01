"""Offline C05 evidence contracts, not live localization-accuracy certification.

Execute production task methods/AST blocks without importing OS/input backends.
Synthetic coordinates/scores prove gate behavior only, never actual game error.
"""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.image.minimap_special_icon import MinimapIconObservation, minimap_icon_geometry
from src.map.discovery_journal import DiscoveryJournal
from src.map.geometry import Point
from src.map.localization_quality import minimap_localization_quality
from src.map.special_kibo_sightings import SpecialKiboSightings
from src.map.tracker import project_minimap_icon


TASK_PATH = Path(__file__).resolve().parents[1] / 'src/tasks/onetime/special_kibo_scan_task.py'


def task_ast():
    module = ast.parse(TASK_PATH.read_text(encoding='utf-8'), filename=str(TASK_PATH))
    return next(node for node in module.body if isinstance(node, ast.ClassDef)
                and any(isinstance(child, ast.FunctionDef) and child.name == '_minimap_pose_tier'
                        for child in node.body))


def offline_task_type(clock):
    """Compile unchanged production methods into an init-free, backend-free type."""
    names = {'_patrol_minimap_locate', '_patrol_minimap_landmark_locate',
             '_patrol_minimap_frame_hook', '_minimap_pose_tier',
             '_minimap_coordinate_anchor_eligible', '_patrol_track_localization_stability',
             '_patrol_localization_stable', '_patrol_minimap_reset_localization_state',
             '_patrol_trace', '_patrol_record_minimap_estimate', '_special_capture',
             '_patrol_watch_blend_weight', '_verify_tp_cache_with_trusted_fix'}
    methods = [node for node in task_ast().body if isinstance(node, ast.FunctionDef) and node.name in names]
    cls = ast.ClassDef(name='OfflineTask', bases=[], keywords=[], body=methods, decorator_list=[])
    globals_ = {'time': clock, 'math': __import__('math'), 'Point': Point,
                'minimap_localization_quality': minimap_localization_quality,
                'CALIBRATION_STRATEGY_BIGMAP_ONLY': '仅大地图',
                'CALIBRATION_STRATEGY_MINIMAP_ONLY': '仅小地图'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(TASK_PATH), 'exec'), globals_)
    return globals_['OfflineTask']


def quality(score=.8, **kwargs):
    return minimap_localization_quality(score=score, trusted_score=.35, watch_score=.25,
        units_per_meter=2., method='route_ncc', captured_at=100., **kwargs)


class QualityPolicyTests(unittest.TestCase):
    def test_high_score_is_navigation_trusted_not_absolute(self):
        q = quality(.99)
        self.assertEqual(q.navigation_tier, 'trusted')
        self.assertGreater(q.uncertainty_units, 0)
        self.assertFalse(q.absolute_verified)
        self.assertTrue(q.uncertainty_is_conservative)
        self.assertEqual(q.uncertainty_basis, 'uncalibrated_conservative_allowance')
        self.assertFalse(q.coordinate_anchor_eligible(frame_stamp=100., now=100.1, units_per_meter=2.))

    def test_score_boundaries_preserve_navigation_tiers(self):
        for score, tier in ((.35, 'trusted'), (.349, 'watch'), (.25, 'watch'), (.249, 'unavailable')):
            with self.subTest(score=score):
                self.assertEqual(quality(score).navigation_tier, tier)

    def test_landmark_source_and_original_method_are_preserved(self):
        q = quality(.99, source='minimap_landmark')
        self.assertEqual(q.navigation_tier, 'watch')
        self.assertEqual(q.to_dict()['source'], 'minimap_landmark')
        self.assertEqual(q.method, 'route_ncc')
        self.assertEqual(q.match_score, .99)

    def test_invalid_scores_scale_and_timestamp_rejected(self):
        base = dict(score=.8, trusted_score=.35, watch_score=.25, units_per_meter=2., method='ncc')
        for key, value in (('score', float('nan')), ('trusted_score', float('inf')),
                           ('watch_score', float('-inf')), ('units_per_meter', 0.),
                           ('units_per_meter', -1.), ('captured_at', float('nan'))):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                minimap_localization_quality(**{**base, key: value})

    def measured(self, **kwargs):
        return replace(quality(), uncertainty_units=6., absolute_verified=True,
            absolute_evidence_id='original-map-frame-100', uncertainty_is_conservative=False,
            uncertainty_basis='independent_same_frame_bigmap', **kwargs)

    def test_independent_same_frame_evidence_can_pass_player_gate(self):
        q = self.measured()
        self.assertTrue(q.coordinate_anchor_eligible(frame_stamp=100., now=100.75, units_per_meter=2.))
        self.assertEqual(q.absolute_evidence_id, 'original-map-frame-100')

    def test_documented_calibration_can_pass_without_changing_provenance(self):
        q = replace(self.measured(), uncertainty_basis='measured_minimap_calibration',
                    absolute_evidence_id='map-version/calibration-evidence')
        self.assertTrue(q.coordinate_anchor_eligible(frame_stamp=100., now=100.1, units_per_meter=2.))
        self.assertEqual(q.source, 'minimap_terrain')
        self.assertEqual(q.method, 'route_ncc')

    def test_verified_flag_alone_is_not_calibration(self):
        for q in (replace(quality(), absolute_verified=True),
                  replace(self.measured(), absolute_evidence_id=None),
                  replace(self.measured(), uncertainty_is_conservative=True),
                  replace(self.measured(), uncertainty_basis='stable_samples')):
            with self.subTest(q=q):
                self.assertFalse(q.coordinate_anchor_eligible(frame_stamp=100., now=100.1, units_per_meter=2.))

    def test_freshness_same_frame_and_nonzero_uncertainty_gate(self):
        q = self.measured()
        for stamp, now, units, error in ((99., 100.1, 2., 6.), (100., 100.751, 2., 6.),
                (100., 99.9, 2., 6.), (100., 100.1, 0., 6.), (100., 100.1, 2., 0.),
                (100., 100.1, 2., -1.), (100., 100.1, 2., 20.01),
                (100., 100.1, 2., float('nan')), (100., float('inf'), 2., 6.)):
            with self.subTest(stamp=stamp, now=now, units=units, error=error):
                self.assertFalse(replace(q, uncertainty_units=error).coordinate_anchor_eligible(
                    frame_stamp=stamp, now=now, units_per_meter=units))
        self.assertTrue(replace(q, uncertainty_units=20.).coordinate_anchor_eligible(
            frame_stamp=100., now=100.1, units_per_meter=2.))

    def test_unverified_high_score_cannot_project_even_near_center(self):
        q = quality(.99)
        result = project_minimap_icon((0., 0.), pixel_radius=100., radius_m=60.,
            units_per_meter=2., pose=(10., 20.), pose_error=q.uncertainty_units,
            pose_verified=q.coordinate_anchor_eligible(frame_stamp=100., now=100.1, units_per_meter=2.))
        self.assertFalse(result.coordinate_eligible)
        self.assertEqual(result.reason, 'pose_unverified')

    def test_45m_and_10m_projection_limits(self):
        for distance, error, eligible in ((45., 20., True), (45.01, 20., False), (0., 20.01, False)):
            with self.subTest(distance=distance, error=error):
                result = project_minimap_icon((distance / 60. * 100., 0.),
                    pixel_radius=100., radius_m=60., units_per_meter=2., pose=(10., 20.),
                    pose_error=error, pose_verified=True)
                self.assertEqual(result.coordinate_eligible, eligible)

    def test_edge_clamped_icon_is_bearing_only(self):
        # A rim icon's drawn radius is not its distance: never a coordinate, even inside 45m.
        for distance in (40., 50.):
            with self.subTest(distance=distance):
                result = project_minimap_icon((distance / 60. * 100., 0.),
                    pixel_radius=100., radius_m=60., units_per_meter=2., pose=(10., 20.),
                    pose_error=0., pose_verified=True, edge_clamped=True)
                self.assertFalse(result.coordinate_eligible)
                self.assertIsNone(result.position)
                self.assertEqual((result.coordinate_status, result.reason), ("edge_bearing_only", "edge_clamped"))


class TaskQualityIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimpleNamespace(perf_counter=lambda: 100.1, time=lambda: 200.)
        self.task = offline_task_type(self.clock)()
        self.task._patrol_units = 2.
        self.task.LOC_STABILITY_JUMP_METERS = 12.
        self.task.LOC_STABILITY_MIN_SAMPLES = 5
        self.task.config = {}
        self.task._patrol_strategy_cfg = dict(strategy='大地图+小地图', trusted=.35, watch=.25)
        self.task.log_info = Mock()
        self.task.info_set = Mock()
        self.task._diagnostic_screen = lambda _frame: 'world'
        self.task._minimap_localizations = 0
        self.task._patrol_minimap_reset_localization_state()
        self.task._minimap_prior = ((0., 0.), 99.)
        self.task._minimap_prediction = (0., 0.)
        self.task._minimap_last_attempt_stamp = 100.
        self.task._patrol_last_world_stamp = 100.
        self.frame = SimpleNamespace(ndim=3)
        self.task._minimap_matcher = SimpleNamespace(locate=lambda *_a, **_kw: ((4., 6.), .9, 'route_ncc'),
                                                   locate_landmark=lambda *_a, **_kw: None)

    def locate(self, score=.9, method='route_ncc'):
        self.task._minimap_matcher.locate = lambda *_a, **_kw: ((4., 6.), score, method)
        self.assertTrue(self.task._patrol_minimap_locate(self.frame))
        self.task._minimap_pose_stamp = 100.
        return self.task._minimap_pose_quality

    def test_real_matcher_path_nonzero_error_does_not_break_trusted_tier(self):
        q = self.locate()
        self.assertEqual(self.task._minimap_pose_tier(), 'trusted')
        self.assertEqual(self.task._minimap_pose_error, q.uncertainty_units)
        self.assertGreater(self.task._minimap_pose_error, 0)
        self.assertFalse(self.task._minimap_coordinate_anchor_eligible(100.))
        self.assertEqual(q.method, 'route_ncc')

    def test_zero_error_does_not_promote_watch(self):
        self.locate(.3)
        self.task._minimap_pose_error = 0.
        self.assertEqual(self.task._minimap_pose_tier(), 'watch')
        self.assertFalse(self.task._minimap_coordinate_anchor_eligible(100.))

    def test_stable_samples_never_promote_absolute_quality(self):
        for _ in range(20):
            q = self.locate(.3)
        self.assertTrue(self.task._patrol_localization_stable())
        self.assertEqual(q.navigation_tier, 'watch')
        self.assertEqual(q.uncertainty_units, 90.)
        self.assertFalse(self.task._minimap_coordinate_anchor_eligible(100.))

    def test_landmark_real_fallback_keeps_provenance_watch_only(self):
        self.task._minimap_matcher.locate = lambda *_a, **_kw: None
        self.task._minimap_matcher.locate_landmark = lambda *_a, **_kw: ((4., 6.), .99, 'blue_crystal_offset')
        self.assertTrue(self.task._patrol_minimap_locate(self.frame))
        self.task._minimap_pose_stamp = 100.
        q = self.task._minimap_pose_quality
        self.assertEqual(q.source, 'minimap_landmark')
        self.assertEqual(q.method, 'blue_crystal_offset')
        self.assertEqual(self.task._minimap_pose_tier(), 'watch')
        self.assertFalse(q.absolute_verified)

    def test_stale_future_or_wrong_frame_quality_has_no_tier(self):
        q = self.locate()
        for stamp in (99., 100.2):
            self.task._minimap_pose_stamp = stamp
            self.assertIsNone(self.task._minimap_pose_tier())
        self.task._minimap_pose_stamp = 100.
        self.task._minimap_pose_quality = replace(q, captured_at=99.99)
        self.assertIsNone(self.task._minimap_pose_tier())

    def test_missing_quality_does_not_fall_back_to_zero_error_trust(self):
        self.locate()
        self.task._minimap_pose_quality = None
        self.task._minimap_pose_error = 0.
        self.assertIsNone(self.task._minimap_pose_tier())

    def test_real_frame_hook_uses_navigation_tier_not_error_sentinel(self):
        self.task._minimap_last_attempt_stamp = None
        result = self.task._patrol_minimap_frame_hook(self.frame, Point(0., 0.))
        self.assertEqual(result, Point(4., 6.))
        self.assertTrue(self.task._minimap_new_pose)
        self.assertGreater(self.task._minimap_pose_error, 0)
        self.assertEqual(self.task._minimap_pose_tier(), 'trusted')
        # Reusing a frame cannot produce new evidence or fuse twice.
        result = self.task._patrol_minimap_frame_hook(self.frame, Point(1., 1.))
        self.assertEqual(result, Point(1., 1.))
        self.assertFalse(self.task._minimap_new_pose)
        self.assertEqual(self.task._minimap_localizations, 1)

    def test_anchor_reset_discards_quality_without_faking_calibration(self):
        self.locate()
        self.task._patrol_minimap_reset_localization_state(
            SimpleNamespace(position=Point(4., 6.)), 3.)
        self.assertIsNone(self.task._minimap_pose_quality)
        self.assertIsNone(self.task._minimap_pose_tier())

    def fusion_environment(self, score):
        q = self.locate(score)
        self.task._minimap_new_pose = True
        self.task._special_pose_error = 4.
        self.task._special_capture = Mock()
        self.task._patrol_loc_stability_samples = [(4., 6., 100.)] * 20
        function = next(node for node in task_ast().body if isinstance(node, ast.FunctionDef)
                        and node.name == '_patrol_follow_route')
        loop = next(node for node in ast.walk(function) if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name) and node.test.id == 'new_trusted'
                    and any(isinstance(child, ast.Assign) and any(isinstance(t, ast.Name)
                            and t.id == 'frame_pose' for t in child.targets) for child in node.body))
        parent = next(node for node in ast.walk(function) if isinstance(getattr(node, 'body', None), list)
                      and loop in node.body)
        start = parent.body.index(loop)
        nodes = []
        for node in parent.body[start:]:
            nodes.append(node)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == '_special_capture':
                break
        env = dict(self=self.task, new_trusted=q.navigation_tier == 'trusted', fused_tier=q.navigation_tier,
            guard_stamp=100., guard_frame=self.frame, latest_trusted_position=None, latest_trusted_stamp=None,
            frame_pose=None, estimate=Point(1., 2.), last_trusted_at=90., blind_distance=42., cursor=0, route=[{}],
            controller=SimpleNamespace(speed=10., heading=None), learning=SimpleNamespace(speed=12.), Point=Point,
            motion_after=lambda _stamp: (Point(2., 3.), .5))
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(TASK_PATH), 'exec'), env)
        return q, env

    def test_production_trusted_fusion_retains_uncertainty_and_navigation_renewal(self):
        q, env = self.fusion_environment(.9)
        self.assertEqual(env['estimate'], Point(6., 9.))
        self.assertEqual(env['last_trusted_at'], 100.)
        self.assertEqual(env['blind_distance'], 6.)
        self.assertEqual(self.task._special_pose_error, q.uncertainty_units + 1.75)
        capture = self.task._special_capture.call_args.kwargs
        self.assertEqual(capture['pose_error'], q.uncertainty_units)
        self.assertEqual(capture['pose'], (4., 6.))
        self.assertFalse(capture['pose_verified'])
        self.assertFalse(self.task._special_pose_verified)

    def test_production_watch_fusion_half_renews_blind_budget(self):
        """watch 档折半续期盲推预算（用户 2026-10-27 定案）。

        原设计只有 trusted 才续期，弱纹理地图全程只有 watch，15 秒预算
        必然耗尽 → "飞一会就开大地图校准"。折中：watch 是真实观测、
        能纠漂，但精度只有 45m，所以只把已飞时间往回拨一半。

        夹具：guard_stamp=100，last_trusted_at=90（已盲推 10 秒），
        blind_distance=42。折半后 → last_trusted_at=95（剩余 5 秒）、
        blind_distance=21。
        绝对坐标锚定门槛不变：latest_trusted_* 仍必须是 None。
        """
        q, env = self.fusion_environment(.3)
        self.assertGreaterEqual(self.task._special_pose_error, q.uncertainty_units)
        self.assertEqual(env['last_trusted_at'], 95.)
        self.assertEqual(env['blind_distance'], 21.)
        self.assertIsNone(env['latest_trusted_position'])
        self.assertIsNone(env['latest_trusted_stamp'])
        self.assertFalse(self.task._special_capture.call_args.kwargs['pose_verified'])

    def test_real_capture_chain_leaves_special_and_egg_sensed_only(self):
        q = self.locate(.99)
        frame = np.zeros((108, 192, 3), dtype=np.uint8)
        (mx, my), _ = minimap_icon_geometry(192, 108)
        # 3px at this 0.1 scale is 30px at 1080p: off the player cursor, well inside 45m.
        center = (mx + 3., my)
        icon = MinimapIconObservation(center, (3., 0.), 90., False, .99, 'synthetic')
        # No constructors/capture/input/flush: real evidence store methods only.
        store = SpecialKiboSightings.__new__(SpecialKiboSightings)
        store.units, store.radius_m = 2., 60.
        store.candidates, store.records, store.last_seen, store._pending_evidence = [], [], {}, {}
        journal = self.task._discoveries = DiscoveryJournal(
            detector=SimpleNamespace(detect=lambda *_a, **_kw: []), sightings=store, egg_path=None,
            map_id='island', units_per_meter=2., radius_m=60., report={}, log=Mock(), ocr=Mock(),
            show_count=Mock(), clock=self.clock)
        journal._egg_notify_last = 200.
        journal._world_marker_seen = 100.1  # Avoid unrelated world-marker detectors.
        with patch('src.image.minimap_special_icon.detect_special_minimap', return_value=[icon]), \
             patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[icon]), \
             patch('src.image.minimap_special_icon.can_exclude_special_minimap', return_value=False):
            self.task._special_capture(frame, force=True, pose=(4., 6.),
                pose_error=q.uncertainty_units, frame_stamp=100.,
                pose_verified=self.task._minimap_coordinate_anchor_eligible(100.))
        for record in (store.records[0], journal.eggs[0]):
            self.assertFalse(record['player_pose_verified'])
            self.assertFalse(record['coordinate_eligible'])
            self.assertIsNone(record['coordinate_anchor'])
            self.assertEqual(record['player_pose_uncertainty_units'], q.uncertainty_units)

    def test_stable_batch_tail_has_no_blind_or_anchor_grace_reset(self):
        function = next(node for node in task_ast().body if isinstance(node, ast.FunctionDef)
                        and node.name == '_patrol_follow_route')
        branch = next(node for node in ast.walk(function) if isinstance(node, ast.If)
            and isinstance(node.test, ast.BoolOp)
            and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr == '_patrol_localization_stable' for child in ast.walk(node.test))
            and any(isinstance(child, ast.Continue) for child in node.body))
        # Execute the unchanged production branch inside a one-iteration loop.
        self.task._special_pose_error = 90.
        self.task._patrol_post_anchor_grace = False
        self.task._patrol_record_minimap_estimate = Mock()
        env = dict(self=self.task, estimate=Point(4., 6.), before=None, time=self.clock,
            batch_held=1., periodic_interval=60., last_trusted_at=90., blind_distance=42.,
            stopped_anchor_pending=False, uuid4=lambda: SimpleNamespace(hex='offline'),
            Measurement=lambda *a, **kw: SimpleNamespace(args=a, **kw))
        self.task._wasd_context = None
        loop = ast.For(target=ast.Name(id='_once', ctx=ast.Store()),
            iter=ast.Tuple(elts=[ast.Constant(value=0)], ctx=ast.Load()), body=branch.body, orelse=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), str(TASK_PATH), 'exec'), env)
        self.assertEqual(env['last_trusted_at'], 90.)
        self.assertEqual(env['blind_distance'], 42.)
        self.assertFalse(env['stopped_anchor_pending'])
        self.assertFalse(self.task._patrol_post_anchor_grace)

    def test_estimate_trace_retains_quality_provenance_but_never_daily_confirmation(self):
        q = self.locate(.9, 'original_match_method')
        self.task._first_report = {'calibration_strategy': {}, 'trajectory': []}
        self.task._special_pose_error = q.uncertainty_units
        self.task._patrol_store = SimpleNamespace(record_estimated_position=Mock(), record_verified_position=Mock())
        self.task._patrol_map_id = 'synthetic'
        self.task._wasd_session = 'offline'
        self.task._patrol_record_minimap_estimate(None, Point(4., 6.))
        trace = self.task._first_report['trajectory'][-1]
        self.assertEqual(trace['kind'], 'estimated')
        self.assertEqual(trace['localization_quality']['method'], 'original_match_method')
        self.assertEqual(trace['localization_quality']['source'], 'minimap_terrain')
        self.assertFalse(trace['localization_quality']['absolute_verified'])
        self.task._patrol_store.record_verified_position.assert_not_called()


if __name__ == '__main__':
    unittest.main()
