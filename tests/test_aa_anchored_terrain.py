"""普通 AA 现有 SIFT 工作槽的双锚升降证据，使用合成小地图与内存时钟。"""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import experiment_registry
from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.aa_terrain_evidence import LocalTerrainResult
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import CRUISE
from src.autopilot.estimator import NavEstimator
from src.autopilot.localizer import Fix
from src.autopilot.pipeline import GuardState
from tests import test_anchored_terrain as pixels, test_autopilot_runtime as fixture


class AATerrainEvidenceTests(unittest.TestCase):
    def runner(self, mode='paired'):
        self.images = pixels.AnchoredTerrainTests()
        self.images.setUp()
        route = [dict(x=600., y=-500., point_id='start'),
                 dict(x=604., y=-930., point_id='climb', altitude_seconds=3.71, altitude_mode='smooth'),
                 dict(x=608., y=-1500., point_id='next', altitude_seconds=2., altitude_mode='smooth'),
                 dict(x=610., y=-1900., point_id='end')]
        config = {SCHEME_CONFIG_KEY: SCHEME_AA, experiment_registry.ANCHORED_TERRAIN_FIX_KEY: mode}
        with patch.object(fixture, 'AutopilotPatrolRunner', AAPatrolRunner):
            r, task, _, clock = fixture.make_runner(route, heading_offset=0., config=config)
        clock.t = 10.
        r.pipeline = r._pipeline_factory()
        r.pipeline.slow.submit = Mock(return_value=False)
        r.brain = AABrain(r.waypoints, r.bcfg, r.gcfg, start_cursor=1, now=9.)
        r.brain.phase = CRUISE
        r.guard = GuardState(clock=clock)
        r._resumed_at = 9.
        r.flight.MAX_ROUTE_VERTICAL_HOLD_SECONDS = 15.
        r.est = NavEstimator(r.ecfg, (600.,-900.), 3., 10., camera_yaw=270.)
        r.est.on_hold(True, 10.)
        r.est.pos.latest.x[2:] = (6., -30.)
        r.act = SimpleNamespace(holding=True, stats={'holds':1}, cancelled=lambda:False,
                                input_allowed=lambda _:True)
        r.localizer.corridor = SimpleNamespace(scale=.5)
        r.localizer.locate = Mock()
        self.source = {}
        task.metadata_for_frame = lambda frame: self.source.get(id(frame))
        r._last_fix_submit = -100.
        return r

    def submit(self, r, stamp, dx, dy, *, native=False, invalid=False, collect=True, raw=None):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[40:207, 61:228] = self.images.roi(dx, dy)
        self.source.clear()
        self.source[id(frame)] = SimpleNamespace(timestamp=stamp-.1 if invalid else stamp,
                                                sequence=round(stamp*100))
        r.clock.t = stamp+.015
        r._control_frame_stamp = stamp
        r.guard.update(stamp, 'world', 'airborne')
        r.est.pos.advance(stamp, (6.,-30.), .3, 2.)
        r.localizer.locate.return_value = (raw or (self.images.source(dx, dy, stamp) if native else
            Fix(None, float('inf'), stamp, reason='votes_outside_window')))
        r._perceive(frame, stamp)
        result = r.pipeline.fix.take()
        if collect and result is not None:
            r._on_fix(result)
        return result

    def pair(self, r):
        self.submit(r, 10., 0, 0, native=True)
        self.submit(r, 10.26, 1, 4, native=True)
        self.submit(r, 10.52, 2, 7)
        self.assertEqual(r._anchored_terrain.anchors, (10.,10.26))

    def test_actual_local_slot_grants_only_a_preverified_route_action_its_own_clock(self):
        r = self.runner()
        self.pair(r)
        fixes = list(r.est.recent_fixes)
        anchors = list(r._raw_fixes)
        journal = Mock(site_binding_enabled=True)
        r.task._discoveries = journal
        r.task._special_frame_source = lambda frame, stamp: {}
        fused = r.auto_report['stats']['fixes_fused']
        result = self.submit(r, 11., 3, 15)
        self.assertIsInstance(result, LocalTerrainResult)
        self.assertEqual(r.localizer.locate.call_count, 4)
        self.assertIsNotNone(r._anchored_terrain.proof)
        self.assertEqual(r.est.pos.last_fix_at, 10.26)
        self.assertEqual(r.auto_report['stats']['fixes_fused'], fused)
        self.assertEqual(r.est._last_fix_fusion['captured_at'], 10.26)
        self.assertEqual(list(r.est.recent_fixes), fixes)
        self.assertEqual(list(r._raw_fixes), anchors)
        self.assertEqual(r._tick_fix.reason, 'votes_outside_window')
        self.assertFalse(journal.accept_binding_fix.call_args.args[0].accepted)
        self.assertEqual(r._anchored_terrain.matcher.anchor_times, (10.,10.26))
        # 归档两次取证都早于真正入队数秒。到点申请先走原定位，用已有辅助帧绑定当前动作。
        r.clock.t = 14.515
        r._control_frame_stamp = 14.5
        r.guard.update(14.5, 'world', 'airborne')
        st = replace(r.est.state(r.clock.t), position=(604.,-930.), last_fix_at=10.26,
                     velocity=(0.,-r.speed), speed=r.speed, character_heading=270., camera_yaw=270.,
                     arrow_heading=270., arrow_captured_at=14.5, arrow_sigma=2., position_sigma=3.)
        r._tick_arrow = ArrowReading(270., sigma_deg=2.)
        with patch.object(r, '_room', return_value=True):
            offer, reason = r._can_start_vertical(st.t, st)
        self.assertIsNotNone(offer, reason)
        self.assertEqual(offer['proof'], 10.26)
        self.assertEqual(offer['terrain_proof'].captured_at, 11.)
        r._queue_vertical(offer, st)
        r.brain.cursor = 2
        r.brain._cursor_at = r.clock.t
        self.submit(r, 14.8, 4, 17)
        self.assertFalse(r._anchored_terrain.matcher.anchor_times)
        self.assertIsNone(r._anchored_terrain.proof)
        r.clock.t = 18.40
        r._control_frame_stamp = 18.38
        r.guard.update(18.38, 'world', 'airborne')
        st = replace(st, t=18.40, arrow_captured_at=18.38)
        self.assertIsNone(r._live_vertical_evidence(st.t, st, age=4.))
        self.assertEqual(r._vertical_source_deadline(st), 19.)
        self.assertEqual(r._live_vertical_evidence(st.t, st, age=4., allow_terrain=False), 'native_fix_missing')
        for field, value in (('cursor',3), ('scope',2), ('focus',False)):
            with self.subTest(field=field):
                target, attr = ((r.brain,'cursor') if field=='cursor' else
                                (r.est.pos,'generation') if field=='scope' else (r.act,'input_allowed'))
                with patch.object(target, attr, value if field!='focus' else lambda _:False):
                    self.assertAlmostEqual(r._vertical_source_deadline(st), 18.26)

    def test_rejects_stale_wrong_generation_bad_nis_and_unconfirmed_native(self):
        r = self.runner()
        self.pair(r)
        item = self.submit(r, 11., 3, 15, collect=False)
        self.assertTrue(item.candidate.accepted)
        rejected_before = list(r.est.pos._rejected)
        outlier = replace(item, candidate=replace(item.candidate, position=(1600., -1400.)))
        r._on_fix(outlier)
        self.assertIsNone(r._anchored_terrain.proof)
        self.assertEqual(list(r.est.pos._rejected), rejected_before)
        self.assertEqual(r.auto_report['anchored_terrain_evidence']['last_result'], 'innovation_gate')
        r.clock.t = 11.45
        r._on_fix(item)
        self.assertIsNone(r._anchored_terrain.proof)
        r.clock.t = 11.03
        r.brain.cursor = 2
        r._on_fix(item)
        self.assertIsNone(r._anchored_terrain.proof)
        r.brain.cursor = 1
        far = self.images.source(1, 1, 11.52)
        self.submit(r, 11.52, 4, 18, raw=replace(far, position=(2000., -2000.)))
        self.assertEqual(r.est._last_fix_fusion['reason'], 'gate')
        self.assertEqual(r._anchored_terrain.matcher.anchor_times, (10.,10.26))
        self.submit(r, 11.80, 5, 22, native=True, invalid=True)
        self.assertEqual(r._anchored_terrain.matcher.anchor_times, (10.,10.26))

    def test_fixed_native_pair_has_bounded_attempts_and_rollback_uses_one_job(self):
        for mode in ('paired','off'):
            with self.subTest(mode=mode):
                r = self.runner(mode)
                self.submit(r, 10., 0, 0, native=True)
                self.submit(r, 10.26, 1, 4, native=True)
                for i in range(1,21):
                    self.submit(r, 10.26+i*.26, 1+i, 4+i*2)
                self.assertEqual(r.localizer.locate.call_count, 22)
                self.assertEqual(r.est.pos.last_fix_at, 10.26)
                if mode == 'paired':
                    diag = r.auto_report['anchored_terrain_evidence']
                    self.assertGreater(diag['attempts'], 1)
                    self.assertLessEqual(diag['attempts'], 6)
                    self.assertLessEqual(diag['captured_at'], 14.)
                else:
                    self.assertIsNone(r._anchored_terrain)
                    self.assertNotIn('anchored_terrain_evidence', r.auto_report)
