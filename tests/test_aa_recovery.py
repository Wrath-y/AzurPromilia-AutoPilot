"""搜索先验恢复的反例：重复假峰、旧帧、扩窗耗尽、独立锚边界。"""
from dataclasses import replace
import unittest

from src.autopilot.aa_recovery import RecoveryConfig, SearchPriorRecovery
from src.autopilot.localizer import Fix
from src.inference.contracts import FrameContext
from src.map.geometry import Point
from src.map.wasd_navigation import Context, Measurement


class PriorRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.context = Context('felis', 'north_up', '907', 'session')
        self.recovery = SearchPriorRecovery(self.context, run_id='run', route_id='202', epoch=1,
            config=RecoveryConfig(units_per_meter=1.))
        self.recovery.seed(Measurement(Point(0, 0), 100., 'anchor', self.context, True),
            frame=FrameContext('anchor',100.,run_id='run',route_id='202'))

    def frame(self, i):
        return FrameContext(f'f{i}', 100.+i*.2, sequence=i, run_id='run', route_id='202')

    def offer(self, i, position, predicted=(0., 0.)):
        frame = self.frame(i)
        return self.recovery.offer(Fix(position, 1., frame.captured_at, accepted=True), frame,
            context=self.context, epoch=1, predicted=predicted, now=frame.captured_at+.05,
            predicted_at=frame.captured_at)

    def test_three_consistent_far_peaks_do_not_reset_or_become_measurements(self):
        for i in (1, 2, 3):
            result = self.offer(i, (100., 100.))
            self.assertFalse(result.accepted)
            self.assertEqual(result.reason, 'innovation_quarantined')
        request = self.recovery.next_search(predicted=(100., 100.), now=100.7)
        self.assertEqual(request.prior, (0, 0))
        self.assertEqual(request.reference_captured_at, 100.)
        self.assertEqual(request.reference_frame_id, 'anchor')
        self.assertFalse(request.is_measurement)

    def test_recovery_accepts_only_fresh_reachable_fix_with_original_stamp(self):
        self.offer(1, (100., 100.))
        result = self.offer(2, (3., 0.), predicted=(3., 0.))
        self.assertTrue(result.accepted)
        self.assertEqual(result.captured_at, 100.4)
        self.assertFalse(result.absolute_verified)
        request = self.recovery.next_search(predicted=(4., 0.), now=100.5)
        self.assertEqual(request.stage, 'predicted_local')
        self.assertEqual(request.reference_captured_at, 100.4)

    def test_repeat_frame_stale_source_and_context_do_not_extend_anchor(self):
        self.assertTrue(self.offer(1, (1., 0.)).accepted)
        self.assertEqual(self.offer(1, (1., 0.)).reason, 'duplicate_or_out_of_order')
        frame = self.frame(2)
        fix = Fix((1., 0.), 1., frame.captured_at, accepted=True)
        for changed in (replace(frame, run_id='other'), replace(frame, route_id='203')):
            result = self.recovery.offer(fix, changed, context=self.context, epoch=1,
                                         predicted=(1., 0.), now=100.5)
            self.assertEqual(result.reason, 'context_mismatch')
        result = self.recovery.offer(fix, frame, context=self.context, epoch=1,
                                     predicted=(1., 0.), now=101.3)
        self.assertEqual(result.reason, 'source_stale_or_mismatch')
        self.assertEqual(self.recovery.next_search(predicted=(1., 0.), now=103.3).stage,
                         'independent_anchor_required')

    def test_current_pose_cannot_be_paired_with_older_source_frame(self):
        frame = self.frame(1)
        fix = Fix((1., 0.), 1., frame.captured_at, accepted=True)
        result = self.recovery.offer(fix, frame, context=self.context, epoch=1,
            predicted=(1., 0.), predicted_at=frame.captured_at+.1, now=frame.captured_at+.1)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, 'same_source_prediction_required')

    def test_expansion_is_finite_and_never_retimes_saved_position(self):
        self.offer(1, (100., 100.))
        requests = [self.recovery.next_search(predicted=None, now=100.5) for _ in range(5)]
        self.assertEqual([r.stage for r in requests], ['last_good_local', 'last_good_local',
            'last_good_expanded', 'last_good_expanded', 'independent_anchor_required'])
        self.assertEqual([r.radius for r in requests[:4]], [45., 45., 90., 90.])
        self.assertTrue(all(r.reference_captured_at == 100. for r in requests))
        self.assertTrue(all(not r.is_measurement for r in requests))

    def test_only_explicit_new_independent_anchor_can_move_reference_far(self):
        self.offer(1, (100., 100.))
        for verified, source in ((False, 'bigmap_player_marker'), (True, 'fused')):
            with self.assertRaises(ValueError):
                self.recovery.seed(Measurement(Point(100, 100), 100.5, 'fake', self.context, verified, source),
                    frame=FrameContext('fake',100.5,run_id='run',route_id='202'))
        self.recovery.seed(Measurement(Point(100, 100), 100.5, 'bigmap2', self.context, True),
            frame=FrameContext('bigmap2',100.5,run_id='run',route_id='202'))
        self.assertEqual(self.recovery.next_search(predicted=None, now=100.6).prior, (100, 100))
        with self.assertRaises(ValueError):
            self.recovery.seed(Measurement(Point(0, 0), 100., 'old', self.context, True),
                frame=FrameContext('old',100.,run_id='run',route_id='202'))
        with self.assertRaises(ValueError):
            self.recovery.seed(Measurement(Point(0, 0), 101., 'mixed-clock', self.context, True),
                frame=FrameContext('mixed-clock',101.,clock_domain='monotonic',run_id='run',route_id='202'))


if __name__ == '__main__':
    unittest.main()
