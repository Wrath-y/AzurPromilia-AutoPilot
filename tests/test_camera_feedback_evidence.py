"""纯内存合成证据测试；不导入真实输入、sim、core 或用户数据。"""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

from src.map.camera_feedback_evidence import (
    MotionExposureLedger, MotionInterval, VelocityEvidence, infer_speed_upper,
)


def motion(start=10., end=11., *, key='W', epoch=1, origin=10., completed=None,
           released=None):
    return SimpleNamespace(key=key, epoch=epoch, pressed_at=origin, sampled_at=end,
                           elapsed_before=start-origin, elapsed_after=end-origin,
                           held_seconds=end-start, ended_at=completed,
                           released_at=released, release_confirmed=released is not None)


def velocity(**changes):
    evidence = VelocityEvidence(3., 4., 10., 10., 10., .5, 'certified',
                                'independent instantaneous error calibration',
                                measurement_kind='instantaneous')
    return replace(evidence, **changes)


class MotionExposureLedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = MotionExposureLedger()

    def test_empty_history_is_unknown(self):
        q = self.ledger.query(10., 12.)
        self.assertFalse(q.complete)
        self.assertEqual(q.w_seconds, 0.)
        self.assertEqual(q.unknown_intervals, ((10., 12.),))
        self.assertEqual(q.conservative_w_seconds, 2.)

    def test_released_w_exposure_survives_repeated_queries(self):
        self.ledger.append_motion(motion(completed=11., released=11.), now=12.)
        self.ledger.append(MotionInterval(11., 12., '', None, 11.), now=12.)
        before = self.ledger.record_count, self.ledger.watermark
        for _ in range(3):
            q = self.ledger.query(10., 12.)
            self.assertTrue(q.complete)
            self.assertEqual(q.w_seconds, 1.)
            self.assertTrue(q.w_intervals[0].release_confirmed)
            self.assertEqual(q.w_intervals[0].started_at, 10.)
        self.assertEqual(before, (self.ledger.record_count, self.ledger.watermark))

    def test_interval_clips_without_rewriting_epoch_events(self):
        self.ledger.append_motion(motion(end=13., completed=13., released=13.), now=13.)
        q = self.ledger.query(11., 12.)
        r = q.w_intervals[0]
        self.assertEqual((r.start, r.end, r.started_at, r.completed_at), (11., 12., 10., 13.))
        self.assertEqual(q.w_seconds, 1.)

    def test_same_epoch_overlap_replay_and_touch_merge(self):
        for m in (motion(), motion(), motion(10.5, 11.5), motion(11.5, 12.)):
            self.ledger.append_motion(m, now=12.)
        self.assertEqual(self.ledger.record_count, 1)
        self.assertEqual(self.ledger.query(10., 12.).w_seconds, 2.)

    def test_same_epoch_gap_not_invented_and_can_be_backfilled(self):
        self.ledger.append_motion(motion(11., 12.), now=12.)
        q = self.ledger.query(10., 12.)
        self.assertEqual(q.unknown_intervals, ((10., 11.),))
        self.assertEqual(q.w_seconds, 1.)
        self.ledger.append_motion(motion(), now=12.)
        self.assertTrue(self.ledger.query(10., 12.).complete)
        self.assertEqual(self.ledger.record_count, 1)

    def test_direction_motion_actual_piece_not_total_epoch(self):
        self.ledger.append_motion(motion(11., 12.), now=12.)
        self.assertEqual(self.ledger.query(11., 12.).w_seconds, 1.)
        self.assertEqual(self.ledger.query(10., 11.).w_seconds, 0.)

    def test_direction_switch_w_diagonal_and_s_receipt(self):
        self.ledger.append_motion(motion(key='WA', completed=11.), now=12.)
        self.ledger.append_motion(motion(11., 12., key='S', epoch=2, origin=11.,
                                         completed=12., released=12.), now=12.)
        q = self.ledger.query(10., 12.)
        self.assertTrue(q.complete)
        self.assertEqual(q.w_seconds, 1.)
        self.assertEqual(len(q.brakes), 1)
        b = q.brakes[0]
        self.assertEqual((b.epoch, b.started_at, b.completed_at, b.released_at), (2, 11., 12., 12.))
        self.assertTrue(b.release_confirmed)
        self.assertFalse(q.w_intervals[0].release_confirmed)

    def test_started_s_does_not_fake_completion_or_coverage(self):
        self.ledger.append_motion(motion(10., 10., key='S'), now=12.)
        q = self.ledger.query(10., 12.)
        self.assertIsNone(q.brakes[0].completed_at)
        self.assertFalse(q.brakes[0].release_confirmed)
        self.assertEqual(q.unknown_intervals, ((10., 12.),))

    def test_s_later_actual_completion_updates_receipt(self):
        self.ledger.append_motion(motion(key='S'), now=12.)
        self.ledger.append_motion(motion(11., 12., key='S', completed=12., released=12.), now=12.)
        q = self.ledger.query(10., 12.)
        self.assertEqual(len(q.brakes), 1)
        self.assertEqual(q.brakes[0].completed_at, 12.)
        self.assertTrue(q.brakes[0].release_confirmed)

    def test_conflicting_overlap_is_atomic(self):
        self.ledger.append_motion(motion(), now=12.)
        before = self.ledger.query(10., 12.)
        for m in (motion(key='S', epoch=2), motion(epoch=2), motion(key='WA')):
            with self.subTest(m=m), self.assertRaises(ValueError):
                self.ledger.append_motion(m, now=12.)
            self.assertEqual(self.ledger.query(10., 12.), before)

    def test_point_inside_other_epoch_rejected(self):
        self.ledger.append_motion(motion(), now=12.)
        with self.assertRaises(ValueError):
            self.ledger.append_motion(motion(10.5, 10.5, epoch=2, origin=10.5), now=12.)

    def test_epoch_event_conflicts_rejected(self):
        self.ledger.append_motion(motion(completed=11., released=11.), now=12.)
        for m in (motion(completed=12., released=12.), motion(origin=9.),
                  motion(11., 12.), motion(completed=11., released=12.)):
            with self.subTest(m=m), self.assertRaises(ValueError):
                self.ledger.append_motion(m, now=12.)

    def test_malformed_motion_is_rejected(self):
        for changes in ({'held_seconds': 99.}, {'sampled_at': 99.},
                        {'elapsed_before': -1.}, {'elapsed_after': math.nan}):
            m = motion()
            m.__dict__.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.ledger.append_motion(m, now=12.)
        self.assertEqual(self.ledger.record_count, 0)

    def test_future_nonfinite_and_reversed_times_rejected(self):
        for r in (MotionInterval(11., 10., 'W', 1, 10.),
                  MotionInterval(10., 13., 'W', 1, 10.),
                  MotionInterval(math.nan, 11., 'W', 1, 10.),
                  MotionInterval(10., 11., 'W', 1, 10., 9.)):
            with self.subTest(r=r), self.assertRaises(ValueError):
                self.ledger.append(r, now=12.)
        for pair in ((12., 10.), (10., math.inf), (math.nan, 12.)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                self.ledger.query(*pair)

    def test_release_requires_matching_actual_receipt(self):
        base = MotionInterval(10., 11., 'S', 1, 10.)
        for r in (replace(base, release_confirmed=True), replace(base, released_at=11.),
                  replace(base, released_at=11., release_confirmed=True),
                  replace(base, completed_at=12., released_at=11., release_confirmed=True)):
            with self.subTest(r=r), self.assertRaises(ValueError):
                self.ledger.append(r, now=12.)

    def test_idle_cannot_invent_motion_events(self):
        for r in (MotionInterval(10., 11., '', 1, 10.),
                  MotionInterval(10., 11., '', None, 10., 11.),
                  MotionInterval(10., 11., 'unknown', 1, 10.),
                  MotionInterval(10., 11., 'W', True, 10.)):
            with self.subTest(r=r), self.assertRaises(ValueError):
                self.ledger.append(r, now=12.)

    def test_clock_domain_checks_and_monotonic_now(self):
        with self.assertRaises(ValueError):
            self.ledger.append_motion(motion(), now=12., time_domain='wall')
        with self.assertRaises(ValueError):
            self.ledger.query(10., 12., time_domain='wall')
        self.ledger.append_motion(motion(), now=12.)
        with self.assertRaises(ValueError):
            self.ledger.prune(now=11.)
        with self.assertRaises(ValueError):
            self.ledger.append_motion(motion(), now=11.)

    def test_time_watermark_old_queries_explicitly_incomplete(self):
        ledger = MotionExposureLedger(retention_seconds=2.)
        ledger.append_motion(motion(end=14., completed=14., released=14.), now=14.)
        q = ledger.query(10., 14.)
        self.assertEqual(q.watermark, 12.)
        self.assertEqual(q.unknown_intervals, ((10., 12.),))
        self.assertEqual(q.w_seconds, 2.)
        self.assertEqual(q.w_intervals[0].started_at, 10.)
        self.assertTrue(ledger.query(12., 14.).complete)
        self.assertFalse(ledger.query(10., 10.).complete)
        with self.assertRaises(ValueError):
            ledger.append_motion(motion(), now=14.)
        ledger.prune(now=20.)
        self.assertEqual(ledger.record_count, 0)
        self.assertFalse(ledger.query(12., 14.).complete)

    def test_capacity_eviction_is_bounded_and_old_interval_unknown(self):
        ledger = MotionExposureLedger(max_records=2, retention_seconds=1000.)
        for i in range(100):
            ledger.append_motion(motion(i, i+1., epoch=i, origin=i), now=i+1.)
            self.assertLessEqual(ledger.record_count, 2)
        q = ledger.query(0., 100.)
        self.assertEqual(q.watermark, 98.)
        self.assertEqual(q.unknown_intervals, ((0., 98.),))
        self.assertEqual(q.w_seconds, 2.)
        self.assertEqual(q.conservative_w_seconds, 100.)
        self.assertTrue(ledger.query(98., 100.).complete)

    def test_query_after_latest_sample_does_not_extend_hold(self):
        self.ledger.append_motion(motion(), now=12.)
        q = self.ledger.query(10., 13.)
        self.assertEqual(q.w_seconds, 1.)
        self.assertEqual(q.unknown_intervals, ((11., 13.),))
        self.assertEqual(self.ledger.record_count, 1)

    def test_disjoint_s_epoch_keeps_original_receipt_without_filling_gap(self):
        self.ledger.append_motion(motion(10., 10.5, key='S'), now=13.)
        self.ledger.append_motion(motion(12., 12.5, key='S', completed=12.5,
                                         released=13.), now=13.)
        q = self.ledger.query(11., 12.)
        self.assertEqual(q.brakes[0].started_at, 10.)
        self.assertEqual(q.brakes[0].completed_at, 12.5)
        self.assertEqual(q.brakes[0].released_at, 13.)
        self.assertEqual(q.unknown_intervals, ((11., 12.),))
        self.assertEqual(q.conservative_w_seconds, 1.)
        self.assertEqual(self.ledger.query(12.6, 13.).brakes, ())

    def test_rejection_does_not_advance_now_or_watermark(self):
        ledger = MotionExposureLedger(retention_seconds=2.)
        ledger.append_motion(motion(), now=11.)
        before = ledger.query(10., 12.)
        with self.assertRaises(ValueError):
            ledger.append_motion(motion(epoch=2), now=100.)
        self.assertEqual(ledger.query(10., 12.), before)
        ledger.append(MotionInterval(11., 12., '', None, 11.), now=12.)
        self.assertTrue(ledger.query(10., 12.).complete)

    def test_idle_coverage_eviction_becomes_unknown_not_zero(self):
        ledger = MotionExposureLedger(retention_seconds=1.)
        ledger.append(MotionInterval(10., 12., '', None, 10.), now=12.)
        self.assertEqual(ledger.query(11., 12.).conservative_w_seconds, 0.)
        ledger.prune(now=14.)
        q = ledger.query(11., 12.)
        self.assertFalse(q.complete)
        self.assertEqual(q.conservative_w_seconds, 1.)
        self.assertEqual(q.w_intervals, ())

    def test_invalid_configuration(self):
        for kwargs in ({'max_records': 0}, {'max_records': True}, {'retention_seconds': 0.},
                       {'retention_seconds': math.inf}, {'time_domain': ''}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MotionExposureLedger(**kwargs)


class VelocityEvidenceTests(unittest.TestCase):
    def infer(self, v=None, ledger=None, **kwargs):
        defaults = dict(acceleration_bound=2., acceleration_source='declared W acceleration bound', now=12.)
        defaults.update(kwargs)
        return infer_speed_upper(v or velocity(), ledger or MotionExposureLedger(), **defaults)

    def test_recently_released_w_is_not_lost(self):
        ledger = MotionExposureLedger()
        ledger.append_motion(motion(completed=11., released=11.), now=12.)
        ledger.append(MotionInterval(11., 12., '', None, 11.), now=12.)
        result = self.infer(ledger=ledger)
        self.assertEqual(result.speed_upper, 7.5)
        self.assertEqual(result.quality, 'conditional_bound')
        self.assertIn('W-only speed growth', result.source)
        self.assertEqual((result.effective_at, result.now), (10., 12.))
        self.assertIn('independent instantaneous', result.source)
        self.assertIn('declared W acceleration bound', result.source)

    def test_missing_history_charged_full_unknown_duration(self):
        result = self.infer()
        self.assertEqual(result.speed_upper, 9.5)
        self.assertFalse(result.exposure.complete)
        self.assertEqual(result.exposure.conservative_w_seconds, 2.)

    def test_partial_unknown_and_w_union_no_double_charge(self):
        ledger = MotionExposureLedger()
        ledger.append_motion(motion(10.5, 11.), now=12.)
        ledger.append(MotionInterval(11.5, 12., '', None, 11.5), now=12.)
        result = self.infer(ledger=ledger)
        self.assertEqual(result.exposure.w_seconds, .5)
        self.assertEqual(result.exposure.conservative_w_seconds, 1.5)
        self.assertEqual(result.speed_upper, 8.5)

    def test_s_started_completed_and_released_never_imply_speed_reduction(self):
        for completed, released in ((None, None), (12., None), (12., 12.)):
            with self.subTest(completed=completed, released=released):
                ledger = MotionExposureLedger()
                ledger.append_motion(motion(end=12., key='S', completed=completed,
                                             released=released), now=12.)
                result = self.infer(ledger=ledger)
                self.assertEqual(result.speed_upper, 5.5)
                self.assertTrue(result.exposure.complete)

    def test_ols_residual_is_unknown_even_when_zero(self):
        v = VelocityEvidence(3., 4., 9., 11., 10., 0., 'residual_estimate', 'OLS residual only')
        result = self.infer(v=v)
        self.assertEqual(result.quality, 'unknown')
        self.assertTrue(math.isinf(result.speed_upper))

    def test_invalid_velocity_is_unknown(self):
        self.assertTrue(math.isinf(self.infer(v=velocity(quality='invalid', error=math.inf)).speed_upper))

    def test_cannot_certify_window_average_by_changing_label(self):
        with self.assertRaises(ValueError):
            velocity(measurement_kind='window_average')
        with self.assertRaises(ValueError):
            velocity(error=math.inf)

    def test_invalid_velocity_numbers_and_provenance(self):
        for changes in ({'vx': math.nan}, {'error': -1.}, {'error': math.nan},
                        {'effective_at': 12.}, {'source': ''}, {'time_domain': ''},
                        {'quality': 'guaranteed'}, {'measurement_kind': 'OLS'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                velocity(**changes)

    def test_inference_rejects_bad_acceleration_time_and_domain(self):
        for kwargs in ({'acceleration_bound': -1.}, {'acceleration_bound': math.inf},
                       {'acceleration_source': ''}, {'now': 9.}, {'now': math.nan},
                       {'time_domain': 'wall'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.infer(**kwargs)
        with self.assertRaises(ValueError):
            self.infer(v=velocity(time_domain='wall'))
        with self.assertRaises(ValueError):
            self.infer(v=velocity(window_end=13.))

    def test_custom_domain_and_zero_acceleration(self):
        ledger = MotionExposureLedger(time_domain='capture-clock')
        ledger.append(MotionInterval(10., 12., 'W', 1, 10.), now=12., time_domain='capture-clock')
        result = self.infer(v=velocity(time_domain='capture-clock'), ledger=ledger,
                            time_domain='capture-clock', acceleration_bound=0.)
        self.assertEqual(result.speed_upper, 5.5)

    def test_eviction_cannot_reduce_conservative_exposure(self):
        ledger = MotionExposureLedger(retention_seconds=1.)
        ledger.append_motion(motion(end=12.), now=12.)
        before = self.infer(ledger=ledger)
        ledger.prune(now=20.)
        after = self.infer(ledger=ledger)
        self.assertEqual(after.speed_upper, before.speed_upper)
        self.assertFalse(after.exposure.complete)


if __name__ == '__main__':
    unittest.main()
