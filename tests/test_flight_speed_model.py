"""G43镜头本次速度先验的时间线/比例/有界学习，纯数学不读屏。"""
import unittest

from src.map.flight_speed_model import FlightSpeedModel


def model():
    return FlightSpeedModel(43., 907., started_at=100.)


class PanelRatioTests(unittest.TestCase):
    def test_panel_907_is_not_907_world_units_per_second(self):
        speed=model()
        self.assertTrue(speed.observe_panel(886,100.1,now=100.2,satiety='green'))
        self.assertAlmostEqual(speed.speed_at(100.2),43.*886/907)
        self.assertLess(speed.speed_at(100.2),50.)
        self.assertEqual(speed.speed_at(100.15),43.)
        self.assertFalse(speed.snapshot(100.2)['actual_speed_verified'])

    def test_distinct_repeats_do_not_multiply_ratio_again(self):
        speed=model()
        for t in (100.1,100.4,100.7):
            self.assertTrue(speed.observe_panel(886,t,now=t+.02))
        self.assertAlmostEqual(speed.speed_at(100.8),43.*886/907)
        self.assertFalse(speed.observe_panel(886,100.7,now=100.8))

    def test_expiry_changes_future_interval_only_and_upper_never_shrinks(self):
        speed=model()
        self.assertFalse(speed.observe_panel(1100,100.1,now=100.1))
        self.assertTrue(speed.observe_panel(1100,100.4,now=100.4))
        self.assertAlmostEqual(speed.speed_at(115.39),43.*1100/907)
        self.assertEqual(speed.speed_at(115.4),43.)
        self.assertEqual(speed.changes_between(115.,116.),[115.,115.4,116.])
        self.assertGreater(speed.upper_at(115.4),speed.upper_at(100.05))

    def test_unconfirmed_increase_raises_only_future_safety_upper(self):
        speed=model()
        previous=speed.upper_at(100.05)
        self.assertFalse(speed.observe_panel(1200,100.1,now=100.1))
        self.assertEqual(speed.speed_at(100.1),43.)
        self.assertEqual(speed.upper_at(100.05),previous)
        self.assertGreater(speed.upper_at(100.1),previous)
        self.assertFalse(speed.events[-1]['nominal_speed_changed'])
        self.assertFalse(speed.events[-1]['panel_change_confirmed'])

    def test_big_change_needs_two_fresh_consistent_distinct_frames(self):
        speed=model()
        self.assertFalse(speed.observe_panel(600,100.1,now=100.1))
        self.assertFalse(speed.observe_panel(600,100.1,now=100.2))
        self.assertEqual(speed.speed_at(100.2),43.)
        self.assertTrue(speed.observe_panel(605,100.4,now=100.4))
        self.assertAlmostEqual(speed.speed_at(100.4),43.*605/907)
        self.assertGreaterEqual(speed.upper_at(100.4),43.*1.15)

    def test_old_big_change_candidate_cannot_confirm_later_drop(self):
        speed=model()
        self.assertFalse(speed.observe_panel(600,100.1,now=100.1))
        self.assertFalse(speed.observe_panel(600,140.,now=140.))
        self.assertEqual(speed.speed_at(140.),43.)

    def test_thirty_second_configured_cadence_can_confirm_two_distinct_reads(self):
        speed=model()
        self.assertFalse(speed.observe_panel(600,100.1,now=100.1))
        self.assertTrue(speed.observe_panel(600,130.1,now=130.1))
        self.assertAlmostEqual(speed.speed_at(130.1),43.*600/907)

    def test_future_stale_invalid_outlier_and_backwards_processing_are_rejected(self):
        for value,stamp,now in ((True,100.1,100.1),(0,100.1,100.1),
                (float('nan'),100.1,100.1),(900,101.,100.9),
                (900,100.1,101.),(9000,100.1,100.1)):
            with self.subTest(value=value):
                speed=model()
                self.assertFalse(speed.observe_panel(value,stamp,now=now))
                self.assertEqual(speed.speed_at(102.),43.)
        speed=model()
        speed.observe_panel(907,101.,now=101.)
        self.assertFalse(speed.observe_panel(886,101.1,now=100.9))

    def test_fresh_panel_increase_uses_correct_new_base_not_old_speed(self):
        speed=model()
        speed.observe_panel(886,100.1,now=100.1)
        speed.observe_panel(907,100.4,now=100.4)
        self.assertEqual(speed.speed_at(100.4),43.)

    def test_satiety_ratio_is_not_multiplied_on_top_of_panel(self):
        speed=model()
        speed.observe_panel(850,100.1,now=100.1,satiety='yellow')
        self.assertAlmostEqual(speed.speed_at(100.1),43.*850/907)

    def test_trimmed_history_cannot_use_future_state_for_old_motion(self):
        speed=model()
        for i in range(300):speed.observe_panel(907,101.+i,now=101.+i)
        self.assertLessEqual(len(speed.states),256)
        with self.assertRaises(ValueError):speed.speed_at(100.)


class RelativeSpeedTests(unittest.TestCase):
    def test_three_nonoverlapping_windows_adjust_at_most_ten_percent(self):
        speed=model()
        self.assertFalse(speed.observe_motion_speed(34.4,100.,101.5,now=101.5))
        self.assertFalse(speed.observe_motion_speed(34.4,101.5,103.,now=103.))
        self.assertTrue(speed.observe_motion_speed(34.4,103.,104.5,now=104.5))
        self.assertAlmostEqual(speed.speed_at(104.5),43.*.9)
        self.assertEqual(speed.speed_at(104.49),43.)
        self.assertGreaterEqual(speed.upper_at(104.5),43.*1.15)

    def test_pending_panel_change_cannot_also_be_absorbed_into_relative_gain(self):
        speed=model()
        self.assertFalse(speed.observe_panel(1100,100.1,now=100.1))
        for i in range(3):
            end=101.5+i*1.5
            self.assertFalse(speed.observe_motion_speed(43.*1100/907,100.+i*1.5,end,now=end))
        self.assertEqual(len(speed._motion_samples),0)
        self.assertEqual(speed.states[-1].motion_gain,1.)
        self.assertEqual(speed.last_rejection,'pending_panel_change_no_motion_learning')

    def test_new_panel_context_resets_gain_instead_of_double_counting_change(self):
        speed=model()
        for i in range(3):
            end=101.5+i*1.5
            speed.observe_motion_speed(34.4,100.+i*1.5,end,now=end)
        self.assertAlmostEqual(speed.states[-1].motion_gain,.9)
        speed.observe_panel(600,104.6,now=104.6)
        self.assertTrue(speed.observe_panel(600,104.9,now=104.9))
        self.assertEqual(speed.states[-1].motion_gain,1.)
        self.assertAlmostEqual(speed.speed_at(104.9),43.*600/907)
        self.assertTrue(speed.events[-1]['relative_gain_reset'])

    def test_stale_HUD_factor_is_not_absorbed_into_gain_and_multiplied_again(self):
        speed=model()
        speed.observe_panel(850,100.1,now=100.1)
        self.assertFalse(speed.observe_motion_speed(43.*850/907,115.1,116.6,now=116.6))
        self.assertEqual(speed.last_rejection,'stale_panel_no_relative_gain_learning')
        speed.observe_panel(850,116.7,now=116.7)
        self.assertAlmostEqual(speed.speed_at(116.7),43.*850/907)
        self.assertEqual(speed.states[-1].motion_gain,1.)

    def test_overlap_transient_window_stale_speed_and_outlier_do_not_learn(self):
        speed=model()
        speed.observe_motion_speed(40.,100.,101.5,now=101.5)
        for value,start,end,now in ((40.,101.,102.5,102.5),(40.,101.5,102.,102.),
                                   (40.,101.5,103.,104.),(100.,101.5,103.,103.)):
            self.assertFalse(speed.observe_motion_speed(value,start,end,now=now))
        self.assertEqual(speed.speed_at(104.),43.)

    def test_yaw_or_position_gap_reset_requires_three_new_windows(self):
        speed=model()
        speed.observe_motion_speed(40.,100.,101.5,now=101.5)
        speed.observe_motion_speed(40.,101.5,103.,now=103.)
        speed.reset_motion_windows('new_yaw_or_untrusted_position')
        self.assertFalse(speed.observe_motion_speed(40.,104.,105.5,now=105.5))
        self.assertEqual(speed.speed_at(105.5),43.)

    def test_panel_change_during_window_uses_time_weighted_nominal(self):
        speed=model()
        speed.observe_panel(850,100.75,now=100.75)
        expected=(43.*.75+43.*850/907*.75)/1.5
        self.assertFalse(speed.observe_motion_speed(expected,100.,101.5,now=101.5))
        self.assertAlmostEqual(speed._motion_samples[-1][1],1.)

    def test_inconsistent_windows_do_not_change_gain(self):
        speed=model()
        for i,g in enumerate((.6,1.,1.4)):
            self.assertFalse(speed.observe_motion_speed(43.*g,100.+i*1.5,101.5+i*1.5,now=101.5+i*1.5))
        self.assertEqual(speed.speed_at(104.5),43.)


if __name__=='__main__':unittest.main()
