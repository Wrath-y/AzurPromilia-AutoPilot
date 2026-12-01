"""B模拟物理的动作延迟与回摆为声明压力假设，不发输入。"""
from dataclasses import replace
import math
import unittest

from src.autopilot.geometry import angle_diff
from src.autopilot.sim import SimProfile, _Truth, _turn_character, _release_character


class ResponsePhysicsTests(unittest.TestCase):
    def test_zero_options_preserve_original_angle_step(self):
        profile=SimProfile()
        truth=_Truth(0.,0.,heading=350.,holding=True)
        original=350.
        for index in range(1,80):
            target=25. if index<40 else 330.
            gap=angle_diff(target,original)
            original=(original+max(-profile.turn_rate*.01,min(profile.turn_rate*.01,gap)))%360.
            _turn_character(truth,profile,index*.01,.01,target)
            self.assertEqual(truth.heading,original)
        before=truth.heading
        _release_character(truth,profile)
        self.assertEqual(truth.heading,before)

    def test_each_W_start_delay_does_not_reset_during_continuous_hold(self):
        profile=replace(SimProfile(),action_start_delay_s=.3)
        truth=_Truth(0.,0.,holding=True,hold_since=1.)
        _turn_character(truth,profile,1.2,.1,90.)
        self.assertEqual(truth.heading,0.)
        _turn_character(truth,profile,1.4,.1,90.)
        self.assertAlmostEqual(truth.heading,9.)
        _turn_character(truth,profile,1.5,.1,90.)
        self.assertAlmostEqual(truth.heading,18.)
        truth.hold_since=2.
        _turn_character(truth,profile,2.2,.1,90.)
        self.assertAlmostEqual(truth.heading,18.)

    def test_rebound_is_limited_to_actual_turn_and_only_once(self):
        profile=replace(SimProfile(),release_rebound_deg=12.)
        for direction in (-1,1):
            truth=_Truth(0.,0.,heading=358.,holding=True)
            _turn_character(truth,profile,.1,.1,(358.+direction*90.)%360.)
            self.assertAlmostEqual(angle_diff(truth.heading,358.),direction*9.)
            _release_character(truth,profile)
            truth.holding=False
            self.assertAlmostEqual(truth.heading,358.)
            _release_character(truth,profile)
            self.assertAlmostEqual(truth.heading,358.)
        truth=_Truth(0.,0.,heading=40.,holding=True,turn_since_hold=30.)
        _release_character(truth,profile)
        self.assertEqual(truth.heading,28.)


if __name__=='__main__':
    unittest.main()
