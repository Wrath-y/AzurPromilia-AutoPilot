"""同线异常转身的离线反例，只调用导航状态机。"""
from dataclasses import replace
import math
import unittest

from src.autopilot.aa_brain import AABrain
from src.autopilot.brain import ALIGN, CRUISE, FAILED, PIVOT, STOPPING, BrainConfig, Waypoint
from src.autopilot.estimator import NavState
from src.autopilot.guidance import GuidanceConfig


class PivotCourseTests(unittest.TestCase):
    @staticmethod
    def brain(desired=128.1):
        angle = math.radians(desired)
        wp = Waypoint(500 * math.cos(angle), 500 * math.sin(angle), 12.)
        brain = AABrain([wp], BrainConfig(), GuidanceConfig(), departure=(0., 0.))
        brain.phase = PIVOT
        return brain

    @staticmethod
    def state(at, camera, arrow):
        return NavState(at, (0., 0.), (0., 0.), 1., 31., camera, 1., camera, 1.,
                        90., 1., 15., True, at, False, hold_seconds=1.5,
                        arrow_heading=arrow, arrow_captured_at=at, arrow_sigma=2.)

    def confirm(self, brain, heading, source):
        rad = math.radians(heading)
        for at in (.8, .95, 1.1):
            st = self.state(at, heading, heading if source == 'arrow' else None)
            # 位移分支只在最后一拍拥有跨度足够的两个定位，箭头分支独立积累三帧。
            fixes = [] if at < 1.1 else [
                dict(source='sift', captured_at=.5, position=(-21*math.cos(rad), -21*math.sin(rad)), sigma=1.),
                dict(source='sift', captured_at=1.1, position=(0., 0.), sigma=1.),
            ]
            cmd = brain.tick(at, st, fixes)
        return cmd

    def test_wrong_course_releases_before_steering_and_preserves_budget_for_realign(self):
        for source in ('arrow', 'sift'):
            with self.subTest(source=source):
                brain = self.brain()
                cmd = self.confirm(brain, 255.9, source)
                self.assertEqual(brain.phase, STOPPING)
                self.assertTrue(cmd.brake)
                self.assertFalse(cmd.hold)
                self.assertEqual(cmd.yaw_pixels, 0)
                self.assertFalse(brain.passed)
                self.assertFalse(any(e['event'] == 'pivot_end' for e in brain.events))
                decision = next(e for e in brain.events if e['event'] == 'aa_pivot_off_course')
                self.assertAlmostEqual(decision['course_gap'], 127.8, places=1)
                deadline = .8 + brain.cfg.pivot_max_s
                self.assertEqual(brain._alignment_deadline, deadline)
                for at in (1.3, 1.5, 1.7):
                    st = replace(self.state(at, 255.9, 255.9), speed=0., holding=False)
                    cmd = brain.tick(at, st, [])
                self.assertEqual(brain.phase, ALIGN)
                self.assertFalse(cmd.hold)
                self.assertNotEqual(cmd.yaw_pixels, 0)
                self.assertEqual(brain._alignment_deadline, deadline)
                brain.tick(deadline+.01, replace(st, t=deadline+.01), [])
                self.assertTrue(brain._retry_used)
                self.assertIsNotNone(brain._reconfirm)

    def test_final_wrong_course_retry_releases_and_cannot_restart_the_budget(self):
        brain = self.brain()
        brain._retry_used = True
        brain._recovery_deadline = 3.
        cmd = self.confirm(brain, 255.9, 'arrow')
        self.assertEqual((brain.phase, cmd.request, cmd.hold, cmd.yaw_pixels), (FAILED, 'fail', False, 0))
        self.assertTrue(any(e.get('code') == 'retry_off_course' for e in brain.events))

    def test_forward_course_continues_including_crossing_zero(self):
        for desired, heading in ((168.2, 198.5), (6., 351.), (180., 90.)):
            for source in ('arrow', 'sift'):
                with self.subTest(desired=desired, heading=heading, source=source):
                    brain = self.brain(desired)
                    cmd = self.confirm(brain, heading, source)
                    self.assertEqual(brain.phase, CRUISE)
                    self.assertTrue(cmd.hold)
                    self.assertFalse(cmd.brake)
                    self.assertIsNone(brain._alignment_deadline)

    def test_pivot_uses_next_leg_after_arc_switch(self):
        brain = self.brain(0.)
        brain.route.append(Waypoint(400., 0., 12.))
        brain._switched = True
        # 在折返段起点，上一入段为0°，下一出段为180°。
        for at in (.8, .95, 1.1):
            st = replace(self.state(at, 180., 180.), position=(500., 0.))
            cmd = brain.tick(at, st, [])
        self.assertEqual(brain.phase, CRUISE)
        self.assertTrue(cmd.hold)
        self.assertEqual(cmd.yaw_pixels, 0)


if __name__ == '__main__':
    unittest.main()
