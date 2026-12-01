"""巡航冲刺判定契约。

用户需求（2026-10）：

* 设置里的开关（``冲刺加速``）+ CD（默认 6s，游戏技能 5.5s，留冗余）。
* **转折点、精确调参、接近航点时不要冲刺**。
* 正常直飞时用，缩短航线耗时。

关键约束：冲刺额外位移**不得进入速度增益学习**，否则 ``MotionLearning``
会把"冲刺"误学成"速度变快"，污染后续所有盲飞推算。
"""
import unittest

from src.map.patrol_sprint import (MAX_SPRINT_SECONDS,
                                   SPRINT_MIN_HELD_SECONDS,
                                   SPRINT_MIN_REMAINING_METERS,
                                   DEFAULT_SPRINT_COOLDOWN, should_sprint)


def _base(**over):
    kw = dict(enabled=True, now=100.0, last_sprint_at=0.0, cooldown=6.0,
              direction_held='W', remaining_meters=200.0, must_reach=False,
              held_seconds=3.0, trusted=True, turning=False)
    kw.update(over)
    return should_sprint(**kw)


class SprintAllowTests(unittest.TestCase):
    def test_straight_cruise_with_margin_is_allowed(self):
        self.assertTrue(_base().allowed)

    def test_cooldown_default_is_six_seconds(self):
        self.assertEqual(DEFAULT_SPRINT_COOLDOWN, 6.0)

    def test_sprint_cap_is_bounded(self):
        self.assertLessEqual(MAX_SPRINT_SECONDS, 2.0)


class SprintDenyTests(unittest.TestCase):
    def test_disabled_in_settings(self):
        self.assertFalse(_base(enabled=False).allowed)

    def test_not_flying_straight(self):
        for key in ('A', 'S', 'D', 'WA', 'WD', None):
            self.assertFalse(_base(direction_held=key).allowed, key)

    def test_turning_blocks_sprint(self):
        d = _base(turning=True)
        self.assertFalse(d.allowed)
        self.assertIn("turning", d.reason)

    def test_untrusted_localization_blocks_sprint(self):
        """盲飞中冲刺会把误差放大。"""
        d = _base(trusted=False)
        self.assertFalse(d.allowed)
        self.assertIn("not trusted", d.reason)

    def test_must_reach_blocks_sprint(self):
        d = _base(must_reach=True)
        self.assertFalse(d.allowed)
        self.assertIn("must-reach", d.reason)

    def test_near_waypoint_reserves_precise_approach(self):
        d = _base(remaining_meters=SPRINT_MIN_REMAINING_METERS - 1)
        self.assertFalse(d.allowed)
        self.assertIn("precise approach", d.reason)

    def test_young_segment_waits_for_speed_settle(self):
        d = _base(held_seconds=SPRINT_MIN_HELD_SECONDS - 0.01)
        self.assertFalse(d.allowed)
        self.assertIn("too young", d.reason)

    def test_cooldown_respected(self):
        d = _base(now=100.0, last_sprint_at=96.0, cooldown=6.0)
        self.assertFalse(d.allowed)
        self.assertIn("cooldown", d.reason)

    def test_cooldown_expires(self):
        self.assertTrue(_base(now=100.0, last_sprint_at=94.0, cooldown=6.0).allowed)


class BoundaryTests(unittest.TestCase):
    def test_exact_remaining_threshold_allowed(self):
        self.assertTrue(_base(remaining_meters=SPRINT_MIN_REMAINING_METERS).allowed)

    def test_exact_held_threshold_allowed(self):
        self.assertTrue(_base(held_seconds=SPRINT_MIN_HELD_SECONDS).allowed)

    def test_decision_is_pure(self):
        """同一输入重复调用结果一致（无内部状态）。"""
        a = _base()
        b = _base()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
