"""Gemini v66 抗中断融合跟飞 A/B 对照与安全底线离线回归（纯内存设备，不发真实输入）。"""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

from src.autopilot.geometry import angle_diff, unit
from src.autopilot.heading_fusion import HeadingFusion
from src.map.input_timeline import Edge, ReplayDenied
from src.tasks.input_track_guard import ReplayRoom
from src.tasks.input_track_policy import RECORDED_DEFAULT
from src.tasks.input_track_replay import Observation, Owner
from src.tasks.recorded_follow import FollowPlan, follow
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock


class SimDevice(MemoryIO):
    """按实际持键与转向推进的纯内存飞行替身。"""

    def __init__(self, clock, *, speed=10.0, heading=0.0):
        super().__init__()
        self.clock = clock
        self.speed = speed
        self.xy = [0.0, 0.0]
        self.heading = heading
        self.commands = []

    def idle(self):
        return not self.held

    def down(self, key, permission):
        self.commands.append(('down', key, self.clock()))
        return super().down(key, permission)

    def up(self, key):
        self.commands.append(('up', key, self.clock()))
        return super().up(key)

    def turn(self, dx, dy, permission):
        self.commands.append(('turn', dx, self.clock()))
        ok = super().turn(dx, dy, permission)
        if ok:
            self.heading = (self.heading - dx / 15.0) % 360.0
        return ok

    def advance(self, seconds):
        if 'W' in self.held and 'S' not in self.held:
            ux, uy = unit(self.heading)
            self.xy[0] += seconds * self.speed * ux
            self.xy[1] += seconds * self.speed * uy
        self.clock.wait(seconds)


def build_plan(geometry, *, speed=10.0, vertical=()):
    distances = [0.0]
    for a, b in zip(geometry, geometry[1:]):
        distances.append(distances[-1] + math.dist(a, b))
    times = tuple(s / speed for s in distances)
    world = SimpleNamespace(
        boundary=((-100.0, -100.0), (250.0, -100.0), (250.0, 200.0), (-100.0, 200.0)),
        holes=(),
    )
    timeline = SimpleNamespace(times=times, duration=times[-1], origin_heading=0.0, samples=())
    return FollowPlan(
        timeline,
        tuple(geometry),
        tuple(distances),
        Edge(0.0, 'down', 'W', until=times[-1]),
        tuple(vertical),
        None,
        world,
        ReplayRoom.freeze(world, 700.0, 1.0),
        15.0,
        False,
    )


class SimObserver:
    def __init__(self, clock, device, *, step=0.08, modifier=None):
        self.clock = clock
        self.device = device
        self.step = step
        self.modifier = modifier or (lambda idx, fix: fix)
        self.frame = 1
        self.token = ('v66-test', 'route', 'map', 1)
        self.active_owner = None
        self.accepted = []
        self.published = []
        self.rejoin_stages = []

    def make_fix(self, *, world_lag=0.0):
        now = self.clock()
        return Observation(
            now,
            tuple(self.device.xy),
            0.2,
            'air',
            self.device.heading,
            now - world_lag,
            source='input_track_sift',
            frame_seq=self.frame,
            frame_id=self.frame,
            token=self.token,
            heading_sigma=1.5,
        )

    def observe(self):
        self.device.advance(self.step)
        self.frame += 1
        fix = self.make_fix()
        result = self.modifier(self.frame, fix)
        self._candidate = result
        return result

    def observe_control(self):
        return self.observe()

    def accept(self, fix):
        if fix is not getattr(self, '_candidate', None):
            raise ReplayDenied('输入轨回放：不能提交旧帧或复制的定位候选')
        self.accepted.append(fix)

    def publish(self, fix, elapsed):
        self.published.append((fix.frame_seq, elapsed))

    def begin_follow_rejoin(self, prior):
        pass

    def observe_rejoin(self, *, expanded):
        return self.observe()

    def set_follow_rejoin_owner(self, owner):
        self.active_owner = owner

    def end_follow_rejoin(self):
        pass

    def follow_rejoin_stage(self, text):
        self.rejoin_stages.append(text)

    def valid_context(self):
        return True


def run_follow(plan, *, speed=10.0, step=0.08, modifier=None, resilient=True, focus_fn=None):
    clock = Clock()
    clock.now = 10.0
    device = SimDevice(clock, speed=speed, heading=0.0)
    focused = focus_fn or (lambda: True)
    owner = Owner(device, focused, clock() + max(20.0, plan.timeline.duration * 2.5),
                  clock=clock, policy=RECORDED_DEFAULT)
    observer = SimObserver(clock, device, step=step, modifier=modifier)
    first = observer.make_fix()
    report = {}
    try:
        result = follow(plan, owner, observer, first, units=1.0, report=report,
                        clock=clock, wait=device.advance, watch=False, resilient=resilient)
        return True, result, report, device
    except ReplayDenied as exc:
        return False, str(exc), report, device
    finally:
        owner.close()


class ResilientFollowV66Tests(unittest.TestCase):
    def test_heading_fusion_unit_yaw_and_cog(self):
        hf = HeadingFusion()
        hf.reset(0.0, 1.5, 1.0, xy=(0.0, 0.0), xy_sigma=0.2)
        hf.predict_yaw(15.0, 1.1)
        est = hf.estimate(1.15)
        self.assertIsNotNone(est)
        self.assertAlmostEqual(est.heading, 15.0, places=2)
        # 连续按 20° 方向前进，COG 应将估计航向平滑拉向 20°。
        hf.update_position((2.8, 1.02), 0.2, 1.3, units=1.0, moving_forward=True)
        est2 = hf.estimate(1.35)
        self.assertIsNotNone(est2)
        self.assertEqual(est2.source, 'cog_fused')
        self.assertGreater(est2.heading, 16.0)
        # 超过无箭头上限（2.5s）后必须返回 None 触发安全降级。
        self.assertIsNone(hf.estimate(4.0))

    def test_ab_long_arrow_blackout_v46_v55_v64(self):
        """复现 v46/v55/v64：1.8s 连续箭头失读但 SIFT 位置正常。v65 停机，v66 平滑飞完。"""
        plan = build_plan(((0.0, 0.0), (60.0, 0.0)), speed=10.0)

        def blackout(frame, fix):
            # 第 10–32 帧（约 1.76s）箭头持续低分拒识，SIFT 位置完全正常。
            if 10 <= frame <= 32:
                return replace(fix, heading=None, heading_sigma=None)
            return fix

        ok_old, _, report_old, _ = run_follow(plan, modifier=blackout, resilient=False)
        ok_new, _, report_new, _ = run_follow(plan, modifier=blackout, resilient=True)
        # v65 被迫触发箭头跳过与停机/刹车重接；v66 靠融合航向零停机、零跳过平滑飞完。
        self.assertGreater(report_old['observations']['skipped']['heading'], 0)
        self.assertTrue(not ok_old or len(report_old['stopped_recovery']['attempts']) >= 1)
        self.assertTrue(ok_new, report_new)
        self.assertEqual(len(report_new['stopped_recovery']['attempts']), 0)
        self.assertEqual(report_new['observations']['skipped']['heading'], 0)
        self.assertGreater(report_new['heading_fusion']['fused_fallbacks'], 15)
        self.assertGreater(report_new['heading_fusion']['cog_updates'], 5)

    def test_ab_latency_and_ocr_lag_v45_v51_v63(self):
        """复现 v45/v51/v63：后台世界 OCR 延迟 1.1s + 单次定位尖峰 0.8s。v65 停机，v66 通过。"""
        plan = build_plan(((0.0, 0.0), (55.0, 0.0)), speed=10.0)

        def laggy(frame, fix):
            # 第 15–28 帧模拟后台 OCR 迟迟未更新（world_stamp 落后 1.1s）。
            if 15 <= frame <= 28:
                return replace(fix, world_stamp=fix.stamp - 1.1)
            # 第 35–42 帧（0.64s）模拟 SIFT 短暂断档返回 None。
            if 35 <= frame <= 42:
                return None
            return fix

        ok_old, _, _, _ = run_follow(plan, modifier=laggy, resilient=False)
        ok_new, _, report_new, _ = run_follow(plan, modifier=laggy, resilient=True)
        self.assertFalse(ok_old)
        self.assertTrue(ok_new, report_new)

    def test_ab_sharp_bend_high_speed_v41_v53_v57(self):
        """复现 v41/v53/v57：高速 14m/s 过 90° 急弯。v66 连续弯道带宽防外甩，顺利通过。"""
        plan = build_plan(((0.0, 0.0), (35.0, 0.0), (35.0, 45.0)), speed=14.0)
        ok_new, _, report_new, _ = run_follow(plan, speed=14.0, step=0.06, resilient=True)
        self.assertTrue(ok_new, report_new)
        max_cap = max((row['cap'] for row in report_new['corrections']), default=0.0)
        self.assertGreater(max_cap, 6.0)

    def test_tiered_cross_track_13m_rejoins_smoothly(self):
        """偏离 13m（落在 10–25m 主动回线带）：v66 不直接炸停，自动刹车回正并飞完。"""
        plan = build_plan(((0.0, 0.0), (70.0, 0.0)), speed=10.0)
        pushed = {'done': False}

        def push_sideways(frame, fix):
            if frame == 20 and not pushed['done']:
                pushed['done'] = True
                # 将外部状态侧推 13m（仅一次扰动）
                return replace(fix, xy=(fix.xy[0], 13.0))
            return fix

        clock = Clock()
        clock.now = 10.0
        device = SimDevice(clock, speed=10.0, heading=0.0)
        owner = Owner(device, lambda: True, clock() + 30.0, clock=clock, policy=RECORDED_DEFAULT)

        def perturb(frame, fix):
            if frame == 20 and not pushed['done']:
                pushed['done'] = True
                device.xy[1] = 13.0
                return replace(fix, xy=(device.xy[0], device.xy[1]))
            return fix

        observer = SimObserver(clock, device, step=0.08, modifier=perturb)
        first = observer.make_fix()
        report = {}
        try:
            res = follow(plan, owner, observer, first, units=1.0, report=report,
                         clock=clock, wait=device.advance, watch=False, resilient=True)
        finally:
            owner.close()
        self.assertEqual(res['status'], 'complete')
        self.assertGreaterEqual(len(report['stopped_recovery']['attempts']), 1)

    def test_safety_focus_loss_and_true_stall_still_stop(self):
        """安全底线验证：失焦立即停机松键；真实卡死超过 3.5s 仍必须停机松键。"""
        plan = build_plan(((0.0, 0.0), (60.0, 0.0)), speed=10.0)
        state = {'focused': True, 'frames': 0}

        def drop_focus(frame, fix):
            state['frames'] = frame
            if frame >= 12:
                state['focused'] = False
            return fix

        ok_focus, _, _, dev_focus = run_follow(
            plan, modifier=drop_focus, resilient=True, focus_fn=lambda: state['focused']
        )
        self.assertFalse(ok_focus)
        self.assertEqual(dev_focus.held, set())

        # 真实卡死：位置锁死在 (5, 0) 不动
        def stuck(frame, fix):
            if frame >= 8:
                return replace(fix, xy=(5.0, 0.0))
            return fix

        ok_stall, reason_stall, _, dev_stall = run_follow(plan, modifier=stuck, resilient=True)
        self.assertFalse(ok_stall)
        self.assertIn('失去实测前进进度', reason_stall)
        self.assertEqual(dev_stall.held, set())

    def test_terminal_early_brake_within_12m_completes(self):
        """复现 612m 实机尾段：完成松 W 与短 S 刹车后在距终点 7.85m 停稳，应正常确认完成。"""
        geometry = ((0.0, 0.0), (50.0, 0.0), (58.0, 0.0))
        distances = (0.0, 50.0, 58.0)
        times = (0.0, 5.0, 5.8)
        world = SimpleNamespace(
            boundary=((-100.0, -100.0), (200.0, -100.0), (200.0, 200.0), (-100.0, 200.0)),
            holes=(),
        )
        timeline = SimpleNamespace(times=times, duration=5.8, origin_heading=0.0, samples=())
        plan = FollowPlan(
            timeline,
            geometry,
            distances,
            Edge(0.0, 'down', 'W', until=5.0),
            (),
            Edge(5.1, 'down', 'S', until=5.25),
            world,
            ReplayRoom.freeze(world, 700.0, 1.0),
            15.0,
            False,
        )
        ok_new, res_new, report_new, _ = run_follow(plan, speed=10.0, step=0.08, resilient=True)
        self.assertTrue(ok_new, report_new)
        self.assertEqual(res_new['status'], 'complete')
        self.assertTrue(report_new.get('brake_confirmed'))
        self.assertGreater(report_new['endpoint_offset_m'], 6.0)
        self.assertLessEqual(report_new['endpoint_offset_m'], 12.0)


if __name__ == '__main__':
    unittest.main()
