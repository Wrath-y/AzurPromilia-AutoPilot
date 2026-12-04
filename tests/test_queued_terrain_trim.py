"""用 008 沐风小径的实录坐标复核连续升降和卡住判据；不读取玩家检查点。"""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.brain import Command
from src.autopilot.terrain_altitude import TerrainAltitudeLoop, vertical_delta_m
from src.map.wasd_navigation import SmoothAltitudeInterrupted
from src.tasks.route_action_execution import execute as execute_route_actions
from tests import test_aa_continuity as nav


# 6557…：计划表游标 5、6、7，依次到达时第一个下降尚在执行。
WAYPOINTS = ((1544.9, -1987.4), (1620.4, -1869.3), (1656., -1820.3), (1617.5, -1668.7))
ARRIVALS = ((1511.2247, -2004.0511), (1599.3688, -1901.2949), (1633.7836, -1850.2030))
# 由同次运行地面基准和此前已确认回执还原；报告显示值为 221.2 m。
SETTLED_Z = 221.16789


class QueuedTerrainTrimTests(unittest.TestCase):
    def setUp(self):
        self.r = AAPatrolRunner.__new__(AAPatrolRunner)
        self.r.route = [dict(x=x, y=y) for x, y in WAYPOINTS]
        self.r.task = SimpleNamespace(_patrol_recorded_path=False)
        self.r.experiment_selection = {'queued_terrain_trim': 'projected'}
        self.r.auto_report = {}
        self.r._vertical = None
        self.r._vertical_queue = deque()
        self.terrain = self.r._terrain_alt = TerrainAltitudeLoop(Path(__file__).resolve().parents[1], 'sprout_valley')
        self.terrain.est_z = SETTLED_Z
        self.assertTrue(self.terrain.enabled)

    @staticmethod
    def action(index, seconds, status):
        x, y = ARRIVALS[index]
        return dict(cursor=index, seconds=seconds, record=dict(x=x, y=y, status=status))

    def test_project_active_then_queued_descent_without_double_counting_elapsed_height(self):
        first = self.r._trim_smooth_seconds(0, -5.9, ARRIVALS[0])
        self.assertEqual(first, -10.9)
        self.r._vertical = self.action(0, first, 'started')
        self.terrain.begin_vertical(-1., 10.)
        live_before = self.terrain.live_est_z(15.)
        second = self.r._trim_smooth_seconds(1, -2.5, ARRIVALS[1])
        self.assertEqual(second, -2.71)
        self.r._vertical_queue.append(self.action(1, second, 'queued'))
        for _ in range(2):
            self.assertEqual(self.r._trim_smooth_seconds(2, -6.6, ARRIVALS[2]), -1.03)
        self.assertEqual(self.terrain.est_z, SETTLED_Z)
        self.assertEqual(self.terrain.live_est_z(15.), live_before)
        self.assertEqual(self.r._vertical['record']['status'], 'started')
        self.assertEqual(self.r._vertical_queue[0]['record']['status'], 'queued')
        # 前序实际完成后切回已结算起点，避免规划时加过的高度再计入一次。
        self.terrain.on_smooth_vertical(first, ARRIVALS[0])
        self.r._vertical = None
        self.assertEqual(self.r._trim_smooth_seconds(2, -6.6, ARRIVALS[2]), -1.03)

    def test_mixed_directions_follow_queue_order_and_clamp_each_action(self):
        self.terrain.est_z = 130.
        self.r._vertical = self.action(0, -8., 'started')
        self.r._vertical_queue.append(self.action(1, 5., 'queued'))
        # 第一段下降会先触及地面上方的模型下界，后面的上升从该高度重新计算。
        settled = TerrainAltitudeLoop(Path(__file__).resolve().parents[1], 'sprout_valley')
        settled.est_z = 130.
        settled.on_smooth_vertical(-8., ARRIVALS[0])
        settled.on_smooth_vertical(5., ARRIVALS[1])
        self.assertGreater(settled.est_z, 130. + vertical_delta_m(-8., 'smooth') + vertical_delta_m(5., 'smooth'))
        expected = settled.trim_waypoint_seconds(self.r.route, 2, -6.6, 'smooth', ARRIVALS[2])
        self.assertEqual(self.r._trim_smooth_seconds(2, -6.6, ARRIVALS[2]), expected)
        self.assertEqual(self.terrain.est_z, 130.)

    def test_unknown_height_returns_authored_seconds_without_inventing_an_origin(self):
        self.terrain.end_vertical(unknown_height=True)
        self.r._vertical_queue.append(self.action(1, -2.71, 'queued'))
        self.assertEqual(self.r._trim_smooth_seconds(2, -6.6, ARRIVALS[2]), -6.6)
        self.assertIsNone(self.terrain.est_z)

    def test_authored_fallback_bypasses_only_queued_projection(self):
        self.r.experiment_selection['queued_terrain_trim'] = 'authored'
        self.assertEqual(self.r._trim_smooth_seconds(0, -5.9, ARRIVALS[0]), -10.9)
        self.r._vertical = self.action(0, -10.9, 'started')
        self.assertEqual(self.r._trim_smooth_seconds(1, -2.5, ARRIVALS[1]), -2.5)

    def queue_projected_zero(self, *, with_predecessor=True):
        fixture = nav.AAContinuityTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        r = fixture.runner
        for entry, point in zip(r.route, r.brain.route):
            entry.update(x=point.x, y=point.y)
        r.route[1].update(
            _actions_version=1, _single_vertical_action='legacy-9-ascend',
            altitude_seconds=1.4, altitude_mode='smooth',
            actions=[dict(id='legacy-9-ascend', kind='ascend', seconds=1.4, mode='smooth')],
        )
        r.task._patrol_action_done = set()
        r._terrain_alt = self.terrain
        r._terrain_alt.ground_z = lambda xy: 100.
        r._terrain_alt.est_z = 135.
        if with_predecessor:
            r._terrain_alt.est_z -= vertical_delta_m(2., 'smooth')
            r._vertical = dict(token=1, seconds=2., release_seen_at=None,
                               record=dict(x=0., y=0., hold_receipt=dict(deadline=12.)))
        fixture.fix(.77)
        fixture.fix(.97)
        st = fixture.sample(1.)
        offer, reason = r._can_start_vertical(st.t, st)
        self.assertEqual(reason, '')
        self.assertEqual(offer['seconds'], 0.)
        r._queue_vertical(offer, st)
        self.assertFalse(r.task._patrol_altitude_done or r.task._patrol_action_done)
        r.brain.cursor = 2
        return r, st

    def test_projected_zero_waits_for_its_turn_and_never_dispatches_keys(self):
        r, st = self.queue_projected_zero()
        r._terrain_alt.on_smooth_vertical(2., st.position)
        r._vertical = None
        r._start_vertical(st.t, st, Command(hold=True, continue_only=True))
        self.assertFalse(r._vertical_queue)
        self.assertEqual(r.task._patrol_altitude_done, {1})
        self.assertEqual(r.task._patrol_action_done, {'legacy-9-ascend'})
        self.assertEqual(r._terrain_alt.est_z, 135.)
        r.act.start_vertical.assert_not_called()

    def test_zero_without_predecessor_is_not_replayed_by_v1_action_executor(self):
        r, st = self.queue_projected_zero(with_predecessor=False)
        r._start_vertical(st.t, st, Command(hold=True, continue_only=True))
        record, = r.report['altitude_actions']
        self.assertEqual((record['status'], record['action_id'], record['planned_seconds']),
                         ('skipped', 'legacy-9-ascend', 1.4))
        self.assertEqual(r.task._patrol_action_done, {'legacy-9-ascend'})
        # 经过 v1 动作列表的实际消费者；它按动作 ID 去重，不能因列表仍有 1.4 秒而补按。
        r.task._patrol_budget = Mock(side_effect=AssertionError('已结算的动作不能再次进入派发'))
        r.task._patrol_waypoint_altitude = Mock()
        execute_route_actions(r.task, r.route[1], 1, st.position)
        r.task._patrol_waypoint_altitude.assert_not_called()
        r.act.start_vertical.assert_not_called()

    def test_failed_predecessor_does_not_credit_a_queued_zero(self):
        r, _ = self.queue_projected_zero()
        r._abort_vertical('vertical_stuck')
        self.assertFalse(r._vertical_queue or r.task._patrol_altitude_done or r.task._patrol_action_done)
        self.assertEqual(r.report['altitude_actions'][0]['status'], 'not_dispatched')
        r.act.start_vertical.assert_not_called()

    def test_skip_with_short_predecessor_receipt_cannot_complete_or_issue_a_new_press(self):
        r, st = self.queue_projected_zero()
        r._terrain_alt.on_smooth_vertical(.5, st.position)
        r._vertical = None
        with self.assertRaises(SmoothAltitudeInterrupted) as exc:
            r._start_vertical(st.t, st, Command(hold=True, continue_only=True))
        self.assertEqual(exc.exception.reason, 'terrain_skip_unconfirmed')
        self.assertFalse(r.task._patrol_altitude_done or r.task._patrol_action_done)
        r.act.start_vertical.assert_not_called()

    def test_stalled_native_displacement_still_blocks_active_vertical(self):
        # 同次运行中止前 1.8s 内的原生 SIFT 采样；即使估计器仍预测在飞也要停键。
        self.r._raw_fixes = [
            (27617.8963723, (1734.86, -1325.47)), (27618.1605364, (1733.06, -1316.86)),
            (27618.4107965, (1734.50, -1317.65)), (27618.6610566, (1731.27, -1316.26)),
            (27618.8974186, (1729.33, -1316.09)), (27619.1615803, (1727.57, -1315.40)),
            (27619.4118401, (1729.69, -1316.36)),
        ]
        self.r.est = SimpleNamespace(heading=SimpleNamespace(hold_since=27565.9))
        self.r.brain = SimpleNamespace(cursor=11)
        self.r.units, self.r.speed = 3.2768, 31.88293632
        self.r._envelope = lambda st: 'ok'
        self.r._recovery_envelope = lambda st, cmd: 'ok'
        self.r._room = lambda *args: True
        st = SimpleNamespace(holding=True, speed_gain=.954525327)
        self.assertEqual(self.r._vertical_path_block(27619.7064783, st, 27620.), 'vertical_stuck')
