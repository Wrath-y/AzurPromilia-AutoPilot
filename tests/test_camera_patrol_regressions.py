"""镜头巡航状态机回归：编译生产方法，不导入/调用游戏输入后端。

对应 2026-10-28 两次 float - None 停机：成功转向漏返回值，盲推分支
落入停车转向重试。只用假 Flight 和时钟；不依赖用户配置、日志或截图。
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.map.camera_steering import CameraSteeringController
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError


TASK_PATH = Path(__file__).resolve().parents[1] / 'src/tasks/onetime/special_kibo_scan_task.py'
CAMERA_MODE = '转镜头 + W（实验）'


def offline_type(clock):
    """执行真实转向方法及其巡航调用块，不实例化生产任务或捕获器。"""
    tree = ast.parse(TASK_PATH.read_text(encoding='utf-8'), filename=str(TASK_PATH))
    task = next(node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == 'SpecialKiboScanTask')
    methods = {node.name: node for node in task.body if isinstance(node, ast.FunctionDef)}
    follow = methods['_patrol_follow_route']
    candidates = [node for node in ast.walk(follow) if isinstance(node, ast.If)
                  and ast.unparse(node.test).startswith('not new_trusted or ')
                  and 'camera_pose_stamp' in ast.unparse(node.test)]
    if len(candidates) != 1:
        raise AssertionError('生产停车转向门控位置不唯一，必须人工复核回归提取器')
    gate = candidates[0]
    siblings = None
    for parent in ast.walk(follow):
        for _, value in ast.iter_fields(parent):
            if isinstance(value, list) and gate in value:
                siblings = value[value.index(gate):]
                break
        if siblings is not None:
            break
    if siblings is None:
        raise AssertionError('生产门控未找到其调用上下文')

    # 仅构造输入状态；下面的分支、成功/失败返回及计时器使用均来自生产 AST。
    window = ast.parse("""
def stopped_window(self, camera, decision, *, new_trusted=False, fused_tier=None):
    camera_pose_stamp = None
    guard_stamp = now = time.perf_counter()
    camera_turn_since = camera_pause_since = now
    camera_attempts = 1
    blind_exhausted = False
    estimate = Point(0., 0.)
    target = Point(-100., -80.)
    key, bearing_error = None, None
    controller = SimpleNamespace(heading=camera.heading)
    stuck_positions = []
    for _ in range(1):
        pass
    return {'key': key, 'blind_exhausted': blind_exhausted,
            'camera_pause_since': camera_pause_since, 'attempts': camera_attempts}
""").body[0]
    window_loop = next(node for node in window.body if isinstance(node, ast.For))
    window_loop.body = deepcopy(siblings)
    cls = ast.ClassDef(name='OfflineTask', bases=[], keywords=[], decorator_list=[],
                       body=[deepcopy(methods['_patrol_camera_yaw']), window])
    namespace = {'time': clock, 'math': math, 'asdict': asdict, 'Point': Point,
                 'SimpleNamespace': SimpleNamespace, 'NavigationError': NavigationError,
                 'PATROL_CONTROL_CAMERA': CAMERA_MODE}
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(module, str(TASK_PATH), 'exec'), namespace)
    return namespace['OfflineTask']


class CameraPatrolRegressionTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimpleNamespace(perf_counter=lambda: 100., sleep=Mock())
        self.task = offline_type(self.clock)()
        self.task._patrol_control_settings = {'mode': CAMERA_MODE}
        self.task._patrol_active_route_id = 'offline-route'
        self.task._first_report = {'camera_steering': {'events': []}}
        self.task._patrol_budget = Mock()
        self.task._patrol_cruise_guard = Mock(return_value=True)
        self.task._patrol_localization_stable = Mock(return_value=False)
        self.task.log_info = Mock()
        self.task.loop = Mock(return_value=[])
        self.task._flight = SimpleNamespace(camera_yaw=Mock(return_value=True),
                                           verify=Mock(return_value=True))
        self.camera = CameraSteeringController(215., pixels_per_degree=15.,
                                               deadzone_deg=3., max_pixels=400)
        self.decision = self.camera.plan(218.4)

    def test_successful_stopped_yaw_returns_true_not_none(self):
        result = self.task._patrol_camera_yaw(self.camera, self.decision)
        self.assertIs(result, True, '派发成功必须明确返回 True，不能被调用方当成失败')
        self.assertEqual(self.camera.turn_epoch, 1)
        event = self.task._first_report['camera_steering']['events'][-1]
        self.assertEqual(event['status'], 'dispatched')
        self.assertFalse(event['heading_measured'], '派发确认仍不等于真实航向测量')
        self.assertFalse(self.task._special_pose_verified)

    def test_unconfirmed_yaw_returns_false_without_committing_heading(self):
        self.task._flight.camera_yaw.return_value = False
        result = self.task._patrol_camera_yaw(self.camera, self.decision)
        self.assertIs(result, False)
        self.assertEqual(self.camera.heading, 215.)
        self.assertEqual(self.camera.turn_epoch, 0)
        event = self.task._first_report['camera_steering']['events'][-1]
        self.assertEqual(event['status'], 'unconfirmed')
        self.assertNotIn('heading_after', event)

    def test_missing_localization_continues_blind_without_stopped_yaw(self):
        result = self.task.stopped_window(self.camera, self.decision)
        self.assertEqual(result['key'], 'W')
        self.assertFalse(result['blind_exhausted'])
        self.assertIsNone(result['camera_pause_since'])
        self.task._flight.camera_yaw.assert_not_called()
        self.assertEqual(self.camera.turn_epoch, 0)

    def test_watch_without_new_evidence_does_not_fall_through_to_yaw(self):
        for stable in (False, True):
            with self.subTest(stable=stable):
                self.task._patrol_localization_stable.return_value = stable
                self.task._flight.camera_yaw.reset_mock()
                camera = CameraSteeringController(215., pixels_per_degree=15.,
                                                  deadzone_deg=3., max_pixels=400)
                result = self.task.stopped_window(camera, self.decision,
                                                 fused_tier='watch')
                self.assertEqual(result['key'], 'W')
                self.assertFalse(result['blind_exhausted'])
                self.task._flight.camera_yaw.assert_not_called()

    def test_fresh_evidence_uses_stopped_yaw_once(self):
        result = self.task.stopped_window(self.camera, self.decision, new_trusted=True,
                                         fused_tier='trusted')
        self.task._flight.camera_yaw.assert_called_once()
        self.assertEqual(self.camera.turn_epoch, 1)
        self.assertFalse(result['blind_exhausted'])
        self.assertIsNone(result['key'])

    def test_unconfirmed_fresh_yaw_waits_without_false_heading(self):
        self.task._flight.camera_yaw.return_value = False
        result = self.task.stopped_window(self.camera, self.decision, new_trusted=True,
                                         fused_tier='trusted')
        self.assertFalse(result['blind_exhausted'])
        self.assertEqual(self.camera.heading, 215.)
        self.assertEqual(self.camera.turn_epoch, 0)
        self.clock.sleep.assert_called_once_with(.05)

    def test_settling_input_gate_failure_is_not_silently_retried(self):
        self.task.loop.return_value = [None]
        self.task._flight.verify.return_value = False
        with self.assertRaisesRegex(NavigationError, '镜头停稳等待时输入门控拒绝'):
            self.task._patrol_camera_yaw(self.camera, self.decision)
        self.task._flight.camera_yaw.assert_called_once()

    def test_wrong_control_mode_never_dispatches(self):
        self.task._patrol_control_settings = {'mode': '固定镜头 WASD'}
        with self.assertRaises(NavigationError):
            self.task._patrol_camera_yaw(self.camera, self.decision)
        self.task._flight.camera_yaw.assert_not_called()


if __name__ == '__main__':
    unittest.main()
