"""实录事件及合成时钟：只读比较两版积压策略，不连接设备。"""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from src.map.input_timeline import Edge, ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt
from src.tasks.input_track_policy import RECORDED_V32, RECORDED_V31
from src.tasks.input_track_tolerant import _require_lease
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock, Rig


ROOT = Path(__file__).resolve().parents[1]
READY = ROOT/'out/recorded-reliability-31-local-20261122/ready/data'
RUN = '05ac15e5126b443684289527f7d98f1f'


class RecordedDrainTests(unittest.TestCase):
    def test_v31_two_slow_mouse_receipts_then_actual_burst(self):
        library = READY/'special_kibo_outputs/patrol_routes.json'
        summary = READY/f'checkpoints/short_full_patrol/{RUN}/summary.json'
        if not library.is_file() or not summary.is_file():
            self.skipTest('需要 v31 本机只读录制与运行摘要')
        route = json.loads(library.read_bytes())['maps']['sprout_valley']['routes']['r-efed79f5']
        report = json.loads(summary.read_bytes())['input_track_runs'][0]['dispatch_diagnostics']
        rows = {x['seq']: x for x in report['recent']}
        plan = compile_timeline(route['input_track'], route['waypoints'], air_speed=907)
        self.assertEqual(report['first_failure']['seq'], 112)
        for policy, complete in ((RECORDED_V31, False), (RECORDED_V32, True)):
            with self.subTest(policy=policy.version):
                clock, io, diag = Clock(), MemoryIO(), rt.dispatch_diagnostics()
                owner = rt.Owner(io, lambda: True, plan.duration+10., clock=clock, policy=policy)
                owner.valid_until = plan.duration+5.
                turn = io.turn

                def turn_with_delay(dx, dy, permission):
                    seq = len(io.events)+1
                    if seq in (110, 111):
                        recorded = rows[seq]
                        self.assertEqual((dx, dy), tuple(recorded['value']))
                        clock.now = recorded['send_at']
                        result = turn(dx, dy, permission)
                        clock.now = recorded['finished_at']
                        return result
                    if seq == 112:
                        clock.now = rows[112]['wake_at']
                    return turn(dx, dy, permission)

                io.turn = turn_with_delay
                try:
                    if complete:
                        rt.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, diag, clock)
                        self.assertEqual(len(io.events), 4414)
                        self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
                        self.assertEqual(diag['dense_drains'], 1)
                    else:
                        with self.assertRaisesRegex(ReplayDenied, '积压鼠标总量超限'):
                            rt.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, diag, clock)
                        self.assertEqual(diag['processed'], 111)
                        self.assertEqual(diag['first_failure']['seq'], 112)
                        self.assertEqual(diag['first_failure']['state'], 'not_sent')
                        self.assertIn('积压鼠标总量超限', diag['first_failure']['reason'])
                    self.assertEqual(diag['peak_backlog_packets'], 9)
                    self.assertEqual(diag['peak_backlog_motion'], 53)
                    self.assertAlmostEqual(diag['peak_backlog_source_ms'], 63.)
                finally:
                    owner.close()

    def test_dense_micro_changes_can_reverse_but_do_not_cancel_absolute_budget(self):
        for count, accepted in ((9, True), (12, True), (13, False)):
            rig = Rig()
            rig.clock.now = .09
            edges = [Edge(i*.006, 'turn', ((1 if i % 2 else -1)*5, 1)) for i in range(count)]
            if accepted:
                rig.run(edges)
                self.assertEqual(rig.values(), [(e.kind, e.value) for e in edges])
                self.assertEqual(rig.diag['dense_drains'], 1)
            else:
                with self.assertRaisesRegex(ReplayDenied, '总量超限'):
                    rig.run(edges)
                self.assertEqual(rig.values(), [])

    def test_visual_branch_keeps_actual_first_failure_and_distinguishes_expiry(self):
        owner = SimpleNamespace(error='输入轨回放：积压鼠标总量超限')
        for clock in (lambda: .14, lambda: .81):
            with self.assertRaisesRegex(ReplayDenied, '积压鼠标总量超限'):
                _require_lease(owner, .8, '连续视觉缺口超过控制许可', clock)
        owner.error = None
        _require_lease(owner, .8, '连续视觉缺口超过控制许可', lambda: .14)
        with self.assertRaisesRegex(ReplayDenied, '连续视觉缺口'):
            _require_lease(owner, .8, '连续视觉缺口超过控制许可', lambda: .81)

    def test_release_failure_does_not_change_first_abort_reason(self):
        rig = Rig()
        rig.owner.apply(Edge(0., 'down', 'W', until=1.), 0.)
        rig.on_emit = lambda kind, value: kind != 'up'
        rig.owner.abort('鼠标拒绝')
        rig.owner.abort('之后取消')
        self.assertEqual(rig.owner.error, '鼠标拒绝')
        self.assertIn('松键未确认', rig.owner.release_error)
        rig.on_emit = lambda kind, value: True
        rig.owner.close()
        self.assertEqual(rig.owner.error, '鼠标拒绝')
