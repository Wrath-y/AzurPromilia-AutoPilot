"""鼠标返回时限：本机实录只读，时钟和设备均为替身。"""
import json
from pathlib import Path
import unittest

from src.map.input_timeline import Edge, ReplayDenied, compile_timeline
from src.tasks import input_track_replay as replay
from src.tasks.input_track_policy import RECORDED_V33, RECORDED_V32
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock, Rig


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'out/recorded-map-default-32-local-20261122/ready/data'
RUN = '370c58e9aacb4157bd877f1a61c4e303'


class RecordedReceiptTests(unittest.TestCase):
    def test_real_v32_slow_receipt_and_next_backlog_preserve_every_original_edge(self):
        report_path = DATA/f'checkpoints/short_full_patrol/{RUN}/summary.json'
        if not report_path.is_file():
            self.skipTest('需要本机 v32 只读回执夹具')
        history = json.loads(report_path.read_bytes())['input_track_runs'][0]['dispatch_diagnostics']
        rows = {row['seq']: row for row in history['recent']}
        library = json.loads((DATA/'special_kibo_outputs/patrol_routes.json').read_bytes())
        route = library['maps']['sprout_valley']['routes']['r-efed79f5']
        plan = compile_timeline(route['input_track'], route['waypoints'], air_speed=907)
        self.assertEqual(history['first_failure']['seq'], 127)
        for policy in (RECORDED_V32, RECORDED_V33):
            with self.subTest(policy=policy.version):
                clock, io, result = Clock(), MemoryIO(), replay.dispatch_diagnostics()
                owner = replay.Owner(io, lambda: True, plan.duration+3., clock=clock, policy=policy)
                owner.valid_until = plan.duration+2.
                original_turn = io.turn
                observed = {}

                def turn(dx, dy, permission):
                    seq = len(io.events)+1
                    recorded = rows.get(seq)
                    if recorded:
                        self.assertEqual((dx, dy), tuple(recorded['value']))
                        clock.now = max(clock.now, recorded['send_at'])
                    accepted = original_turn(dx, dy, permission)
                    if recorded:
                        clock.now = recorded['finished_at']
                        observed[seq] = clock.now
                    return accepted

                io.turn = turn
                try:
                    if policy is RECORDED_V32:
                        with self.assertRaisesRegex(ReplayDenied, '已发但回执过晚'):
                            replay.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, result, clock)
                        self.assertEqual(result['first_failure']['seq'], 127)
                        self.assertEqual(result['first_failure']['state'], 'sent')
                    else:
                        replay.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, result, clock)
                        self.assertEqual(result['processed'], 4414)
                        self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
                        self.assertGreaterEqual(result['peak_backlog_packets'], 11)
                        self.assertFalse(io.held)
                    self.assertEqual(observed[127], rows[127]['finished_at'])
                finally:
                    owner.close()

    def test_submitted_turn_may_return_after_drain_but_not_past_source_deadline(self):
        for returned, accepted in ((.141, True), (.151, False)):
            rig = Rig(RECORDED_V33)
            rig.clock.now = .06
            rig.on_emit = lambda *args: (setattr(rig.clock, 'now', returned) or True)
            if accepted:
                rig.run([Edge(0, 'turn', (2, 0))])
                row = rig.diag['recent'][-1]
                self.assertAlmostEqual(row['submit_until'], .135)
                self.assertAlmostEqual(row['receipt_until'], .15)
                self.assertGreater(row['finished_at'], row['submit_until'])
            else:
                with self.assertRaisesRegex(ReplayDenied, '回执过晚'):
                    rig.run([Edge(0, 'turn', (2, 0))])
                self.assertEqual(rig.diag['first_failure']['state'], 'sent')
            self.assertEqual(rig.values(), [('turn', (2, 0))])

    def test_successful_return_does_not_extend_the_next_packet_submission_window(self):
        rig = Rig(RECORDED_V33)
        rig.clock.now = .06
        rig.on_emit = lambda *args: (setattr(rig.clock, 'now', .141) or True)
        with self.assertRaisesRegex(ReplayDenied, '排空超时'):
            rig.run([Edge(0., 'turn', (2, 0)), Edge(.02, 'turn', (3, 0))])
        self.assertEqual(rig.values(), [('turn', (2, 0))])
        self.assertEqual(rig.diag['processed'], 1)
        self.assertEqual(rig.diag['first_failure']['state'], 'not_sent')

    def test_unconfirmed_focus_loss_or_phase_and_key_boundary_stop_next_event(self):
        for fault in ('unconfirmed', 'focus', 'phase', 'key'):
            with self.subTest(fault=fault):
                rig = Rig(RECORDED_V33)
                rig.clock.now = .06

                def emit(kind, value):
                    if fault == 'focus':
                        rig.hwnd += 1
                    rig.clock.now = .13
                    return fault != 'unconfirmed'

                rig.on_emit = emit
                phases = ((0., 'air'), (.12, 'ground')) if fault == 'phase' else ()
                follow = Edge(.12, 'down', 'W', until=.5) if fault == 'key' else Edge(.14, 'turn', (3, 0))
                with self.assertRaises(ReplayDenied):
                    rig.run([Edge(0., 'turn', (2, 0)), follow], phases=phases)
                self.assertEqual(rig.values(), [('turn', (2, 0))])
                self.assertEqual(rig.diag['first_failure']['state'],
                                 'unconfirmed' if fault == 'unconfirmed' else 'sent')
