"""鼠标返回跨原松键边界的交接；历史实录只读，输入设备和时钟均为替身。"""
import json
from pathlib import Path
import unittest

from src.map.input_timeline import Edge, ReplayDenied, compile_timeline
from src.tasks import input_track_replay as replay
from src.tasks.input_track_policy import RECORDED_V34, RECORDED_V33
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock, Rig


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'out/recorded-receipt-33-local-20261122/ready/data'
RUN = 'bdc78f7ebbb44c4b9b9ffb6eebb778a3'


class RecordedReleaseTests(unittest.TestCase):
    def test_actual_v33_turn_returns_after_space_up_and_full_order_is_preserved(self):
        summary = DATA / f'checkpoints/short_full_patrol/{RUN}/summary.json'
        if not summary.is_file():
            self.skipTest('需要本机 v33 只读回执夹具')
        report = json.loads(summary.read_bytes())['input_track_runs'][0]['dispatch_diagnostics']
        failed = report['first_failure']
        saved = json.loads((DATA/'special_kibo_outputs/patrol_routes.json').read_bytes())
        route = saved['maps']['sprout_valley']['routes']['r-efed79f5']
        plan = compile_timeline(route['input_track'], route['waypoints'], air_speed=907)
        self.assertEqual(failed['seq'], 234)
        self.assertEqual(failed['state'], 'sent')
        self.assertEqual(plan.edges[233].source_at, plan.edges[234].source_at)
        self.assertEqual(plan.edges[234].value, (-2, 1))
        self.assertEqual(plan.edges[235].kind, 'up')
        self.assertEqual(plan.edges[235].value, 'Space')
        for policy in (RECORDED_V33, RECORDED_V34):
            with self.subTest(policy=policy.version):
                clock, io, diag = Clock(), MemoryIO(), replay.dispatch_diagnostics()
                owner = replay.Owner(io, lambda: True, plan.duration+3., clock=clock, policy=policy)
                owner.valid_until = plan.duration+2.
                original_turn = io.turn
                handoffs = []
                original_finish = replay._DispatchTolerance.finish

                def turn(dx, dy, permission):
                    if len(io.events) != 233:
                        return original_turn(dx, dy, permission)
                    self.assertEqual((dx, dy), tuple(failed['value']))
                    clock.now = failed['send_at']
                    accepted = original_turn(dx, dy, permission)
                    clock.now = failed['finished_at']
                    return accepted

                def finish(tolerance, edge, row, now):
                    if row.get('release_handoff') and row['seq'] == failed['seq']:
                        handoffs.extend(row['release_handoff'])
                    return original_finish(tolerance, edge, row, now)

                def turn_batch(values, permission):
                    at_boundary = len(io.events) == 233
                    if at_boundary:
                        self.assertEqual(values, ((0, 2), (-2, 1)))
                        clock.now = failed['send_at']
                    if not permission():
                        return 0
                    io.events.extend(('turn', value) for value in values)
                    if at_boundary:
                        clock.now = failed['finished_at']
                    return len(values)

                io.turn = turn
                io.turn_batch = turn_batch
                from unittest.mock import patch
                try:
                    with patch.object(replay._DispatchTolerance, 'finish', finish):
                        if policy is RECORDED_V33:
                            with self.assertRaisesRegex(ReplayDenied, '原按键或相位边界已过'):
                                replay.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, diag, clock)
                            self.assertEqual(diag['first_failure']['seq'], 234)
                            self.assertEqual(diag['first_failure']['state'], 'sent')
                        else:
                            replay.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, diag, clock)
                            self.assertEqual(diag['processed'], 4414)
                            self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
                            self.assertEqual([item['key'] for item in handoffs], ['Space'])
                            self.assertAlmostEqual(handoffs[0]['due_at'], plan.edges[235].at)
                finally:
                    owner.close()

    def test_incomplete_batch_is_not_retried_or_counted_as_individual_successes(self):
        edges = [Edge(.01, 'turn', (0, 2), source_at=1.), Edge(.01, 'turn', (-2, 1), source_at=1.),
                 Edge(.02, 'turn', (1, 2), source_at=1.01)]
        for count in (0, 1, None, True, 2):
            with self.subTest(count=count):
                rig, attempts = Rig(RECORDED_V34), []

                def batch(values, permission):
                    attempts.append(values)
                    if count != 2:
                        self.assertTrue(permission())
                    return count

                rig.fg.turn_batch = batch
                with self.assertRaisesRegex(ReplayDenied, '没有对应的提交记录' if count == 2 else '批次未全部确认'):
                    rig.run(edges)
                self.assertEqual(attempts, [((0, 2), (-2, 1))])
                self.assertEqual(rig.diag['processed'], 0)
                self.assertEqual(rig.diag['first_failure'].get('batch_inserted'), count if type(count) is int else None)
                self.assertEqual([row['state'] for row in rig.diag['recent']],
                                 ['not_sent' if count == 2 else 'unconfirmed']*2)

    def test_oversize_group_is_not_split(self):
        rig = Rig(RECORDED_V34)
        rig.fg.turn_batch = lambda *args: self.fail('超限批次不应提交')
        with self.assertRaisesRegex(ReplayDenied, '批次超限'):
            rig.run([Edge(.01, 'turn', (0, 2), source_at=1.)]*25)
        self.assertEqual(rig.values('turn'), [])
        self.assertEqual(rig.diag['processed'], 0)

    def test_crossed_release_cannot_confirm_batch_if_another_old_turn_is_unsent(self):
        rig = Rig(RECORDED_V34)

        def batch(values, permission):
            self.assertTrue(permission())
            rig.clock.now = .121
            return len(values)

        rig.fg.turn_batch = batch
        edges = [Edge(0., 'down', 'Space', until=.12), Edge(.118, 'turn', (0, 2), source_at=1.),
                 Edge(.118, 'turn', (-2, 1), source_at=1.), Edge(.119, 'turn', (1, 2), source_at=1.001),
                 Edge(.12, 'up', 'Space')]
        with self.assertRaisesRegex(ReplayDenied, '原按键或相位边界已过'):
            rig.run(edges)
        self.assertEqual(rig.values(), [('down', 'space'), ('up', 'space')])
        self.assertEqual(rig.diag['first_failure']['batch_inserted'], 2)
        self.assertNotIn('release_handoff', rig.diag['first_failure'])

    def test_equal_execution_time_with_different_source_ticks_does_not_batch(self):
        rig = Rig(RECORDED_V34)
        rig.fg.turn_batch = lambda *args: self.fail('异源时刻不许合批')
        rig.run([Edge(.01, 'turn', (0, 2), source_at=1.), Edge(.01, 'turn', (-2, 1), source_at=1.01)])
        self.assertEqual(rig.values(), [('turn', (0, 2)), ('turn', (-2, 1))])

    def test_watchdog_receipt_is_consumed_once_and_only_if_the_release_is_owned(self):
        for owned in (True, False):
            with self.subTest(owned=owned):
                rig = Rig(RECORDED_V34)
                edges = [Edge(0., 'down', 'Space', until=.12), Edge(.119, 'turn', (0, 2)), Edge(.12, 'up', 'Space')]

                def emit(kind, value):
                    if kind == 'turn':
                        rig.clock.now = .121
                        if not owned:
                            rig.held.clear()
                        rig.owner.check()
                    return True

                rig.on_emit = emit
                if owned:
                    rig.run(edges)
                    self.assertEqual(rig.diag['recent'][1]['release_handoff'][0]['key'], 'Space')
                    self.assertEqual(rig.values('up'), [('up', 'space')])
                else:
                    with self.assertRaisesRegex(ReplayDenied, '松键未确认'):
                        rig.run(edges)
                    self.assertEqual(rig.values('up'), [])

    def test_cutoffs_mixed_edges_late_unknown_release_and_focus_are_still_rejected(self):
        for fault in ('submit_late', 'too_late', 'down', 'phase', 'unknown_up', 'focus', 'second_boundary'):
            with self.subTest(fault=fault):
                rig = Rig(RECORDED_V34)
                edges = [Edge(0., 'down', 'Space', until=.12), Edge(.119, 'turn', (0, 2)), Edge(.12, 'up', 'Space')]
                if fault == 'down':
                    edges.append(Edge(.12, 'down', 'W', until=.5))
                if fault == 'second_boundary':
                    edges.append(Edge(.123, 'down', 'W', until=.5))

                def emit(kind, value):
                    if kind == 'turn':
                        rig.clock.now = .131 if fault == 'too_late' else .124
                        if fault == 'focus':
                            rig.hwnd += 1
                    return not (kind == 'up' and fault == 'unknown_up')

                def wait(delay):
                    rig.clock.wait(delay)
                    if fault == 'submit_late' and rig.clock() >= .119:
                        rig.clock.now = .12

                rig.on_emit = emit
                phases = ((0., 'air'), (.12, 'ground')) if fault == 'phase' else ()
                with self.assertRaises(ReplayDenied):
                    rig.run(edges, phases=phases, wait=wait)
                self.assertEqual(rig.values('down'), [('down', 'space')])
                self.assertEqual(len(rig.values('turn')), 0 if fault == 'submit_late' else 1)
                self.assertNotIn('release_handoff', rig.diag['first_failure'])
