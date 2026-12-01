"""原松键优先的有界鼠标排空；历史报告只读，设备、时间和相位均用替身。"""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from src.map.input_timeline import Edge, ReplayDenied, compile_timeline
from src.tasks import input_track_replay as replay
from src.tasks.input_track_monitor import PhaseMonitor, PoseMonitor, control_expiry, validate_measurement
from src.tasks.input_track_policy import RECORDED_DEFAULT, RECORDED_V34
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock, Rig
from tests.test_input_track_monitor_v28 import fix, plan


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'out/recorded-release-handoff-34-local-20261122/ready/data'
RUN = '7b7e04cbe9844654921ef0e7157d813e'


class RecordedToleranceTests(unittest.TestCase):
    def test_actual_v34_late_wake_releases_space_then_sends_both_original_packets(self):
        summary = DATA / f'checkpoints/short_full_patrol/{RUN}/summary.json'
        if not summary.is_file():
            self.skipTest('需要本机 v34 只读回执夹具')
        report = json.loads(summary.read_bytes())['input_track_runs'][0]['dispatch_diagnostics']
        failure = report['first_failure']
        route = json.loads((DATA/'special_kibo_outputs/patrol_routes.json').read_bytes())
        route = route['maps']['sprout_valley']['routes']['r-efed79f5']
        compiled = compile_timeline(route['input_track'], route['waypoints'], air_speed=907)
        self.assertEqual((report['processed'], failure['seq'], failure['state']), (233, 234, 'not_sent'))
        self.assertEqual((compiled.edges[233].value, compiled.edges[234].value), ((0, 2), (-2, 1)))
        boundary = compiled.edges[235].at
        self.assertEqual((compiled.edges[235].kind, compiled.edges[235].value), ('up', 'Space'))
        self.assertAlmostEqual(failure['wake_at']-boundary, .0002982)
        for policy in (RECORDED_V34, RECORDED_DEFAULT):
            with self.subTest(policy=policy.version):
                clock, io, diag = Clock(), MemoryIO(), replay.dispatch_diagnostics()
                owner = replay.Owner(io, lambda: True, compiled.duration+4., clock=clock, policy=policy)
                owner.valid_until = compiled.duration+3.
                observed, releases = [], []
                original_up = io.up

                def up(key):
                    releases.append((key, clock()))
                    return original_up(key)

                def batch(values, permission):
                    if permission():
                        if len(io.events) == 234:
                            observed.append((values, clock()))
                        io.events.extend(('turn', value) for value in values)
                        return len(values)
                    return 0

                def wait(delay):
                    clock.wait(delay)
                    if len(io.events) == 233 and clock() >= compiled.edges[233].at:
                        clock.now = failure['wake_at']

                io.up, io.turn_batch = up, batch
                try:
                    if policy is RECORDED_V34:
                        with self.assertRaisesRegex(ReplayDenied, '原按键或相位边界已过'):
                            replay.dispatch_edges(compiled, owner, 0., lambda _: True, wait, diag, clock)
                        self.assertEqual(diag['processed'], 233)
                        self.assertEqual(diag['first_failure']['state'], 'not_sent')
                    else:
                        replay.dispatch_edges(compiled, owner, 0., lambda _: True, wait, diag, clock,
                                              release_phase_allowed=lambda _: True)
                        original = [(e.kind, e.value) for e in compiled.edges]
                        expected = original[:233]+[original[235]]+original[233:235]+original[236:]
                        self.assertEqual(io.events, expected)
                        self.assertEqual(diag['processed'], 4414)
                        self.assertEqual(diag['release_drains'], 1)
                        self.assertEqual(observed, [(((0, 2), (-2, 1)), failure['wake_at'])])
                        self.assertEqual(releases[0], ('Space', failure['wake_at']))
                finally:
                    owner.close()

    def run_tail(self, rig, *, moves=None, extra=(), phases=(), wake=.121, phase_ok=True, receipt=.0):
        moves = moves if moves is not None else [Edge(.118, 'turn', (0, 2), source_at=1.),
                                               Edge(.118, 'turn', (-2, 1), source_at=1.)]
        edges = [Edge(0., 'down', 'W', until=.6), Edge(0., 'down', 'Space', until=.12),
                 *moves, Edge(.12, 'up', 'Space'), *extra, Edge(.6, 'up', 'W')]
        session = SimpleNamespace(edges=tuple(edges), times=tuple(t for t, _ in phases),
                                  samples=tuple(dict(phase=p) for _, p in phases))

        def wait(delay):
            rig.clock.wait(delay)
            if len(rig.events) == 2 and rig.clock() >= moves[0].at:
                rig.clock.now = wake

        def batch(values, permission):
            if not permission():
                return 0
            rig.events.extend(('turn', value, rig.clock()) for value in values)
            rig.clock.wait(receipt)
            return len(values)

        rig.fg.turn_batch = batch
        replay.dispatch_edges(session, rig.owner, 0., lambda _: True, wait, rig.diag, rig.clock,
                              release_phase_allowed=lambda _: phase_ok)

    def test_short_wake_scans_and_reports_release_before_mouse(self):
        for wake in (.1179, .12, .1202982, .128, .147, .154):
            with self.subTest(wake=wake):
                rig = Rig(RECORDED_DEFAULT)
                self.run_tail(rig, wake=max(.118, wake))
                start = [('down', 'w'), ('down', 'space')]
                turns = [('turn', (0, 2)), ('turn', (-2, 1))]
                up = [('up', 'space')]
                self.assertEqual(rig.values(), start+(up+turns if wake >= .12 else turns+up)+[('up', 'w')])
                self.assertEqual(rig.diag['release_drains'], int(wake >= .12))
                if wake >= .12:
                    row = rig.diag['recent'][2]
                    self.assertEqual(row['dispatch_mode'], 'post_release_drain')
                    self.assertEqual(row['release_drain']['releases'][0]['send_at'], wake)

    def test_long_huge_mixed_stale_or_unconfirmed_tail_is_never_sent(self):
        normal = [Edge(.118, 'turn', (0, 2), source_at=1.), Edge(.118, 'turn', (-2, 1), source_at=1.)]
        cases = dict(late=dict(wake=.156), packet=dict(moves=[Edge(.118, 'turn', (13, 0), source_at=1.)]),
                     count=dict(moves=normal[:1]*13), total=dict(moves=[Edge(.118, 'turn', (12, 0), source_at=1.)]*5),
                     span=dict(moves=[normal[0], Edge(.119, 'turn', (1, 1), source_at=1.031)]),
                     unknown=dict(moves=[Edge(.118, 'turn', (2, 1))]), phase=dict(phase_ok=False),
                     phase_at=dict(phases=((0., 'air'), (.12, 'ground'))),
                     mixed=dict(extra=(Edge(.12, 'down', 'Ctrl', until=.2),)),
                     second=dict(wake=.126, extra=(Edge(.123, 'down', 'Ctrl', until=.2),)),
                     false_release=dict(), focus=dict(), cancel=dict(), expired=dict())
        for kind, args in cases.items():
            with self.subTest(kind=kind):
                rig = Rig(RECORDED_DEFAULT)
                if kind == 'false_release':
                    rig.on_emit = lambda event, key: (event, key) != ('up', 'space')
                elif kind == 'focus':
                    rig.on_identity = lambda: setattr(rig, 'hwnd', 72) if rig.clock() >= .12 else None
                elif kind == 'cancel':
                    rig.on_identity = lambda: rig.task.executor.exit_event.set() if rig.clock() >= .12 else None
                elif kind == 'expired':
                    rig.owner.valid_until = .1205
                with self.assertRaises(ReplayDenied):
                    self.run_tail(rig, **args)
                self.assertEqual(rig.values('turn'), [])
                self.assertEqual(rig.values('down'), [('down', 'w'), ('down', 'space')])

    def test_pre_boundary_receipt_can_leave_bounded_tail_for_next_source_tick(self):
        rig = Rig(RECORDED_DEFAULT)

        def emit(kind, value):
            if kind == 'turn' and value == (0, 2):
                rig.clock.now = .131  # 超过 v34 的 10ms 返回交接，但仍在 v35 固定短尾窗内。
            return True

        rig.on_emit = emit
        self.run_tail(rig, moves=[Edge(.117, 'turn', (0, 2), source_at=1.),
                                  Edge(.119, 'turn', (-2, 1), source_at=1.002)], wake=.117)
        self.assertEqual(rig.values(), [('down', 'w'), ('down', 'space'), ('turn', (0, 2)),
                                        ('up', 'space'), ('turn', (-2, 1)), ('up', 'w')])
        self.assertEqual(rig.diag['release_drains'], 1)

    def test_slow_receipt_does_not_extend_tail(self):
        rig = Rig(RECORDED_DEFAULT)
        with self.assertRaises(ReplayDenied):
            self.run_tail(rig, wake=.148, receipt=.010)
        self.assertEqual(len(rig.values('turn')), 2)
        self.assertEqual(rig.diag['processed'], 2)
        self.assertEqual(rig.diag['first_failure']['state'], 'sent')

    def test_runtime_visual_gap_relaxes_while_confident_contradictions_still_stop(self):
        p = RECORDED_DEFAULT
        observed = fix(10.)
        self.assertAlmostEqual(control_expiry(observed, p), 11.2)
        validate_measurement(observed, p, 11.10)
        with self.assertRaises(ReplayDenied):
            validate_measurement(observed, RECORDED_V34, 11.10)
        with self.assertRaises(ReplayDenied):
            validate_measurement(observed, p, 11.21)
        with self.assertRaisesRegex(ReplayDenied, '明显远离'):
            PoseMonitor(plan(), 1., p, {}).update(fix(1., x=20.1), 1., 1.01)
        monitor = PhaseMonitor(p, {})
        for stamp in (1., 1.13):
            monitor.update(fix(stamp, phase='ground'), 'air', stamp)
        with self.assertRaisesRegex(ReplayDenied, '连续多帧确认空地'):
            monitor.update(fix(1.26, phase='ground'), 'air', 1.26)
