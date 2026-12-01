"""录制起步角用真实水平位移和派生执行腿比较；只读编译，无游戏输入。"""
import json
from pathlib import Path
import unittest

from dataclasses import replace

from skibo.server.playback import check_playback
from src.map.input_timeline import ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt
from src.tasks.input_track_policy import RECORDED_DEFAULT
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock
from src.map.map_data import load_map
from src.map.patrol_routes import validate_route
from src.map.recorded_route_edit import FeedbackLeg, departure_geometry, preview_edit, project


ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / 'out/route-workbench-30-local-20261122/ready/data'


class RecordedDepartureTests(unittest.TestCase):
    def test_ignores_stationary_prep_and_preserves_original_departure(self):
        samples = [dict(t=i*.2, x=x, y=y, phase='air', segment=1, heading=90.)
                   for i, (x, y) in enumerate(((0, 0), (.01, 0), (0, 0), (0, 0), (0, 3), (0, 8), (0, 12)))]
        track = dict(samples=samples, intervals=[dict(start=.65, end=1.2, key='W')], turns=[], origin_policy='stable_v1')
        stationary = FeedbackLeg(0., .6, (.0, 0.), (.01, 0.), 'air', 1, True, ())
        forward = FeedbackLeg(.6, 1.2, (.01, 0.), (0., 12.), 'air', 1, False, ())
        result = departure_geometry(track, (stationary, forward))
        self.assertFalse(result['blocked'])
        self.assertAlmostEqual(result['source_bearing'], 90.)
        self.assertAlmostEqual(result['target_bearing'], 90.)
        back = FeedbackLeg(.6, 1.2, (.01, 0.), (0., -12.), 'air', 1, True, ())
        self.assertTrue(departure_geometry(track, (stationary, back))['blocked'])

    def test_v30_user_routes_give_same_preview_and_preflight_direction(self):
        store = READY / 'special_kibo_outputs/patrol_routes.json'
        if not store.exists():
            self.skipTest('需要 v30 本机只读录制夹具')
        data = store.read_bytes()
        routes = json.loads(data)['maps']['sprout_valley']['routes']
        original = routes['r-efed79f5']
        edited = routes['r-d7306aea']
        invalid = routes['r-14bf9768']
        world = load_map(READY / 'assets/map/sprout_valley.json')
        config = {'飞行速度(单位)': 907., '米↔单位换算': 3.2768}
        self.assertEqual(original['input_track'], edited['input_track'])
        departure = departure_geometry(edited['input_track'], project(edited))
        self.assertTrue(departure['blocked'])
        self.assertAlmostEqual(departure['target_bearing'], 214.15, places=2)
        self.assertAlmostEqual(departure['turn_deg'], 140.68, places=2)
        self.assertEqual(preview_edit(edited, edited, world_map=world)['execution']['departure'], departure)
        result = check_playback(edited, world, config)
        self.assertFalse(result['valid'])
        self.assertEqual(result['issues'], [departure['reason']])
        self.assertTrue(check_playback(original, world, config)['valid'])
        self.assertIn('定位覆盖外尚有输入', ' '.join(check_playback(invalid, world, config)['issues']))
        self.assertEqual(validate_route(edited, world).to_dict()['input_track'], original['input_track'])
        self.assertEqual(store.read_bytes(), data)

    def test_v30_raw_trace_clock_and_burst_keep_every_source_edge(self):
        store = READY / 'special_kibo_outputs/patrol_routes.json'
        run = READY / 'checkpoints/short_full_patrol/38c3676ef396438480543e62feea65f4/summary.json'
        if not store.exists() or not run.exists():
            self.skipTest('需要 v30 本机只读录制与运行夹具')
        original = json.loads(store.read_bytes())['maps']['sprout_valley']['routes']['r-efed79f5']
        report = json.loads(run.read_bytes())['input_track_runs'][0]['dispatch_diagnostics']
        failure = report['first_failure']
        plan = compile_timeline(original['input_track'], original['waypoints'], air_speed=907)
        offending = plan.edges[163]
        self.assertEqual(failure['seq'], 164)
        self.assertEqual(tuple(failure['value']), offending.value)
        self.assertAlmostEqual(failure['due_at'], offending.at)
        self.assertEqual(sum(abs(dx)+abs(dy) for edge in plan.edges[163:]
                             if edge.kind == 'turn' and edge.at <= failure['finished_at']
                             for dx, dy in (edge.value,)), 108)
        for policy, complete in ((replace(RECORDED_DEFAULT, coherent_turn_packets=0, dense_turn_max_packet=0), False), (RECORDED_DEFAULT, True)):
            clock, io, diag = Clock(), MemoryIO(), rt.dispatch_diagnostics()
            owner = rt.Owner(io, lambda: True, plan.duration+10., clock=clock, policy=policy)
            owner.valid_until = plan.duration+5.
            injected = False
            turn = io.turn

            def inject_after_receipt(dx, dy, permission):
                nonlocal injected
                if len(io.events) == 163:
                    injected = True  # 同时刻第一包已经确认，只推迟尚未提交的 seq164。
                    clock.now = failure['finished_at']
                return turn(dx, dy, permission)

            io.turn = inject_after_receipt

            try:
                if complete:
                    rt.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, diag, clock)
                    self.assertTrue(injected)
                    self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
                    self.assertEqual(diag['peak_backlog_motion'], 108)
                else:
                    with self.assertRaisesRegex(ReplayDenied, '总量超限'):
                        rt.dispatch_edges(plan, owner, 0., lambda _: True, clock.wait, diag, clock)
                    self.assertEqual(diag['first_failure']['seq'], 164)
            finally:
                owner.close()
