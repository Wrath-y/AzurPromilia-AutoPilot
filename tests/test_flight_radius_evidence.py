"""离线逐弯几何与历史覆盖；不运行设备。"""
from dataclasses import replace
import json
import math
import unittest

from src.autopilot.geometry import unit
from src.map.flight_chain import compile_chain
from src.map.flight_corner import add
from src.map.flight_nodes import FlightNode, FlightPlan
from tests.test_flight_corner import FIXTURE
from tools.check_flight_speed import arrow_spans, build_report, inventory


class FlightRadiusEvidenceTests(unittest.TestCase):
    def test_only_requested_arc_changes_and_original_nodes_remain(self):
        b = (12., 0.)
        c = add(b, unit(35.), 18.)
        d = add(c, unit(80.), 20.)
        nodes = tuple(FlightNode(t, xy, 'air', 0) for t, xy in enumerate(((0.,0.),b,c,d)))
        plan = FlightPlan(nodes, (), 3., (), (), 0., 4.)
        kwargs = dict(speed=6., delay=.15, rate=65., units=1.)
        base = compile_chain(plan, **kwargs)
        radii = {2.: 7.}
        variant = compile_chain(plan, radii_m=radii, **kwargs)
        self.assertEqual(radii, {2.: 7.})
        self.assertEqual(variant.source, plan)
        first, second = [p for p in variant.pieces if p.center is not None]
        self.assertAlmostEqual(first.radius, 6/math.radians(65))
        self.assertEqual(second.radius, 7.)
        self.assertEqual(first, next(p for p in base.pieces if p.center is not None))
        for a,b in zip(variant.pieces,variant.pieces[1:]):
            self.assertEqual(a.end, b.start)
            self.assertAlmostEqual(a.source_end, b.source_start)
        for invalid in ({0.: 7.}, {5.: 7.}, {2.: math.nan}, {2.: 100.}):
            with self.subTest(radius=invalid), self.assertRaises(ValueError):
                compile_chain(plan, radii_m=invalid, **kwargs)
        required = replace(plan, nodes=(nodes[0],nodes[1],replace(nodes[2],required=True),nodes[3]))
        with self.assertRaises(ValueError):
            compile_chain(required, radii_m=radii, **kwargs)

    def test_route_identity_and_missing_arrow_are_not_synthesized(self):
        track = {'reference_speed': 907}
        route = dict(input_track=track)
        data = {'maps': {'m': {'routes': {'r':route, 'copy':dict(input_track=dict(track)),
                                         'other':dict(input_track={'reference_speed':907, 'duration':1})}}}}
        self.assertEqual([r['kind'] for r in inventory(data,route,'m','r')],
                         ['original_recording','duplicate_source_not_independent','unmatched_recording'])
        rows = [dict(t=i/10,phase='air',segment=1,heading=5.) for i in range(6)]
        rows[2].pop('heading')
        self.assertAlmostEqual(arrow_spans(rows,0.,.5), .3)
        rows[4]['segment'] = 2
        self.assertAlmostEqual(arrow_spans(rows,0.,.5), .1)

    def test_actual_late_radius_comparison_never_claims_new_replay_coverage(self):
        if not FIXTURE.is_file():
            self.skipTest('需要本机路线和历史夹具')
        before = FIXTURE.read_bytes()
        report = build_report(extra_replay_ids=('f'*32,))
        self.assertTrue(report['motion_evidence']['history'])
        self.assertTrue(all(r['raw_xy_coverage_s']['k5']==0. and r['visual_heading_coverage_s'] is None
                            for r in report['motion_evidence']['history']))
        self.assertTrue(any(r['run_id']=='f'*32 for r in report['inventory']['rejected_replays']))
        baseline = report['actions'][-1]
        for trial in report['radius_trials']:
            self.assertEqual(trial['status'],'diagnostic_only')
            self.assertFalse(trial['continuous_certificate'])
            action = trial['actions'][-1]
            self.assertEqual(action['target_seconds'],baseline['target_seconds'])
            self.assertLess(action['min_seconds'],baseline['min_seconds'])
            self.assertGreater(action['cap_only_lower_seconds'], action['target_seconds'])
            self.assertTrue(action['anchors_ok'])
        capture = report['passive_capture']['windows'][-1]
        self.assertLess(capture['start_s'],capture['press_s'])
        self.assertGreater(capture['end_s'],capture['release_s'])
        self.assertEqual(FIXTURE.read_bytes(),before)
        json.dumps(report,allow_nan=False)
