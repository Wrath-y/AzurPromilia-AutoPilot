"""以008原始航点、真实地形资产和两次升降回执结算高度对照地形前瞻。"""
from collections import deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.terrain_altitude import TerrainAltitudeLoop, vertical_delta_m


# 每项为地图坐标和原航点平滑时长。起点有独立起飞动作，末段含一个必达点。
ROUTE_008 = (
    (359.6,-1134.,3.6), (837.9911,-1228.8597,0.), (1311.2089,-1422.5542,0.),
    (1288.2,-1855.8,10.6), (908.,-2345.2,-2.4), (1544.9,-1987.4,-5.9), (1620.4,-1869.3,-2.5),
    (1656.,-1820.3,-6.6), (1617.5,-1668.7,0.), (1751.1,-1560.3,1.4), (1744.9216,-1350.4294,4.),
    (1705.,-1040.5,0.), (977.091,-823.5825,10.), (764.5,-761.1,0.), (545.8052,-795.8048,-8.),
    (281.6623,-858.6231,-5.), (-54.2,-919.8,-1.), (18.6,-1026.8,-5.7), (-20.,-1573.,5.1),
    (372.,-1889.5,3.), (793.8037,-1638.2557,-6.), (852.1563,-1451.5104,0.),
)


class TransitClimbClearanceTests(TestCase):
    def setUp(self):
        r = self.r = AAPatrolRunner.__new__(AAPatrolRunner)
        r.route = []
        for x,y,seconds in ROUTE_008:
            actions = ([dict(kind='ascend' if seconds > 0 else 'descend',seconds=abs(seconds),mode='smooth')]
                       if seconds else [])
            r.route.append(dict(x=x,y=y,altitude_seconds=seconds,actions=actions,_actions_version=1))
        r.route[0]['actions'].insert(0,dict(kind='takeoff'))
        r.route[20]['must_reach'] = True
        r.task = SimpleNamespace(_patrol_recorded_path=False)
        r.auto_report = {}
        r.experiment_selection = {}
        r._vertical = None
        r._vertical_queue = deque()
        self.terrain = r._terrain_alt = TerrainAltitudeLoop(Path(__file__).resolve().parents[1], 'sprout_valley')
        self.terrain.est_z = 175.65221
        self.xy = (1014.74,-831.92)

    def trim(self, selection, index=12, position=None):
        self.r.experiment_selection['transit_climb_clearance'] = selection
        return self.r._trim_smooth_seconds(index,self.r.route[index]['altitude_seconds'],position or self.xy)

    def test_both_008_receipt_histories_change_only_the_climb_before_the_crest(self):
        for xy,settled,old,new in (
                ((1014.00,-833.23),175.03149,9.03,11.74), ((1014.74,-831.92),175.65221,8.94,11.64)):
            with self.subTest(xy=xy):
                self.terrain.est_z = settled
                self.assertEqual(self.trim('next_point',position=xy),old)
                self.assertEqual(self.trim('crest',position=xy),new)
                evidence = self.terrain.events[-1]
                self.assertEqual((evidence['next_point_target_z'],evidence['crest_ground_z'],evidence['target_z']),
                                 (229.4,211.2,246.2))
                self.assertAlmostEqual(settled+vertical_delta_m(new,'smooth'),246.2,delta=.04)
                self.assertEqual(self.terrain.est_z,settled)
        for i,(x,y,seconds) in enumerate(ROUTE_008):
            if i != 12 and seconds:
                with self.subTest(other_cursor=i):
                    self.assertEqual(self.trim('crest',i,(x,y)),self.trim('next_point',i,(x,y)))

    def test_legacy_selection_recorded_navigation_and_height_limits(self):
        self.assertEqual(self.r._trim_smooth_seconds(12,10.,self.xy),8.94)
        self.r._continuous_turn = False
        self.assertEqual(self.trim('crest'),8.94)
        self.r._continuous_turn = True
        self.r.task._patrol_recorded_path = True
        self.assertEqual(self.trim('crest'),10.)
        self.r.task._patrol_recorded_path = False
        self.terrain.field['ceiling_z'] = self.terrain.ceiling_z = 233.
        seconds = self.trim('crest')
        self.assertAlmostEqual(self.terrain.est_z+vertical_delta_m(seconds,'smooth'),233.,delta=.04)
        self.terrain.field['ceiling_z'] = self.terrain.ceiling_z = 227.
        self.assertEqual(self.trim('crest'),self.trim('next_point'))
        self.terrain.est_z = None
        self.assertEqual(self.trim('crest'),10.)

    def test_gaps_hard_stops_mixed_actions_and_turns_keep_the_original_target(self):
        original = deepcopy(self.r.route)
        for i,overrides in (
                (12,{'ground_arrival':True}), (12,{'actions':[dict(kind='takeoff'),*original[12]['actions']]}),
                (13,{'must_reach':True}), (13,{'gather_seconds':2.}), (13,{'recording_gap_before':True}),
                (13,{'altitude_seconds':.5}), (13,{'actions':[dict(kind='land')]}),
                (14,{'ground_arrival':True}), (14,{'actions':[dict(kind='ascend',seconds=8.,mode='smooth')]}),
                (14,{'x':1200., 'y':-761.1})):
            with self.subTest(cursor=i,overrides=overrides):
                self.r.route = deepcopy(original)
                self.r.route[i].update(overrides)
                self.assertEqual(self.trim('crest'),self.trim('next_point'))

    def test_incomplete_ground_coverage_and_a_level_following_leg_cannot_extend_the_target(self):
        normal = self.terrain.ground_z
        for unavailable_at,missing in ((900.,None),(655.,None),(655.,float('nan')),(655.,float('inf'))):
            with self.subTest(unavailable_at=unavailable_at,missing=missing):
                with patch.object(self.terrain,'ground_z',side_effect=lambda p: (
                        missing if abs(p[0]-unavailable_at) < 20. else normal(p))):
                    self.assertEqual(self.trim('crest'),self.trim('next_point'))
        with patch.object(self.terrain,'ground_z',return_value=200.):
            self.assertEqual(self.trim('crest'),self.trim('next_point'))
        with patch.dict(self.terrain.field, bounds=(600.,-3000.,3000.,3000.)):
            self.assertEqual(self.trim('crest'),self.trim('next_point'))
        with patch.dict(self.terrain.field, ceiling_z=None):
            self.assertEqual(self.trim('crest'),self.trim('next_point'))

    def test_longer_climb_remains_within_the_existing_trim_and_duration_limits(self):
        self.r.route[12]['actions'][0]['seconds'] = self.r.route[12]['altitude_seconds'] = 3.
        self.terrain.est_z = 197.
        self.assertEqual(self.trim('crest'),8.)
        self.terrain.est_z = 125.
        self.assertEqual(self.trim('crest'),14.)
