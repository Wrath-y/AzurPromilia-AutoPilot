"""212终点与准备定位回归；仅合成测量/临时目录，不发送游戏输入。"""
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.autopilot.brain import Brain, BrainConfig, Waypoint, ANCHOR, DONE
from src.autopilot.guidance import GuidanceConfig
from src.map.geometry import Point
from src.map.wasd_navigation import Context
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class EndpointAllowanceTests(unittest.TestCase):
    def brain(self, *, must=False, action=False, radius=12., units=1.):
        brain=Brain([Waypoint(0.,0.,radius,must_reach=must,has_action=action,final=True)],
                    BrainConfig(units=units),GuidanceConfig(units=units))
        brain.phase=ANCHOR
        brain._anchor_reason='route_end_confirmation'
        return brain

    def test_recorded_first_anchor_finishes_without_repeat_approaches(self):
        unit=3.2768
        target=(-818.6599733983852,2472.995161664648)
        positions=((-836.6255874953995,2493.810466004623,13.392545441188549),
                   (-800.5982684306073,2493.263292101855,16.401269521734765),
                   (-794.4020893782717,2458.8664710197277,14.099836820277023))
        for x,y,error in positions:
            with self.subTest(position=(x,y)):
                offset=(x-target[0],y-target[1])
                brain=self.brain(radius=12.*unit,units=unit)
                brain.on_anchor(20.,offset,error,captured_at=19.)
                self.assertEqual(brain.phase,DONE)
                self.assertTrue(brain.passed[0]['relaxed_endpoint'])
                self.assertEqual(brain.passed[0]['captured_at'],19.)
                self.assertLessEqual(brain.passed[0]['distance_world'],12.*unit)

    def test_small_uncertainty_overrun_is_allowed_only_for_plain_final(self):
        for must,action in ((False,False),(True,False),(False,True)):
            with self.subTest(must=must,action=action):
                brain=self.brain(must=must,action=action)
                brain.on_anchor(20.,(8.4,0.),4.1,captured_at=19.)
                self.assertEqual(bool(brain.passed),not must and not action)

    def test_centre_outside_original_circle_or_excessive_error_still_rejected(self):
        for distance,error in ((12.01,1.),(8.,7.01),(15.,0.),(10.,10.)):
            with self.subTest(distance=distance,error=error):
                brain=self.brain()
                brain.on_anchor(20.,(distance,0.),error,captured_at=19.)
                self.assertFalse(brain.passed)
                self.assertNotEqual(brain.phase,DONE)

    def test_original_strict_success_and_nonfinal_contract_unchanged(self):
        brain=self.brain(must=True)
        brain.on_anchor(20.,(7.,0.),4.,captured_at=19.)
        self.assertEqual(brain.phase,DONE)
        self.assertFalse(brain.passed[0]['relaxed_endpoint'])
        plain=Brain([Waypoint(0.,0.,12.),Waypoint(100.,0.,12.,final=True)],BrainConfig(units=1.),GuidanceConfig(units=1.))
        plain.on_anchor(20.,(11.,0.),20.,captured_at=19.)
        self.assertEqual(plain.cursor,1)
        self.assertFalse(plain.passed[0]['relaxed_endpoint'])


@dataclass
class Marker:
    pixel: tuple=(10.,10.)
    uncertainty_px: float=1.


class PreflightProducerTests(unittest.TestCase):
    def task(self,root):
        task=SpecialKiboScanTask(metadata_only=True,data_root=root)
        task.config={}
        task._first_out=root
        task._first_report={'observations':[],'trajectory':[]}
        task._wasd_context=Context('test','fixed','speed','session')
        task._flight=MagicMock()
        task._flight._held_keys=set()
        task.executor=SimpleNamespace(interaction=SimpleNamespace(park_map_cursor=lambda *a: (0,0)))
        task.get_game_hwnd=lambda:None
        task._first_fresh_frame=lambda: (np.zeros((40,60,3),np.uint8),time.perf_counter())
        task._diagnostic_screen=lambda frame:'bigmap'
        for name in ('_patrol_budget','_first_stage','_special_capture','_special_flush','_first_transition',
                     '_patrol_recognition_budget','log_info','_patrol_checkpoint'):
            setattr(task,name,MagicMock())
        task._bigmap_registrar=SimpleNamespace(last_M=np.array([[1.,0.,0.],[0.,1.,0.]]),
            last_inliers=50,last_residual_world=1.,locate_player=lambda *args:
            SimpleNamespace(verified=True,world=(120.,80.),marker=Marker()))
        return task

    def test_pre_tp_observations_keep_evidence_without_flight_trace(self):
        with TemporaryDirectory() as folder:
            task=self.task(Path(folder))
            for label in ('ground_origin','ground_origin_0','ground_origin_2'):
                with patch('src.tasks.onetime.special_kibo_scan_task.BigMapMarkerDetector'):
                    measurement,error=task._patrol_observe(label,leave_map_open=True)
                self.assertTrue(measurement.verified)
                self.assertEqual(measurement.source,'bigmap_player_marker')
                self.assertEqual(task._first_report['trajectory'],[])
                row=task._first_report['observations'][-1]
                self.assertEqual(row['stage'],'preflight')
                self.assertFalse(row['trajectory_eligible'])
                payload=json.loads((Path(folder)/(label+'.json')).read_text(encoding='utf-8'))
                self.assertFalse(payload['trajectory_eligible'])
                self.assertTrue((Path(folder)/(label+'.png')).exists())
            task._patrol_checkpoint.assert_not_called()

    def test_trace_defence_keeps_normal_departure_and_nearby_labels(self):
        with TemporaryDirectory() as folder:
            task=self.task(Path(folder))
            for label in ('ground_origin','ground_origin_10'):
                task._patrol_trace(Point(1.,2.),1.,'verified',label=label,captured_at=3.)
            self.assertEqual(task._first_report['trajectory'],[])
            for label in ('cached_preascent_origin','teleport_arrival','ground_origin_backup'):
                task._patrol_trace(Point(1.,2.),1.,'verified',label=label,captured_at=3.)
            self.assertEqual([p['label'] for p in task._first_report['trajectory']],
                             ['cached_preascent_origin','teleport_arrival','ground_origin_backup'])


class SprintAdmissionTests(unittest.TestCase):
    def task(self):
        task=SpecialKiboScanTask(metadata_only=True)
        task.config={'冲刺加速':True}
        task._patrol_units=1.
        task._first_report={}
        task._flight=SimpleNamespace(_lock=threading.RLock(),_direction='W',_direction_started=99.8,
                                    direction_held='W',_sprint_last_at=-float('inf'),sprint=MagicMock(return_value=True))
        task._patrol_wasd_b_selected=lambda:False
        task._patrol_cruise_guard=MagicMock(return_value=True)
        task.log_info=MagicMock()
        return task

    def test_whole_batch_time_does_not_authorize_new_W_sprint(self):
        task=self.task()
        args=dict(target={'x':100.,'y':0.},estimate=Point(0.,0.),controller=None,
                  held_seconds=50.,must_reach=False,trusted=True)
        with patch('src.tasks.onetime.special_kibo_scan_task.time.monotonic',return_value=100.):
            self.assertFalse(task._patrol_try_sprint(**args))
            task._flight.sprint.assert_not_called()
            task._flight._direction_started=98.
            self.assertTrue(task._patrol_try_sprint(**args))
        task._flight.sprint.assert_called_once_with(1.,cooldown=6.,screen_guard=task._patrol_cruise_guard)

    def test_wasd_B_defers_unmodelled_sprint_without_changing_setting(self):
        task=self.task()
        task._patrol_wasd_b_selected=lambda:True
        args=dict(target={'x':100.,'y':0.},estimate=Point(0.,0.),controller=None,
                  held_seconds=50.,must_reach=False,trusted=True)
        self.assertFalse(task._patrol_try_sprint(**args))
        self.assertFalse(task._patrol_try_sprint(**args))
        task._flight.sprint.assert_not_called()
        self.assertTrue(task.config['冲刺加速'])
        self.assertEqual(task._first_report['wasd_b_sprint_deferred']['reason'],'speed_envelope_unvalidated')
        task.log_info.assert_called_once()


if __name__=='__main__':
    unittest.main()
