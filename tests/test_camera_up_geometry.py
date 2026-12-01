"""D同帧角度/图标/独立回放边界；不创建输入或服务。"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.autopilot.camera_up.contracts import FrameIdentity,CameraUpFix
from src.autopilot.camera_up.geometry import (character_world_yaw,compose_transform,
    freeze_matrix,inverse_transform,pose_from_matrix,transform_point,validate_similarity,world_icon_offset)
from src.autopilot.camera_up.discovery import icon_evidence
from src.autopilot.camera_up.replay import replay,measure_frame
from src.autopilot.localizer import CorridorImage
from src.perception.sampled_discovery import read_sources
from tests import test_camera_up_localizer as fixtures


class CameraUpGeometryTests(unittest.TestCase):
    def test_cardinal_camera_and_character_angles(self):
        corridor=CorridorImage(np.zeros((2,2,3),np.uint8),.5,100.,900.)
        for camera in (0.,90.,180.,270.,359.,1.,42.):
            matrix=fixtures.roi_to_map((320.,320.),camera)
            position,yaw=pose_from_matrix(matrix,(83.5,83.),corridor)
            self.assertAlmostEqual(math.dist(position,corridor.to_world(320.,320.)),0.)
            self.assertLess(fixtures.angle_error(yaw,camera),1e-9)
            for screen in (0.,90.,180.,270.):
                self.assertEqual(character_world_yaw(camera,screen),(camera+screen-90.)%360.)

    def test_transform_roundtrip_and_reject_shear_reflection(self):
        matrix=fixtures.roi_to_map((310.,333.),37.,1.12)
        identity=compose_transform(matrix,inverse_transform(matrix))
        self.assertLess(math.dist(transform_point(identity,(10.5,-2.3)),(10.5,-2.3)),1e-9)
        for bad in ([[1,0,0],[0,-1,0]],[[1,.2,0],[0,1,0]],[[0,0,0],[0,0,0]],[[math.nan,0,0],[0,1,0]]):
            with self.assertRaises(ValueError):validate_similarity(bad)
        self.assertAlmostEqual(world_icon_offset((0,-10),0.,2.)[0],20.)
        self.assertAlmostEqual(world_icon_offset((10,0),90.,2.)[0],20.)

    def test_identity_rejects_unknown_mode_and_boolean_time(self):
        for changes in (dict(orientation_mode='north_up'),dict(captured_at=True),dict(epoch=True)):
            with self.assertRaises(ValueError):fixtures.identity(**changes)

    def test_icon_rotation_uses_exact_source_without_creating_anchor(self):
        corridor=CorridorImage(np.zeros((640,640,3),np.uint8),.5,0.,1280.)
        matrix=fixtures.roi_to_map((320.,320.),0.)
        position,yaw=pose_from_matrix(matrix,(83.5,83.),corridor)
        source=fixtures.identity()
        from src.autopilot.camera_up.localizer import _frame_digest
        frame=np.zeros((1080,1920,3),np.uint8)
        fix=CameraUpFix(source,position,yaw,freeze_matrix(matrix),2.,1.,True,'sift_similarity',
                        diagnostics={'frame_sha256':_frame_digest(frame)})
        with patch('src.image.minimap_special_icon.detect_egg_minimap',return_value=[((144.5,103.),1.,1.)]), \
                patch('src.image.minimap_special_icon.detect_special_minimap',return_value=[]):
            rows=icon_evidence(frame,source,fix,corridor,units_per_meter=3.2768)
            self.assertGreater(rows[0]['estimated_position'][0],position[0])
            self.assertAlmostEqual(rows[0]['world_bearing_deg'],90.)
            self.assertFalse(rows[0]['coordinate_allowed'])
            other=icon_evidence(frame,replace(source,frame_id='other'),fix,corridor,units_per_meter=3.2768)
            self.assertIsNone(other[0]['estimated_position'])
            frame[0,0]=255
            changed=icon_evidence(frame,source,fix,corridor,units_per_meter=3.2768)
            self.assertIsNone(changed[0]['estimated_position'])

    def test_camera_up_read_cannot_silently_enter_north_up_replay(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)
            (path/'summary.json').write_text(json.dumps(dict(minimap_mode='camera_up')),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'独立D'):
                read_sources(path)

    def test_scheduled_absolute_rejection_keeps_bounded_current_frame_tracking(self):
        from src.autopilot.camera_up.localizer import SiftCameraUpLocalizer
        from src.autopilot.camera_up.tracking import CameraUpTracker
        corridor=CorridorImage(fixtures.terrain(),.5,100.,900.)
        clock=fixtures.ManualClock()
        localizer=SiftCameraUpLocalizer(corridor,clock=clock)
        tracker=CameraUpTracker(corridor,clock=clock)
        first,_=fixtures.render(corridor.image,camera_yaw=90.)
        initial=fixtures.identity('anchor',10.)
        anchor=localizer.locate(first,initial)
        self.assertTrue(tracker.update(first,initial,absolute_fix=anchor).accepted)
        current,_=fixtures.render(corridor.image,camera_yaw=95.)
        identity=fixtures.identity('current',10.25)
        rejected=CameraUpFix(identity,None,None,None,None,None,False,'sift_similarity',reason='few_inliers')
        clock.value=10.25
        with patch.object(localizer,'locate',return_value=rejected):
            selected,tracked,absolute,last=measure_frame(localizer,tracker,current,identity,
                last_absolute=10.,prior=anchor.position,absolute_interval=.25)
        self.assertTrue(selected.accepted,selected.to_dict())
        self.assertEqual(selected.method,'relative_flow')
        self.assertEqual(selected.reference_frame_id,'anchor')
        self.assertEqual(last,10.)
        self.assertIs(absolute,rejected)
        self.assertFalse(selected.absolute_verified)
        expired=fixtures.identity('expired',14.)
        clock.value=14.
        with patch.object(localizer,'locate',return_value=replace(rejected,identity=expired)):
            selected,tracked,_,last=measure_frame(localizer,tracker,current,expired,
                last_absolute=last,prior=anchor.position,absolute_interval=.25)
        self.assertFalse(selected.accepted)
        self.assertFalse(tracked.accepted)
        self.assertEqual(last,10.)

    def test_independent_replay_runs_real_layered_measurements(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir()
            terrain=fixtures.terrain()
            encoded=cv2.imencode('.png',terrain)[1].tobytes()
            (root/'terrain.png').write_bytes(encoded)
            reference=dict(schema=1,map_id='test-map',coordinate_system='project_world_east_north',
                image='terrain.png',image_sha256=hashlib.sha256(encoded).hexdigest(),scale=.5,ox=100.,oy=900.,units_per_meter=3.2768)
            (root/'reference.json').write_text(json.dumps(reference),encoding='utf-8')
            doc=dict(minimap_mode='camera_up',mode_basis='synthetic_layered',map_id='test-map',
                frame_size=[1920,1080],planned_frames=3,saved_frames=3,complete=True,
                capture_clock='perf_counter',window_identity={},frames=[])
            for index,yaw in enumerate((90.,95.,100.)):
                frame,_=fixtures.render(terrain,camera_yaw=yaw)
                raw=cv2.imencode('.png',frame)[1].tobytes();name=f'{index}.png'
                (source/name).write_bytes(raw)
                doc['frames'].append(dict(status='saved',full_frame=name,sequence=index+1,capture_clock='perf_counter',
                    capture_timestamp=100.+index*.25,capture_time_unix=1700000100.+index*.25,
                    full_frame_sha256=hashlib.sha256(raw).hexdigest()))
            (source/'summary.json').write_text(json.dumps(doc),encoding='utf-8')
            # 仅替换无关的图标检测；位置与旋转走实际SIFT/LK。
            with patch('src.autopilot.camera_up.replay.icon_evidence',return_value=[]):
                result=replay(source,root/'reference.json',root/'result')
            self.assertEqual(result['status'],'complete',result.get('error'))
            self.assertTrue(result['source_unchanged'])
            self.assertTrue(result['reference_unchanged'])
            self.assertEqual(result['counts']['processed'],3)
            self.assertEqual(result['counts']['accepted'],3)
            self.assertFalse(result['navigation_started'])
            self.assertFalse(result['absolute_verified'])
            self.assertIsNone(result['accuracy'])


if __name__=='__main__':unittest.main()
