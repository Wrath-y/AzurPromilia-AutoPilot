"""只读已有 1080p 帧与模拟守卫；窗口只用于故障回放，不合成或延长证据。"""
import base64
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

from src.autopilot.altitude_frames import AltitudeFrameWindow
from src.autopilot.arrow import ArrowReading, ROI_HALF
from src.autopilot.runner import AutopilotPatrolRunner as Runner


class AltitudeFrameWindowTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1080,1920,3), np.uint8)
        self.reading = ArrowReading(None, score=.49, reason='off_center')

    def test_bounded_adjacent_images_keep_original_pixels_and_unique_identities(self):
        window = AltitudeFrameWindow()
        for seq in range(60):
            self.frame[123,144,:] = seq
            window.observe(self.frame, stamp=seq/12, sequence=seq, action_cursor=4,
                           phase='approach' if seq < 25 else 'resume', reading=self.reading)
        window.observe(self.frame, stamp=8., sequence=59, action_cursor=5, phase='approach', reading=self.reading)
        ev = window.evidence()
        self.assertEqual(ev['action_cursor'],4)
        for key, expected in [('approach',range(13,25)),('resume_start',range(25,37)),('resume_tail',range(48,60))]:
            self.assertEqual([r['frame_id'] for r in ev[key]],list(expected))
            for row in ev[key]:
                im = np.frombuffer(base64.b64decode(row['bgr']),np.uint8).reshape(2*ROI_HALF+1,2*ROI_HALF+1,3)
                self.assertEqual(im[ROI_HALF,ROI_HALF].tolist(), [row['frame_id']]*3)
                self.assertEqual(row['captured_at'],row['frame_id']/12)
                self.assertIsNone(row['arrow']['heading'])
        window.observe(self.frame, stamp=8., sequence=60, action_cursor=5, phase='approach', reading=self.reading)
        self.assertEqual(window.evidence()['resume_start'],[])

    def test_production_reader_only_rechecks_exact_owned_world_frame_near_action(self):
        from src.autopilot.arrow import ArrowReader
        from src.core.capture import FrameRegistry
        from tests.test_altitude_arrow import sprite
        r = Runner.__new__(Runner)
        r.reader = ArrowReader()
        self.frame[107:140,128:161] = sprite(r.reader, 90.)
        registry = FrameRegistry(); meta = registry.record(self.frame, 12.)
        r.task = NS(metadata_for_frame=registry.metadata_for_frame, _patrol_failure_evidence=object())
        r.brain = NS(recorded_context=object(), cursor=2, phase='cruise', _post_altitude=None, _cursor_at=11.,
                     target=NS(xy=(0.,0.), radius=12., final=False,must_reach=False,has_action=True))
        r.route = [{},{},{'altitude_seconds':-1.1}]
        r.act=NS(holding=True);r._blind=r._vertical=r._altitude_resume=None;r.leading_ground=0;r.speed=30.
        r.est=NS(pos=NS(state_at=Mock(return_value=([0.,0.,0.,0.],None))))
        r._resumed_at=11.5;r._control_frame_stamp=12.;r._world_airborne=Mock(return_value=NS(stamp=12.))
        read = lambda frame:r._read_current_arrow(frame, meta.timestamp, 12.1)
        self.assertEqual(read(self.frame).source,'altitude_core_sprite')
        self.assertIsNone(read(self.frame.copy()).heading)
        r.est.pos.state_at.return_value=([1000.,0.,0.,0.],None)
        self.assertIsNone(read(self.frame).heading)
        r.est.pos.state_at.return_value=([0.,0.,0.,0.],None)
        r.route[2]['altitude_mode']='stop'
        self.assertIsNone(read(self.frame).heading)
        self.assertEqual(len(r._altitude_frames.evidence()['approach']),1)

    def test_ordinary_post_action_uses_same_owned_frame_without_lowering_reader_gates(self):
        r=Runner.__new__(Runner)
        r._continuous_turn=True
        r.experiment_selection={'ordinary_altitude':'stopped'}
        r.reader=Mock();r.reader.read_frame.return_value=self.reading
        r.reader.read_altitude_frame.return_value=ArrowReading(55.,score=.99,margin=.1,sigma_deg=3.)
        r.brain=NS(recorded_context=None,cursor=4,phase='align',_post_altitude=(4,11.8),RECOVERY_MAX_S=9.)
        r.task=NS(metadata_for_frame=Mock(return_value=NS(sequence=70,timestamp=12.)),_patrol_failure_evidence=None)
        r._resumed_at=11.9;r._control_frame_stamp=12.;r._altitude_resume=4
        r._world_airborne=Mock(return_value=NS(stamp=12.))
        self.assertEqual(r._read_current_arrow(self.frame,12.,12.1).heading,55.)
        r.reader.read_altitude_frame.assert_called_once_with(self.frame,captured_at=12.,not_before=11.9)
        r.task.metadata_for_frame.return_value=None
        self.assertIs(r._read_current_arrow(self.frame,12.,12.1),self.reading)
        self.assertEqual(r.reader.read_altitude_frame.call_count,1)

    def test_altitude_reader_scoped_after_resume_and_never_for_unknown_original(self):
        r = Runner.__new__(Runner)
        r.reader = Mock(); r.reader.read_frame.return_value=self.reading
        r.reader.read_altitude_frame.return_value=ArrowReading(55.,score=.99,margin=.1,sigma_deg=3.)
        r.task=NS(metadata_for_frame=Mock(return_value=NS(sequence=70,timestamp=12.)),_patrol_failure_evidence=None)
        r.brain=NS(recorded_context=object(),cursor=4,phase='align',_post_altitude=(4,11.8),RECOVERY_MAX_S=9.)
        r._altitude_resume=4;r._altitude_resume_diagnostics={'action_cursor':3};r._resumed_at=11.9;r._control_frame_stamp=12.
        r._world_airborne=Mock(return_value=NS(stamp=12.))
        self.assertEqual(r._read_current_arrow(self.frame,12.,12.1).heading,55.)
        r.reader.read_altitude_frame.assert_called_once_with(self.frame,captured_at=12.,not_before=11.9)
        r.reader.reset_mock()
        for why in ('old','wrong_control_frame','late','unknown_frame','no_guard','not_recorded'):
            saved=(r.brain.recorded_context,r._control_frame_stamp,r._resumed_at)
            r._world_airborne.return_value=None if why=='no_guard' else object()
            r.task.metadata_for_frame.return_value=None if why=='unknown_frame' else NS(sequence=70,timestamp=12.)
            if why=='wrong_control_frame':r._control_frame_stamp=11.95
            if why=='old':r._resumed_at=12.
            if why=='not_recorded':r.brain.recorded_context=None
            self.assertIs(r._read_current_arrow(self.frame,12.,13. if why=='late' else 12.1),self.reading)
            r.brain.recorded_context,r._control_frame_stamp,r._resumed_at=saved
        r.reader.read_altitude_frame.assert_not_called()
        self.assertFalse(hasattr(r,'_altitude_frames'))
