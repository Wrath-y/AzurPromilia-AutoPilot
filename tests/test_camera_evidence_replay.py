"""原始时序回放只能读临时副本，不能发输入或改写用户资料。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import replay_camera_evidence as replay


class ReadOnlyReplayTests(unittest.TestCase):
    def setUp(self):
        self.directory=TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name)
        self.run=self.root/'source/run';self.run.mkdir(parents=True)
        self.report=dict(status='yaw_sign_mismatch',control_settings={'pixels_per_degree':15.},
            camera_steering={'events':[
                {'event':'yaw_committed','at':101.,'mouse_dx':115,'camera_prior':106.8535819256759},
                {'event':'heading_confirmed','at':102.,'source':'minimap_displacement','heading':125.76151877382698}]})
        self.file=self.run/'summary.json'
        self.file.write_text(json.dumps(self.report),encoding='utf-8')
        self.before=self.file.read_bytes()

    def test_real_short_turn_values_replay_without_mouse_or_sensitivity_verdict(self):
        result=replay.replay_run(self.run,None)
        self.assertEqual(result['original_status'],'yaw_sign_mismatch')
        probe=result['displacement_policy_probes'][0]
        self.assertIsNone(probe['stop_reason'])
        self.assertEqual(probe['trained_pixel_samples'],0)
        self.assertEqual(self.file.read_bytes(),self.before)

    def test_existing_output_is_not_overwritten(self):
        output=self.root/'out/existing';output.mkdir(parents=True)
        (output/'keep.txt').write_text('旧证据',encoding='utf-8')
        with patch.object(replay,'ROOT',self.root),self.assertRaises(ValueError):
            replay.run(self.root,[self.run],output)
        self.assertEqual((output/'keep.txt').read_text(encoding='utf-8'),'旧证据')
        self.assertEqual(self.file.read_bytes(),self.before)

    def test_new_report_is_scoped_to_out_and_does_not_rewrite_source(self):
        output=self.root/'out/new'
        with patch.object(replay,'ROOT',self.root):
            result=replay.run(self.root,[self.run],output)
        self.assertTrue((output/'replay.json').is_file())
        self.assertFalse(result['external_code_executed'])
        self.assertEqual(result['new_dependencies'],[])
        self.assertEqual(self.file.read_bytes(),self.before)

    def test_output_outside_out_is_rejected_before_reading_or_writing(self):
        output=self.root/'outside'
        with patch.object(replay,'ROOT',self.root),self.assertRaises(ValueError):
            replay.run(self.root,[self.run],output)
        self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
