"""AA任务收尾必须在关闭确认/松键后保存最终journal，失败保留引用可重试。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import json

import numpy as np
from src.autopilot import SCHEME_AA,SCHEME_CONFIG_KEY
from src.map.discovery_journal import DiscoveryJournal
from src.perception.aa_session import AATrialSession
from tests.test_perception_task_lifecycle import TaskMethods


class AACleanupTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.task=TaskMethods()
        self.task.config={SCHEME_CONFIG_KEY:SCHEME_AA}
        self.task._first_out=self.root/'run'
        self.task._first_report={}
        self.task._flight=SimpleNamespace(_held_keys=set())
        self.trial=AATrialSession.__new__(AATrialSession)
        self.trial.close=Mock(return_value=True)
        self.trial.flush=Mock(return_value=True)
        self.trial.diagnostics=Mock(return_value={'status':'closed'})
        self.task._perception_trial=self.trial
        self.journal=DiscoveryJournal(detector=Mock(),sightings=None,egg_path=self.root/'run/eggs.json',
            map_id='fixture',units_per_meter=1.,radius_m=60.,report=self.task._first_report,
            log=Mock(),ocr=Mock(),show_count=Mock(),boss_sites=[])
        self.task._discoveries=self.journal
        self.journal.record_eggs([((174.5,123.),1.,1.)],np.zeros((1080,1920,3),np.uint8),
                                capture_timestamp=100.,timestamp=1000.,pose=None,pose_error=None)

    def test_confirmed_close_writes_dirty_journal_and_trial_evidence(self):
        self.assertTrue(self.task._close_perception_trial())
        self.assertIsNone(self.task._perception_trial)
        self.assertTrue((self.root/'run/egg_evidence/egg_0001.png').is_file())
        self.assertEqual(len(json.loads((self.root/'run/eggs.json').read_text(encoding='utf-8'))['eggs']),1)
        self.trial.flush.assert_called_once_with(self.task._first_out)
        self.assertFalse(self.journal._egg_dirty)

    def test_unconfirmed_close_never_flushes_journal(self):
        self.trial.close.return_value=False
        self.journal.flush=Mock()
        self.assertFalse(self.task._close_perception_trial())
        self.assertIs(self.task._perception_trial,self.trial)
        self.journal.flush.assert_not_called()
        self.trial.flush.assert_not_called()

    def test_failed_write_or_held_input_preserves_reference_for_retry(self):
        original=self.journal.flush
        self.journal.flush=Mock()  # dirty remains true
        self.assertFalse(self.task._close_perception_trial())
        self.assertIs(self.task._perception_trial,self.trial)
        self.trial.flush.assert_not_called()
        self.journal.flush=original
        self.task._flight._held_keys={'w'}
        self.assertFalse(self.task._close_perception_trial())
        self.assertIs(self.task._perception_trial,self.trial)
        self.task._flight._held_keys=set()
        self.assertTrue(self.task._close_perception_trial())
        self.assertIsNone(self.task._perception_trial)


if __name__=='__main__':unittest.main()
