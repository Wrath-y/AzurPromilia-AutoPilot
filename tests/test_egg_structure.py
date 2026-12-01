"""真实局部图的结构否决合同；画布只恢复1080p尺度，不冒充原完整帧。"""
from copy import deepcopy
from pathlib import Path
import unittest

import cv2
import numpy as np

from src.image.minimap_special_icon import classify_minimap_candidate
from src.perception.egg_structure import egg_candidate_evidence, has_recent_model_shell

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT/'tests/fixtures/minimap_icons'


def fixture(name):
    crop = cv2.imread(str(FIXTURES/f'{name}.png'))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:crop.shape[0], :crop.shape[1]] = crop
    return frame


class EggStructureTests(unittest.TestCase):
    def test_actual_boss_portraits_remain_conflicts(self):
        for name, center in (('boss_real', (168, 203)), ('boss_blue_dragon_1', (134, 172)),
                             ('boss_blue_dragon_2', (168, 157))):
            with self.subTest(name=name):
                frame = fixture(name)
                kind = classify_minimap_candidate(frame, center)
                self.assertEqual(kind, 'boss')
                evidence = egg_candidate_evidence(frame, center, kind)
                self.assertIn(evidence['conflict'], ('boss_portrait', 'boss_core'))
                self.assertFalse(evidence['shell'])

    def test_actual_puzzle_remains_conflict(self):
        frame, center = fixture('puzzle_on_petals'), (151, 156.5)
        kind = classify_minimap_candidate(frame, center)
        self.assertEqual(kind, 'puzzle')
        self.assertEqual(egg_candidate_evidence(frame, center, kind)['conflict'], 'puzzle')

    def test_model_shell_requires_matching_recent_unique_history(self):
        proof = dict(source=dict(frame_id='b', captured_at=100.), temporal=dict(
            shell_witness_frame_ids=['a'], history=[
                dict(frame_id='a', captured_at=99.6, shell_witness=True),
                dict(frame_id='b', captured_at=100., shell_witness=False)]))
        self.assertTrue(has_recent_model_shell(proof))
        for changes in ({'shell_witness_frame_ids': ['missing']}, {'shell_witness_frame_ids': []},
                        {'history': [dict(frame_id='a', captured_at=96., shell_witness=True),
                                     dict(frame_id='b', captured_at=100.)]},
                        {'history': [dict(frame_id='b', captured_at=99.6, shell_witness=True),
                                     dict(frame_id='b', captured_at=100.)]}):
            candidate = deepcopy(proof)
            candidate['temporal'].update(changes)
            self.assertFalse(has_recent_model_shell(candidate))
        for invalid in (None, {}, {'source': 'bad'}, {'temporal': 'bad'}):
            self.assertFalse(has_recent_model_shell(invalid))


if __name__ == '__main__':
    unittest.main()
