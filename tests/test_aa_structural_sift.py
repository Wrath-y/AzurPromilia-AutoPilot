"""结构掩膜SIFT仅显式候选，不影响A默认；使用有界合成ROI。"""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np

from src.autopilot.aa_structural_sift import StructuralSiftLocalizer
from src.autopilot.geometry import MinimapRoi
from src.autopilot.localizer import SiftCorridorLocalizer
from tests.test_aa_localizer import scene, roi_at


class StructuralSiftTests(unittest.TestCase):
    def test_no_structure_keeps_same_sift_result_and_source(self):
        corridor = scene()
        roi = roi_at(corridor)
        base = SiftCorridorLocalizer(corridor)
        candidate = StructuralSiftLocalizer(corridor)
        with patch('src.autopilot.aa_structural_sift.build_structural_mask',
                   side_effect=lambda image, mask: (mask.copy(), {'reject_query': False})):
            a = base.locate_roi(roi, 1., prior=(0., 0.), search_radius=20.)
            b = candidate.locate_roi(roi, 1., prior=(0., 0.), search_radius=20.)
        self.assertTrue(a.accepted)
        self.assertEqual(replace(a, elapsed=0., backend=b.backend), replace(b, elapsed=0.))
        self.assertEqual(b.backend, 'aa_structural_sift')
        self.assertEqual(b.captured_at, 1.)

    def test_rejected_structure_never_falls_back_to_ring(self):
        corridor = scene()
        candidate = StructuralSiftLocalizer(corridor)
        roi = roi_at(corridor)
        with patch('src.autopilot.aa_structural_sift.build_structural_mask',
                   return_value=(candidate._mask, {'reject_query': True})), \
                patch.object(candidate, '_locate_roi') as sift:
            result = candidate.locate_roi(roi, 1.)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, 'structural_mask_rejected')
        sift.assert_not_called()

    def test_explicit_mask_cannot_reopen_center_or_outer_ring(self):
        candidate = StructuralSiftLocalizer(scene())
        roi = roi_at(candidate.corridor)
        before = candidate._mask.copy()
        with patch('src.autopilot.aa_structural_sift.build_structural_mask',
                   return_value=(np.full((167,167),255,np.uint8), {'reject_query': False})):
            candidate.locate_roi(roi, 1., prior=(0.,0.), search_radius=20.)
        np.testing.assert_array_equal(candidate._mask, before)
        self.assertEqual(candidate.last_query_mask['valid_pixels'], np.count_nonzero(before))
        for bad in (roi.image[:160], np.zeros((1080,1920,3),np.uint8)):
            self.assertFalse(candidate.locate_roi(MinimapRoi(bad,roi.center,1.),1.).accepted)
        flat = MinimapRoi(np.full((167,167,3),100,np.uint8),roi.center,1.)
        result = candidate.locate_roi(flat,1.)
        self.assertFalse(result.accepted)
        self.assertEqual(result.backend, 'aa_structural_sift')


if __name__ == '__main__':
    unittest.main()
