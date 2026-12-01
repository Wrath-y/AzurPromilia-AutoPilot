"""岸线候选仅离线，不把相关高分当绝对位置证据。"""
import unittest
from dataclasses import replace

import cv2
import numpy as np

from src.autopilot.geometry import MinimapRoi
from src.autopilot.localizer import CorridorImage
from src.autopilot.shoreline_shadow import ShorelineShadow, ShorelineBudget


class ShorelineShadowTests(unittest.TestCase):
    def fixture(self, *, periodic=False):
        rng=np.random.default_rng(472)
        field=rng.integers(0,256,(320,320),dtype=np.uint8)
        field=cv2.GaussianBlur(field,(0,0),1.)
        if periodic:
            field=np.tile(np.tile(np.array([25,25,225,225],np.uint8),8),(320,10))[:320,:320]
        image=cv2.cvtColor(field,cv2.COLOR_GRAY2BGR)
        corridor=CorridorImage(image,1.,0.,320.)
        roi=MinimapRoi(image[77:244,77:244].copy(),(83.5,83.),1.)
        return corridor,roi,(160.5,160.)

    def test_synthetic_local_candidate_retains_shadow_identity(self):
        corridor,roi,prior=self.fixture()
        candidate=ShorelineShadow(corridor,budget=replace(ShorelineBudget(),max_seconds=1.))
        result=candidate.locate_roi(roi,10.,prior=prior,search_radius=30.)
        self.assertTrue(result['accepted'],result)
        self.assertFalse(result['navigation_enabled'])
        self.assertFalse(result['absolute_verified'])
        self.assertEqual(result['position'],list(prior))
        self.assertLessEqual(result['response_pixels'],16384)

    def test_uniform_water_and_repeating_edges_do_not_supply_position(self):
        corridor,roi,prior=self.fixture(periodic=True)
        candidate=ShorelineShadow(corridor,budget=replace(ShorelineBudget(),max_seconds=1.))
        for value in (30,100,220):
            blank=MinimapRoi(np.full((167,167,3),value,np.uint8),(83.5,83.),1.)
            self.assertEqual(candidate.locate_roi(blank,10.,prior=prior,search_radius=30.)['reason'],'textureless')
        result=candidate.locate_roi(roi,10.,prior=prior,search_radius=30.)
        self.assertFalse(result['accepted'],result)
        self.assertIn(result['reason'],('competing_peak','score'))

    def test_radius_geometry_and_budget_fail_closed(self):
        corridor,roi,prior=self.fixture()
        candidate=ShorelineShadow(corridor,budget=replace(ShorelineBudget(),max_seconds=1.))
        self.assertEqual(candidate.locate_roi(roi,10.,prior=prior,search_radius=100.)['reason'],'search_budget')
        self.assertEqual(candidate.locate_roi(roi,10.,prior=(float('nan'),0),search_radius=20.)['reason'],'invalid_prior')
        self.assertFalse(candidate.locate_roi(None,10.,prior=prior,search_radius=20.)['accepted'])
        with self.assertRaises(ValueError):
            ShorelineShadow(corridor,budget=replace(ShorelineBudget(),max_seconds=-1.))
        clock=type('Clock',(),{'perf_counter':lambda self:next(self.values)})()
        clock.values=iter([0.,.1,.1])
        candidate=ShorelineShadow(corridor,clock=clock)
        self.assertEqual(candidate.locate_roi(roi,10.,prior=prior,search_radius=20.)['reason'],'time_budget')


if __name__=='__main__':unittest.main()
