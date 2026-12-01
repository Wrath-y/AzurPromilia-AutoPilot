"""合成地形验证可达ROI/低频结构；不以分数升级绝对定位、不用用户原数据。"""
import math
import unittest

import cv2
import numpy as np

from src.image.minimap_local import (MinimapLocalMatcher,MINIMAP_CENTER_RATIO,
    MINIMAP_RADIUS_PX,MINIMAP_EDGE_FADE_PX,MINIMAP_MASK_RIM_PX,MINIMAP_CENTER_EXCLUDE_PX,
    grad_domain,_top_peaks,_masked_ncc)
from src.map.camera_navigation import CameraNavigation,CameraNavConfig,PositionFix
from src.map.geometry import Point


def base():
    rng=np.random.default_rng(41)
    field=rng.integers(0,256,size=(512,512),dtype=np.uint8)
    field=cv2.GaussianBlur(field,(0,0),2.)
    field=cv2.normalize(field,None,35,225,cv2.NORM_MINMAX)
    return cv2.cvtColor(field,cv2.COLOR_GRAY2BGR)


def matcher(image=None):
    return MinimapLocalMatcher(base() if image is None else image,[(-80.,-80.),(80.,80.)],
        units_per_meter=1.,radius_m=60.,base_world_size=512.)


def render(m,position):
    frame=np.zeros((1080,1920,3),np.uint8)
    side=round(2*MINIMAP_RADIUS_PX);half=side//2
    bx,by=m._world_to_base_px(*position)
    x=round((bx-m._crop_rect[0])*m._upscale-side/2.)
    y=round((by-m._crop_rect[1])*m._upscale-side/2.)
    cx=round(MINIMAP_CENTER_RATIO[0]*1920);cy=round(MINIMAP_CENTER_RATIO[1]*1080)
    crop=m.corridor_crop_bgr[y:y+side,x:x+side]
    assert crop.shape==(side,side,3)
    frame[cy-half:cy-half+side,cx-half:cx-half+side]=crop
    return frame


def full_response_reference(m,frame,prior,reach):
    side=round(2*MINIMAP_RADIUS_PX);half=side//2
    cx=round(MINIMAP_CENTER_RATIO[0]*1920);cy=round(MINIMAP_CENTER_RATIO[1]*1080)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    template=grad_domain(gray[cy-half:cy-half+side,cx-half:cx-half+side])
    mask=np.zeros((side,side),np.uint8)
    cv2.circle(mask,(half,half),round(MINIMAP_RADIUS_PX-MINIMAP_EDGE_FADE_PX-MINIMAP_MASK_RIM_PX),255,-1)
    cv2.circle(mask,(half,half),round(MINIMAP_CENTER_EXCLUDE_PX),0,-1)
    response=cv2.matchTemplate(m._crop_grad,template,cv2.TM_CCORR_NORMED,mask=mask)
    bx,by=m._world_to_base_px(*prior)
    px=(bx-m._crop_rect[0])*m._upscale-side/2.;py=(by-m._crop_rect[1])*m._upscale-side/2.
    yy,xx=np.ogrid[:response.shape[0],:response.shape[1]]
    response[(xx-px)**2+(yy-py)**2>(reach*m.minimap_px_per_unit)**2]=-1.
    peaks=_top_peaks(response,m._max_peaks,max(4,side//3))
    scored=[]
    for x,y,_ in peaks:
        score=_masked_ncc(m._crop_grad[y:y+side,x:x+side],template,mask.astype(np.float64)/255.)
        if math.isfinite(score) and score>=.25:scored.append((score,x,y))
    if not scored:return None
    score,x,y=max(scored)
    return m._peak_to_world(x,y,side),score


class StructureMatcherTests(unittest.TestCase):
    def test_prior_ROI_preserves_world_offsets_at_multiple_positions(self):
        m=matcher()
        for position,prior in [((0.,0.),(5.,-5.)),((-80.,60.),(-75.,55.)),((80.,-60.),(75.,-55.))]:
            with self.subTest(position=position):
                frame=render(m,position)
                expected=full_response_reference(m,frame,prior,30.)
                result=m.locate(frame,prior_world=prior,max_distance_units=30.,threshold=.25)
                self.assertIsNotNone(result)
                self.assertIsNotNone(expected)
                self.assertLessEqual(math.dist(result[0],expected[0]),1.)
                self.assertAlmostEqual(result[1],expected[1],places=4)
                diag=m.last_localization_diagnostics
                self.assertLess(diag['response_pixels'],diag['full_response_pixels'])

    def test_structure_locates_rendered_map_with_provenance(self):
        m=matcher();frame=render(m,(0.,0.))
        result=m.locate_structure(frame,prior_world=(0.,0.),max_distance_units=20.,threshold=.25)
        self.assertIsNotNone(result)
        self.assertTrue(result[2].startswith('structure_'))
        self.assertGreaterEqual(result[1],.4)
        self.assertLess(math.dist(result[0],(0.,0.)),2.)
        self.assertIsNotNone(m._crop_structure)

    def test_pure_water_and_uniform_land_stay_unavailable(self):
        m=matcher()
        for color in [(220,160,50),(30,80,150),(0,0,0)]:
            frame=np.full((1080,1920,3),color,np.uint8)
            self.assertIsNone(m.locate_structure(frame,prior_world=(0.,0.),max_distance_units=30.))
            self.assertEqual(m.last_localization_diagnostics['reason'],'textureless')

    def test_wrong_prior_does_not_reacquire_far_similar_location(self):
        m=matcher();frame=render(m,(80.,-60.))
        result=m.locate_structure(frame,prior_world=(-80.,60.),max_distance_units=8.,threshold=.4)
        self.assertIsNone(result)

    def test_no_world_frame_or_crop_outside_prior_cannot_match(self):
        m=matcher();frame=render(m,(0.,0.))
        self.assertIsNone(m.locate_structure(None,prior_world=(0.,0.),max_distance_units=20.))
        self.assertIsNone(m.locate_structure(frame,world_visible=False,prior_world=(0.,0.),max_distance_units=20.))
        self.assertIsNone(m.locate_structure(frame,prior_world=(5000.,5000.),max_distance_units=20.))
        with self.assertRaises(ValueError):m.locate(frame,terrain_band='invented')

    def test_high_structure_score_still_requires_watch_consistency(self):
        n=CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.),0.,
                           speed=10.,config=CameraNavConfig(units=1.))
        for at in (100.1,100.3):
            fix=PositionFix(Point(0.,0.),at,'minimap',45.,.95,'structure_anchored_masked_ncc')
            self.assertFalse(n.observe_minimap(fix,now=at))
        self.assertTrue(n.observe_minimap(PositionFix(Point(0.,0.),100.5,'minimap',45.,.95,
                                  'structure_anchored_masked_ncc'),now=100.5))
        self.assertFalse(n.last_fix.verified)
        self.assertEqual(n.events[-1]['tier'],'watch')
        self.assertFalse(n.reached(Point(0.,0.),now=100.5,final=True))


    def test_periodic_terrain_with_competing_far_peaks_is_not_unique_location(self):
        field=np.full((512,512,3),100,np.uint8)
        for x in range(0,512,30):cv2.rectangle(field,(x,0),(x+12,511),(210,210,210),-1)
        for y in range(0,512,30):cv2.line(field,(0,y),(511,y),(45,45,45),3)
        m=matcher(field)
        self.assertIsNone(m.locate_structure(render(m,(0.,0.)),prior_world=(0.,0.),
                                            max_distance_units=65.,threshold=.4))


if __name__=='__main__':unittest.main()
