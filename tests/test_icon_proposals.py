"""小地图候选只负责覆盖，不能由颜色直接确认；纯合成与窗口无关。"""
import unittest
from unittest.mock import Mock,patch
import numpy as np
import cv2

from src.perception.proposals import icon_proposals
from src.inference.factory import create_model


class ProposalTests(unittest.TestCase):
    def test_translated_shell_produces_local_proposal_without_mutating_image(self):
        for center in ((50,50),(145,80),(170,160)):
            image=np.zeros((220,220,3),np.uint8)
            cv2.ellipse(image,center,(9,13),0,0,360,(230,230,230),-1)
            cv2.circle(image,center,4,(40,180,220),-1)
            before=image.copy();rows=icon_proposals(image,max_candidates=12)
            self.assertTrue(any(np.hypot(r['center'][0]-center[0],r['center'][1]-center[1])<5 for r in rows))
            self.assertTrue(all(r['status']=='proposal' for r in rows))
            self.assertLessEqual(len(rows),12)
            np.testing.assert_array_equal(before,image)

    def test_candidate_budget_and_large_terrain_are_bounded(self):
        image=np.zeros((220,220,3),np.uint8)
        image[:100]=(20,180,230)
        self.assertEqual(icon_proposals(image),[])
        for x in range(20,200,20):
            for y in range(120,200,20):
                cv2.circle(image,(x,y),3,(245,245,245),-1)
        self.assertLessEqual(len(icon_proposals(image,max_candidates=5)),5)

    def test_explicit_domain_blocks_player_center_and_ui_without_guessing_scale(self):
        image=np.zeros((220,220,3),np.uint8)
        cv2.circle(image,(30,30),5,(240,240,240),-1)
        cv2.circle(image,(110,110),5,(240,240,240),-1)
        cv2.circle(image,(150,150),5,(240,240,240),-1)
        yy,xx=np.mgrid[:220,:220];radius=np.hypot(xx-110,yy-110)
        valid=((radius>=9)&(radius<=85)).astype(np.uint8)*255
        rows=icon_proposals(image,valid_mask=valid)
        self.assertTrue(rows)
        self.assertTrue(all(np.hypot(r['center'][0]-150,r['center'][1]-150)<3 for r in rows))

    def test_default_factory_uses_cpu_and_explicit_optional_does_not_install(self):
        with patch('src.inference.adapters.openvino.OpenVINOModel') as factory:
            create_model('model.json')
        factory.assert_called_once_with('model.json',device='CPU',allow_cpu_fallback=False)
        with patch('src.inference.adapters.onnxruntime.OnnxRuntimeModel') as factory:
            create_model('model.json',backend='ort_directml')
        factory.assert_called_once_with('model.json',device='DML')
        with self.assertRaises(ValueError):
            create_model('model.json',backend='ort_cuda',allow_cpu_fallback=True)


if __name__=='__main__':
    unittest.main()
