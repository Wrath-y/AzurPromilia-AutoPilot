"""3D距离是可选辅助；Mock OCR不操作游戏，不凭文字建立类别。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from src.perception.world_range import read_world_ranges, unique_range_evidence, WorldRangeReading, WorldRangeResult


class WorldRangeTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.zeros((1080,1920,3),np.uint8)
        self.hit=((600.,700.),120,45)

    def label(self, text='48m', x=585, y=730, confidence=.95):
        return SimpleNamespace(name=text,x=x,y=y,width=30,height=16,confidence=confidence)

    def detect(self, labels, eggs=None, *, icon_counts=None):
        with patch('src.image.minimap_special_icon.detect_egg_world',return_value=eggs if eggs is not None else [self.hit]), \
                patch('src.image.minimap_special_icon.detect_world_marker',return_value=[]):
            return read_world_ranges(self.frame,Mock(return_value=labels),icon_counts=icon_counts)

    def test_fixed_below_label_produces_distance_not_position(self):
        counts={}
        rows,status=self.detect([self.label()],icon_counts=counts)
        self.assertEqual(status,'ok')
        self.assertEqual(rows[0].distance_m,48)
        self.assertFalse(hasattr(rows[0],'position'))
        self.assertEqual(counts,{'egg':1,'special':0})
        result=WorldRangeResult('f1',10.,('run','202','felis'),0,rows,'ok',icon_counts=counts)
        evidence=unique_range_evidence(result,label='egg',frame_id='f1',captured_at=10.,
            context=('run','202','felis'),same_category_count=1)
        self.assertEqual(evidence['horizontal_upper_bound_m'],51.)
        self.assertEqual(evidence['proof']['distance_semantics'],'3d_straight_line')

    def test_invalid_or_ambiguous_text_never_uses_first_number(self):
        for labels in ([self.label('0m')],[self.label('48')],[self.label('4800m')],
                       [self.label(confidence=.4)],[self.label(x=700)],
                       [self.label(),self.label('49m',x=590)]):
            rows,status=self.detect(labels)
            self.assertEqual(rows,())
            self.assertNotEqual(status,'ok')

    def test_multiple_minimap_targets_or_multiple_world_icons_stay_unpaired(self):
        row=WorldRangeReading('egg',(600.,700.),(585.,730.,30.,16.),'48m',48,.95)
        for count,readings in ((2,(row,)),(1,(row,row))):
            result=WorldRangeResult('f1',10.,('run','202','felis'),0,readings,'ok',icon_counts={'egg':1})
            self.assertIsNone(unique_range_evidence(result,label='egg',frame_id='f1',captured_at=10.,
                context=('run','202','felis'),same_category_count=count))

    def test_two_world_eggs_with_only_one_readable_label_are_not_unique(self):
        counts={}
        rows,status=self.detect([self.label()],
            eggs=[self.hit,((900.,700.),120,45)],icon_counts=counts)
        self.assertEqual(status,'ok')
        self.assertEqual(len(rows),1)
        self.assertEqual(counts,{'egg':2,'special':0})
        result=WorldRangeResult('f1',10.,('run','202','felis'),0,rows,status,icon_counts=counts)
        self.assertIsNone(unique_range_evidence(result,label='egg',frame_id='f1',captured_at=10.,
            context=('run','202','felis'),same_category_count=1))

    def test_counts_precede_conflict_filter_and_survive_ocr_failure(self):
        counts={}
        with patch('src.image.minimap_special_icon.detect_egg_world',
                   return_value=[self.hit,((900.,700.),120,45)]), \
                patch('src.image.minimap_special_icon.detect_world_marker',return_value=[self.hit]):
            rows,status=read_world_ranges(self.frame,Mock(return_value=[self.label(x=885)]),
                icon_counts=counts)
        self.assertEqual(status,'ok')
        self.assertEqual(len(rows),1)
        self.assertEqual(counts,{'egg':2,'special':1})
        with patch('src.image.minimap_special_icon.detect_egg_world',return_value=[self.hit]), \
                patch('src.image.minimap_special_icon.detect_world_marker',return_value=[]):
            rows,status=read_world_ranges(self.frame,Mock(side_effect=RuntimeError()),icon_counts=counts)
        self.assertEqual(rows,())
        self.assertEqual(status,'enhancement_error:RuntimeError')
        self.assertEqual(counts,{'egg':1,'special':0})

    def test_legacy_or_invalid_counts_do_not_imply_world_uniqueness(self):
        row=WorldRangeReading('egg',(600.,700.),(585.,730.,30.,16.),'48m',48,.95)
        for counts in ({},{'egg':0},{'egg':2},{'egg':True},{'egg':1.},None):
            with self.subTest(counts=counts):
                result=WorldRangeResult('f1',10.,('run','202','felis'),0,(row,),'ok',icon_counts=counts)
                self.assertIsNone(unique_range_evidence(result,label='egg',frame_id='f1',captured_at=10.,
                    context=('run','202','felis'),same_category_count=1))
        legacy=WorldRangeResult('f1',10.,('run','202','felis'),0,(row,),'ok')
        self.assertEqual(legacy.icon_counts,{})
        other=WorldRangeResult('f1',10.,('run','202','felis'),0,(row,),'ok')
        self.assertIsNot(legacy.icon_counts,other.icon_counts)

    def test_counts_include_unreadable_icons_and_candidate_budget(self):
        counts={'egg':99}
        rows,status=self.detect([],icon_counts=counts)
        self.assertEqual(rows,())
        self.assertNotEqual(status,'ok')
        self.assertEqual(counts,{'egg':1,'special':0})
        rows,status=self.detect([self.label()],eggs=[],icon_counts=counts)
        self.assertEqual(rows,())
        self.assertEqual(counts,{'egg':0,'special':0})
        rows,status=self.detect([],eggs=[self.hit]*5,icon_counts=counts)
        self.assertEqual((rows,status),((),'candidate_budget'))
        self.assertEqual(counts,{'egg':5,'special':0})

    def test_unique_egg_gets_bounded_ocr_despite_other_category_noise(self):
        counts={}
        noise=[((900.+i*70,500.),100) for i in range(5)]
        ocr=Mock(return_value=[self.label()])
        with patch('src.image.minimap_special_icon.detect_egg_world',return_value=[self.hit]), \
                patch('src.image.minimap_special_icon.detect_world_marker',return_value=noise):
            rows,status=read_world_ranges(self.frame,ocr,icon_counts=counts)
        self.assertEqual(status,'ok')
        self.assertEqual(counts,{'egg':1,'special':5})
        self.assertEqual(rows[0].category,'egg')
        self.assertLessEqual(ocr.call_count,4)

    def test_ocr_exception_is_degraded_empty_not_patrol_failure(self):
        with patch('src.image.minimap_special_icon.detect_egg_world',return_value=[self.hit]), \
                patch('src.image.minimap_special_icon.detect_world_marker',return_value=[]):
            rows,status=read_world_ranges(self.frame,Mock(side_effect=RuntimeError('mock unavailable')))
        self.assertEqual(rows,())
        self.assertEqual(status,'enhancement_error:RuntimeError')

    def test_label_without_icon_and_cross_frame_are_not_evidence(self):
        rows,status=self.detect([self.label()],eggs=[])
        self.assertEqual(rows,())
        row=WorldRangeReading('egg',(600.,700.),(585.,730.,30.,16.),'48m',48,.95)
        result=WorldRangeResult('f1',10.,('run','202','felis'),0,(row,),'ok')
        self.assertIsNone(unique_range_evidence(result,label='egg',frame_id='f2',captured_at=10.,
            context=('run','202','felis'),same_category_count=1))


if __name__=='__main__':unittest.main()
