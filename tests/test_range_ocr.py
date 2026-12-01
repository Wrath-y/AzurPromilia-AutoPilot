"""浮标使用独立OCR实例，不与导航识别共享锁。"""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
from src.perception.range_ocr import IndependentRangeOCR
from src.perception.world_range import WorldRangeProbe


class RangeOCRTests(unittest.TestCase):
    def test_independent_engine_is_lazy_and_initialized_once(self):
        engine=Mock();engine.initialize.return_value=True
        engine.ocr.return_value=['fixture']
        with patch('src.core.ocr.OCREngine', return_value=engine) as factory:
            ocr=IndependentRangeOCR(model_dir='local-models',assets_dir='assets')
            factory.assert_not_called()
            self.assertEqual(ocr(frame='frame',box=(0,0,80,40)),['fixture'])
            self.assertEqual(ocr(frame='frame',box=(0,0,80,40)),['fixture'])
            engine.initialize.assert_called_once()
            factory.assert_called_once()

    def test_unavailable_optional_engine_returns_empty_without_retry_storm(self):
        engine=Mock();engine.initialize.return_value=False
        with patch('src.core.ocr.OCREngine',return_value=engine):
            ocr=IndependentRangeOCR(model_dir='missing',assets_dir='assets')
            self.assertEqual(ocr(frame='frame',box=(0,0,80,40)),[])
            self.assertEqual(ocr(frame='frame',box=(0,0,80,40)),[])
            engine.initialize.assert_called_once()
            engine.ocr.assert_not_called()

    def test_loading_cannot_upgrade_stale_original_frame(self):
        clock=SimpleNamespace(t=10.)
        clock.perf_counter=lambda:clock.t
        def initialize():
            clock.t=12.
            return True
        ocr=Mock();ocr.initialize.side_effect=initialize
        probe=WorldRangeProbe.__new__(WorldRangeProbe)
        probe.closed=False;probe._generation=0;probe.clock=clock;probe.ocr=ocr
        with patch('src.perception.world_range.read_world_ranges') as read:
            self.assertIsNone(probe._run(object(),'f1',10.,('run','202','map'),0,0))
            read.assert_not_called()


if __name__=='__main__':unittest.main()
