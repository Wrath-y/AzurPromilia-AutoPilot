"""HUD采样周期和原帧采集时间分离，旧调用不制造新鲜证据。"""
import unittest
from types import SimpleNamespace
import numpy as np
from src.image.flight_hud import FlightHudMonitor


class HudCaptureTimeTests(unittest.TestCase):
    def monitor(self):
        return FlightHudMonitor(lambda _c:[SimpleNamespace(name='907',confidence=1.)],
                                satiety_interval=0.,speed_interval=0.)

    def test_sampling_monotonic_time_does_not_replace_capture_perf_time(self):
        sample=self.monitor().poll(np.zeros((1080,1920,3),dtype=np.uint8),airborne=True,
                                   now=601.,captured_at=100.9)
        self.assertEqual(sample.speed_stamp,601.)
        self.assertEqual(sample.speed_captured_at,100.9)
        self.assertEqual(sample.satiety_captured_at,100.9)

    def test_legacy_call_without_stamp_cannot_claim_fresh_speed(self):
        sample=self.monitor().poll(np.zeros((1080,1920,3),dtype=np.uint8),airborne=True,now=601.)
        self.assertEqual(sample.speed,907)
        self.assertIsNone(sample.speed_captured_at)

    def test_invalid_stamp_is_nonfatal_but_not_speed_evidence(self):
        for stamp in (True,float('nan'),-1.,'100'):
            with self.subTest(stamp=stamp):
                sample=self.monitor().poll(np.zeros((1080,1920,3),dtype=np.uint8),
                    airborne=True,now=601.,captured_at=stamp)
                self.assertEqual(sample.speed,907)
                self.assertIsNone(sample.speed_captured_at)
                self.assertTrue(sample.errors)


if __name__=='__main__':unittest.main()
