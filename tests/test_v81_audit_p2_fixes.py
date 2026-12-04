import time
import unittest
from types import SimpleNamespace

from src.autopilot.aa_brain import AABrain
from src.autopilot.brain import CRUISE, BrainConfig, Waypoint
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.pipeline import Pipeline


class _SlowQuiesceWorker:
    def __init__(self, name, sleep_s=0.35):
        self.name = name
        self.sleep_s = sleep_s
        self.timeouts_seen = []

    def quiesce(self, timeout=8.0):
        self.timeouts_seen.append(timeout)
        time.sleep(min(self.sleep_s, timeout))
        return timeout >= self.sleep_s

    def stop(self, timeout=3.0):
        self.timeouts_seen.append(timeout)
        time.sleep(min(self.sleep_s, timeout))
        return timeout >= self.sleep_s

    def resume(self):
        pass


class TestV81AuditP2Fixes(unittest.TestCase):
    # --- P2-1: flyby_pass / estimated must NEVER be tagged native_sift_ordered_cross_section ---
    def test_p2_1_estimated_flyby_pass_not_labeled_native_sift(self):
        wps = [
            Waypoint(0.0, 0.0, 20.0),
            Waypoint(100.0, 0.0, 20.0),
            Waypoint(200.0, 100.0, 20.0, final=True),
        ]
        brain = AABrain(wps, BrainConfig(units=3.2768), GuidanceConfig())
        brain.cursor = 1
        brain._set(CRUISE, 1.0)
        brain._shape_cursor = 1
        brain._shape = SimpleNamespace(dummy=True)

        brain._pass(2.0, 'flyby_pass', 'estimated', 1.8)
        self.assertNotEqual(brain.passed[-1].get('arrival_evidence'), 'native_sift_ordered_cross_section')

        # Real minimap pass with shape corridor still receives native_sift_ordered_cross_section
        brain._pass(2.5, 'arrival', 'minimap', 2.4)
        self.assertEqual(brain.passed[-1].get('arrival_evidence'), 'native_sift_ordered_cross_section')

    # --- P2-2: Pipeline.quiesce / stop share a single absolute deadline across slow + fix ---
    def test_p2_2_pipeline_quiesce_and_stop_share_single_deadline(self):
        pipe = Pipeline(worker_factory=lambda name: _SlowQuiesceWorker(name, sleep_s=0.30))
        t0 = time.monotonic()
        ok = pipe.quiesce(timeout=0.35)
        elapsed = time.monotonic() - t0
        self.assertFalse(ok)
        # Previously took ~0.60s (2 * 0.30s) or up to 2 * timeout; now bounded by ~0.35s
        self.assertLess(elapsed, 0.50)
        self.assertLess(pipe.fix.timeouts_seen[-1], 0.15)

        pipe2 = Pipeline(worker_factory=lambda name: _SlowQuiesceWorker(name, sleep_s=0.30))
        t1 = time.monotonic()
        ok2 = pipe2.stop(timeout=0.35)
        elapsed2 = time.monotonic() - t1
        self.assertFalse(ok2)
        self.assertLess(elapsed2, 0.50)
        self.assertLess(pipe2.fix.timeouts_seen[-1], 0.15)

    # --- P1-4: aa_rejoin nudge never fabricates ArrowReading or stamps clock() on fallback frame ---
    def test_p1_4_rejoin_nudge_does_not_forge_arrow_or_clock_timestamp(self):
        import inspect
        from src.autopilot import aa_rejoin

        src_text = inspect.getsource(aa_rejoin.perform)
        self.assertNotIn('observe_arrow', src_text)
        self.assertNotIn('rejoin_two_point_nudge', src_text)
        self.assertIn('metadata_for_frame', src_text)
        self.assertIn("source='rejoin_nudge'", src_text)


if __name__ == '__main__':
    unittest.main()
