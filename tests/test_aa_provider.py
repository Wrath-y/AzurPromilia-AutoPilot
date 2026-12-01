"""AA计时使用真实worker完成与take时刻，不改原单槽/鲜度判断。"""
from dataclasses import replace
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from src.perception.aa_provider import AATimedProvider
from src.perception.egg_trial import TrialResult
from src.perception.selection import POLICY


class AATimedProviderTests(unittest.TestCase):
    def setUp(self):
        self.clock=SimpleNamespace(now=100.)
        self.clock.perf_counter=lambda:self.clock.now
        self.frame=np.zeros((1080,1920,3),np.uint8)
        self.started=threading.Event();self.release=threading.Event()
        self.note=Mock()
        def process(job):
            self.started.set()
            if not self.release.wait(1.):raise AssertionError('假推理未获释放')
            return TrialResult(job,status='complete',timings={'total_ms':10.})
        self.processor=SimpleNamespace(ready=True,policy=dict(POLICY),process=process,
            _diag=SimpleNamespace(note=self.note),close=Mock(return_value=True),
            snapshot=lambda full=True:dict(ready=True,disabled=False,reason=None))
        self.provider=AATimedProvider(self.processor,run_id='run',clock=self.clock)
        self.addCleanup(self.cleanup)
        self.provider.reset('route',1,after=99.)

    def cleanup(self):
        self.release.set()
        self.assertTrue(self.provider.close(.5))

    def offer(self):
        return self.provider.submit(self.frame,frame_id='source',captured_at=100.,observation_time=1000.,
            route_id='route',map_id='map',epoch=1,pose=None,pose_error=None,pose_verified=False,
            units_per_meter=1.,radius_m=60.)

    def finished(self):
        worker=self.provider._worker
        deadline=time.monotonic()+1.
        with worker._cv:
            while worker._busy or worker._job is not None:
                remaining=deadline-time.monotonic()
                self.assertGreater(remaining,0.)
                worker._cv.wait(remaining)

    def test_completion_to_take_is_measured_without_changing_source_time(self):
        self.assertTrue(self.offer())
        self.assertTrue(self.started.wait(.5))
        self.clock.now=100.02
        self.release.set();self.finished()
        self.clock.now=100.09
        result=self.provider.take(route_id='route',epoch=1)
        self.assertEqual(result.job.captured_at,100.)
        self.assertEqual(result.job.observation_time,1000.)
        self.assertAlmostEqual(result.timings['aa_compute_to_take_ms'],70.)
        self.assertAlmostEqual(result.timings['aa_source_to_take_ms'],90.)
        self.assertEqual(result.timings['total_ms'],10.)
        self.assertIn('precedes worker result publication',result.timings['aa_timing_basis'])
        self.assertIsNone(self.provider.take(route_id='route',epoch=1))

    def test_measurements_do_not_allow_stale_or_old_context_result(self):
        self.assertTrue(self.offer());self.assertTrue(self.started.wait(.5))
        self.clock.now=100.02;self.release.set();self.finished()
        self.clock.now=100.8
        self.assertIsNone(self.provider.take(route_id='route',epoch=1))
        self.assertTrue(any(call.args[0]=='result_stale' for call in self.note.call_args_list))


if __name__=='__main__':unittest.main()
