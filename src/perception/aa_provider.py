"""AA专用计算完成/领取计时；复用原provider和严格单槽准入。"""
from __future__ import annotations

from dataclasses import replace
import threading
import time

from src.autopilot.pipeline import LatestWorker
from .egg_trial import EggTrialProvider


class AATimedWorker(LatestWorker):
    def __init__(self,name,*,clock=time):
        super().__init__(name)
        self.clock=clock
        self._timing_lock=threading.Lock()
        self._timing=None

    def submit(self,fn,*args):
        submitted=self.clock.perf_counter()
        def measured():
            started=self.clock.perf_counter()
            try:
                return fn(*args)
            finally:
                finished=self.clock.perf_counter()
                with self._timing_lock:
                    self._timing=dict(submitted_at=submitted,started_at=started,compute_finished_at=finished)
        return super().submit(measured)

    def take_timing(self):
        with self._timing_lock:
            value,self._timing=self._timing,None
            return value


class AATimedProvider(EggTrialProvider):
    def __init__(self,processor,*,run_id,clock=time):
        super().__init__(processor,run_id=run_id,clock=clock,
                         worker_factory=lambda name:AATimedWorker(name,clock=clock))

    def take(self,*,route_id,epoch,now=None):
        result=super().take(route_id=route_id,epoch=epoch,now=now)
        if result is None:
            return None
        timing=self._worker.take_timing()
        if timing is None:
            return result
        taken=self.clock.perf_counter()
        measured=dict(result.timings,
            aa_worker_submitted_at=timing['submitted_at'],aa_worker_started_at=timing['started_at'],
            aa_worker_compute_finished_at=timing['compute_finished_at'],aa_taken_at=taken,
            aa_worker_queue_ms=max(0.,timing['started_at']-timing['submitted_at'])*1000.,
            aa_compute_to_take_ms=max(0.,taken-timing['compute_finished_at'])*1000.,
            aa_source_to_take_ms=max(0.,taken-result.job.captured_at)*1000.,
            aa_timing_basis='perf_counter; compute_finished precedes worker result publication')
        return replace(result,timings=measured)
