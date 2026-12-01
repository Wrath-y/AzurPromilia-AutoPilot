"""门面控制边界及有界采样；用 Event 验证先后关系，不用耗时阈值猜测。"""
from pathlib import Path
import json
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.image.character_heading import CharacterHeading, CharacterHeadingReader
from src.image.heading_manager import CharacterHeadingFacade, HeadingEngineMode, HeadingShadowLogger

ROOT = Path(__file__).resolve().parents[1]


class HeadingFacadeTests(unittest.TestCase):
    def facade(self, mode="legacy", exp=None, **kwargs):
        f = CharacterHeadingFacade(ROOT, mode=mode, **kwargs)
        f._legacy_reader = Mock()
        f._legacy_reader.read.return_value = CharacterHeading(heading=270., source="minimap_arrow", reason="legacy")
        f._exp_reader = Mock()
        f._exp_reader.read.return_value = exp or CharacterHeading(heading=130., source="minimap_arrow", reason="raw")
        self.addCleanup(f.close, 2.)
        return f

    def frame(self):
        return np.zeros((80, 100, 3), np.uint8)

    def wait(self, event):
        self.assertTrue(event.wait(3.), "线程未到达预期 Event")

    def blocked_exp(self, f):
        entered, release = threading.Event(), threading.Event()
        def read(*args, **kwargs):
            entered.set()
            if not release.wait(5.):
                raise RuntimeError("测试未释放实验线程")
            return CharacterHeading(heading=130.)
        f._exp_reader.read.side_effect = read
        self.addCleanup(release.set)
        return entered, release

    def test_default_and_unknown_modes_are_exact_legacy_without_exp_or_log(self):
        for mode in (None, "invalid", HeadingEngineMode.legacy):
            f = self.facade(mode, shadow_output="must-not-exist.jsonl")
            frame = object()
            with patch.object(Path, "mkdir", side_effect=AssertionError("unexpected write")):
                self.assertIs(f.read(frame, source="minimap_arrow"), f._legacy_reader.read.return_value)
                self.assertTrue(f.flush())
            f._legacy_reader.read.assert_called_once_with(frame, source="minimap_arrow", center=None)
            f._exp_reader.read.assert_not_called()
            self.assertIsNone(f._shadow_logger)
            self.assertEqual(f.diagnostics["control_source"], "legacy")

    def test_real_legacy_matches_original(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        f = self.facade()
        f._legacy_reader = CharacterHeadingReader(ROOT)
        self.assertEqual(f.read(frame, source="minimap_arrow"), CharacterHeadingReader(ROOT).read(frame, source="minimap_arrow"))

    def test_shadow_read_returns_before_blocked_exp_and_snapshot_is_independent(self):
        f = self.facade("shadow")
        entered, release = self.blocked_exp(f)
        frame = self.frame()
        frame[0, 0] = 19
        f.set_context(run_id="r", frame_id=7, captured_at=12.5)
        # read 已经返回，然后才放行实验；若同步等待，此 Event 屏障必失败。
        returned = threading.Event()
        results = []
        producer = threading.Thread(target=lambda: (results.append(f.read(frame, source="minimap_arrow", center=(42, 39))), returned.set()))
        producer.start()
        self.wait(entered)
        self.wait(returned)
        self.assertFalse(release.is_set())
        self.assertIs(results[0], f._legacy_reader.read.return_value)
        frozen = f._exp_reader.read.call_args.args[0]
        frame[:] = 99
        self.assertEqual(frozen[0, 0, 0], 19)
        self.assertFalse(frozen.flags.writeable)
        self.assertEqual(f._exp_reader.read.call_args.kwargs["center"], (42, 39))
        f._exp_reader.set_context.assert_called_with(captured_at=12.5)
        release.set()
        producer.join(2.)
        self.assertTrue(f.flush(2.))
        self.assertEqual(f.diagnostics["experimental"]["heading"], 130.)
        self.assertEqual(f.diagnostics["frame_id"], 7)
        self.assertEqual(f.diagnostics["snapshot"]["bytes"], frame.nbytes)

    def test_shadow_read_does_not_wait_for_logger_io(self):
        with tempfile.TemporaryDirectory() as td:
            f = self.facade("shadow", log_dir=td)
            entered, release = threading.Event(), threading.Event()
            log = Mock()
            log.diagnostics = {}
            def record(**kwargs):
                entered.set()
                self.assertTrue(release.wait(5.))
            log.record.side_effect = record
            f._shadow_logger = log
            self.addCleanup(release.set)
            f.read(self.frame(), source="minimap_arrow")
            self.wait(entered)
            returned = threading.Event()
            producer = threading.Thread(target=lambda: (f.read(self.frame(), source="minimap_arrow"), returned.set()))
            producer.start()
            self.wait(returned)
            self.assertFalse(release.is_set())
            self.assertFalse(f.flush(0.))
            release.set()
            producer.join(2.)
            self.assertTrue(f.close(2.))
            self.assertNotEqual(log.record.call_args_list[0].kwargs["entry"]["sequence"],
                                log.record.call_args_list[-1].kwargs["entry"]["sequence"])

    def test_queue_is_one_pending_busy_and_lock_contention_drop_without_copy(self):
        f = self.facade("shadow")
        entered, release = self.blocked_exp(f)
        frame = self.frame()
        f.read(frame, source="minimap_arrow")
        self.wait(entered)
        f.read(frame, source="minimap_arrow")
        for _ in range(30):
            self.assertIs(f.read(frame, source="minimap_arrow"), f._legacy_reader.read.return_value)
        self.assertEqual(f.diagnostics["async"]["pending"], 1)
        self.assertEqual(f.diagnostics["async"]["submitted"], 2)
        self.assertEqual(f.diagnostics["async"]["snapshots_bytes"], 2*frame.nbytes)
        self.assertEqual(f.diagnostics["async"]["dropped_busy"], 30)
        with f._work_lock:
            self.assertIs(f.read(frame, source="minimap_arrow"), f._legacy_reader.read.return_value)
        release.set()
        self.assertTrue(f.close(2.))
        self.assertEqual(f.diagnostics["async"]["completed"], 2)
        self.assertEqual(f.diagnostics["async"]["queue_high_water"], 1)

    def test_shadow_sampled_raw_rejection_and_exception_never_become_fallback_success(self):
        f = self.facade("shadow")
        f._exp_reader.read.side_effect = [CharacterHeading(heading=130.), CharacterHeading(reason="raw reject"), RuntimeError("oops")]
        for index in range(3):
            self.assertIs(f.read(self.frame(), source="minimap_arrow"), f._legacy_reader.read.return_value)
            self.assertTrue(f.flush(2.))
            self.assertEqual(f.diagnostics["control_source"], "legacy")
            self.assertFalse(f.diagnostics["fallback"])
        self.assertIsNone(f.diagnostics["experimental"]["heading"])
        self.assertIn("exception", f.diagnostics["experimental"]["reason"])
        self.assertEqual(f.diagnostics["async"]["errors"], 1)
        self.assertEqual(f._legacy_reader.read.call_count, 3)

    def test_switch_to_formal_does_not_wait_for_previous_shadow(self):
        f = self.facade("shadow")
        entered, release = self.blocked_exp(f)
        f.read(self.frame(), source="minimap_arrow")
        self.wait(entered)
        f.set_mode("experimental")
        self.assertIs(f.read(self.frame(), source="minimap_arrow"), f._legacy_reader.read.return_value)
        self.assertFalse(release.is_set())
        self.assertEqual(f.diagnostics["experimental"]["method"], "experimental_busy")
        self.assertTrue(f.diagnostics["fallback"])
        self.assertEqual(f._legacy_reader.read.call_count, 2)
        release.set()
        self.assertTrue(f.close(2.))
        self.assertIsNone(f.diagnostics["last_comparison"])

    def test_formal_experimental_success_does_not_run_legacy(self):
        f = self.facade("experimental")
        self.assertIs(f.read(object(), source="minimap_arrow"), f._exp_reader.read.return_value)
        f._legacy_reader.read.assert_not_called()
        self.assertFalse(f.diagnostics["fallback"])
        self.assertIsNone(f.diagnostics["legacy"])
        self.assertEqual(f.diagnostics["effective_mode"], "experimental")

    def test_formal_rejection_exception_and_invalid_result_fallback_once(self):
        for raw in (CharacterHeading(reason="uncertain"), RuntimeError("crash"), None, CharacterHeading(heading=float("nan"))):
            with self.subTest(raw=raw):
                f = self.facade("experimental")
                if isinstance(raw, Exception):
                    f._exp_reader.read.side_effect = raw
                else:
                    f._exp_reader.read.return_value = raw
                self.assertIs(f.read(object(), source="minimap_arrow"), f._legacy_reader.read.return_value)
                f._legacy_reader.read.assert_called_once()
                self.assertTrue(f.diagnostics["fallback"])
                self.assertTrue(f.diagnostics["fallback_reason"])
                self.assertIsNone(f.diagnostics["experimental"]["heading"])

    def test_formal_trace_io_uses_worker_not_read_thread(self):
        f = self.facade("experimental", shadow_output="unused")
        log = Mock()
        log.diagnostics = {}
        f._shadow_logger = log
        threads = []
        log.record.side_effect = lambda **kw: threads.append(threading.current_thread())
        f.read(object(), source="minimap_arrow")
        self.assertTrue(f.flush(2.))
        self.assertEqual(len(threads), 1)
        self.assertIsNot(threads[0], threading.current_thread())

    def test_reset_during_active_and_pending_is_generation_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            f = self.facade("shadow", log_dir=td)
            entered, release = self.blocked_exp(f)
            f.set_context(run_id="old", frame_id="old1")
            f.read(self.frame(), source="minimap_arrow")
            self.wait(entered)
            f.read(self.frame(), source="minimap_arrow")
            f.set_context(run_id="new", frame_id="new1")
            self.assertEqual(f.diagnostics["reset_reason"], "run_or_route_changed")
            f._exp_reader.reset_temporal_state.assert_not_called()
            release.set()
            self.assertTrue(f.flush(2.))
            self.assertIsNone(f.diagnostics["last_comparison"])
            self.assertEqual(f.diagnostics["async"]["dropped_stale"], 2)
            self.assertFalse((Path(td)/"heading_compare.jsonl").exists())
            f.read(self.frame(), source="minimap_arrow")
            self.assertTrue(f.flush(2.))
            f._exp_reader.reset_temporal_state.assert_called_once()
            rows = [json.loads(line) for line in (Path(td)/"heading_compare.jsonl").read_text().splitlines()]
            self.assertEqual([r["run_id"] for r in rows], ["new"])
            self.assertEqual(rows[0]["generation"], 1)

    def test_diagnostics_snapshot_and_context_are_small(self):
        f = self.facade()
        f.set_context(frame=np.zeros((1080, 1920, 3), np.uint8), run="r"*5000)
        self.assertEqual(f._context["frame"], "<ndarray>")
        self.assertEqual(len(f._context["run"]), 200)
        f.read(object(), source="minimap_arrow")
        snapshot = f.diagnostics
        snapshot["legacy"]["heading"] = 0
        self.assertEqual(f.diagnostics["legacy"]["heading"], 270.)

    def test_experimental_reset_failure_cannot_break_fallback(self):
        f = self.facade("experimental")
        f._exp_reader.read.side_effect = RuntimeError("raw crash")
        f._exp_reader.reset_temporal_state.side_effect = RuntimeError("reset crash")
        self.assertIs(f.read(object(), source="minimap_arrow"), f._legacy_reader.read.return_value)
        f._legacy_reader.read.assert_called_once()
        self.assertIsNone(f._exp_reader)

    def test_tail_flush_contains_complete_sample_contract(self):
        with tempfile.TemporaryDirectory() as td:
            f = self.facade("shadow", log_dir=td)
            f.set_context(run="run", route="route", frame_id="f1", captured_at=1.)
            f.read(self.frame(), source="minimap_arrow")
            path = Path(td)/"heading_compare.jsonl"
            self.assertTrue(f.flush(2.))
            self.assertTrue(f.flush(2.))
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            for field in ("requested_mode", "effective_mode", "control_source", "fallback", "fallback_reason",
                          "frame_id", "captured_at", "elapsed_ms", "legacy", "experimental", "generation", "snapshot"):
                self.assertIn(field, rows[0])
            for field in ("heading", "score", "direction_margin", "uncertainty_deg", "method", "reason", "elapsed_ms"):
                self.assertIn(field, rows[0]["experimental"])

    def test_flush_close_timeout_idempotence_reuse_and_single_worker(self):
        f = self.facade("shadow")
        entered, release = self.blocked_exp(f)
        f.read(self.frame(), source="minimap_arrow")
        self.wait(entered)
        worker = f._worker
        self.assertFalse(f.flush(0.))
        self.assertFalse(f.close(0.))
        f.read(self.frame(), source="minimap_arrow")
        self.assertIs(f._worker, worker)
        self.assertEqual(f.diagnostics["async"]["submitted"], 1)
        release.set()
        self.assertTrue(f.close(2.))
        self.assertFalse(worker.is_alive())
        self.assertTrue(f.close(0.))
        f.read(self.frame(), source="minimap_arrow")
        self.assertTrue(f.close(2.))
        self.assertEqual(f.diagnostics["async"]["completed"], 2)

    def test_flush_only_worker_exits_after_bounded_idle(self):
        f = self.facade("shadow")
        f.read(self.frame(), source="minimap_arrow")
        worker = f._worker
        self.assertTrue(f.flush(2.))
        worker.join(3.)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(f._worker)

    def test_multiple_finish_callers_are_safe(self):
        f = self.facade("shadow")
        entered, release = self.blocked_exp(f)
        f.read(self.frame(), source="minimap_arrow")
        self.wait(entered)
        results = []
        callers = [threading.Thread(target=lambda: results.append(f.close(2.))) for _ in range(4)]
        for caller in callers: caller.start()
        release.set()
        for caller in callers: caller.join(3.)
        self.assertEqual(results, [True]*4)
        self.assertIsNone(f._worker)

    def test_no_default_path_or_write_side_effect(self):
        f = self.facade("shadow")
        with patch.object(Path, "mkdir", side_effect=AssertionError("unexpected write")):
            f.read(self.frame(), source="minimap_arrow")
            self.assertTrue(f.flush(2.))
        self.assertIsNone(f.shadow_logger.output_path)
        self.assertEqual(f.shadow_logger.diagnostics["buffered"], 0)

    def test_snapshot_rejection_is_counted_without_affecting_control(self):
        f = self.facade("shadow")
        for frame in (object(), np.zeros(32*1024*1024+1, np.uint8)):
            self.assertIs(f.read(frame, source="minimap_arrow"), f._legacy_reader.read.return_value)
        self.assertEqual(f.diagnostics["async"]["dropped_snapshot"], 2)
        f._exp_reader.read.assert_not_called()

    def test_logger_failure_counts_and_recovers_without_blocking_control(self):
        with tempfile.TemporaryDirectory() as td:
            blocked = Path(td)/"not_a_directory"
            blocked.write_text("blocked", encoding="utf-8")
            f = self.facade("shadow", shadow_output=blocked/"heading.jsonl")
            for _ in range(3):
                self.assertIs(f.read(self.frame(), source="minimap_arrow"), f._legacy_reader.read.return_value)
                self.assertTrue(f.flush(2.))
            self.assertEqual(f.shadow_logger.dropped, 3)
            self.assertEqual(f.shadow_logger.diagnostics["buffered"], 0)
            self.assertGreater(f.shadow_logger.write_errors, 0)
            blocked.unlink()
            f.read(self.frame(), source="minimap_arrow")
            self.assertTrue(f.flush(2.))
            self.assertEqual(f.shadow_logger.written, 1)

    def test_result_diagnostics_are_detached_for_control_fallback_and_async(self):
        for mode in ("legacy", "experimental", "shadow"):
            with self.subTest(mode=mode):
                f = self.facade(mode)
                legacy_raw = {"layers": {"full": {"score": .41}}, "failed_gate": "score"}
                exp_raw = {"layers": [{"margin": .01}], "failed_gate": "margin"}
                f._legacy_reader.read.return_value = CharacterHeading(diagnostics=legacy_raw)
                f._exp_reader.read.return_value = CharacterHeading(diagnostics=exp_raw)
                f.read(self.frame(), source="minimap_arrow")
                self.assertTrue(f.flush(2.))
                legacy_raw["layers"]["full"]["score"] = 99
                exp_raw["layers"][0]["margin"] = 99
                snapshot = f.diagnostics
                self.assertEqual(snapshot["control"]["diagnostics"]["layers"]["full"]["score"], .41)
                self.assertEqual(snapshot["legacy"]["diagnostics"]["failed_gate"], "score")
                if mode != "legacy":
                    self.assertEqual(snapshot["experimental"]["diagnostics"]["layers"][0]["margin"], .01)
                self.assertEqual(snapshot["fallback"], mode == "experimental")
                self.assertIn("dropped_busy", snapshot["async"])
                snapshot["control"]["diagnostics"]["layers"].clear()
                self.assertTrue(f.diagnostics["control"]["diagnostics"]["layers"])

    def test_read_context_is_snapshotted_before_reader_can_change_it(self):
        f = self.facade()
        raw = f._legacy_reader.read.return_value
        f.set_context(run_id="r", frame_id="first", captured_at=12.)
        def read(*args, **kwargs):
            f.set_context(frame_id="next", captured_at=13.)
            return raw
        f._legacy_reader.read.side_effect = read
        self.assertIs(f.read(object(), source="world_heading"), raw)
        self.assertEqual(f.diagnostics["frame_id"], "first")
        self.assertEqual(f.diagnostics["captured_at"], 12.)
        self.assertEqual(f.diagnostics["source"], "world_heading")

    def test_external_logger_exception_is_counted_worker_survives(self):
        f = self.facade("shadow", shadow_output="unused")
        log = Mock()
        log.diagnostics = {}
        log.record.side_effect = [RuntimeError("I/O crash"), None]
        f._shadow_logger = log
        for _ in range(2):
            f.read(self.frame(), source="minimap_arrow")
            self.assertTrue(f.flush(2.))
        self.assertEqual(f.diagnostics["async"]["errors"], 1)
        self.assertEqual(f.diagnostics["async"]["completed"], 1)

    def test_logger_rotation_limits_files_and_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            log = HeadingShadowLogger(Path(td)/"bounded.jsonl", buffer_size=2, max_file_bytes=1024, max_files=3)
            for index in range(100): log.record(entry={"frame_id": index, "payload": "x"*200})
            log.flush()
            files = list(Path(td).iterdir())
            self.assertEqual(len(files), 3)
            self.assertTrue(all(p.stat().st_size <= 1024 for p in files))
            self.assertEqual(log.written, 100)
            self.assertEqual(log.dropped, 0)
            for path in files:
                for line in path.read_text().splitlines(): json.loads(line)

    def test_logger_recovery_after_one_failure_and_oversized_row_drop(self):
        with tempfile.TemporaryDirectory() as td:
            log = HeadingShadowLogger(Path(td)/"recovered.jsonl", buffer_size=1, max_file_bytes=1024)
            with patch.object(Path, "open", side_effect=OSError("disk full")):
                log.record(entry={"frame_id": 1})
            log.record(entry={"frame_id": 2})
            log.record(entry={"payload": "x"*3000})
            self.assertEqual(log.write_errors, 1)
            self.assertEqual(log.dropped, 2)
            self.assertEqual(log.written, 1)
            self.assertEqual(json.loads(log.output_path.read_text())["frame_id"], 2)


if __name__ == "__main__": unittest.main()
