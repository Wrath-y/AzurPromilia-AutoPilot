"""巡航失败留证只用合成帧、临时目录及故障注入；由 check_offline guard 执行。"""
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import cv2
import numpy as np

from src.map.patrol_failure_evidence import (
    KINDS, MAX_DIAGNOSTICS, MAX_FRAME_BYTES, MAX_METADATA_BYTES, PatrolFailureEvidence,
)


class PatrolFailureEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "run"
        self.now = 100.
        self.evidence = PatrolFailureEvidence(clock=lambda: self.now)

    @staticmethod
    def frame(value=23):
        image = np.empty((12, 19, 3), dtype=np.uint8)
        image[:] = (value, value + 1, value + 2)
        return image

    def finish(self, evidence=None, **kwargs):
        evidence = evidence or self.evidence
        evidence.freeze("heading_unavailable", context=kwargs)
        return evidence.write(self.out)

    def image(self, result, kind="latest_capture"):
        path = Path(result["output_dir"]) / result["frames"][kind]["image"]
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)

    def errors(self, result):
        return [item["code"] for item in result["errors"]]

    def test_construct_remember_freeze_reset_perform_no_io_or_encoding(self):
        clock = Mock(return_value=100.)
        with patch.object(Path, "mkdir", side_effect=AssertionError("不能创建目录")), \
             patch.object(Path, "open", side_effect=AssertionError("不能打开文件")), \
             patch("builtins.open", side_effect=AssertionError("不能打开文件")), \
             patch.object(cv2, "imencode", side_effect=AssertionError("不能编码")) as encode, \
             patch.object(threading.Thread, "start", side_effect=AssertionError("不能创建线程")), \
             patch("src.map.patrol_failure_evidence.uuid4", side_effect=AssertionError("不能提前分配目录")):
            evidence = PatrolFailureEvidence(clock=clock)
            self.assertTrue(evidence.remember(self.frame(), captured_at=None))
            clock.assert_not_called()
            self.assertTrue(evidence.freeze("failed"))
            clock.assert_called_once_with()
            evidence.reset()
            encode.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_write_without_freeze_has_no_io_and_does_not_prevent_later_write(self):
        self.evidence.remember(self.frame(), captured_at=90.)
        result = self.evidence.write(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("not_frozen", self.errors(result))
        self.assertFalse(self.out.exists())
        self.assertTrue(self.finish()["ok"])

    def test_raw_copy_hashes_shape_capture_stamp_and_full_frame_are_exact(self):
        frame = self.frame()
        original = frame.copy()
        self.assertTrue(self.evidence.remember(frame, captured_at=12.75, frame_id="capture:12.75"))
        self.assertTrue(frame.flags.writeable)
        frame[:] = 255
        result = self.finish(route_id="201", map="test-map", run="synthetic-run", stage="turn", cursor=7)
        self.assertTrue(result["ok"])
        self.assertEqual((result["schema"], result["schema_version"]), ("patrol_failure_evidence", 1))
        self.assertEqual(result["failure"]["status"], "heading_unavailable")
        self.assertEqual(result["failure"]["failed_at"], 100.)
        self.assertEqual(result["context"],
                         {"route_id": "201", "map": "test-map", "run": "synthetic-run", "stage": "turn", "cursor": 7})
        row = result["frames"]["latest_capture"]
        self.assertEqual((row["captured_at"], row["frame_id"], row["age_at_failure"]),
                         (12.75, "capture:12.75", 87.25))
        self.assertEqual((row["shape"], row["bytes"], row["dtype"], row["color_order"]),
                         (list(original.shape), original.nbytes, "uint8", "BGR"))
        self.assertEqual(row["sha256"], hashlib.sha256(original.tobytes()).hexdigest())
        self.assertEqual(row["source"], "latest_capture")
        self.assertEqual(row["image_scope"], "raw_full_frame")
        np.testing.assert_array_equal(self.image(result), original)
        png = (Path(result["output_dir"]) / row["image"]).read_bytes()
        self.assertEqual(row["png_sha256"], hashlib.sha256(png).hexdigest())
        self.assertEqual(row["png_bytes"], len(png))
        self.assertEqual(json.loads(Path(result["metadata_path"]).read_text("utf-8")), result)
        self.assertEqual(len(list(Path(result["output_dir"]).iterdir())), 2)
        self.assertIn("not_remembered", result["frames"]["latest_world"]["missing"])
        self.assertTrue(any("不是独立故障因果证明" in text for text in result["limitations"]))
        self.assertTrue(any("不保证它是 world" in text for text in result["limitations"]))

    def test_first_freeze_wins_and_context_details_are_detached(self):
        details = {"reason": "rejected", "scores": [0.1, 0.2]}
        context = {"route_id": "first", "cursor": {"index": 3}}
        self.evidence.remember(self.frame(), captured_at=80., details=details)
        details["scores"][0] = 9
        self.assertTrue(self.evidence.freeze("first_failure", context=context))
        context["route_id"] = "later"
        context["cursor"]["index"] = 99
        self.now = 900.
        self.assertFalse(self.evidence.remember(self.frame(80), captured_at=89., kind="latest_capture"))
        self.assertFalse(self.evidence.remember(None, captured_at=None))
        self.assertFalse(self.evidence.freeze("second_failure", context={"route_id": "second"}))
        result = self.evidence.write(self.out)
        self.assertEqual(result["failure"]["status"], "first_failure")
        self.assertEqual(result["failure"]["failed_at"], 100.)
        self.assertEqual(result["context"]["route_id"], "first")
        self.assertEqual(result["context"]["cursor"], {"index": 3})
        self.assertEqual(result["frames"]["latest_capture"]["details"]["scores"], [0.1, 0.2])
        np.testing.assert_array_equal(self.image(result), self.frame())

    def test_thirteen_plus_rejections_always_keep_final_raw_frame(self):
        self.evidence.remember(self.frame(2), captured_at=1., kind="latest_world")
        for index in range(20):
            frame = self.frame(index)
            self.assertTrue(self.evidence.remember(frame, captured_at=float(index + 2),
                                                  frame_id=index, kind="latest_heading_rejection"))
            self.assertTrue(self.evidence.remember(frame, captured_at=float(index + 2), frame_id=index))
        result = self.finish()
        self.assertEqual(result["frames"]["latest_heading_rejection"]["frame_id"], 19)
        np.testing.assert_array_equal(self.image(result, "latest_heading_rejection"), self.frame(19))
        np.testing.assert_array_equal(self.image(result), self.frame(19))
        np.testing.assert_array_equal(self.image(result, "latest_world"), self.frame(2))
        self.assertEqual(len(list(Path(result["output_dir"]).glob("*.png"))), 3)

    def test_same_original_known_stamp_reuses_immutable_copy_without_retaining_original(self):
        frame = self.frame()
        original_ref = weakref.ref(frame)
        for kind in KINDS:
            self.evidence.remember(frame, captured_at=10., frame_id=8, kind=kind)
        raw_frames = [entry.raw for entry in self.evidence._slots.values()]
        self.assertEqual(len({id(raw.image) for raw in raw_frames}), 1)
        self.assertFalse(raw_frames[0].image.flags.writeable)
        with self.assertRaises(ValueError):
            raw_frames[0].image.setflags(write=True)
        frame[:] = 60
        self.evidence.remember(frame, captured_at=10., frame_id=8)
        self.assertIs(self.evidence._slots["latest_capture"].raw, raw_frames[0])
        del frame
        gc.collect()
        self.assertIsNone(original_ref())
        result = self.finish()
        for kind in KINDS:
            np.testing.assert_array_equal(self.image(result, kind), self.frame())

    def test_different_original_same_stamp_and_changed_stamp_do_not_reuse(self):
        frame = self.frame()
        self.evidence.remember(frame, captured_at=10., frame_id=8, kind="latest_world")
        other = self.frame(50)
        self.evidence.remember(other, captured_at=10., frame_id=8)
        self.assertIsNot(self.evidence._slots["latest_capture"].raw, self.evidence._slots["latest_world"].raw)
        frame[:] = (70, 71, 72)
        self.evidence.remember(frame, captured_at=11., frame_id=9, kind="latest_heading_rejection")
        result = self.finish()
        np.testing.assert_array_equal(self.image(result), other)
        np.testing.assert_array_equal(self.image(result, "latest_world"), self.frame())
        np.testing.assert_array_equal(self.image(result, "latest_heading_rejection"), self.frame(70))

    def test_unknown_stamp_reused_array_is_recopied_and_does_not_inherit_known_stamp(self):
        frame = self.frame()
        self.evidence.remember(frame, captured_at=10., frame_id="known", kind="latest_world")
        self.evidence.remember(frame, captured_at=None, frame_id=None)
        frame[:] = (70, 71, 72)
        self.evidence.remember(frame, captured_at=None, frame_id=None)
        result = self.finish()
        row = result["frames"]["latest_capture"]
        self.assertIsNone(row["captured_at"])
        self.assertIsNone(row["frame_id"])
        self.assertIsNone(row["age_at_failure"])
        self.assertIn("captured_at_unknown", row["missing"])
        self.assertIn("frame_id_unknown", row["missing"])
        np.testing.assert_array_equal(self.image(result), self.frame(70))
        self.assertEqual(result["frames"]["latest_world"]["captured_at"], 10.)

    def test_missing_invalid_and_future_timestamps_are_explicit(self):
        for stamp in (None, float("nan"), float("inf"), True, "12", object()):
            with self.subTest(stamp=type(stamp).__name__):
                evidence = PatrolFailureEvidence(clock=lambda: self.now)
                self.assertTrue(evidence.remember(self.frame(), captured_at=stamp, frame_id="only-id"))
                row = self.finish(evidence)["frames"]["latest_capture"]
                self.assertIsNone(row["captured_at"])
                self.assertIsNone(row["age_at_failure"])
                self.assertEqual(row["frame_id"], "only-id")
        self.evidence.remember(self.frame(), captured_at=101., frame_id="future")
        row = self.finish()["frames"]["latest_capture"]
        self.assertEqual(row["captured_at"], 101.)
        self.assertIsNone(row["age_at_failure"])
        self.assertIn("capture_failure_time_inconsistent", row["missing"])

    def test_invalid_frame_id_is_unknown_and_zero_stamp_is_valid(self):
        for frame_id in (True, object(), [], 2**100, "x" * 513):
            evidence = PatrolFailureEvidence(clock=lambda: 0.)
            evidence.remember(self.frame(), captured_at=0., frame_id=frame_id)
            row = self.finish(evidence)["frames"]["latest_capture"]
            self.assertEqual((row["captured_at"], row["age_at_failure"]), (0., 0.))
            self.assertIsNone(row["frame_id"])

    def test_invalid_and_oversize_frames_clear_only_the_target_and_do_not_crash(self):
        huge = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (4096, 4096, 3))
        invalid = (None, "not-image", [[1, 2, 3]], np.zeros((4, 4), np.uint8),
                   np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.float32),
                   np.zeros((0, 4, 3), np.uint8), huge)
        for frame in invalid:
            evidence = PatrolFailureEvidence(clock=lambda: self.now)
            evidence.remember(self.frame(), captured_at=12., frame_id="stale")
            evidence.remember(self.frame(5), captured_at=14., frame_id="world", kind="latest_world")
            self.assertFalse(evidence.remember(frame, captured_at=77., frame_id="bad"))
            result = self.finish(evidence)
            row = result["frames"]["latest_capture"]
            self.assertFalse(row["available"])
            self.assertIsNone(row["captured_at"])
            self.assertIsNone(row["frame_id"])
            self.assertIsNone(row["image"])
            self.assertTrue(row["missing"])
            self.assertEqual(result["frames"]["latest_world"]["captured_at"], 14.)
            self.assertEqual(len(list(Path(result["output_dir"]).glob("*.png"))), 1)
        self.assertIn("frame_too_large", result["frames"]["latest_capture"]["missing"])

    def test_frame_byte_limit_checked_before_copy_and_cache_has_only_three_slots(self):
        width = MAX_FRAME_BYTES // 3
        largest = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (1, width, 3))
        self.assertTrue(self.evidence.remember(largest, captured_at=10., kind="latest_capture"))
        too_large = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (1, width + 1, 3))
        self.assertFalse(self.evidence.remember(too_large, captured_at=11., kind="latest_world"))
        self.assertIn("latest_capture", self.evidence._slots)
        self.assertNotIn("latest_world", self.evidence._slots)
        self.evidence.reset()
        for index in range(40):
            self.evidence.remember(self.frame(index), captured_at=index, kind=KINDS[index % 3])
        self.assertEqual(set(self.evidence._slots), set(KINDS))
        self.assertTrue(all(entry.raw.image.nbytes <= MAX_FRAME_BYTES for entry in self.evidence._slots.values()))

    def test_noncontiguous_readonly_frames_are_preserved_without_mutating_source(self):
        frame = self.frame()[::-1, ::-2, :]
        frame.setflags(write=False)
        original = frame.copy()
        self.assertTrue(self.evidence.remember(frame, captured_at=12.))
        self.assertFalse(frame.flags.writeable)
        np.testing.assert_array_equal(self.image(self.finish()), original)
        np.testing.assert_array_equal(frame, original)

    def test_reset_in_same_run_drops_old_route_frames_and_keeps_history(self):
        for kind in KINDS:
            self.evidence.remember(self.frame(), captured_at=10., frame_id="old", kind=kind)
        first = self.finish(route_id="first", run="same-run")
        old_files = {path: path.read_bytes() for path in Path(first["output_dir"]).iterdir()}
        refs = [weakref.ref(entry.raw.image) for entry in self.evidence._slots.values()]
        self.evidence.reset()
        self.assertTrue(all(ref() is None for ref in refs))
        self.now = 200.
        self.evidence.remember(self.frame(80), captured_at=190., frame_id="new")
        second = self.finish(route_id="second", run="same-run")
        self.assertNotEqual(first["output_dir"], second["output_dir"])
        self.assertEqual(second["context"]["route_id"], "second")
        self.assertEqual(second["failure"]["failed_at"], 200.)
        self.assertFalse(second["frames"]["latest_world"]["available"])
        self.assertFalse(second["frames"]["latest_heading_rejection"]["available"])
        np.testing.assert_array_equal(self.image(second), self.frame(80))
        for path, data in old_files.items():
            self.assertEqual(path.read_bytes(), data)
        self.assertEqual(len(list((self.out / "failure_debug").iterdir())), 2)

    def test_reset_before_write_drops_frozen_route(self):
        self.evidence.remember(self.frame(), captured_at=10.)
        self.evidence.freeze("first", context={"route_id": "first"})
        self.evidence.reset()
        result = self.finish(route_id="second")
        self.assertTrue(result["ok"])
        self.assertTrue(all(not row["available"] for row in result["frames"].values()))
        self.assertEqual(list(Path(result["output_dir"]).glob("*.png")), [])
        self.assertEqual(result["context"]["route_id"], "second")

    def test_diagnostics_and_metadata_are_bounded_and_json_safe(self):
        for _ in range(MAX_DIAGNOSTICS + 50):
            self.assertFalse(self.evidence.remember(None, captured_at=None, kind=[]))
        details = {"nan": float("nan"), "image": self.frame(), "huge": "x" * 100000}
        details["cycle"] = details
        self.assertTrue(self.evidence.remember(self.frame(), captured_at=None, details=details))
        result = self.finish(cursor=object())
        self.assertTrue(result["ok"])
        self.assertLessEqual(len(result["diagnostics"]), MAX_DIAGNOSTICS)
        self.assertGreaterEqual(result["diagnostics_dropped"], 50)
        row = result["frames"]["latest_capture"]
        self.assertLessEqual(len(json.dumps(row["details"]).encode()), MAX_METADATA_BYTES)
        self.assertIsNone(result["context"]["cursor"])
        json.dumps(result, allow_nan=False)

    def test_clock_error_and_invalid_status_still_freeze_once_and_report_unknown(self):
        for clock in (Mock(side_effect=ValueError("bad clock")), Mock(return_value=float("nan"))):
            evidence = PatrolFailureEvidence(clock=clock)
            evidence.remember(self.frame(), captured_at=12.)
            self.assertTrue(evidence.freeze(object()))
            self.assertFalse(evidence.freeze("later"))
            result = evidence.write(self.out)
            self.assertTrue(result["ok"])
            self.assertIsNone(result["failure"]["failed_at"])
            self.assertIsNone(result["failure"]["status"])
            self.assertIsNone(result["frames"]["latest_capture"]["age_at_failure"])
            self.assertIn("failure_time_unknown", result["frames"]["latest_capture"]["missing"])
            clock.assert_called_once_with()

    def test_encode_false_exception_and_oversize_payload_return_error_dicts(self):
        huge = np.broadcast_to(np.zeros(1, np.uint8), (2 * MAX_FRAME_BYTES + 1,))
        effects = ({"return_value": (False, None)}, {"side_effect": cv2.error("encode failed")},
                   {"return_value": (True, np.array([], dtype=np.uint8))}, {"return_value": (True, huge)})
        for effect in effects:
            evidence = PatrolFailureEvidence(clock=lambda: self.now)
            evidence.remember(self.frame(), captured_at=12.)
            evidence.freeze("failed")
            with patch.object(cv2, "imencode", **effect):
                result = evidence.write(self.out)
            self.assertFalse(result["ok"])
            self.assertIn("png_encode_failed", self.errors(result))
            self.assertTrue(result["metadata_written"])
            self.assertIsNone(result["frames"]["latest_capture"]["image"])
            self.assertEqual(json.loads(Path(result["metadata_path"]).read_text("utf-8")), result)

    def test_one_encode_failure_does_not_drop_other_frozen_slots(self):
        for index, kind in enumerate(KINDS):
            self.evidence.remember(self.frame(index), captured_at=10. + index, kind=kind)
        original_encode = cv2.imencode
        calls = []

        def encode(extension, image):
            calls.append(threading.current_thread())
            if len(calls) == 1:
                raise OSError("first frame failed")
            return original_encode(extension, image)

        self.evidence.freeze("failed")
        with patch.object(cv2, "imencode", side_effect=encode):
            result = self.evidence.write(self.out)
        self.assertFalse(result["ok"])
        self.assertEqual(calls, [threading.current_thread()] * 3)
        self.assertEqual(len(list(Path(result["output_dir"]).glob("*.png"))), 2)
        np.testing.assert_array_equal(self.image(result, "latest_heading_rejection"), self.frame(2))

    def test_directory_failure_is_nonthrowing_idempotent_and_does_not_delete_files(self):
        self.out.mkdir()
        sentinel = self.out / "keep.txt"
        sentinel.write_bytes(b"user-owned synthetic sentinel")
        self.evidence.remember(self.frame(), captured_at=10.)
        self.evidence.freeze("failed")
        with patch.object(Path, "mkdir", side_effect=PermissionError("disk denied")):
            result = self.evidence.write(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("output_directory_failed", self.errors(result))
        self.assertEqual(self.evidence.write(self.root / "retry"), result)
        self.assertFalse((self.root / "retry").exists())
        self.assertEqual(sentinel.read_bytes(), b"user-owned synthetic sentinel")

    def test_png_and_json_write_failures_return_errors_without_control_callbacks(self):
        original_open = Path.open
        for suffix, error in ((".png", "png_write_failed"), (".json", "metadata_write_failed")):
            evidence = PatrolFailureEvidence(clock=lambda: self.now)
            evidence.remember(self.frame(), captured_at=12.)
            evidence.freeze("failed")

            def blocked_open(path, *args, **kwargs):
                if path.suffix == suffix:
                    raise OSError("disk write failed")
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", blocked_open):
                result = evidence.write(self.out)
            self.assertFalse(result["ok"])
            self.assertIn(error, self.errors(result))
            self.assertEqual(result["metadata_written"], suffix != ".json")
            self.assertEqual(evidence.write(self.out), result)

    def test_uuid_collision_never_overwrites_or_removes_existing_files(self):
        directory = self.out / "failure_debug" / "fixed"
        directory.mkdir(parents=True)
        sentinel = directory / "latest_capture.png"
        sentinel.write_bytes(b"keep")
        self.evidence.remember(self.frame(), captured_at=10.)
        self.evidence.freeze("failed")
        with patch("src.map.patrol_failure_evidence.uuid4", return_value=SimpleNamespace(hex="fixed")):
            result = self.evidence.write(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("output_directory_failed", self.errors(result))
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertEqual(list(directory.iterdir()), [sentinel])

    def test_successful_write_is_idempotent_across_paths_and_return_value_mutation(self):
        self.evidence.remember(self.frame(), captured_at=10.)
        result = self.finish(route_id="first")
        expected = json.loads(Path(result["metadata_path"]).read_text("utf-8"))
        result["context"]["route_id"] = "tampered"
        result["frames"]["latest_capture"]["shape"][0] = 999
        result["errors"].append({"code": "fake"})
        with patch.object(cv2, "imencode", side_effect=AssertionError("不可重复编码")), \
             patch.object(Path, "mkdir", side_effect=AssertionError("不可重复写入")), \
             patch.object(Path, "open", side_effect=AssertionError("不可重复写入")):
            second = self.evidence.write(self.root / "other-run")
        self.assertEqual(second, expected)
        self.assertFalse((self.root / "other-run").exists())
        self.assertEqual(len(list((self.out / "failure_debug").iterdir())), 1)

    def test_non_path_output_returns_metadata_error_without_throwing(self):
        self.evidence.remember(self.frame(), captured_at=10.)
        self.evidence.freeze("failed")
        result = self.evidence.write(object())
        self.assertFalse(result["ok"])
        self.assertIn("output_directory_failed", self.errors(result))
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
