"""拒识留证只用合成帧、mock 和临时目录；Event 控制异步边界，不 sleep。"""
import ast
import copy
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.image.character_heading import CharacterHeading
from src.image.heading_evidence import HeadingRejectionEvidence
from src.image.heading_manager import CharacterHeadingFacade
from src.image.minimap_locator import minimap_frame

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "src/tasks/onetime/special_kibo_scan_task.py"


class HeadingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / "run" / "heading_rejections"
        self.now = 100.

    def facade(self, **kwargs):
        kwargs.setdefault("rejection_output", self.out)
        f = CharacterHeadingFacade(ROOT, clock=lambda: self.now, **kwargs)
        f._legacy_reader = Mock()
        f._legacy_reader.read.return_value = CharacterHeading(source="minimap_arrow", reason="拒识",
            diagnostics={"layers": {"full": {"score": .42}}, "failed_gate": "shape"})
        f._exp_reader = Mock()
        f._exp_reader.read.return_value = CharacterHeading(heading=90.)
        self.addCleanup(f.close, 2.)
        return f

    def frame(self, height=1080):
        return np.full((height, round(height*16/9), 3), 23, np.uint8)

    def read(self, f, stamp=10., frame=None, **context):
        f.set_context(run_id="run", route_id="route", frame_id=f"capture:{stamp}", captured_at=stamp, **context)
        result = f.read(self.frame() if frame is None else frame, source="minimap_arrow")
        self.assertIs(result, f._legacy_reader.read.return_value)
        return result

    def rows(self, out=None):
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((out or self.out).glob("*.json"))]

    def block_encoder(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        original = cv2.imencode
        def encode(ext, crop):
            calls.append((threading.current_thread(), crop))
            if len(calls) == 1:
                entered.set()
                if not release.wait(5.):
                    raise RuntimeError("测试未释放编码线程")
            return original(ext, crop)
        self.addCleanup(release.set)
        return entered, release, calls, encode

    def test_default_legacy_rejection_has_no_file_logger_or_worker(self):
        f = self.facade(rejection_output=None, shadow_output=self.out / "unused.jsonl")
        with patch.object(threading.Thread, "start", side_effect=AssertionError("unexpected worker")), \
             patch.object(Path, "mkdir", side_effect=AssertionError("unexpected write")):
            self.read(f)
            self.assertTrue(f.flush())
        self.assertIsNone(f._worker)
        self.assertIsNone(f._shadow_logger)
        self.assertFalse(f.diagnostics["rejection"]["enabled"])
        self.assertFalse(self.out.exists())

    def test_optin_only_rejected_minimap_and_explicit_capture_pair(self):
        f = self.facade()
        with patch.object(threading.Thread, "start", side_effect=AssertionError("unexpected worker")):
            for source in ("bigmap_arrow", "world_heading"):
                f.set_context(frame_id="known", captured_at=10.)
                f.read(self.frame(), source=source)
            f._legacy_reader.read.return_value = CharacterHeading(heading=90.)
            self.read(f)
            f._legacy_reader.read.return_value = CharacterHeading()
            for context in ({}, {"captured_at": 20.}, {"frame_id": "only"},
                            {"frame": "tp_arrival", "captured_at": 20.},
                            {"frame_id": None, "captured_at": None},
                            {"frame_id": True, "captured_at": 20.},
                            {"frame_id": "bad", "captured_at": float("nan")}):
                f.set_context(**context)
                f.read(self.frame(), source="minimap_arrow")
        self.assertEqual(f.diagnostics["rejection"]["dropped_capture"], 7)
        self.assertFalse(self.out.exists())

    def test_read_returns_before_io_and_crop_metadata_are_exact_snapshots(self):
        f = self.facade(shadow_output=self.out / "unused.jsonl")
        frame = self.frame()
        raw = f._legacy_reader.read.return_value.diagnostics
        entered, release, calls, encode = self.block_encoder()
        with patch("src.image.heading_evidence.cv2.imencode", side_effect=encode):
            self.read(f, stamp=12.75, frame=frame)
            self.assertTrue(entered.wait(2.))
            worker = f._worker
            self.assertFalse(release.is_set())
            self.assertIsNot(calls[0][0], threading.current_thread())
            self.assertEqual(calls[0][1].shape, (65, 65, 3))
            self.assertFalse(calls[0][1].flags.writeable)
            frame[:] = 255
            raw["layers"]["full"]["score"] = 99
            f.set_context(frame_id="later", captured_at=99.)
            self.assertFalse(f.flush(0.))
            self.assertFalse(f.close(0.))
            self.now += 2.
            self.read(f, stamp=14.75)
            self.assertIs(f._worker, worker)
            self.assertEqual(f.diagnostics["async"]["submitted"], 1)
            release.set()
            self.assertTrue(f.close(2.))
        row, = self.rows()
        self.assertEqual((row["captured_at"], row["capture_timestamp"], row["frame_id"]),
                         (12.75, 12.75, "capture:12.75"))
        self.assertEqual((row["sequence"], row["generation"], row["run_id"], row["route_id"]), (1, 0, "run", "route"))
        self.assertEqual(row["raw"]["diagnostics"]["layers"]["full"]["score"], .42)
        self.assertEqual(row["capture_source"], "caller")
        self.assertIsNone(row["raw"]["heading"])
        self.assertIsNone(f._shadow_logger)
        image = cv2.imdecode(np.frombuffer((self.out / row["image"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.assertTrue(np.all(image == 23))
        self.assertEqual(len(list(self.out.iterdir())), 2)

    def test_raw_side_scales_without_resize_and_bytes_are_bounded(self):
        for height, side in ((720, 43), (1080, 65), (2160, 129)):
            out = self.out / str(height)
            f = self.facade(rejection_output=out)
            self.read(f, frame=self.frame(height))
            self.assertTrue(f.close(2.))
            row, = self.rows(out)
            self.assertEqual(row["crop"]["raw_side"], side)
            self.assertEqual(row["crop"]["bytes"], side*side*3)
            self.assertLessEqual(row["png_bytes"], 256*1024)
            self.assertEqual(row["crop"]["policy"], "raw_center_no_resize")
        f = self.facade()
        huge_view = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (5400, 9600, 3))
        self.read(f, frame=huge_view)
        self.assertEqual(f.diagnostics["rejection"]["dropped_crop"], 1)
        self.assertIsNone(f._worker)

    def test_busy_queue_only_two_crops_and_consumed_capture_cannot_be_reused(self):
        f = self.facade()
        entered, release, calls, encode = self.block_encoder()
        with patch("src.image.heading_evidence.cv2.imencode", side_effect=encode):
            self.read(f)
            self.assertTrue(entered.wait(2.))
            self.now += 1.
            self.read(f, 11.)
            self.assertEqual(f._pending["kind"], "evidence")
            self.assertNotIn("frame", f._pending)
            for stamp in range(12, 18):
                self.now += 1.
                self.read(f, float(stamp))
            stats = f.diagnostics
            self.assertEqual(stats["async"]["pending"], 1)
            self.assertEqual(stats["rejection"]["reserved"], 2)
            self.assertEqual(stats["rejection"]["crop_bytes"], 2*65*65*3)
            self.assertEqual(stats["rejection"]["dropped_busy"], 6)
            release.set()
            self.assertTrue(f.close(2.))
        f.read(self.frame(), source="minimap_arrow")
        self.assertEqual(f.diagnostics["rejection"]["dropped_capture"], 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual([row["sequence"] for row in self.rows()], [1, 2])

    def test_interval_duplicate_capture_and_cap_survive_route_reset(self):
        f = self.facade()
        self.read(f)
        self.assertTrue(f.flush(2.))
        self.now += 2.
        self.read(f, 10.)
        self.read(f, 10.5)
        self.assertEqual(f.diagnostics["rejection"]["dropped_capture"], 1)
        self.assertEqual(f.diagnostics["rejection"]["dropped_interval"], 1)
        for index in range(1, 12):
            self.now += 1.
            self.read(f, 10.+index)
            self.assertTrue(f.flush(2.))
        f.set_context(route_id="new-route")
        self.now += 1.
        f.set_context(frame_id="last", captured_at=30.)
        self.assertIs(f.read(self.frame(), source="minimap_arrow"), f._legacy_reader.read.return_value)
        self.assertTrue(f.close(2.))
        self.assertEqual(len(self.rows()), 12)
        self.assertEqual(f.diagnostics["rejection"]["dropped_cap"], 1)
        self.assertEqual(f.diagnostics["rejection"]["reserved"], 12)

    def test_reset_cancels_active_encode_and_pending_without_changing_output_path(self):
        f = self.facade()
        entered, release, calls, encode = self.block_encoder()
        with patch("src.image.heading_evidence.cv2.imencode", side_effect=encode):
            self.read(f)
            self.assertTrue(entered.wait(2.))
            self.now += 1.
            self.read(f, 11.)
            f.set_context(run_id="new-run", route_id="new-route", frame_id="new", captured_at=12.)
            release.set()
            self.assertTrue(f.close(2.))
        self.assertEqual(f.diagnostics["rejection"]["dropped_stale"], 2)
        self.assertFalse(self.out.exists())
        self.now += 2.
        f.set_context(frame_id="new", captured_at=13.)
        f.read(self.frame(), source="minimap_arrow")
        self.assertEqual(f.diagnostics["rejection"]["dropped_run"], 1)
        new_out = self.out.parent.parent / "new-run" / "heading_rejections"
        new = self.facade(rejection_output=new_out)
        self.read(new, 14.)
        self.assertTrue(new.close(2.))
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.rows(new_out)), 1)

    def test_shadow_writes_same_job_before_exp_and_returns_legacy_immediately(self):
        f = self.facade(mode="shadow", shadow_output=self.out.parent / "compare.jsonl")
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def experimental(*args, **kwargs):
            entered.set()
            if not release.wait(5.):
                raise RuntimeError("测试未释放实验线程")
            raise ValueError("实验失败")
        f._exp_reader.read.side_effect = experimental
        self.read(f)
        self.assertTrue(entered.wait(2.))
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(f.diagnostics["async"]["submitted"], 1)
        self.assertEqual(f.diagnostics["rejection"]["written"], 1)
        self.assertFalse(release.is_set())
        release.set()
        self.assertTrue(f.close(2.))
        self.assertEqual(len(self.rows()), 1)
        row = json.loads((self.out.parent / "compare.jsonl").read_text())
        self.assertEqual(row["captured_at"], self.rows()[0]["captured_at"])
        self.assertEqual(row["sequence"], self.rows()[0]["sequence"])
        self.assertIn("exception", row["experimental"]["method"])

    def test_encode_and_disk_failure_do_not_change_control_and_worker_recovers(self):
        f = self.facade()
        with patch("src.image.heading_evidence.cv2.imencode", side_effect=OSError("encode failed")):
            self.read(f)
            self.assertTrue(f.flush(2.))
        self.now += 1.
        with patch("src.image.heading_evidence.os.link", side_effect=OSError("disk failed")):
            self.read(f, 11.)
            self.assertTrue(f.flush(2.))
        self.assertEqual(f.diagnostics["rejection"]["write_errors"], 2)
        self.assertEqual(list(self.out.iterdir()), [])
        self.now += 1.
        self.read(f, 12.)
        self.assertTrue(f.close(2.))
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(f.diagnostics["rejection"]["reserved"], 3)

    def test_collision_and_partial_publish_never_overwrite_existing_files(self):
        for suffix in (".png", ".json"):
            with self.subTest(suffix=suffix):
                out = self.out / suffix[1:]
                out.mkdir(parents=True)
                existing = out / ("rejection_000001_fixed" + suffix)
                existing.write_bytes(b"keep")
                f = self.facade(rejection_output=out)
                with patch("src.image.heading_evidence.uuid4", return_value=SimpleNamespace(hex="fixed")):
                    self.read(f)
                    self.assertTrue(f.close(2.))
                self.assertEqual(existing.read_bytes(), b"keep")
                self.assertEqual(list(out.iterdir()), [existing])
                self.assertEqual(f.diagnostics["rejection"]["write_errors"], 1)

    def test_oversize_metadata_and_encoded_payload_are_rejected(self):
        f = self.facade()
        f._legacy_reader.read.return_value = CharacterHeading(diagnostics={"large": "x"*9000})
        self.read(f)
        self.assertEqual(f.diagnostics["rejection"]["dropped_metadata"], 1)
        self.assertIsNone(f._worker)
        f._legacy_reader.read.return_value = CharacterHeading()
        with patch("src.image.heading_evidence.cv2.imencode", return_value=(True, np.zeros(256*1024+1, np.uint8))):
            self.read(f)
            self.assertTrue(f.close(2.))
        self.assertEqual(f.diagnostics["rejection"]["write_errors"], 1)
        self.assertFalse(self.out.exists())

    def test_prepare_exception_keeps_existing_worker_and_no_second_worker(self):
        f = self.facade()
        entered, release, calls, encode = self.block_encoder()
        with patch("src.image.heading_evidence.cv2.imencode", side_effect=encode):
            self.read(f)
            self.assertTrue(entered.wait(2.))
            worker = f._worker
            self.now += 1.
            with patch.object(f._rejection, "prepare", side_effect=RuntimeError("prepare failed")):
                self.read(f, 11.)
            self.assertIs(f._worker, worker)
            self.read(f, 12.)
            self.assertIs(f._worker, worker)
            release.set()
            self.assertTrue(f.close(2.))
        self.assertEqual(f.diagnostics["async"]["errors"], 1)
        self.assertEqual(len(calls), 2)


class TaskHeadingContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(TASK.read_text(encoding="utf-8"))

    def method(self, name):
        node = next(node for node in ast.walk(self.tree) if isinstance(node, ast.FunctionDef) and node.name == name)
        namespace = {"Path": Path, "getattr": getattr, "PATROL_CONTROL_CAMERA": "camera"}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)], type_ignores=[])), str(TASK), "exec"), namespace)
        return namespace[name]

    def test_tp_uses_exact_frame_timestamp_and_unknown_clears_previous_pair(self):
        method = self.method("_minimap_heading_from_frame")
        reader = Mock()
        reader.read.return_value = CharacterHeading(heading=45.)
        frame = object()
        task = SimpleNamespace(_patrol_control_settings={"mode": "camera"}, _patrol_heading_reader=lambda: reader,
                               _patrol_wasd_b_selected=lambda: False,
                               timestamp_for_frame=Mock(return_value=12.5), _first_report={})
        self.assertEqual(method(task, frame), 45.)
        task.timestamp_for_frame.assert_called_with(frame)
        self.assertEqual(reader.set_context.call_args.kwargs["frame_id"], "12.5")
        self.assertEqual(reader.set_context.call_args.kwargs["captured_at"], 12.5)
        task.timestamp_for_frame.return_value = None
        self.assertEqual(method(task, frame), 45.)
        self.assertIsNone(reader.set_context.call_args.kwargs["frame_id"])
        self.assertIsNone(reader.set_context.call_args.kwargs["captured_at"])

    def test_bigmap_setter_precedes_read_and_uses_known_stamp(self):
        observe = next(node for node in ast.walk(self.tree) if isinstance(node, ast.FunctionDef) and node.name == "_patrol_observe")
        block = next(node for node in ast.walk(observe) if isinstance(node, ast.If)
                     and ast.unparse(node.test) == "reader is not None")
        reader = Mock()
        reader.read.return_value = CharacterHeading(heading=90.)
        frame = object()
        namespace = dict(reader=reader, frame=frame, stamp=45.25, self=SimpleNamespace(),
                         result=SimpleNamespace(marker=SimpleNamespace(pixel=(2, 3))))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(block)], type_ignores=[])), str(TASK), "exec"), namespace)
        self.assertEqual(reader.method_calls[0].args, ())
        self.assertEqual(reader.method_calls[0].kwargs, {"frame_id": "45.25", "captured_at": 45.25})
        self.assertEqual(reader.method_calls[1].args, (frame,))
        self.assertEqual(namespace["self"]._camera_bigmap_heading["captured_at"], 45.25)

    def test_factory_binds_rejection_path_to_run_and_replaces_reader(self):
        method = self.method("_patrol_heading_reader")
        task = SimpleNamespace(storage_root=ROOT, config={}, _patrol_flush_heading_reader=Mock())
        with patch("src.image.heading_manager.CharacterHeadingFacade") as factory:
            first = method(task)
            self.assertIsNone(factory.call_args.kwargs["rejection_output"])
            task._first_out = Path("synthetic_run")
            second = method(task)
            self.assertEqual(factory.call_args.kwargs["rejection_output"], Path("synthetic_run/heading_rejections"))
            task._patrol_flush_heading_reader.assert_called_once_with(close=True)
            self.assertIs(method(task), second)
            self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
