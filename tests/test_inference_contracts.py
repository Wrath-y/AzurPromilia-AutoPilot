"""契约、惰性导入、元数据目录和有限指标的纯标准库测试。"""
from __future__ import annotations

import builtins
import importlib
from importlib.util import resolve_name
import json
import sys
import unittest
from importlib import metadata
from unittest.mock import patch

from src.inference.catalog import inspect_catalog
from src.inference.contracts import BackendEvidence, Box, Classification, FrameContext, InferenceResult, Timing
from src.inference.metrics import BoundedMetrics, StageTimer


class ContractsTests(unittest.TestCase):
    def test_json_snapshot_and_source_timestamp(self):
        context = FrameContext("frame", 1.25, clock_domain="camera", sequence=3, original_size=(100, 80))
        payload = {"classification": Classification(0, "boss", 0.8).to_dict(),
                   "boxes": [Box(1, 2, 3, 4, 0.9, "text").to_dict()]}
        result = InferenceResult("ok", payload, context, {"version": "1.0.0"}, BackendEvidence("mock"), Timing(infer_ms=10))
        payload["boxes"].clear()
        snapshot = result.to_dict()
        self.assertEqual(snapshot["context"]["captured_at"], 1.25)
        self.assertEqual(snapshot["context"]["clock_domain"], "camera")
        self.assertEqual(snapshot["context"]["original_size"], [100, 80])
        self.assertEqual(len(snapshot["payload"]["boxes"]), 1)
        json.dumps(snapshot, allow_nan=False)
        snapshot["payload"]["boxes"].clear()
        self.assertEqual(len(result.payload["boxes"]), 1)

    def test_unknown_source_time_stays_none(self):
        context = FrameContext("frame")
        self.assertIsNone(context.to_dict()["captured_at"])
        self.assertEqual(context.clock_domain, "perf_counter")

    def test_nonfinite_numbers_and_opaque_payloads_rejected(self):
        for factory in (lambda: FrameContext("frame", float("nan")),
                        lambda: FrameContext("frame", sequence=True),
                        lambda: FrameContext("frame", original_size=(-1, 4)),
                        lambda: Classification(0, "boss", float("inf")),
                        lambda: Box(0, 0, -1, 2, 0.9), lambda: Timing(infer_ms=-1),
                        lambda: InferenceResult("ok", {"array": object()}, FrameContext("frame"), None,
                                                BackendEvidence("mock"), Timing())):
            with self.subTest(factory=factory), self.assertRaises(ValueError):
                factory()

    def test_imports_and_status_do_not_import_runtime_or_application(self):
        original_import = builtins.__import__
        original_import_module = importlib.import_module
        forbidden = ("numpy", "cv2", "torch", "openvino", "onnxruntime", "onnxocr", "src.core", "src.perception")

        def check(name):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                raise AssertionError(f"导入了运行时：{name}")

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            resolved = resolve_name("." * level + name, globals["__package__"]) if level else name
            check(resolved)
            return original_import(name, globals, locals, fromlist, level)

        def guarded_import_module(name, *args, **kwargs):
            check(name)
            return original_import_module(name, *args, **kwargs)

        with patch.dict(sys.modules):
            for name in list(sys.modules):
                if name == "src.inference" or name.startswith("src.inference."):
                    del sys.modules[name]
            with patch("builtins.__import__", side_effect=guarded_import), patch("importlib.import_module", side_effect=guarded_import_module):
                for name in ("src.inference", "src.inference.catalog", "src.inference.metrics", "src.inference.adapters"):
                    importlib.import_module(name)
                adapters = importlib.import_module("src.inference.adapters")
                ov = adapters.OpenVINOModel("does-not-exist.json")
                ocr = adapters.LegacyOcrAdapter()
                ort = adapters.OnnxRuntimeModel("does-not-exist.json", device="CUDA")
                self.assertFalse(ov.status["available"])
                self.assertFalse(ocr.status["available"])
                self.assertFalse(ort.status["available"])


class CatalogTests(unittest.TestCase):
    def test_missing_dependency_metadata_never_imports_provider(self):
        calls = []

        def missing(name):
            calls.append(name)
            raise metadata.PackageNotFoundError(name)

        with patch("importlib.import_module", side_effect=AssertionError("不能导入后端")):
            rows = inspect_catalog(missing)
        self.assertFalse(any(row["available"] for row in rows))
        self.assertTrue(next(row for row in rows if row["id"] == "openvino_cpu")["implemented"])
        self.assertEqual(len(calls), len(set(calls)))

    def test_dependency_presence_does_not_implement_loftr_or_verify_gpu(self):
        rows = {row["id"]: row for row in inspect_catalog(lambda _: "1.2.3")}
        self.assertTrue(rows["openvino_cpu"]["available"])
        self.assertFalse(rows["openvino_gpu"]["device_verified"])
        for key in ("ort_cuda", "ort_directml"):
            self.assertTrue(rows[key]["implemented"])
            self.assertTrue(rows[key]["available"])
            self.assertFalse(rows[key]["device_verified"])
        self.assertFalse(rows["loftr"]["implemented"])
        self.assertFalse(rows["loftr"]["available"])
        self.assertEqual(rows["loftr"]["reason"], "not_implemented")
        self.assertIn("onnxocr-ppocrv5", rows["legacy_ocr"]["dependencies"])


class MetricsTests(unittest.TestCase):
    def test_failure_and_repeated_stage_are_timed(self):
        ticks = iter([0.0, 0.01, 0.03, 0.04, 0.09, 0.1])
        timer = StageTimer(lambda: next(ticks))
        with self.assertRaises(RuntimeError), timer.stage("compile_ms"):
            raise RuntimeError("mock GPU failed")
        with timer.stage("compile_ms"):
            pass
        timing = timer.snapshot()
        self.assertAlmostEqual(timing.compile_ms, 70)
        self.assertAlmostEqual(timing.end_to_end_ms, 100)
        self.assertIsNone(timing.warmup_ms)
        self.assertIsNone(timing.preprocess_ms)

    def test_bounded_samples_and_independent_snapshots(self):
        metrics = BoundedMetrics(2)
        for value in range(3):
            metrics.record(str(value), Timing(infer_ms=value))
        snapshot = metrics.snapshot()
        self.assertEqual([sample["status"] for sample in snapshot], ["1", "2"])
        snapshot[0]["timing"]["infer_ms"] = 999
        self.assertEqual(metrics.snapshot()[0]["timing"]["infer_ms"], 1)
        for value in (0, -1, True, 4097):
            with self.assertRaises(ValueError):
                BoundedMetrics(value)


if __name__ == "__main__":
    unittest.main()
