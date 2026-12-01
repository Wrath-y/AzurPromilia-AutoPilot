"""旧 OCR 包装器仅使用假引擎，覆盖每次调用的状态归属。"""
from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.inference.adapters import legacy_ocr as legacy_ocr_module
from src.inference.adapters.legacy_ocr import LegacyOcrAdapter
from src.inference.contracts import FrameContext


class Engine:
    def __init__(self):
        self.calls = 0
        self.initializations = 0
        self.last = "not_run"
        self.error = None
        self.available = True
        self.gate = threading.Lock()
        self.options = []

    def initialize(self):
        self.initializations += 1
        return self.available

    @property
    def status(self):
        # 第二个并发调用不能抢在首个调用读取状态前开始。
        if self.gate.locked():
            self.gate.release()
        return {"last_call": self.last, "last_error": self.error,
                "initialization_error": None if self.available else "missing local model"}

    def ocr(self, frame, **kwargs):
        if not self.gate.acquire(blocking=False):
            raise AssertionError("下一帧覆盖了状态")
        self.calls += 1
        self.options.append(kwargs)
        self.error = None
        self.last = frame
        if frame == "error":
            self.error = "fake recognition failure"
        if frame == "ok":
            return [SimpleNamespace(x=1, y=2, width=3, height=4, confidence=0.9, name="word")]
        return []


class LegacyOcrTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.context = FrameContext("frame", 12.5, clock_domain="capture")
        self.adapter = LegacyOcrAdapter(engine_factory=lambda: self.engine)

    def test_no_import_or_factory_until_explicit_initialize(self):
        with patch("src.inference.adapters.legacy_ocr.importlib.import_module", side_effect=AssertionError("不能导入 OCR")):
            adapter = LegacyOcrAdapter(engine_factory=lambda: self.fail("不能构造引擎"))
            self.assertFalse(adapter.status["available"])
            self.assertEqual(adapter.infer(None, self.context).status, "unavailable")
        self.assertEqual(self.engine.initializations, 0)

    def test_explicit_initializer_imports_only_owned_engine(self):
        calls = []

        def factory(**kwargs):
            calls.append(kwargs)
            return self.engine

        importer = Mock(return_value=SimpleNamespace(OCREngine=factory))
        with patch.object(legacy_ocr_module, "importlib", SimpleNamespace(import_module=importer)):
            adapter = LegacyOcrAdapter(assets_dir="temporary-assets", model_dir="temporary-model")
            self.assertTrue(adapter.initialize())
            self.assertTrue(adapter.initialize())
            importer.assert_called_once_with("src.core.ocr")
        self.assertEqual(calls, [{"assets_dir": "temporary-assets", "model_dir": "temporary-model"}])
        self.assertEqual(self.engine.initializations, 1)

    def test_empty_failure_empty_input_unavailable_are_distinct(self):
        self.assertTrue(self.adapter.initialize())
        results = {}
        for status in ("ok", "empty", "error", "empty_input", "unavailable"):
            result = self.adapter.infer(status, self.context)
            results[status] = result
            self.assertEqual(result.status, status)
            self.assertIs(result.context, self.context)
            self.assertEqual(result.to_dict()["context"]["captured_at"], 12.5)
            self.assertIsNone(result.backend.effective_device)
            self.assertIsNone(result.timing.preprocess_ms)
        self.assertEqual(results["empty"].payload, {"boxes": []})
        self.assertIsNone(results["error"].payload)
        self.assertEqual(results["error"].error["message"], "fake recognition failure")
        self.assertEqual(results["ok"].payload["boxes"][0]["name"], "word")
        self.assertIsNone(results["empty"].error)

    def test_call_status_snapshot_and_forwarded_options(self):
        self.assertTrue(self.adapter.initialize())
        failed = self.adapter.infer("error", self.context)
        succeeded = self.adapter.infer("ok", self.context, box=(1, 2, 3, 4), match="word", threshold=0.7)
        self.assertEqual(failed.status, "error")
        self.assertEqual(succeeded.status, "ok")
        self.assertEqual(self.engine.options[-1], {"box": (1, 2, 3, 4), "match": "word", "threshold": 0.7})
        self.assertEqual(self.adapter.status["last_call"], "ok")
        self.assertIsNone(self.adapter.status["last_error"])
        self.assertIsNotNone(failed.error)

    def test_calls_and_status_reads_serialize(self):
        self.assertTrue(self.adapter.initialize())
        statuses = ["ok", "empty", "error", "empty_input"] * 4
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda value: self.adapter.infer(value, self.context), statuses))
        self.assertEqual([result.status for result in results], statuses)

    def test_initialization_failure_cached_and_close_terminal(self):
        self.engine.available = False
        self.assertFalse(self.adapter.initialize())
        self.assertFalse(self.adapter.initialize())
        self.assertEqual(self.engine.initializations, 1)
        self.assertIn("missing local model", self.adapter.status["initialization_error"]["message"])
        self.assertIsNotNone(self.adapter.status["initialization_timing"]["cold_load_ms"])
        self.assertEqual(self.adapter.infer("empty", self.context).status, "unavailable")
        self.adapter.close()
        self.adapter.close()
        self.assertEqual(self.adapter.infer("empty", self.context).status, "closed")
        self.assertFalse(self.adapter.initialize())

    def test_missing_legacy_module_remains_unavailable(self):
        with patch("src.inference.adapters.legacy_ocr.importlib.import_module", side_effect=ModuleNotFoundError("mock missing")):
            adapter = LegacyOcrAdapter()
            self.assertFalse(adapter.initialize())
        self.assertFalse(adapter.status["available"])
        self.assertEqual(adapter.infer("empty", self.context).status, "unavailable")


if __name__ == "__main__":
    unittest.main()
