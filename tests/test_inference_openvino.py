"""假 NumPy / Core / InferRequest：不加载任何真实推理后端。"""
from __future__ import annotations

import hashlib
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.inference.adapters import openvino as openvino_module
from src.inference.adapters.openvino import OpenVINOModel
from src.inference.contracts import FrameContext


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class FakeArray:
    def __init__(self, shape=(1, 3, 32, 32), dtype="float32", values=None, finite=True):
        self.shape, self.dtype, self.finite = tuple(shape), dtype, finite
        self.values = [0.0] * self.shape[-1] if values is None else values

    def __getitem__(self, index):
        return SimpleNamespace(tolist=lambda: list(self.values))

    def min(self):
        return min(self.values)

    def max(self):
        return max(self.values)


class FakeNumpy:
    ndarray = FakeArray
    float32 = "float32"
    dtype = staticmethod(str)
    asarray = staticmethod(lambda value: value)
    isfinite = staticmethod(lambda value: SimpleNamespace(all=lambda: value.finite))
    zeros = staticmethod(lambda shape, dtype: FakeArray(shape, dtype))


class Port:
    def __init__(self, name, shape, dtype="f32"):
        self.name, self.shape, self.dtype = name, shape, dtype

    def get_names(self):
        return {self.name}

    def get_element_type(self):
        return SimpleNamespace(get_type_name=lambda: self.dtype)


class FakeModel:
    def __init__(self):
        self.inputs = [Port("image", [1, 3, 32, 32])]
        self.outputs = [Port("logits", [1, 2])]


class Request:
    def __init__(self, clock):
        self.clock = clock
        self.calls = 0
        self.error = None
        self.output = FakeArray((1, 2), values=[1.0, 3.0])
        self.gate = threading.Lock()

    def infer(self, inputs):
        if not self.gate.acquire(blocking=False):
            raise RuntimeError("并发使用了请求")
        try:
            self.calls += 1
            self.clock.advance(0.004)
            if self.error:
                raise self.error
            return {"logits": self.output}
        finally:
            self.gate.release()


class Compiled(FakeModel):
    def __init__(self, core, device):
        super().__init__()
        self.core, self.device = core, device

    def get_property(self, key):
        if not self.core.report_devices:
            raise RuntimeError("无设备证据")
        return [self.device + ".0" if self.device == "GPU" else self.device]

    def create_infer_request(self):
        return self.core.request


class Core:
    runtime_version = "mock-1"

    def __init__(self, clock):
        self.clock = clock
        self.request = Request(clock)
        self.compiled_devices = []
        self.configurations = []
        self.reads = []
        self.fail_devices = set()
        self.report_devices = True
        self.model = FakeModel()

    def read_model(self, **kwargs):
        self.reads.append(kwargs)
        self.clock.advance(0.002)
        return self.model

    def compile_model(self, model, device, config):
        self.compiled_devices.append(device)
        self.configurations.append(dict(config))
        self.clock.advance(0.003)
        if device in self.fail_devices:
            raise RuntimeError(f"无法编译 {device}")
        return Compiled(self, device)


def write_manifest(root):
    artifacts = []
    for path, role in (("model.xml", "model"), ("model.bin", "weights")):
        content = b"mock"
        (root / path).write_bytes(content)
        artifacts.append({"path": path, "role": role, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    document = {
        "schema": 1, "model_id": "fake", "version": "1.0.0", "task": "classification", "adapter": "icon_classifier",
        "artifacts": artifacts, "input": {"name": "image", "shape": [1, 3, 32, 32], "dtype": "float32",
        "layout": "NCHW", "color": "RGB", "preprocessing": "icon-letterbox-v1"},
        "outputs": [{"name": "logits", "shape": [1, 2], "dtype": "float32"}],
        "classes": ["boss", "background"], "provenance": {}, "evaluation": {"status": "unvalidated"},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


class OpenVINOTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = write_manifest(Path(self.temp.name))
        self.clock = Clock()
        self.core = Core(self.clock)
        self.imports = []
        self.factory_calls = 0
        self.context = FrameContext("frame-1", 123.25, sequence=7, run_id="run", original_size=(1920, 1080))
        patcher = patch.object(openvino_module, "importlib", SimpleNamespace(import_module=self.import_module))
        patcher.start()
        self.addCleanup(patcher.stop)

    def import_module(self, name):
        self.imports.append(name)
        if name == "numpy":
            return FakeNumpy
        raise ModuleNotFoundError(name)

    def factory(self):
        self.factory_calls += 1
        return self.core

    def adapter(self, **kwargs):
        return OpenVINOModel(self.path, core_factory=self.factory, clock=self.clock, **kwargs)

    def test_constructor_and_status_have_zero_load_effects(self):
        with patch("src.inference.adapters.openvino.load_manifest", side_effect=AssertionError("不能读文件")):
            adapter = self.adapter()
            snapshot = adapter.status
            snapshot["backend"]["name"] = "changed"
            self.assertEqual(adapter.status["initialization"], "not_initialized")
            self.assertEqual(adapter.status["backend"]["name"], "openvino")
            self.assertEqual(adapter.infer(None, self.context).status, "unavailable")
        self.assertEqual(self.imports, [])
        self.assertEqual(self.factory_calls, 0)

    def test_compile_once_warmup_and_json_result(self):
        adapter = self.adapter()
        self.assertTrue(adapter.initialize())
        self.assertTrue(adapter.initialize())
        self.assertEqual(self.factory_calls, 1)
        self.assertEqual(self.core.compiled_devices, ["CPU"])
        self.assertEqual(self.core.configurations, [{"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": "1",
                                                   "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}])
        self.assertTrue(adapter.status["thread_profile"]["applied"])
        self.assertEqual(self.core.request.calls, 1)
        result = adapter.infer(FakeArray(), self.context)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.payload["classes"], ["boss", "background"])
        self.assertEqual(result.payload["logits"], [1.0, 3.0])
        self.assertEqual(result.payload["classification"]["class_id"], 1)
        self.assertAlmostEqual(sum(result.payload["scores"]), 1)
        self.assertIs(result.context, self.context)
        self.assertEqual(result.to_dict()["context"]["captured_at"], 123.25)
        json.dumps(result.to_dict(), allow_nan=False)
        self.assertIsNone(result.timing.preprocess_ms)
        self.assertIsNone(result.timing.cold_load_ms)
        self.assertIsNone(result.timing.source_frame_age_ms)
        self.assertEqual(result.timing.queue_wait_ms, 0)
        self.assertAlmostEqual(result.timing.infer_ms, 4)
        cold = adapter.status["initialization_timing"]
        self.assertAlmostEqual(cold["cold_load_ms"], 2)
        self.assertAlmostEqual(cold["compile_ms"], 3)
        self.assertAlmostEqual(cold["warmup_ms"], 4)
        self.assertEqual(result.backend.runtime_version, "mock-1")

    def test_concurrent_initialize_and_infer_cache_per_instance(self):
        adapter = self.adapter()
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertTrue(all(pool.map(lambda _: adapter.initialize(), range(6))))
            results = list(pool.map(lambda _: adapter.infer(FakeArray(), self.context), range(6)))
        self.assertEqual(self.factory_calls, 1)
        self.assertEqual(self.core.compiled_devices, ["CPU"])
        self.assertTrue(all(result.status == "ok" for result in results))
        second = self.adapter()
        self.assertTrue(second.initialize())
        self.assertEqual(self.factory_calls, 2)
        self.assertEqual(self.core.compiled_devices, ["CPU", "CPU"])

    def test_opt_in_fallback_accumulates_failed_compile_time(self):
        self.core.fail_devices = {"GPU"}
        adapter = self.adapter(device="GPU", allow_cpu_fallback=True)
        self.assertTrue(adapter.initialize())
        evidence = adapter.status["backend"]
        self.assertEqual(evidence["requested_device"], "GPU")
        self.assertEqual(evidence["effective_device"], "CPU")
        self.assertEqual(evidence["execution_devices"], ["CPU"])
        self.assertEqual(evidence["device_evidence"], "runtime")
        self.assertIn("GPU", evidence["fallback_reason"])
        self.assertEqual(self.core.compiled_devices, ["GPU", "CPU"])
        self.assertEqual(self.core.configurations[0], {})
        self.assertEqual(self.core.configurations[1]["INFERENCE_NUM_THREADS"], 1)
        timing = adapter.status["initialization_timing"]
        self.assertAlmostEqual(timing["compile_ms"], 6)
        self.assertAlmostEqual(timing["end_to_end_ms"], 12)

    def test_failed_fallback_retains_both_timings_and_error(self):
        self.core.fail_devices = {"GPU", "CPU"}
        adapter = self.adapter(device="GPU", allow_cpu_fallback=True)
        self.assertFalse(adapter.initialize())
        status = adapter.status
        self.assertAlmostEqual(status["initialization_timing"]["compile_ms"], 6)
        self.assertIsNone(status["initialization_timing"]["warmup_ms"])
        self.assertIn("GPU", status["backend"]["fallback_reason"])
        self.assertIn("CPU", status["initialization_error"]["message"])
        self.assertFalse(adapter.initialize())
        self.assertEqual(self.core.compiled_devices, ["GPU", "CPU"])

    def test_no_fallback_without_permission_and_declared_evidence(self):
        self.core.fail_devices = {"GPU"}
        adapter = self.adapter(device="GPU")
        self.assertFalse(adapter.initialize())
        self.assertEqual(self.core.compiled_devices, ["GPU"])
        self.core.fail_devices.clear()
        self.core.report_devices = False
        adapter = self.adapter(device="GPU")
        self.assertTrue(adapter.initialize())
        self.assertEqual(adapter.status["backend"]["device_evidence"], "declared")
        self.assertEqual(adapter.status["backend"]["execution_devices"], [])

    def test_missing_runtime_is_cached_without_alternate_provider(self):
        adapter = OpenVINOModel(self.path, clock=self.clock)
        self.assertFalse(adapter.initialize())
        self.assertFalse(adapter.initialize())
        self.assertEqual(self.imports, ["numpy", "openvino"])
        self.assertFalse(adapter.status["available"])
        self.assertEqual(adapter.infer(FakeArray(), self.context).status, "unavailable")
        self.assertIsNotNone(adapter.status["initialization_timing"]["cold_load_ms"])

    def test_bad_manifest_does_not_import_dependencies(self):
        self.path.write_text("{}", encoding="utf-8")
        adapter = self.adapter()
        self.assertFalse(adapter.initialize())
        self.assertEqual(self.imports, [])

    def test_model_ports_must_match_manifest_before_compile(self):
        self.core.model.inputs[0].shape = [1, 3, 64, 64]
        adapter = self.adapter()
        self.assertFalse(adapter.initialize())
        self.assertEqual(self.core.compiled_devices, [])

    def test_invalid_inputs_do_not_reach_request(self):
        adapter = self.adapter()
        self.assertTrue(adapter.initialize())
        for tensor in (None, [], FakeArray((3, 32, 32)), FakeArray(dtype="float64"), FakeArray(finite=False),
                       FakeArray(values=[-0.1]), FakeArray(values=[1.01])):
            with self.subTest(tensor=tensor):
                result = adapter.infer(tensor, self.context)
                self.assertEqual(result.status, "invalid_input")
                self.assertIsNone(result.timing.infer_ms)
        self.assertEqual(self.core.request.calls, 1)

    def test_failed_inference_and_invalid_output_are_not_empty(self):
        adapter = self.adapter()
        self.assertTrue(adapter.initialize())
        self.core.request.error = RuntimeError("fake failure")
        result = adapter.infer(FakeArray(), self.context)
        self.assertEqual(result.status, "error")
        self.assertAlmostEqual(result.timing.infer_ms, 4)
        self.assertIsNone(result.timing.postprocess_ms)
        self.assertIsNone(result.payload)
        self.core.request.error = None
        for output in (FakeArray((1, 0)), FakeArray((1, 2), finite=False), FakeArray((1, 2), dtype="float16")):
            self.core.request.output = output
            result = adapter.infer(FakeArray(), self.context)
            self.assertEqual(result.status, "error")
            self.assertIsNotNone(result.timing.postprocess_ms)
        self.core.request.output = FakeArray((1, 2), values=[1.0, 3.0])
        self.assertEqual(adapter.infer(FakeArray(), self.context).status, "ok")
        self.assertIsNone(adapter.status["last_error"])

    def test_failed_warmup_timing_and_close(self):
        self.core.request.error = RuntimeError("warmup failed")
        adapter = self.adapter()
        self.assertFalse(adapter.initialize())
        self.assertAlmostEqual(adapter.status["initialization_timing"]["warmup_ms"], 4)
        adapter.close()
        adapter.close()
        self.assertFalse(adapter.initialize())
        self.assertEqual(adapter.infer(None, self.context).status, "closed")


if __name__ == "__main__":
    unittest.main()
