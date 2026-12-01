"""可选 ORT 后端的 FakeSession 测试；不导入 NumPy / ORT / GPU 库。"""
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

from src.inference.adapters import onnxruntime as ort_module
from src.inference.adapters.onnxruntime import OnnxRuntimeModel
from src.inference.contracts import FrameContext


class Array:
    def __init__(self, shape=(1, 3, 32, 32), dtype="float32", values=None, finite=True):
        self.shape, self.dtype, self.finite = shape, dtype, finite
        self.values = [0.5] if values is None else values

    def min(self):
        return min(self.values)

    def max(self):
        return max(self.values)

    def __getitem__(self, index):
        return SimpleNamespace(tolist=lambda: list(self.values))


class Numpy:
    ndarray, float32 = Array, "float32"
    dtype = staticmethod(str)
    asarray = staticmethod(lambda value: value)
    isfinite = staticmethod(lambda value: SimpleNamespace(all=lambda: value.finite))
    zeros = staticmethod(lambda shape, dtype: Array(shape, dtype, [0.0]))


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


class Options:
    def __init__(self):
        self.entries = {}

    def add_session_config_entry(self, name, value):
        self.entries[name] = value


class Session:
    def __init__(self, clock, providers):
        self.clock, self.providers = clock, providers
        self.disabled_fallback = False
        self.calls = []
        self.error = None
        self.output = Array((1, 2), values=[2.0, 0.0])
        self.inputs = [SimpleNamespace(name="image", shape=[1, 3, 32, 32], type="tensor(float)")]
        self.outputs = [SimpleNamespace(name="logits", shape=[1, 2], type="tensor(float)")]
        self.gate = threading.Lock()

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_providers(self):
        return self.providers

    def disable_fallback(self):
        self.disabled_fallback = True

    def run(self, names, inputs):
        if not self.gate.acquire(blocking=False):
            raise RuntimeError("session 被并发调用")
        try:
            self.calls.append((names, inputs))
            self.clock.value += 0.004
            if self.error:
                raise self.error
            return [self.output]
        finally:
            self.gate.release()


def manifest(root, ir=False):
    artifacts = []
    files = [("model.xml", "model"), ("model.bin", "weights")] if ir else [("model.onnx", "model")]
    for name, role in files:
        content = b"fake local model"
        (root / name).write_bytes(content)
        artifacts.append({"path": name, "role": role, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    path = root / "manifest.json"
    path.write_text(json.dumps({
        "schema": 1, "model_id": "fake", "version": "1.0.0", "adapter": "icon_classifier", "task": "classification",
        "artifacts": artifacts, "input": {"name": "image", "shape": [1, 3, 32, 32], "dtype": "float32",
        "layout": "NCHW", "color": "RGB", "preprocessing": "icon-letterbox-v1"},
        "outputs": [{"name": "logits", "shape": [1, 2], "dtype": "float32"}], "classes": ["boss", "background"],
        "provenance": {}, "evaluation": {"status": "development"},
    }), encoding="utf-8")
    return path


class OnnxRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = manifest(self.root)
        self.clock = Clock()
        self.available = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        self.session = Session(self.clock, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.created = []
        self.imports = []
        self.runtime_calls = 0
        self.context = FrameContext("f", 42.5, clock_domain="recorded", original_size=(128, 128))
        self.runtime = SimpleNamespace(__version__="fake-ort", SessionOptions=Options,
                                       ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
                                       get_available_providers=lambda: self.available,
                                       InferenceSession=lambda *_args, **_kwargs: self.fail("必须用注入 session"))
        patcher = patch.object(ort_module, "importlib", SimpleNamespace(import_module=self.import_module))
        patcher.start()
        self.addCleanup(patcher.stop)

    def import_module(self, name):
        self.imports.append(name)
        if name == "numpy":
            return Numpy
        raise ModuleNotFoundError(name)

    def runtime_factory(self):
        self.runtime_calls += 1
        self.clock.value += 0.002
        return self.runtime

    def session_factory(self, path, **kwargs):
        self.created.append((path, kwargs))
        self.clock.value += 0.003
        return self.session

    def adapter(self, device="CUDA"):
        return OnnxRuntimeModel(self.path, device, session_factory=self.session_factory,
                                runtime_factory=self.runtime_factory, clock=self.clock)

    def test_requires_explicit_gpu_selection_and_lazy_status(self):
        with self.assertRaises(TypeError):
            OnnxRuntimeModel(self.path)
        with self.assertRaises(ValueError):
            OnnxRuntimeModel(self.path, "CPU")
        adapter = self.adapter()
        snapshot = adapter.status
        snapshot["backend"]["name"] = "modified"
        self.assertEqual(adapter.status["backend"]["name"], "onnxruntime")
        self.assertEqual(adapter.infer(None, self.context).status, "unavailable")
        self.assertEqual(self.runtime_calls, 0)
        self.assertEqual(self.imports, [])
        self.assertEqual(self.created, [])

    def test_ir_is_invalid_before_any_runtime_import(self):
        self.path = manifest(self.root, ir=True)
        adapter = self.adapter()
        self.assertFalse(adapter.initialize())
        self.assertEqual(adapter.status["initialization_error"]["code"], "invalid_manifest")
        self.assertIn("IR", adapter.status["initialization_error"]["message"])
        self.assertEqual(self.runtime_calls, 0)
        self.assertEqual(self.imports, [])

    def test_requested_provider_must_be_available_no_cpu_substitution(self):
        self.available = ["CPUExecutionProvider"]
        adapter = self.adapter()
        self.assertFalse(adapter.initialize())
        self.assertFalse(adapter.initialize())
        self.assertEqual(adapter.status["initialization_error"]["code"], "provider_unavailable")
        self.assertEqual(self.runtime_calls, 1)
        self.assertEqual(self.created, [])
        self.assertEqual(self.imports, [])

    def test_session_cannot_silently_discard_requested_provider(self):
        self.session.providers = ["CPUExecutionProvider"]
        adapter = self.adapter()
        self.assertFalse(adapter.initialize())
        self.assertEqual(adapter.status["initialization_error"]["code"], "provider_unavailable")
        self.assertEqual(self.session.calls, [])
        self.assertIsNone(adapter.status["backend"]["effective_device"])

    def test_cuda_output_and_device_evidence_are_honest(self):
        adapter = self.adapter()
        self.assertTrue(adapter.initialize())
        self.assertTrue(adapter.initialize())
        self.assertEqual(len(self.created), 1)
        self.assertEqual(self.created[0][1]["providers"], ["CUDAExecutionProvider"])
        self.assertTrue(self.session.disabled_fallback)
        result = adapter.infer(Array(), self.context)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.payload["classes"], ["boss", "background"])
        self.assertEqual(result.payload["logits"], [2.0, 0.0])
        self.assertAlmostEqual(sum(result.payload["scores"]), 1)
        self.assertEqual(result.backend.device_evidence, "declared")
        self.assertEqual(result.backend.execution_devices, ())
        self.assertEqual(result.backend.runtime_version, "fake-ort")
        self.assertEqual(result.backend.requested_device, "CUDA")
        self.assertIsNone(result.backend.fallback_reason)
        self.assertIs(result.context, self.context)
        self.assertEqual(result.to_dict()["context"]["captured_at"], 42.5)
        self.assertIsNone(result.timing.source_frame_age_ms)
        self.assertIsNone(result.timing.preprocess_ms)
        json.dumps(result.to_dict(), allow_nan=False)
        cold = adapter.status["initialization_timing"]
        self.assertAlmostEqual(cold["cold_load_ms"], 2)
        self.assertAlmostEqual(cold["compile_ms"], 3)
        self.assertAlmostEqual(cold["warmup_ms"], 4)

    def test_dml_uses_sequential_execution_without_memory_pattern(self):
        self.session.providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        adapter = self.adapter("DML")
        self.assertTrue(adapter.initialize())
        options = self.created[0][1]["sess_options"]
        self.assertEqual(self.created[0][1]["providers"], ["DmlExecutionProvider"])
        self.assertEqual(options.execution_mode, "sequential")
        self.assertFalse(options.enable_mem_pattern)
        self.assertEqual(options.intra_op_num_threads, 1)
        self.assertEqual(options.inter_op_num_threads, 1)
        self.assertEqual(options.entries["session.intra_op.allow_spinning"], "0")
        self.assertTrue(adapter.status["thread_profile"]["applied"])

    def test_missing_dependency_does_not_install_or_try_others(self):
        adapter = OnnxRuntimeModel(self.path, "CUDA", clock=self.clock)
        self.assertFalse(adapter.initialize())
        self.assertFalse(adapter.initialize())
        self.assertEqual(self.imports, ["onnxruntime"])
        self.assertEqual(adapter.infer(Array(), self.context).status, "unavailable")

    def test_inputs_ports_and_failure_timing(self):
        adapter = self.adapter()
        self.assertTrue(adapter.initialize())
        for tensor in (None, Array((1, 3, 16, 16)), Array(dtype="float64"), Array(finite=False),
                       Array(values=[-1]), Array(values=[1.1])):
            self.assertEqual(adapter.infer(tensor, self.context).status, "invalid_input")
        self.assertEqual(len(self.session.calls), 1)
        self.session.error = RuntimeError("fake run failure")
        result = adapter.infer(Array(), self.context)
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.payload)
        self.assertAlmostEqual(result.timing.infer_ms, 4)
        self.assertIsNone(result.timing.postprocess_ms)
        self.session.error = None
        self.session.output = Array((1, 0), values=[])
        self.assertEqual(adapter.infer(Array(), self.context).status, "error")
        self.session.inputs[0].shape = [1, 3, 16, 16]
        self.assertFalse(self.adapter().initialize())

    def test_serialization_warmup_failure_and_close(self):
        adapter = self.adapter()
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertTrue(all(pool.map(lambda _: adapter.initialize(), range(6))))
            self.assertTrue(all(r.status == "ok" for r in pool.map(lambda _: adapter.infer(Array(), self.context), range(6))))
        self.assertEqual(len(self.created), 1)
        self.session.error = RuntimeError("warmup failure")
        failed = self.adapter()
        self.assertFalse(failed.initialize())
        self.assertAlmostEqual(failed.status["initialization_timing"]["warmup_ms"], 4)
        adapter.close()
        adapter.close()
        self.assertFalse(adapter.initialize())
        self.assertEqual(adapter.infer(None, self.context).status, "closed")


if __name__ == "__main__":
    unittest.main()
