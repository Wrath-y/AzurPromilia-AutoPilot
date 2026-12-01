"""回放/导出回归合同：临时清单、假数据源和假会话，不运行图像或推理库。"""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.inference.adapters import openvino as openvino_adapter
from src.inference.contracts import BackendEvidence, FrameContext, InferenceResult, Timing
from src.inference.manifest import ManifestError, load_manifest


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["boss", "background"]


def source_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


def digest(data):
    return hashlib.sha256(data).hexdigest()


class FakeSession:
    def __init__(self, outcomes, *, ready=True, device="CPU"):
        self.outcomes, self.ready, self.device = outcomes, ready, device
        self.initialized = self.closed = False
        self.calls = []

    @property
    def status(self):
        return {"initialization": "ready" if self.initialized and self.ready else "failed",
                "available": self.initialized and self.ready,
                "backend": {"name": "mock", "requested_device": self.device, "effective_device": self.device}}

    def initialize(self):
        self.initialized = True
        return self.ready

    def infer(self, tensor, context):
        self.calls.append((tensor["id"], context))
        outcome = self.outcomes.get(tensor["id"], "ok")
        label = tensor["label"]["class_id"]
        index = CLASSES.index(label)
        scores = [0.05, 0.05]
        scores[index] = 0.95
        payload = {"classification": {"class_id": index, "label": label, "score": 0.95},
                   "classes": list(CLASSES), "scores": scores, "logits": [float(v) for v in scores]}
        return InferenceResult(
            outcome, payload if outcome == "ok" else None, context, {"model_id": "mock"},
            BackendEvidence("mock", requested_device=self.device, effective_device=self.device),
            Timing(infer_ms=3.0, end_to_end_ms=3.0),
            None if outcome == "ok" else {"code": "inference_failed", "message": "fake failure"},
        )

    def close(self):
        self.closed = True


class PerceptionReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.document = {"schema": 1, "dataset_id": "reviewed-fixture", "roots": {"source": "."},
                         "classes": [{"id": label, "name": label, "kind": "positive" if index == 0 else "background"}
                                     for index, label in enumerate(CLASSES)], "samples": []}
        for split in ("train", "validation", "test"):
            for label in CLASSES:
                identity = split + "-" + label
                self.document["samples"].append({
                    "id": identity, "group_id": split + "-group", "split": split,
                    "roi": [0, 0, 32, 32], "parents": [], "annotation_complete": True, "synthetic": False,
                    "label": {"class_id": label, "status": "reviewed",
                              "visibility": "visible" if label == "boss" else "absent",
                              "provenance": {"identity_confirmed": True, "reviewer": "mock",
                                             "reviewed_at": "2026-11-09", "evidence": identity, "review_scope": "roi"}},
                    "source": {"path": identity + ".png", "sha256": digest(identity.encode()),
                               "frame_id": None, "captured_at": 12.5, "clock_domain": "recorded",
                               "session_id": split + "-session", "sequence": 7,
                               "run_id": split + "-run", "route_id": "route", "size": [32, 32], "scope": "crop"},
                })
        self.dataset_path = self.root / "dataset.json"
        self.save_dataset()
        self.model_root = self.root / "model"
        self.model_root.mkdir()
        artifacts = []
        for name, role in (("model.xml", "model"), ("model.bin", "weights")):
            data = b"mock local artifact"
            (self.model_root / name).write_bytes(data)
            artifacts.append({"path": name, "role": role, "bytes": len(data), "sha256": digest(data)})
        self.model_document = {
            "schema": 1, "model_id": "mock-icon", "version": "1.0.0", "task": "classification",
            "adapter": "icon_classifier", "artifacts": artifacts,
            "input": {"name": "image", "shape": [1, 3, 32, 32], "dtype": "float32",
                      "layout": "NCHW", "color": "RGB", "preprocessing": "icon-letterbox-v1"},
            "outputs": [{"name": "logits", "shape": [1, 2], "dtype": "float32"}],
            "classes": list(CLASSES), "provenance": {"kind": "reviewed_dataset", "training_groups": ["train-group"],
                                                     "dataset_sha256": digest(self.dataset_path.read_bytes())},
            "evaluation": {"status": "development"},
        }
        self.model_path = self.model_root / "manifest.json"
        self.save_model()
        self.outcomes, self.sessions = {}, []
        self.ready = True
        self.dataset_reader = Mock(side_effect=lambda _path, verify=True: deepcopy(self.document))
        self.sample_loader = Mock(side_effect=lambda _path, sample: deepcopy(sample))
        self.converter = Mock(return_value=object())
        self.ov_save = Mock(side_effect=self.save_fake_ir)
        fake_tiny = fake_module("src.perception.tiny_model", ARCHITECTURE="mock-tiny-v1",
                                LINEAR_ARCHITECTURE="mock-linear-v1", TinyIconClassifier=object,
                                to_openvino=self.converter)
        replacements = {
            "cv2": fake_module("cv2", setNumThreads=Mock()),
            "psutil": fake_module("psutil", Process=lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1024))),
            "openvino": fake_module("openvino", save_model=self.ov_save),
            "src.perception.tiny_model": fake_tiny,
            "src.perception.dataset": fake_module("src.perception.dataset", read_dataset=self.dataset_reader,
                                                    load_sample=self.sample_loader),
            "src.perception.preprocess": fake_module("src.perception.preprocess",
                prepare_patch=lambda sample: (sample, {"preprocessing": "mock", "masked": False}, None)),
        }
        self.stack.enter_context(patch.dict(sys.modules, replacements))
        # lab_io 保留真实导出/哈希/写盘路径，只有训练模型和 OpenVINO 由替身提供。
        self.lab_io = source_module("_replay_contract_lab_io", "src/perception/lab_io.py")
        self.stack.enter_context(patch.dict(sys.modules, {"src.perception.lab_io": self.lab_io}))
        self.replay = source_module("_replay_contract_tool", "tools/replay_perception.py")
        self.benchmark = source_module("_benchmark_contract_tool", "tools/benchmark_perception.py")
        self.stack.enter_context(patch.object(openvino_adapter, "OpenVINOModel", self.session_factory))

    def save_dataset(self):
        self.dataset_path.write_text(json.dumps(self.document), encoding="utf-8")

    def save_model(self):
        self.model_path.write_text(json.dumps(self.model_document), encoding="utf-8")

    def save_fake_ir(self, _model, path, *, compress_to_fp16):
        self.assertFalse(compress_to_fp16)
        Path(path).write_bytes(b"mock exported xml")
        Path(path).with_suffix(".bin").write_bytes(b"mock exported weights")

    def session_factory(self, _path, device="CPU", allow_cpu_fallback=False):
        session = FakeSession(dict(self.outcomes), ready=self.ready, device=device)
        self.sessions.append(session)
        return session

    def run_replay(self, name="replay", **kwargs):
        return self.replay.run_replay(self.dataset_path, self.model_path, self.root / name,
                                      model_factory=self.session_factory, **kwargs)

    def cli_arguments(self, output):
        return ["--dataset", str(self.dataset_path), "--model", str(self.model_path), "--output", str(output)]

    def test_exported_manifest_uses_frozen_schema_and_verifies_artifacts(self):
        directory = self.root / "export"
        directory.mkdir()
        model = SimpleNamespace(architecture="mock-tiny-v1", parameters={"b3": [0.0, 0.0]})
        with patch("src.inference.manifest.load_manifest", wraps=load_manifest) as validator:
            path = self.lab_io.export_model(directory, model, list(CLASSES), model_id="mock-export",
                                           provenance={"kind": "reviewed_dataset"}, evaluation={"status": "development"})
            validator.assert_called_once_with(path, verify=True)
        validated = load_manifest(path)
        self.assertEqual(set(validated.document), set(self.model_document))
        self.assertEqual(validated.document["provenance"]["architecture"], "mock-tiny-v1")
        self.assertEqual(validated.document["provenance"]["preprocessing"]["version"], "icon-letterbox-v1")
        self.assertFalse(validated.document["evaluation"]["production_enabled"])
        self.assertEqual(validated.artifact("weights").read_bytes(), b"mock exported weights")
        self.converter.assert_called_once_with(model)
        self.ov_save.assert_called_once()
        document = deepcopy(validated.document)
        document["architecture"] = "misplaced"
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(ManifestError):
            load_manifest(path)

    def test_none_frame_ids_with_different_hashes_are_both_evaluated(self):
        report = self.run_replay()
        self.assertEqual(report["status"], "complete")
        self.assertEqual([row["status"] for row in report["rows"]], ["ok", "ok"])
        self.assertEqual(report["quality"]["labeled_samples"], 2)
        self.assertEqual(report["quality"]["accuracy"], 1.0)
        self.assertEqual(report["succeeded"], 2)
        self.assertEqual([identity for identity, _ in self.sessions[0].calls], ["test-boss", "test-background"])
        self.assertTrue(all(row["original_source"]["frame_id"] is None for row in report["rows"]))
        self.assertEqual(report["rows"][0]["context"]["captured_at"], 12.5)
        self.assertIsNone(report["rows"][0]["historical_frame_age_ms"])
        self.assertTrue(self.sessions[0].closed)

    def test_same_source_session_and_roi_is_deduplicated_once(self):
        duplicate = deepcopy(next(sample for sample in self.document["samples"] if sample["id"] == "test-boss"))
        duplicate["id"] = "duplicate-boss"
        self.document["samples"].append(duplicate)
        self.save_dataset()
        report = self.run_replay()
        self.assertEqual(report["requested_samples"], 3)
        self.assertEqual([row["status"] for row in report["rows"]], ["ok", "ok", "duplicate_sample"])
        self.assertEqual(report["quality"]["labeled_samples"], 2)
        self.assertEqual(report["latency"]["count"], 2)
        self.assertEqual(report["failed"], 0)
        self.assertEqual(self.sample_loader.call_count, 2)
        self.assertIsNone(report["rows"][-1]["true_label"])

    def test_class_set_mismatch_is_rejected_before_output_or_session(self):
        original = deepcopy(self.document["classes"])
        for index, classes in enumerate((original[:1], original + [{"id": "unknown", "name": "unknown", "kind": "other"}])):
            with self.subTest(classes=classes):
                self.document["classes"] = classes
                self.save_dataset()
                output = self.root / f"mismatch-{index}"
                with self.assertRaisesRegex(ValueError, "类别集合不一致"):
                    self.replay.run_replay(self.dataset_path, self.model_path, output, model_factory=self.session_factory)
                self.assertFalse(output.exists())
                self.assertEqual(self.sessions, [])
                self.assertEqual(self.sample_loader.call_count, 0)

    def test_independence_requires_same_dataset_hash_and_disjoint_known_training_groups(self):
        baseline = deepcopy(self.model_document["provenance"])
        cases = [
            ("same", dict(baseline), True, True),
            ("missing-hash", {key: value for key, value in baseline.items() if key != "dataset_sha256"}, False, False),
            ("changed-hash", {**baseline, "dataset_sha256": "0" * 64}, False, False),
            ("overlap", {**baseline, "training_groups": ["test-group"]}, False, True),
            ("unknown-training", {**baseline, "training_groups": []}, False, True),
        ]
        for name, provenance, independent, same_dataset in cases:
            with self.subTest(name=name):
                self.model_document["provenance"] = provenance
                self.save_model()
                report = self.run_replay(name)
                self.assertTrue(report["dataset_readiness"]["ready_for_independent_evaluation"])
                self.assertEqual(report["same_training_dataset"], same_dataset)
                self.assertEqual(report["independent_evaluation"], independent)
                self.assertEqual(report["status"], "complete")

    def test_initialized_replay_failures_fail_cli_and_preserve_metric_denominator(self):
        for name, outcomes in (("all-error", ("error", "error")), ("mixed", ("ok", "error"))):
            with self.subTest(name=name):
                self.outcomes = dict(zip(("test-boss", "test-background"), outcomes))
                output = self.root / name
                with redirect_stdout(io.StringIO()):
                    code = self.replay.main(self.cli_arguments(output))
                report = json.loads((output / "replay.json").read_text(encoding="utf-8"))
                self.assertEqual(code, 2)
                self.assertTrue(report["model_status"]["available"])
                self.assertEqual(report["status"], "inference_failed")
                self.assertEqual(report["succeeded"], outcomes.count("ok"))
                self.assertEqual(report["failed"], outcomes.count("error"))
                self.assertEqual(report["latency"]["count"], outcomes.count("ok"))
                self.assertEqual(report["failure_latency"]["count"], outcomes.count("error"))
                self.assertEqual(report["quality"]["labeled_samples"], 2)
                self.assertEqual(report["quality"]["abstentions"], outcomes.count("error"))
                self.assertEqual(report["quality"]["per_class"]["background"]["fn"], 1)
                self.assertTrue(self.sessions[-1].closed)

    def test_benchmark_separates_failed_latency_and_only_successful_run_exits_zero(self):
        cases = (("all-error", ("error", "error")), ("mixed", ("ok", "error")), ("success", ("ok", "ok")))
        for name, outcomes in cases:
            with self.subTest(name=name):
                self.outcomes = dict(zip(("train-boss", "train-background"), outcomes))
                output = self.root / ("benchmark-" + name)
                with redirect_stdout(io.StringIO()):
                    code = self.benchmark.main(self.cli_arguments(output) + ["--max-samples", "2", "--repeats", "1"])
                report = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
                run = report["runs"][0]
                complete = all(outcome == "ok" for outcome in outcomes)
                self.assertEqual(code, 0 if complete else 2)
                self.assertTrue(run["initialized"])
                self.assertEqual(run["complete"], complete)
                self.assertEqual(run["succeeded"], outcomes.count("ok"))
                self.assertEqual(run["failed"], outcomes.count("error"))
                self.assertEqual(run["warm_latency"]["count"], outcomes.count("ok"))
                self.assertEqual(run["failure_latency"]["count"], outcomes.count("error"))
                if not run["succeeded"]:
                    self.assertIsNone(run["warm_latency"]["p50_ms"])
                self.assertTrue(self.sessions[-1].closed)

    def test_empty_replay_selection_cannot_report_success(self):
        output = self.root / "empty"
        with redirect_stdout(io.StringIO()):
            code = self.replay.main(self.cli_arguments(output) + ["--split", "unassigned"])
        report = json.loads((output / "replay.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "empty_selection")
        self.assertEqual(report["succeeded"], 0)
        self.assertEqual(report["failed"], 0)
        self.assertEqual(report["latency"]["count"], 0)
        self.assertEqual(self.sessions[0].calls, [])
        self.assertTrue(self.sessions[0].closed)


if __name__ == "__main__":
    unittest.main()
