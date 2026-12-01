"""清单契约：仅临时文件和标准库，不读取项目模型。"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.inference.manifest import ManifestError, load_manifest


def make_manifest(root: Path) -> tuple[Path, dict]:
    files = {"model.xml": b"mock ir", "model.bin": b"mock weights"}
    for name, content in files.items():
        (root / name).write_bytes(content)
    document = {
        "schema": 1, "model_id": "test.icon", "version": "1.0.0",
        "task": "classification", "adapter": "icon_classifier",
        "artifacts": [{"path": name, "role": "model" if name.endswith("xml") else "weights",
                       "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name, data in files.items()],
        "input": {"name": "image", "shape": [1, 3, 32, 32], "dtype": "float32", "layout": "NCHW",
                  "color": "RGB", "preprocessing": "icon-letterbox-v1"},
        "outputs": [{"name": "logits", "shape": [1, 2], "dtype": "float32"}],
        "classes": ["boss", "background"], "provenance": {"source": "mock"},
        "evaluation": {"status": "development"},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path, document


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path, self.document = make_manifest(self.root)

    def save(self, document=None):
        self.path.write_text(json.dumps(self.document if document is None else document), encoding="utf-8")

    def test_public_interface_digest_and_ir_roles(self):
        model = load_manifest(self.path)
        self.assertEqual(model.document, self.document)
        self.assertEqual(model.root, self.root)
        self.assertEqual(model.digest, hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(model.artifact("weights"), self.root / "model.bin")
        with self.assertRaises(KeyError):
            model.artifact("unknown")

    def test_onnx_and_manifestless_legacy_contract(self):
        data = b"fake onnx"
        (self.root / "model.onnx").write_bytes(data)
        self.document["artifacts"] = [{"path": "model.onnx", "role": "model", "bytes": len(data),
                                        "sha256": hashlib.sha256(data).hexdigest()}]
        self.save()
        self.assertEqual(load_manifest(self.path).artifact("model").suffix, ".onnx")
        self.document.update(task="ocr", adapter="legacy_ocr", artifacts=[], classes=[])
        self.save()
        self.assertEqual(load_manifest(self.path).document["adapter"], "legacy_ocr")

    def test_reject_path_escapes_aliases_and_reserved_names(self):
        invalid = ["../model.xml", "/model.xml", "C:/model.xml", "C:model.xml", "a\\model.xml",
                   "a//model.xml", "./model.xml", "a/../model.xml", "model.xml ", "dir./model.xml",
                   "nul.xml", "COM1.xml", "LPT¹.xml", "a/model.xml:stream", "a/\x00model.xml"]
        for path in invalid:
            with self.subTest(path=path):
                self.document["artifacts"][0]["path"] = path
                self.save()
                with self.assertRaises(ManifestError):
                    load_manifest(self.path, verify=False)

    def test_hash_size_role_and_missing_file(self):
        mutations = [lambda d: d["artifacts"][0].update(sha256="0" * 64),
                     lambda d: d["artifacts"][0].update(bytes=100),
                     lambda d: d["artifacts"][0].update(bytes=True),
                     lambda d: d["artifacts"][0].update(bytes=-1),
                     lambda d: d["artifacts"][0].update(role="python_module"),
                     lambda d: d["artifacts"][1].update(role="model"),
                     lambda d: d["artifacts"][0].update(path="missing.xml"),
                     lambda d: d["artifacts"].pop(),
                     lambda d: d["artifacts"][1].update(path="MODEL.XML")]
        for mutation in mutations:
            document = copy.deepcopy(self.document)
            mutation(document)
            self.save(document)
            with self.subTest(document=document), self.assertRaises(ManifestError):
                load_manifest(self.path)

    def test_verify_false_only_skips_hash_and_class_file_content(self):
        self.document["artifacts"][0]["sha256"] = "0" * 64
        self.save()
        self.assertEqual(load_manifest(self.path, verify=False).document, self.document)
        with self.assertRaises(ManifestError):
            load_manifest(self.path)
        self.document["artifacts"][0]["bytes"] += 1
        self.save()
        with self.assertRaises(ManifestError):
            load_manifest(self.path, verify=False)

    def test_shapes_class_map_task_versions_and_numbers(self):
        mutations = [lambda d: d.update(schema=True), lambda d: d.update(schema=2),
                     lambda d: d.update(version="latest"), lambda d: d.update(version="01.0.0"),
                     lambda d: d.update(adapter="src.custom.Classifier"),
                     lambda d: d.update(module="evil"), lambda d: d.update(task="detection"),
                     lambda d: d["input"].update(shape=[1, 3, 64, 64]),
                     lambda d: d["input"].update(shape=[True, 3, 32, 32]),
                     lambda d: d["input"].update(shape=[1, 3, -1, 32]),
                     lambda d: d["input"].update(dtype="float64"),
                     lambda d: d["input"].update(layout="NHWC"),
                     lambda d: d["input"].update(preprocessing="module.call"),
                     lambda d: d["outputs"][0].update(shape=[1, 3]),
                     lambda d: d.update(classes=["boss", "BOSS"]),
                     lambda d: d.update(classes=["boss", ""]), lambda d: d.update(classes=[]),
                     lambda d: d["provenance"].update(score=float("nan")),
                     lambda d: d["evaluation"].update(status="validated")]
        for mutation in mutations:
            document = copy.deepcopy(self.document)
            mutation(document)
            self.save(document)
            with self.subTest(document=document), self.assertRaises(ManifestError):
                load_manifest(self.path)

    def test_optional_classes_file_preserves_order(self):
        data = json.dumps(self.document["classes"]).encode()
        (self.root / "classes.json").write_bytes(data)
        entry = {"path": "classes.json", "role": "classes", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        self.document["artifacts"].append(entry)
        self.save()
        load_manifest(self.path)
        data = json.dumps(list(reversed(self.document["classes"]))).encode()
        (self.root / "classes.json").write_bytes(data)
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.save()
        with self.assertRaises(ManifestError):
            load_manifest(self.path)

    def test_duplicate_json_keys_and_case_rejected(self):
        for raw in ('{"schema":1,"schema":1}', '{"schema":1,"Schema":1}'):
            self.path.write_text(raw, encoding="utf-8")
            with self.assertRaises(ManifestError):
                load_manifest(self.path)

    def test_limits_before_model_loading(self):
        for constant, value in (("MAX_MANIFEST_BYTES", 1), ("MAX_ARTIFACTS", 1),
                                ("MAX_ARTIFACT_BYTES", 1), ("MAX_TOTAL_BYTES", 1)):
            with self.subTest(constant=constant), patch("src.inference.manifest." + constant, value):
                with self.assertRaises(ManifestError):
                    load_manifest(self.path)

    def test_symlink_file_and_parent_rejected(self):
        target = self.root / "model.xml"
        link = self.root / "linked.xml"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("当前平台不允许创建符号链接")
        self.document["artifacts"][0]["path"] = link.name
        self.save()
        with self.assertRaises(ManifestError):
            load_manifest(self.path, verify=False)
        directory = self.root / "linked"
        directory.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ManifestError):
            load_manifest(directory / "manifest.json", verify=False)

    def test_windows_junction_attribute_rejected_without_privileges(self):
        original = Path.lstat

        def lstat(path, *args, **kwargs):
            if path == self.root / "model.xml":
                return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400)
            return original(path, *args, **kwargs)

        with patch.object(Path, "lstat", lstat), self.assertRaises(ManifestError):
            load_manifest(self.path, verify=False)


if __name__ == "__main__":
    unittest.main()
