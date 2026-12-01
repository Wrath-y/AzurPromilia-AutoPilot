"""本地蛋模型管理契约：仅标准库、临时文件及伪模型，不初始化推理后端。"""
from __future__ import annotations

import builtins
import copy
import hashlib
import importlib
from importlib import metadata
from importlib.util import resolve_name
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from src.inference import local_models as local
from src.perception.selection import EGG_TRIAL, EXISTING, MODE_KEY, MODEL_KEY, POLICY, SHADOW
from tools.install_perception_model import main as install_main


ROW_KEYS = {"id", "label", "model_id", "version", "manifest_sha256", "usable", "reason",
            "development", "backend", "device", "policy_version"}


def _mask_bytes() -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00\xff\x00\xff\xff")) + chunk(b"IEND", b""))


def make_manifest(root: Path, *, nested: bool = False) -> tuple[Path, dict]:
    root.mkdir(parents=True)
    prefix = "assets/" if nested else ""
    files = [(prefix + "model.xml", "model", b"mock ir"),
             (prefix + "model.bin", "weights", b"mock weights"),
             (prefix + "foreground-mask.png", "foreground_mask", _mask_bytes())]
    artifacts = []
    for relative, role, data in files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        artifacts.append({"path": relative, "role": role, "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
    document = {
        "schema": 1, "model_id": "test.egg", "version": "1.0.0",
        "task": "classification", "adapter": "icon_classifier", "artifacts": artifacts,
        "input": {"name": "image", "shape": [1, 3, 32, 32], "dtype": "float32", "layout": "NCHW",
                  "color": "RGB", "preprocessing": "icon-letterbox-v1"},
        "outputs": [{"name": "logits", "shape": [1, 3], "dtype": "float32"}],
        "classes": ["egg", "other_icon", "background"],
        "provenance": {"foreground_mask": {"mode": "candidate_foreground_v1",
                       "sha256": artifacts[2]["sha256"], "size": [2, 2]}},
        "evaluation": {"status": "development", "production_approved": False},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path, document


class LocalPerceptionModelsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.document = make_manifest(self.root / "source")
        self.data_root = self.root / "userdata"
        patcher = patch.object(local.metadata, "version", return_value="1.2.3")
        self.read_version = patcher.start()
        self.addCleanup(patcher.stop)

    def save(self, document=None):
        self.source.write_text(json.dumps(self.document if document is None else document), encoding="utf-8")

    def install(self, reference=None):
        return local.install_model(self.source, self.data_root, artifact_id=reference)

    def resolve(self, reference, mode=EGG_TRIAL, **kwargs):
        return local.resolve_selection(self.data_root, {MODE_KEY: mode, MODEL_KEY: reference}, **kwargs)

    def installed_path(self, reference):
        return self.data_root / "models" / "perception" / reference

    def test_existing_ignores_retained_reference_and_never_reads_files_or_dependencies(self):
        with patch.object(local, "_store", side_effect=AssertionError("不能检查目录")), \
             patch.object(local, "load_manifest", side_effect=AssertionError("不能读清单")), \
             patch.object(local.metadata, "version", side_effect=AssertionError("不能检查依赖")), \
             patch.object(Path, "lstat", side_effect=AssertionError("不能读取文件状态")):
            result = self.resolve("../retained-old-model", EXISTING)
            default = local.resolve_selection(object(), {})
        self.assertEqual(result, default)
        self.assertEqual(set(result), {"mode", "model_ref", "fingerprint", "model_path", "model_identity", "policy"})
        self.assertEqual(result["model_ref"], "")
        self.assertIsNone(result["model_path"])
        self.assertIsNone(result["model_identity"])
        result["policy"]["min_score"] = 0
        self.assertEqual(POLICY["min_score"], .80)
        self.assertFalse(self.data_root.exists())

    def test_missing_store_is_read_only_and_no_parent_search(self):
        self.assertEqual(local.list_models(self.data_root), [])
        self.assertFalse(self.data_root.exists())
        self.install("parent-only")
        nested = self.data_root / "child"
        self.assertEqual(local.list_models(nested), [])
        with self.assertRaises(local.ModelSelectionError):
            local.resolve_selection(nested, {MODE_KEY: SHADOW, MODEL_KEY: "parent-only"})
        self.assertFalse(nested.exists())

    def test_install_only_declared_assets_and_unchanged_manifest_no_config_mutation(self):
        (self.source.parent / "training-weights.json").write_text("private training data", encoding="utf-8")
        self.data_root.mkdir()
        protected = self.data_root / "configs"
        protected.mkdir()
        config = protected / "config.json"
        config.write_bytes(b'{"keep":true}')
        before = self.source.read_bytes()
        row = self.install()
        expected = "test.egg-1.0.0-" + hashlib.sha256(before).hexdigest()[:12]
        self.assertEqual(row["id"], expected)
        self.assertEqual(set(row), ROW_KEYS)
        self.assertTrue(row["usable"])
        self.assertTrue(row["development"])
        self.assertEqual((row["backend"], row["device"], row["policy_version"]), ("openvino", "CPU", POLICY['version']))
        directory = self.installed_path(expected)
        self.assertEqual({file.name for file in directory.iterdir()},
                         {"model.xml", "model.bin", "foreground-mask.png", "manifest.json"})
        self.assertEqual((directory / "manifest.json").read_bytes(), before)
        self.assertEqual(config.read_bytes(), b'{"keep":true}')
        self.assertEqual(self.source.read_bytes(), before)
        self.assertNotIn(str(self.root), json.dumps(row))
        self.assertIn("开发试用", row["label"])
        self.assertIn("未作生产验证", row["label"])
        self.assertEqual(local.list_models(self.data_root), [row])

    def test_resolve_identity_path_policy_and_dependencies(self):
        row = self.install("egg-local")
        config = {MODE_KEY: EGG_TRIAL, MODEL_KEY: row["id"]}
        before = copy.deepcopy(config)
        result = local.resolve_selection(self.data_root, config)
        self.assertEqual(config, before)
        self.assertEqual(result["model_path"], str(self.installed_path(row["id"]) / "manifest.json"))
        self.assertEqual(result["model_identity"]["manifest_sha256"], row["manifest_sha256"])
        self.assertEqual(result["model_identity"]["classes"], ["egg", "other_icon", "background"])
        self.assertNotIn(str(self.root), json.dumps(result["model_identity"]))
        self.assertEqual(result["policy"], POLICY)
        self.assertIsNot(result["policy"], POLICY)
        self.assertEqual({call.args[0] for call in self.read_version.call_args_list}, {"openvino", "numpy"})

    def test_bad_selection_and_nonlegacy_empty_ids_rejected(self):
        for mode in (SHADOW, EGG_TRIAL):
            for reference in ("", " ", "../egg", "a/b", "a\\b", "/egg", "C:egg", "C:/egg",
                              "egg.", "egg ", ".", "..", "CON", "nul.txt", "COM1", "a:stream", 7, None):
                with self.subTest(mode=mode, reference=reference), self.assertRaises(local.ModelSelectionError):
                    self.resolve(reference, mode)
        for config in ({MODE_KEY: "gpu"}, {MODE_KEY: []}, None, []):
            with self.subTest(config=config), self.assertRaises(local.ModelSelectionError):
                local.resolve_selection(self.data_root, config)
        self.assertFalse(self.data_root.exists())

    def test_fingerprint_stable_across_locations_mtime_dependency_versions_and_verify(self):
        row = self.install("same-id")
        result = self.resolve(row["id"])
        self.assertRegex(result["fingerprint"], r"^[0-9a-f]{64}$")
        for path in self.installed_path(row["id"]).iterdir():
            os.utime(path, (1_700_000_000, 1_700_000_000))
        self.read_version.return_value = "9.9.9"
        self.assertEqual(result["fingerprint"], self.resolve(row["id"], verify=False)["fingerprint"])
        other = self.root / "other-userdata"
        local.install_model(self.source, other, artifact_id=row["id"])
        relocated = local.resolve_selection(other, {MODE_KEY: EGG_TRIAL, MODEL_KEY: row["id"]})
        self.assertEqual(result["fingerprint"], relocated["fingerprint"])
        self.assertNotEqual(result["fingerprint"], self.resolve(row["id"], SHADOW)["fingerprint"])
        self.install("different-id")
        self.assertNotEqual(result["fingerprint"], self.resolve("different-id")["fingerprint"])
        with patch.dict(POLICY, {"min_score": .81}):
            self.assertNotEqual(result["fingerprint"], self.resolve(row["id"])["fingerprint"])
        weights = self.installed_path(row["id"]) / "model.bin"
        changed = b"new weights!"
        weights.write_bytes(changed)
        manifest = self.installed_path(row["id"]) / "manifest.json"
        document = json.loads(manifest.read_text(encoding="utf-8"))
        document["artifacts"][1].update(bytes=len(changed), sha256=hashlib.sha256(changed).hexdigest())
        manifest.write_text(json.dumps(document), encoding="utf-8")
        self.assertNotEqual(result["fingerprint"], self.resolve(row["id"])["fingerprint"])

    def test_missing_dependency_marks_row_unusable_but_allows_offline_install(self):
        with patch.object(local.metadata, "version", side_effect=metadata.PackageNotFoundError("openvino")):
            row = self.install("offline")
            self.assertFalse(row["usable"])
            self.assertEqual(row["reason"], "missing_dependencies")
            self.assertEqual(local.list_models(self.data_root), [row])
            with self.assertRaises(local.ModelSelectionError) as error:
                self.resolve(row["id"])
            self.assertEqual(error.exception.reason, "missing_dependencies")
        with patch.object(local.metadata, "version", return_value=""):
            self.assertFalse(local.list_models(self.data_root)[0]["usable"])

    def test_list_has_bounded_rows_loads_and_does_not_recurse(self):
        self.install("first")
        store = self.data_root / "models" / "perception"
        for number in range(local.MAX_MODELS + 4):
            make_manifest(store / f"model-{number:02}")
        make_manifest(store / "outer" / "nested")
        with patch.object(local, "load_manifest", wraps=local.load_manifest) as loader:
            rows = local.list_models(self.data_root)
        self.assertEqual(len(rows), 32)
        self.assertEqual(loader.call_count, 32)
        self.assertNotIn("nested", {row["id"] for row in rows})
        self.assertNotIn("outer", {row["id"] for row in rows})
        self.assertEqual([row["id"] for row in rows], sorted(row["id"] for row in rows))

    def test_directories_without_manifest_never_trigger_recursive_search(self):
        make_manifest(self.data_root / "models" / "perception" / "outer" / "inner")
        self.assertEqual(local.list_models(self.data_root), [])
        with self.assertRaises(local.ModelSelectionError):
            self.resolve("outer")

    def test_read_and_install_reject_hash_tampering_and_skip_only_hash_when_requested(self):
        row = self.install("tamper")
        path = self.installed_path(row["id"]) / "model.bin"
        path.write_bytes(b"x" * path.stat().st_size)
        self.assertFalse(local.list_models(self.data_root)[0]["usable"])
        with self.assertRaises(local.ModelSelectionError) as error:
            self.resolve(row["id"])
        self.assertNotIn(str(self.root), str(error.exception))
        self.assertEqual(self.resolve(row["id"], verify=False)["model_ref"], row["id"])
        path.write_bytes(b"longer than declared")
        with self.assertRaises(local.ModelSelectionError):
            self.resolve(row["id"], verify=False)
        (self.source.parent / "model.bin").write_bytes(b"bad")
        other = self.root / "not-created"
        with self.assertRaises(local.ModelSelectionError):
            local.install_model(self.source, other)
        self.assertFalse(other.exists())

    def test_class_order_adapter_and_mask_metadata_checked_before_install(self):
        mutations = [
            lambda d: d.update(classes=["background", "other_icon", "egg"]),
            lambda d: d.update(classes=["egg", "other_icon", "boss"]),
            lambda d: d.update(adapter="legacy_ocr", task="ocr"),
            lambda d: d["input"].update(color="BGR"),
            lambda d: d["input"].update(shape=[1, 3, 64, 64]),
            lambda d: d["artifacts"].pop(),
            lambda d: d["provenance"].clear(),
            lambda d: d["provenance"]["foreground_mask"].update(sha256="0" * 64),
            lambda d: d["provenance"]["foreground_mask"].update(mode="any"),
            lambda d: d["provenance"]["foreground_mask"].pop("size"),
            lambda d: d["provenance"]["foreground_mask"].update(size=[True, 2]),
            lambda d: d["provenance"]["foreground_mask"].update(size=[129, 2]),
            lambda d: d["evaluation"].update(status="production_ready"),
        ]
        for mutate in mutations:
            document = copy.deepcopy(self.document)
            mutate(document)
            self.save(document)
            with self.subTest(document=document), self.assertRaises(local.ModelSelectionError):
                self.install("invalid")
            self.assertFalse(self.data_root.exists())

    def test_unvalidated_models_remain_development_only(self):
        self.document["evaluation"].update(status="unvalidated", production_approved=True)
        self.save()
        row = self.install("unvalidated")
        self.assertTrue(row["development"])
        self.assertTrue(row["usable"])
        self.assertEqual(row["reason"], "development_only")
        self.assertIn("未作生产验证", row["label"])

    def test_nested_assets_supported_but_not_arbitrary_extras(self):
        source, _ = make_manifest(self.root / "nested-source", nested=True)
        (source.parent / "assets" / "unlisted.py").write_text("raise RuntimeError()", encoding="utf-8")
        row = local.install_model(source, self.data_root)
        directory = self.installed_path(row["id"])
        self.assertTrue((directory / "assets" / "model.xml").is_file())
        self.assertFalse((directory / "assets" / "unlisted.py").exists())
        self.assertEqual(len(local.list_models(self.data_root)), 1)

    def test_size_limit_rejects_before_creating_destination(self):
        with patch.object(local, "MAX_INSTALL_BYTES", 1), self.assertRaises(local.ModelSelectionError):
            self.install()
        self.assertFalse(self.data_root.exists())

    def test_deterministic_destination_and_override_never_overwrite(self):
        row = self.install()
        directory = self.installed_path(row["id"])
        before = {path.name: path.read_bytes() for path in directory.iterdir()}
        for reference in (None, row["id"], row["id"].upper()):
            with self.subTest(reference=reference), self.assertRaises(local.ModelSelectionError):
                self.install(reference)
        self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, before)
        self.assertEqual(self.install("explicit-id")["id"], "explicit-id")

    def test_generated_ids_sanitize_model_version_and_bound_length(self):
        for model_id in ("NUL.egg", "egg..dev", "x" * 128):
            self.document.update(model_id=model_id, version="1.0.0+build.42")
            self.save()
            row = self.install()
            self.assertLessEqual(len(row["id"]), 128)
            self.assertNotIn("..", row["id"])
            self.assertNotIn("+", row["id"])
            self.assertEqual(self.resolve(row["id"])["model_identity"]["model_id"], model_id)

    def test_invalid_or_protected_destinations_create_nothing(self):
        for reference in ("../escape", "nested/egg", "C:egg", "NUL", "egg.", "configs", "logs", "checkpoints"):
            with self.subTest(reference=reference), self.assertRaises(local.ModelSelectionError):
                self.install(reference)
            self.assertFalse(self.data_root.exists())
        for name in ("configs", "logs", "checkpoints", "cache", "special_kibo_outputs"):
            target = self.root / name
            with self.subTest(name=name), self.assertRaises(local.ModelSelectionError):
                local.install_model(self.source, target)
            self.assertFalse(target.exists())
        for entry in self.document["artifacts"]:
            entry["path"] = "../" + entry["path"]
        self.save()
        with self.assertRaises(local.ModelSelectionError):
            self.install()
        self.assertFalse(self.data_root.exists())

    def test_declared_protected_subdirectories_are_rejected(self):
        old = self.source.parent / "model.xml"
        target = self.source.parent / "configs" / "model.xml"
        target.parent.mkdir()
        old.rename(target)
        self.document["artifacts"][0]["path"] = "configs/model.xml"
        self.save()
        with self.assertRaises(local.ModelSelectionError):
            self.install()
        self.assertFalse(self.data_root.exists())

    def test_incomplete_copy_is_retained_and_never_selectable_or_overwritten(self):
        with patch.object(local, "_copy_asset", side_effect=OSError("模拟复制失败")), \
             self.assertRaises(local.ModelSelectionError):
            self.install("incomplete")
        directory = self.installed_path("incomplete")
        self.assertTrue(directory.is_dir())
        self.assertFalse((directory / "manifest.json").exists())
        self.assertEqual(local.list_models(self.data_root), [])
        with self.assertRaises(local.ModelSelectionError):
            self.install("incomplete")
        with self.assertRaises(local.ModelSelectionError):
            self.resolve("incomplete")

    def test_handle_ctime_difference_does_not_reject_unchanged_source(self):
        original = os.fstat

        def handle_stat(fd):
            value = original(fd)
            return SimpleNamespace(st_dev=value.st_dev, st_ino=value.st_ino, st_size=value.st_size,
                                   st_mtime_ns=value.st_mtime_ns, st_ctime_ns=value.st_ctime_ns + 10_000_000)

        with patch.object(local.os, "fstat", side_effect=handle_stat):
            row = self.install("handle-ctime")
        self.assertTrue(row["usable"])
        self.assertEqual(local.list_models(self.data_root), [row])

    def test_changed_handle_size_or_mtime_still_rejects_source(self):
        original = os.fstat
        for field in ("st_size", "st_mtime_ns"):
            def handle_stat(fd):
                value = original(fd)
                fields = {name: getattr(value, name) for name in
                          ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}
                fields[field] += 1
                return SimpleNamespace(**fields)
            with self.subTest(field=field), patch.object(local.os, "fstat", side_effect=handle_stat), \
                 self.assertRaises(local.ModelSelectionError):
                self.install("handle-changed")
            self.assertFalse(self.data_root.exists())

    def test_source_change_during_copy_leaves_no_manifest(self):
        original = local._copy_asset
        changed = False

        def copy_and_change(source, target, entry):
            nonlocal changed
            original(source, target, entry)
            if not changed:
                changed = True
                self.document["provenance"]["changed"] = True
                self.save()

        with patch.object(local, "_copy_asset", side_effect=copy_and_change), \
             self.assertRaises(local.ModelSelectionError):
            self.install("changed-source")
        directory = self.installed_path("changed-source")
        self.assertTrue((directory / "model.xml").exists())
        self.assertFalse((directory / "manifest.json").exists())

    def test_source_artifact_changed_after_copy_is_rechecked(self):
        original = local._copy_asset

        def copy_and_change(source, target, entry):
            original(source, target, entry)
            if entry["role"] == "model":
                source.write_bytes(b"changed")

        with patch.object(local, "_copy_asset", side_effect=copy_and_change), \
             self.assertRaises(local.ModelSelectionError):
            self.install("changed-asset")
        self.assertFalse((self.installed_path("changed-asset") / "manifest.json").exists())

    def test_case_aliases_and_collisions_are_rejected_without_platform_assumptions(self):
        self.install("egg-case")
        with self.assertRaises(local.ModelSelectionError):
            self.resolve("EGG-CASE")
        original = local._names
        store = self.data_root / "models" / "perception"

        def collision(path):
            names = original(path)
            if path == store:
                names["egg-case"] = ["egg-case", "EGG-CASE"]
            return names

        with patch.object(local, "_names", side_effect=collision):
            self.assertTrue(all(not row["usable"] for row in local.list_models(self.data_root)))
            with self.assertRaises(local.ModelSelectionError):
                self.resolve("egg-case")

    def test_asset_case_collision_is_unusable(self):
        self.install("asset-case")
        original = local._names
        directory = self.installed_path("asset-case")

        def collision(path):
            names = original(path)
            if path == directory:
                names["model.xml"] = ["model.xml", "MODEL.XML"]
            return names

        with patch.object(local, "_names", side_effect=collision):
            self.assertFalse(local.list_models(self.data_root)[0]["usable"])
            with self.assertRaises(local.ModelSelectionError):
                self.resolve("asset-case")

    def test_junctions_rejected_at_root_store_model_manifest_and_assets(self):
        self.install("junction-test")
        directory = self.installed_path("junction-test")
        original = Path.lstat
        for target in (self.data_root, self.data_root / "models", directory,
                       directory / "manifest.json", directory / "model.xml"):
            def lstat(path, *args, **kwargs):
                result = original(path, *args, **kwargs)
                if path == target:
                    return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=0x400)
                return result
            with self.subTest(target=target.name), patch.object(Path, "lstat", lstat):
                with self.assertRaises(local.ModelSelectionError):
                    self.resolve("junction-test")
        source = self.source

        def source_link(path, *args, **kwargs):
            if path == source:
                return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400)
            return original(path, *args, **kwargs)

        with patch.object(Path, "lstat", source_link), self.assertRaises(local.ModelSelectionError):
            self.install("source-link")
        self.assertFalse(self.installed_path("source-link").exists())

    def test_symbolic_link_model_and_install_parent_rejected(self):
        self.install("real")
        link = self.installed_path("linked")
        try:
            link.symlink_to(self.installed_path("real"), target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("当前平台不允许创建符号链接")
        with self.assertRaises(local.ModelSelectionError):
            self.resolve("linked")
        other = self.root / "linked-data"
        other.symlink_to(self.data_root, target_is_directory=True)
        with self.assertRaises(local.ModelSelectionError):
            local.install_model(self.source, other, artifact_id="no-write")
        self.assertFalse(self.installed_path("no-write").exists())

    def test_cli_requires_source_and_root_and_returns_safe_json(self):
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as error:
            install_main([])
        self.assertEqual(error.exception.code, 2)
        output = io.StringIO()
        argv = ["--source", str(self.source), "--data-root", str(self.data_root), "--id", "cli-model"]
        with patch("sys.stdout", new=output):
            self.assertEqual(install_main(argv), 0)
        row = json.loads(output.getvalue())
        self.assertEqual(row["id"], "cli-model")
        self.assertNotIn(str(self.root), output.getvalue())
        errors = io.StringIO()
        with patch("sys.stderr", new=errors):
            self.assertEqual(install_main(argv), 2)
        self.assertEqual(json.loads(errors.getvalue())["reason"], "destination_exists")

    def test_imports_do_not_load_runtime_image_capture_or_input_modules(self):
        original_import = builtins.__import__
        original_module = importlib.import_module
        forbidden = ("numpy", "openvino", "cv2", "PIL", "torch", "onnxruntime", "pynput",
                     "win32api", "src.core", "src.inference.adapters", "src.perception.preprocess")

        def check(name):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                raise AssertionError(f"不应导入运行时：{name}")

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            resolved = resolve_name("." * level + name, globals["__package__"]) if level else name
            check(resolved)
            return original_import(name, globals, locals, fromlist, level)

        def guarded_module(name, *args, **kwargs):
            check(name)
            return original_module(name, *args, **kwargs)

        with patch.dict(sys.modules):
            sys.modules.pop("src.inference.local_models", None)
            with patch("builtins.__import__", side_effect=guarded_import), \
                 patch("importlib.import_module", side_effect=guarded_module):
                module = importlib.import_module("src.inference.local_models")
                self.assertEqual(module.resolve_selection(object(), {})["mode"], EXISTING)
                self.assertEqual(module.list_models(self.root / "missing"), [])


if __name__ == "__main__":
    unittest.main()
