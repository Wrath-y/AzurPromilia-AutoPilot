"""白壳显式安装合同；全部文件和目标均位于临时目录，不访问真实 data-root。"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_icon_baseline import ANCHOR, egg_fixture
from src import experiment_registry as registry
from src.perception.icons import install as installer
from src.perception.icons.baseline import load_template
from tools.install_perception_model import main
from tools.prepare_icon_baseline import prepare_template


class ShellInstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image, foreground = egg_fixture()
        frame, mask = self.root / "frame.png", self.root / "reviewed.png"
        for path, pixels in ((frame, image), (mask, foreground)):
            ok, encoded = cv2.imencode(".png", pixels)
            self.assertTrue(ok)
            path.write_bytes(encoded.tobytes())
        self.source = prepare_template(frame, (0, 0, 44, 40), ANCHOR, self.root / "source",
                                       foreground_mask_path=mask, encounter_id="synthetic-install",
                                       frame_sequence=1, reference_status="stable-shell")
        self.data = self.root / "destination"
        self.target = self.data / registry.SHELL_TEMPLATE_RELATIVE
        self.document = json.loads(self.source.read_text(encoding="utf-8"))

    def write_document(self):
        self.source.write_text(json.dumps(self.document, ensure_ascii=False, indent=3), encoding="utf-8")

    def install(self):
        return installer.install_shell_template(self.source, self.data)

    def assert_rejected(self, reason=None):
        with self.assertRaises(installer.ShellTemplateInstallError) as caught:
            self.install()
        if reason:
            self.assertEqual(caught.exception.reason, reason)
        self.assertFalse(self.target.parent.exists())

    def test_preserves_raw_manifest_all_assets_and_provenance_without_extra_files(self):
        # source.path 故意指向不存在的路径，安装只保留来源声明。
        self.document["source"]["path"] = str(self.root / "never-read.png")
        self.document["provenance"] = {"license": "unreviewed", "note": "合成素材"}
        self.document["calibration"] = {"calibration_id": "synthetic-only", "approved": False}
        # 覆盖合法子目录复制。
        record = self.document["assets"]["comparison"]
        nested = self.source.parent / "preview"
        nested.mkdir()
        (self.source.parent / record["path"]).rename(nested / "comparison.png")
        record["path"] = "preview/comparison.png"
        self.write_document()
        (self.source.parent / "extra.txt").write_text("不得复制", encoding="utf-8")
        raw = self.source.read_bytes()
        result = self.install()
        self.assertEqual(self.target.read_bytes(), raw)
        self.assertEqual(result["id"], "egg-shell-v1")
        self.assertTrue(result["development"])
        self.assertFalse(result["selection_changed"])
        self.assertEqual(result["calibration"], self.document["calibration"])
        self.assertEqual(result["status"], self.document["status"])
        self.assertEqual(result["template_id"], load_template(self.target).template_id)
        self.assertEqual(result["manifest_sha256"], hashlib.sha256(raw).hexdigest())
        expected = {"manifest.json"} | {record["path"] for record in self.document["assets"].values()}
        actual = {path.relative_to(self.target.parent).as_posix()
                  for path in self.target.parent.rglob("*") if path.is_file()}
        self.assertEqual(actual, expected)
        for record in self.document["assets"].values():
            self.assertEqual((self.target.parent / record["path"]).read_bytes(),
                             (self.source.parent / record["path"]).read_bytes())

    def test_existing_destination_is_never_modified_even_when_empty(self):
        self.target.parent.mkdir(parents=True)
        self.assertRaises(installer.ShellTemplateInstallError, self.install)
        self.assertTrue(self.target.parent.is_dir())
        sentinel = self.target.parent / "keep.txt"
        sentinel.write_bytes(b"existing")
        with self.assertRaises(installer.ShellTemplateInstallError) as caught:
            self.install()
        self.assertEqual(caught.exception.reason, "destination_exists")
        self.assertEqual(sentinel.read_bytes(), b"existing")
        self.assertEqual(list(self.target.parent.iterdir()), [sentinel])

    def test_tampered_preview_and_template_contract_fail_before_creation(self):
        preview = self.source.parent / self.document["assets"]["comparison"]["path"]
        original = preview.read_bytes()
        preview.write_bytes(original + b"tampered")
        self.assert_rejected("invalid_manifest")
        preview.write_bytes(original)
        self.document["template_id"] = "wrong"
        self.write_document()
        self.assert_rejected("invalid_manifest")
        self.assertFalse(self.data.exists())

    def test_paths_escape_reserved_names_case_and_directory_collisions_fail(self):
        original = json.loads(json.dumps(self.document))
        for path in ("../outside.png", "C:/outside.png", "/outside.png", "CON.png", "LPT¹.png",
                     "mask.png.", "dir\\mask.png", "a/../mask.png", "Manifest.json", "MASK.png"):
            with self.subTest(path=path):
                self.document = json.loads(json.dumps(original))
                self.document["assets"]["comparison"]["path"] = path
                self.write_document()
                self.assert_rejected()
        for path in ("mask.png/child.png", "mask.png"):
            self.document = json.loads(json.dumps(original))
            self.document["assets"]["comparison"]["path"] = path
            self.write_document()
            self.assert_rejected("case_collision")

    def test_manifest_asset_count_and_byte_budgets_fail_before_loading(self):
        raw = self.source.read_bytes()
        with mock.patch.object(installer, "_load", side_effect=AssertionError("预算检查必须先于解码")):
            self.source.write_bytes(b" " * (registry.SHELL_MANIFEST_MAX_BYTES + 1))
            self.assert_rejected("size_limit")
            self.source.write_bytes(raw)
            for index in range(registry.SHELL_MAX_ASSETS + 1):
                self.document["assets"][f"extra-{index}"] = self.document["assets"]["comparison"]
            self.write_document()
            self.assert_rejected("asset_limit")
            self.source.write_bytes(raw)
            with mock.patch.object(registry, "SHELL_MAX_ASSET_BYTES", 1):
                self.assert_rejected("size_limit")
            with mock.patch.object(registry, "SHELL_MAX_TOTAL_BYTES", 1):
                self.assert_rejected("size_limit")

    def test_oversized_template_rejected_before_destination_creation(self):
        template = SimpleNamespace(mask=SimpleNamespace(shape=(65, 44)), label="egg")
        with mock.patch.object(installer, "load_template", return_value=template):
            self.assert_rejected("size_limit")

    def test_reparse_point_on_source_or_destination_ancestor_is_rejected(self):
        # 模拟 Windows reparse 属性，避免测试需要创建 junction 的系统权限。
        self.data.mkdir()
        original = Path.lstat
        for blocked in (self.source.parent, self.data):
            def lstat(path, *args, **kwargs):
                info = original(path, *args, **kwargs)
                if path == blocked:
                    return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
                return info
            with self.subTest(blocked=blocked.name), mock.patch.object(Path, "lstat", lstat):
                self.assert_rejected("unsafe_path")

    def test_symlink_source_or_destination_is_rejected_when_supported(self):
        link = self.root / "linked"
        try:
            link.symlink_to(self.source.parent, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("当前系统无符号链接权限")
        with self.assertRaises(installer.ShellTemplateInstallError):
            installer.install_shell_template(link / self.source.name, self.data)
        with self.assertRaises(installer.ShellTemplateInstallError):
            installer.install_shell_template(self.source, link / "target")
        self.assertFalse((self.source.parent / "target").exists())

    def test_copy_failure_cleans_only_owned_files_and_keeps_existing_parent(self):
        self.data.mkdir()
        sentinel = self.data / "keep.txt"
        sentinel.write_bytes(b"existing")
        original = installer._copy_asset
        calls = 0

        def fail(source, target, entry, files):
            nonlocal calls
            self.assertFalse(self.target.exists(), "清单必须最后发布")
            calls += 1
            original(source, target, entry, files)
            if calls == 2:
                raise OSError("synthetic copy failure")

        with mock.patch.object(installer, "_copy_asset", side_effect=fail):
            self.assert_rejected("installation_io_error")
        self.assertEqual(list(self.data.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"existing")

    def test_failed_post_install_validation_cleans_manifest_and_keeps_foreign_file(self):
        original = installer._load

        def fail(path):
            if path == self.target:
                (self.target.parent / "foreign.txt").write_bytes(b"not ours")
                raise ValueError("synthetic final verification failure")
            return original(path)

        with mock.patch.object(installer, "_load", side_effect=fail):
            with self.assertRaises(installer.ShellTemplateInstallError):
                self.install()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.target.parent.iterdir()), [self.target.parent / "foreign.txt"])
        self.assertEqual((self.target.parent / "foreign.txt").read_bytes(), b"not ours")

    def test_source_change_during_copy_is_detected_and_cleaned(self):
        original = installer._copy_asset
        for change in ("manifest", "asset"):
            original_manifest = self.source.read_bytes()
            asset = self.source.parent / self.document["assets"]["comparison"]["path"]
            original_asset = asset.read_bytes()
            altered = False

            def change_source(source, target, entry, files):
                nonlocal altered
                original(source, target, entry, files)
                if not altered:
                    altered = True
                    if change == "manifest":
                        self.source.write_bytes(original_manifest + b" ")
                    else:
                        asset.write_bytes(original_asset + b"changed")

            with self.subTest(change=change), mock.patch.object(installer, "_copy_asset", side_effect=change_source):
                self.assert_rejected("source_changed")
            self.source.write_bytes(original_manifest)
            asset.write_bytes(original_asset)

    def test_cli_default_model_unchanged_shell_id_rejected_and_shell_resource_limit_used(self):
        args = ["--source", str(self.source), "--data-root", str(self.data)]
        with mock.patch("src.inference.local_models.install_model", return_value={"id": "old"}) as model:
            with mock.patch("tools.install_perception_model._shell_resources") as resources:
                with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                    self.assertEqual(main(args), 0)
                self.assertEqual(json.loads(output.getvalue()), {"id": "old"})
                model.assert_called_once_with(self.source, self.data, artifact_id=None)
                resources.assert_not_called()
        with mock.patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as caught:
                main(args + ["--kind", "shell", "--id", "egg-shell-v1"])
            self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.data.exists())
        with mock.patch("tools.install_perception_model._shell_resources", return_value={"enforced": True}) as resources:
            with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(main(args + ["--kind", "shell"]), 0)
            resources.assert_called_once_with()
            result = json.loads(output.getvalue())
            self.assertEqual(result["kind"], "shell")
            self.assertFalse(result["selection_changed"])
            self.assertIn("开发影子", result["message"])


if __name__ == "__main__":
    unittest.main()
