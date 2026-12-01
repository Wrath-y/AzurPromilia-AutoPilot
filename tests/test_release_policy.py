"""Release/offline engineering tests using isolated roots, never import app."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release = load_tool("check_release")
offline = load_tool("check_offline")


class FakeMetadata(dict):
    def get_all(self, name, default=None):
        value = self.get(name)
        if value is None:
            return default
        return value if isinstance(value, list) else [value]


class FakeDistribution:
    def __init__(self, directory, name="unknown-extra", files=None):
        self.directory = directory
        self.metadata = FakeMetadata({"Name": name, "License": "Outer-license-only",
                                      "Classifier": ["License :: fake-evidence"],
                                      "License-File": ["LICENSE.txt"]})
        self.version = "1.2.3"
        self.files = files

    def locate_file(self, value):
        return self.directory / value


def empty_inventory():
    return {"distributions": [], "components": [], "errors": [], "python_runtime": {}, "limitations": []}


class ReleasePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="skibo-release-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.paths = {
            "app.py": b"raise RuntimeError('app must not run')\n",
            "src/core/safe.py": b"answer = 42\n",
            "assets/icons/fluent/Play_black.svg": b"<svg>synthetic MIT test fixture</svg>",
            "assets/icons/fluent/LICENSE": b"MIT License test fixture\n",
            "uv.lock": b'version = 1\n[[package]]\nname = "demo"\nversion = "1.0"\n',
            "pyproject.toml": b'[project]\nname="demo"\nversion="1.0"\ndependencies=[]\n',
        }
        entries = []
        for path, raw in self.paths.items():
            self.put(path, raw)
            category = "fluent-mit" if path.startswith("assets/") else "engineering" if path in {"uv.lock", "pyproject.toml"} else "project-source"
            entry = {"path": path, "category": category, "license": "MIT-test-fixture" if category == "fluent-mit" else "NOASSERTION"}
            if category == "fluent-mit":
                entry["sha256"] = hashlib.sha256(raw).hexdigest()
            entries.append(entry)
        self.policy = {"schema": 1, "files": entries, "approval_file": "docs/release-approvals.json",
                       "unavailable_features": [{"feature": "map", "reason": "unverified rights"}]}
        self.save_policy()
        self.output = self.base / "staged"

    def put(self, path, data):
        target = self.root.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data if isinstance(data, bytes) else data.encode())
        return target

    def save_policy(self):
        self.put("release-policy.json", json.dumps(self.policy))

    def audit(self, commercial=False, approvals=None):
        with mock.patch.object(release, "distribution_inventory", return_value=empty_inventory()):
            return release.audit_release(self.root, commercial=commercial, approvals_path=approvals)

    def test_explicit_subset_and_file_hashes(self):
        report = self.audit()
        self.assertTrue(report["engineering_subset_ok"])
        self.assertTrue(report["read_only"])
        self.assertFalse(report["commercial_ok"])
        self.assertEqual({f["path"] for f in report["files"]}, set(self.paths))
        for entry in report["files"]:
            self.assertEqual(entry["sha256"], hashlib.sha256(self.paths[entry["path"]]).hexdigest())
            self.assertTrue(entry["license"])
        release.build_staging(self.root, self.output, report)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["files"], report["files"])
        self.assertEqual(manifest["subset_sha256"], release.canonical_digest(manifest["files"]))
        self.assertIn("sbom", manifest)
        self.assertFalse(manifest["commercial_ok"])
        self.assertTrue(release.verify_staging(self.output)["ok"])

    def test_new_desktop_sources_and_pinned_frontend_bundle_stage(self):
        additions = [('app_desktop.py', 'project-source', b'# safe fixture'),
                     ('skibo/server/app.py', 'project-source', b'# safe fixture'),
                     ('skibo/desktop_close.py', 'project-source', b'# safe fixture'),
                     ('frontend/src/App.tsx', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/lib/desktop-close-state.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/lib/useDesktopCloseGuard.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/map/CoverageLayer.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/map/coverage-mask.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/map/coordinate-guides.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/map/CoordinateGuideLayer.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/map/landmarks.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/map/MapLegend.tsx', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/discoveries/DiscoveryEvidence.tsx', 'frontend-source', b'export const demo = 1'),
                     ('frontend/src/features/discoveries/evidence.ts', 'frontend-source', b'export const demo = 1'),
                     ('frontend/package.json', 'engineering', b'{"private":true}'),
                     ('frontend/scripts/check-config-writes.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/check-patrol-state.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/check-live-state.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/check-coverage-mask.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/check-desktop-close.mjs', 'engineering', b'# fixture'),
                     ('tests/test_native_close.py', 'engineering', b'# fixture'),
                     ('tools/check_native_close.py', 'engineering', b'# fixture'),
                     ('tools/desktop_fixture.py', 'engineering', b'# fixture'),
                     ('tests/test_desktop_artifact.py', 'engineering', b'# fixture'),
                     ('tools/check_frontend_ui.py', 'engineering', b'# fixture'),
                     ('tools/frontend_ui_fixture.py', 'engineering', b'# fixture'),
                     ('tests/test_frontend_ui.py', 'engineering', b'# fixture'),
                     ('tests/test_capture_backends.py', 'engineering', b'# fixture'),
                     ('src/core/wgc_capture.py', 'project-source', b'# fixture'),
                     ('frontend/scripts/check-ui-flows.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/ui-flows.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/check-refresh-cycle.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/check-renderer-lifetime.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/check-coordinate-guides.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/map-aids-flows.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/check-discovery-evidence.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/discovery-evidence-flows.mjs', 'engineering', b'// fixture'),
                     ('tests/test_discovery_evidence.py', 'engineering', b'# fixture'),
                     ('tools/check_map_performance.py', 'engineering', b'# fixture'),
                     ('tools/map_performance_fixture.py', 'engineering', b'# fixture'),
                     ('tools/map_performance_metrics.py', 'engineering', b'# fixture'),
                     ('tests/test_map_performance.py', 'engineering', b'# fixture'),
                     ('frontend/scripts/map-performance-flows.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/check-map-performance.mjs', 'engineering', b'# fixture'),
                     ('frontend/scripts/check-map-readiness.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/map-startup-flows.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/check-name-layout.mjs', 'engineering', b'// fixture'),
                     ('frontend/scripts/name-label-flows.mjs', 'engineering', b'// fixture'),
                     ('frontend/src/features/map/name-layout.ts', 'frontend-source', b'export const names = []'),
                     ('frontend/src/features/map/NameLabelLayer.ts', 'frontend-source', b'export class Names {}'),
                     ('frontend/src/lib/map-readiness.ts', 'frontend-source', b'export const ready = true'),
                     ('frontend/src/components/shell/MapReadinessPanel.tsx', 'frontend-source', b'export const ready = true'),
                     ('docs/frontend/INCREMENTAL_FOLLOWUP.md', 'engineering', b'# fixture'),
                     ('docs/frontend/FUNCTIONAL_BACKLOG.md', 'engineering', b'# fixture'),
                     ('tests/test_map_upload.py', 'engineering', b'# fixture'),
                     ('tests/test_data_root.py', 'engineering', b'# fixture'),
                     ('docs/frontend/UI_PARITY_MATRIX.json', 'engineering', b'{}'),
                     ('frontend/dist/index.html', 'frontend-build', b'<html>fixture</html>'),
                     ('frontend/dist/assets/demo.js', 'frontend-build', b'console.log(1)')]
        for path, category, content in additions:
            self.put(path, content)
            entry = {'path': path, 'category': category, 'license': 'NOASSERTION; fixture only'}
            if category == 'frontend-build':
                entry['sha256'] = hashlib.sha256(content).hexdigest()
            self.policy['files'].append(entry)
        self.save_policy()
        report = self.audit()
        self.assertTrue(report['engineering_subset_ok'])
        self.assertFalse(report['commercial_ok'])
        self.assertNotIn('app_desktop.py', report['inventory']['unknown_files'])
        release.build_staging(self.root, self.output, report)
        self.assertEqual((self.output / 'frontend/dist/assets/demo.js').read_bytes(), b'console.log(1)')
        self.assertTrue(release.verify_staging(self.output)['ok'])

    def test_history_page_source_exception_does_not_allow_user_history(self):
        self.assertIsNone(release.denied_reason('frontend/src/features/history/HistoryPanel.tsx'))
        self.assertIsNone(release.denied_reason('frontend/src/features/history'))
        self.assertIsNotNone(release.denied_reason('frontend/src/features/history/user-record.json'))
        self.assertIsNotNone(release.denied_reason('history/HistoryPanel.tsx'))
        self.assertIsNotNone(release.denied_reason('checkpoints/history/summary.json'))

    def test_brand_icon_is_exact_hashed_path_not_a_generic_image_escape(self):
        self.assertTrue(release.permitted_family('assets/brand/kibo-scan.ico', 'brand-original'))
        self.assertTrue(release.permitted_family('frontend/dist/favicon.svg', 'brand-original'))
        for path in ('assets/brand/png/kibo-scan-1024.png', 'assets/map/felis.png', 'assets/images/1.png',
                     'frontend/dist/assets/other.svg'):
            self.assertFalse(release.permitted_family(path, 'brand-original'), path)
        self.put('assets/brand/kibo-scan.ico', b'\x00\x00\x01\x00')
        self.policy['files'].append({'path': 'assets/brand/kibo-scan.ico', 'category': 'brand-original',
                                     'license': 'NOASSERTION; fixture'})
        self.save_policy()
        with self.assertRaises(release.PolicyError):
            release.load_policy(self.root)

    def test_frontend_build_requires_hash_and_rejects_modified_bundle(self):
        path = 'frontend/dist/assets/demo.js'
        self.put(path, b'original')
        entry = {'path': path, 'category': 'frontend-build', 'license': 'NOASSERTION'}
        self.policy['files'].append(entry)
        self.save_policy()
        with self.assertRaises(release.PolicyError):
            release.load_policy(self.root)
        entry['sha256'] = hashlib.sha256(b'original').hexdigest()
        self.save_policy()
        self.assertTrue(self.audit()['engineering_subset_ok'])
        self.put(path, b'changed')
        with self.assertRaises(release.PolicyError):
            self.audit()

    def test_frontend_asset_family_does_not_allow_arbitrary_binaries(self):
        for path, category in [('frontend/dist/assets/unreviewed.exe', 'frontend-build'),
                               ('frontend/dist/assets/model.onnx', 'frontend-build'),
                               ('frontend/src/secret.json', 'frontend-source'),
                               ('frontend/scripts/not-reviewed.mjs', 'engineering'),
                               ('docs/frontend/not-reviewed.json', 'engineering'),
                               ('docs/frontend/UI_PARITY_AUDIT.md', 'engineering'),
                               ('out/build/app_desktop.py', 'project-source')]:
            with self.subTest(path=path):
                entry = {'path': path, 'category': category, 'license': 'MIT', 'sha256': '0' * 64}
                policy = copy.deepcopy(self.policy)
                policy['files'].append(entry)
                with self.assertRaises(release.PolicyError):
                    release.validate_policy(policy)

    def test_local_packaging_outputs_and_browser_traces_are_not_scanned(self):
        self.put('out/build-env/secret.txt', b'private')
        self.put('.playwright-cli/trace.json', b'private')
        self.put('frontend/tsconfig.tsbuildinfo', b'cache')
        inventory = self.audit()['inventory']
        self.assertIn('out', inventory['excluded_directory_entries'])
        self.assertIn('.playwright-cli', inventory['excluded_directory_entries'])
        self.assertNotIn('out/build-env/secret.txt', inventory['unknown_files'])
        self.assertIn('frontend/tsconfig.tsbuildinfo', inventory['excluded_files'])

    def test_frontend_dependency_inventory_checks_lock_and_keeps_missing_license(self):
        tool = load_tool('check_frontend_dependencies')
        self.put('frontend/package-lock.json', json.dumps({'packages': {'': {},
            'node_modules/demo': {'version': '1.0'}, 'node_modules/dev-only': {'version': '1', 'dev': True}}}))
        self.put('frontend/node_modules/demo/package.json', '{"name":"demo","version":"1.0","license":"MIT"}')
        self.put('frontend/node_modules/demo/LICENSE', 'MIT fixture')
        result = tool.inspect(self.root)
        self.assertTrue(result['ok'])
        self.assertEqual(len(result['packages']), 1)
        self.assertEqual(result['packages'][0]['license_files'][0]['sha256'], hashlib.sha256(b'MIT fixture').hexdigest())
        self.put('frontend/node_modules/demo/package.json', '{"name":"demo","version":"1.0"}')
        result = tool.inspect(self.root)
        self.assertFalse(result['ok'])
        self.assertEqual(result['packages'][0]['license'], 'NOASSERTION')

    def test_unknown_pyc_history_user_data_never_staged(self):
        private = ["src/core/__pycache__/safe.cpython-312.pyc", "src/core/rogue.py",
                   "src/core/originals/safe.py", "src/core/safe.backup-20260101.py",
                   "logs/audit/run.py", "originals/app.py", "vendor-source/engine.py",
                   "checkpoints/run/summary.json", "configs/user.json", "cache/data",
                   "special_kibo_outputs/report.json", ".venv/secret.pyc", "icons/game.png",
                   "assets/map/map.png", "assets/images/template.png", "assets/lang/home.json",
                   "assets/ocrfix/test.json", "assets/ocr_fix/test.json",
                   "assets/icons/fluent/unreviewed.svg"]
        for path in private:
            self.put(path, b"private historical/unknown fixture")
        report = self.audit()
        self.assertIn("src/core/rogue.py", report["inventory"]["unknown_files"])
        release.build_staging(self.root, self.output, report)
        actual = {p.relative_to(self.output).as_posix() for p in self.output.rglob("*") if p.is_file()}
        self.assertEqual(actual, set(self.paths) | {"manifest.json"})
        for path in private:
            self.assertFalse((self.output / path).exists(), path)

    def test_traversal_absolute_windows_and_wildcard_policy_rejected(self):
        for path in ("../outside.py", "src/../../outside.py", "/app.py", "C:/app.py", "src\\evil.py", "src//x.py", "src/./x.py", "src/*.py", "src", "src/CON.py", "src/space .py."):
            with self.subTest(path=path):
                policy = copy.deepcopy(self.policy)
                policy["files"].append({"path": path, "category": "project-source", "license": "NOASSERTION"})
                self.put("release-policy.json", json.dumps(policy))
                with self.assertRaises(release.PolicyError):
                    release.load_policy(self.root)

    def test_deny_overrides_whitelist_and_self_owned_claim(self):
        for path, category in (("src/originals/x.py", "project-source"), ("src/core/x.pyc", "project-source"),
                               ("src/core/x.orig", "project-source"), ("src/core/x.backup.py", "project-source"),
                               ("assets/map/owned.json", "self-owned"), ("icons/icon.png", "engineering"),
                               ("logs/audit/readme.py", "project-source")):
            with self.subTest(path=path):
                self.policy["files"].append({"path": path, "category": category, "license": "MIT"})
                self.save_policy()
                with self.assertRaises(release.PolicyError):
                    release.load_policy(self.root)
                self.policy["files"].pop()

    def test_fluent_notice_is_mandatory_and_case_duplicates_rejected(self):
        self.policy["files"] = [e for e in self.policy["files"] if e["path"] != "assets/icons/fluent/LICENSE"]
        self.save_policy()
        with self.assertRaisesRegex(release.PolicyError, "require the pinned bundled LICENSE"):
            release.load_policy(self.root)
        self.policy["files"].append({"path": "src/core/Safe.py", "category": "project-source", "license": "NOASSERTION"})
        self.save_policy()
        with self.assertRaisesRegex(release.PolicyError, "case-colliding"):
            release.load_policy(self.root)

    def test_modified_pinned_mit_asset_blocked(self):
        self.put("assets/icons/fluent/Play_black.svg", b"different bytes or third-party replacement")
        with self.assertRaisesRegex(release.PolicyError, "hash mismatch"):
            self.audit()
        self.assertFalse(self.output.exists())

    def test_missing_subset_file_blocks(self):
        (self.root / "src/core/safe.py").unlink()
        with self.assertRaisesRegex(release.PolicyError, "Missing"):
            self.audit()

    def test_existing_target_refuses_overwrite(self):
        self.output.mkdir()
        marker = self.output / "keep"
        marker.write_text("do not overwrite")
        with self.assertRaisesRegex(release.PolicyError, "already exists"):
            release.build_staging(self.root, self.output, self.audit())
        self.assertEqual(marker.read_text(), "do not overwrite")

    def test_output_must_be_explicit_absolute_safe_location(self):
        for path in (Path("relative-stage"), self.root / "configs/new", self.root.parent / "project-new/no-parent", self.root):
            with self.subTest(path=str(path)):
                with self.assertRaises(release.PolicyError):
                    release.build_staging(self.root, path, self.audit())
        self.assertFalse((self.root / "configs/new").exists())

    def test_source_changed_since_audit_never_creates_target(self):
        report = self.audit()
        self.put("src/core/safe.py", b"changed = True\n")
        with self.assertRaisesRegex(release.PolicyError, "changed since"):
            release.build_staging(self.root, self.output, report)
        self.assertFalse(self.output.exists())

    def test_symlink_source_cannot_escape(self):
        outside = self.base / "outside.py"
        outside.write_text("do not include")
        source = self.root / "src/core/safe.py"
        source.unlink()
        try:
            source.symlink_to(outside)
        except OSError as exc:
            self.skipTest(f"OS denies symlink creation: {exc}")
        with self.assertRaisesRegex(release.PolicyError, "Symlink"):
            self.audit()

    def test_hash_tamper_unknown_file_and_traversal_manifest_detected(self):
        release.build_staging(self.root, self.output, self.audit())
        target = self.output / "src/core/safe.py"
        target.write_text("tampered")
        result = release.verify_staging(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("Hash/size" in e for e in result["errors"]))
        target.write_bytes(self.paths["src/core/safe.py"])
        (self.output / "unexpected.pyc").write_bytes(b"private")
        self.assertFalse(release.verify_staging(self.output)["ok"])
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][0]["path"] = "../outside.py"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(release.PolicyError):
            release.verify_staging(self.output)

    def test_unapproved_commercial_fails_with_precise_gates(self):
        approvals = self.put("docs/release-approvals.json", json.dumps({"schema": 1, "approvals": [
            {"gate": g, "status": "unapproved"} for g in release.REQUIRED_GATES]}))
        report = self.audit(commercial=True, approvals=approvals)
        self.assertFalse(report["ok"])
        self.assertFalse(report["commercial_ok"])
        self.assertEqual({gap["gate"] for gap in report["rights_gaps"]}, set(release.REQUIRED_GATES))
        self.assertTrue(all(gap["reason"] for gap in report["rights_gaps"]))
        with self.assertRaisesRegex(release.PolicyError, "commercial release remains blocked"):
            release.build_staging(self.root, self.output, report)
        self.assertFalse(self.output.exists())

    def test_bad_approvals_never_become_authorization(self):
        for data in ({"schema": 1, "approved": True}, {"schema": True, "approvals": []},
                     {"schema": 1, "approvals": [{"gate": "source_agpl", "status": "approved", "license": "MIT"}]},
                     {"schema": 1, "approvals": [{"gate": "wildcard", "status": "approved"}]}):
            with self.subTest(data=data):
                path = self.put("docs/release-approvals.json", json.dumps(data))
                report = self.audit(commercial=True, approvals=path)
                self.assertFalse(report["ok"])
                self.assertEqual(report["approvals"]["status"], "unapproved")
                self.assertTrue(report["approvals"]["errors"])

    def test_bound_evidence_record_is_still_not_legal_grant(self):
        report = self.audit()
        evidence = self.put("docs/rights-evidence.txt", "synthetic unverified assertion")
        record = {"gate": "source_agpl", "status": "approved", "reviewer": "test-only",
                  "basis": "synthetic", "scope": "exact-subset-and-policy",
                  "policy_sha256": report["policy_sha256"], "subset_sha256": report["subset_sha256"],
                  "evidence": "docs/rights-evidence.txt", "evidence_sha256": release.sha256_file(evidence)}
        path = self.put("docs/release-approvals.json", json.dumps({"schema": 1, "approvals": [record]}))
        result = self.audit(commercial=True, approvals=path)
        self.assertEqual(result["approvals"]["records"][0]["status"], "recorded-not-verified")
        self.assertFalse(result["ok"])
        self.assertFalse(result["commercial_ok"])
        record["evidence"] = "../outside.txt"
        path.write_text(json.dumps({"schema": 1, "approvals": [record]}))
        self.assertTrue(self.audit(commercial=True, approvals=path)["approvals"]["errors"])

    def test_cli_default_read_only_and_missing_output_errors(self):
        before = {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with mock.patch.object(release, "distribution_inventory", return_value=empty_inventory()), mock.patch("builtins.print") as output:
            self.assertEqual(release.main(["--root", str(self.root)]), 0)
            result = json.loads(output.call_args.args[0])
            self.assertTrue(result["read_only"])
            self.assertEqual(release.main(["--root", str(self.root), "--commercial"]), 1)
            self.assertEqual(release.main(["build-staging", "--root", str(self.root)]), 2)
        after = {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(self.output.exists())

    def test_all_distributions_and_unknown_native_components_inventoried(self):
        distroot = self.base / "distribution"
        distroot.mkdir()
        payloads = {"component.dll": b"native", "component.pyd": b"extension", "component.a": b"static",
                    "codec.so.2": b"versioned", "LICENSE.txt": b"notice", "model.onnx": b"weight"}
        for value, raw in payloads.items():
            (distroot / value).write_bytes(raw)
        distributions = [FakeDistribution(distroot, name, list(payloads)) for name in
                         ("unknown-extra", "pynput", "PySide6_Essentials", "shiboken6", "opencv-python", "shapely")]
        sbom = release.distribution_inventory(distributions)
        self.assertEqual(len(sbom["distributions"]), len(distributions))
        self.assertFalse(sbom["errors"])
        for row in sbom["distributions"]:
            self.assertEqual(row["license_metadata"], "Outer-license-only")
            self.assertEqual(row["license_expression"], "NOASSERTION")
            self.assertEqual(len(row["native_binaries"]), 4)
            self.assertEqual(len(row["license_notices"]), 1)
            self.assertEqual(len(row["model_weights"]), 1)
            for evidence in row["native_binaries"] + row["license_notices"] + row["model_weights"]:
                self.assertEqual(evidence["sha256"], hashlib.sha256(payloads[evidence["path"]]).hexdigest())
                self.assertEqual(evidence["rights_status"], "unreviewed")
        for component in ("Qt", "pynput", "FFmpeg", "GEOS"):
            self.assertIn(component, {c["name"] for c in sbom["components"]})
        self.assertTrue(any("LGPL" in c["license_evidence"] for c in sbom["components"] if c["name"] == "FFmpeg"))

    def test_missing_native_record_or_binary_is_not_silently_ignored(self):
        no_files = FakeDistribution(self.base, files=None)
        missing = FakeDistribution(self.base, name="missing", files=["absent.dll"])
        sbom = release.distribution_inventory([no_files, missing])
        self.assertEqual(len(sbom["distributions"]), 2)
        self.assertEqual(len(sbom["errors"]), 2)
        self.assertIsNone(sbom["distributions"][0]["native_binaries"][0]["sha256"])

    def test_ast_and_history_are_read_only_and_never_import_app(self):
        self.put("checkpoints/run/summary.json", '{"route": [], "state": "old"}')
        self.put("logs/audit_test.py", "raise RuntimeError('historical tests never execute')")
        summary = self.root / "checkpoints/run/summary.json"
        before = summary.read_bytes()
        static = offline.ast_check(self.root)
        self.assertTrue(static["ok"])
        history = offline.history_check(self.root)
        self.assertEqual(history["count"], 1)
        self.assertTrue(history["ok"])
        self.assertEqual(before, summary.read_bytes())
        self.assertFalse((self.root / "configs").exists())
        self.put("tests/test_bad.py", "import app\n")
        self.assertFalse(offline.ast_check(self.root)["ok"])
        self.put("tests/test_bad.py", "from app import main\n")
        self.assertFalse(offline.ast_check(self.root)["ok"])

    @unittest.skipUnless(os.environ.get("SKIBO_OFFLINE_CHECK") == "1", "Input guard assertions only run inside guarded offline child")
    def test_offline_guard_allows_neutral_keys_but_blocks_channels_and_os_input(self):
        from pynput import keyboard, mouse
        from pynput.keyboard import Key, KeyCode
        import ctypes
        import win32api
        import win32gui
        self.assertEqual(KeyCode.from_char("w").char, "w")
        self.assertIsNotNone(Key.shift.value)
        for channel in (keyboard.Controller, keyboard.Listener, mouse.Controller, mouse.Listener):
            with self.assertRaisesRegex(RuntimeError, "live input channels"):
                channel()
        for operation, args in ((win32api.keybd_event, (0, 0, 0, 0)),
                                (win32api.SetCursorPos, ((0, 0),)),
                                (win32gui.PostMessage, (0, 0, 0, 0)),
                                (ctypes.windll.user32.SendInput, (0, None, 0)),
                                (ctypes.WinDLL("user32").mouse_event, (0, 0, 0, 0, 0))):
            with self.assertRaisesRegex(RuntimeError, "real OS input"):
                operation(*args)

    def test_invalid_history_json_and_ast_fail_visible(self):
        self.put("checkpoints/run/summary.json", "not json")
        self.assertFalse(offline.history_check(self.root)["ok"])
        self.put("src/core/safe.py", "broken = (\n")
        self.assertFalse(offline.ast_check(self.root)["ok"])


class RefreshPolicyTests(unittest.TestCase):
    setUp = ReleasePolicyTests.setUp
    put = ReleasePolicyTests.put
    save_policy = ReleasePolicyTests.save_policy
    audit = ReleasePolicyTests.audit

    def prepare_refresh(self):
        for value in release.ROOT_LICENSE_FILES | {"LICENSES/README.md"}:
            self.put(value, "synthetic license text, not authorization")
        body = b"third party original notice\xff"
        self.put("LICENSES/python/demo/LICENSE", body)
        self.put(release.LICENSE_CATALOG, json.dumps({"files": [{
            "path": "python/demo/LICENSE", "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest()}]}))
        self.put(release.BASELINE_FILE, json.dumps({"maps": {
            "felis": {"routes": [{}] * 12}, "sprout_valley": {"routes": [{}] * 12}}}))
        self.policy["commercial_status"] = "unapproved"
        self.policy["approved_policy_sha256"] = "old-approved-digest-must-not-rebind"
        self.policy["files"].append({"path": "src/retired.py", "category": "project-source",
                                     "license": "legacy evidence preserved in removed report"})
        self.save_policy()
        return load_tool("refresh_release_policy")

    def test_refresh_deterministic_scope_and_approval_preservation(self):
        tool = self.prepare_refresh()
        self.put("tools/audit_public_source.py", b"# exact protected source")
        self.put("tools/audit/user.py", b"# private")
        self.put("src/new.py", b"# new source")
        self.put("docs/unknown.json", b"{}")
        self.put("LICENSES/unindexed.json", b"{}")
        self.put("resources/unknown.json", b"{}")
        self.put("special_kibo_outputs/private.py", b"# user data")
        self.put("frontend/public/apap.svg", b"<svg/>")
        approvals = self.put("docs/release-approvals.json", '{"policy_sha256":"old"}')
        before = approvals.read_bytes()
        new, report = tool.refresh(self.root)
        again, same = tool.refresh(self.root)
        self.assertEqual(new, again)
        self.assertEqual(report, same)
        paths = {e["path"] for e in new["files"]}
        self.assertIn("tools/audit_public_source.py", paths)
        self.assertIn(release.BASELINE_FILE, paths)
        self.assertIn("LICENSES/python/demo/LICENSE", paths)
        self.assertNotIn("release-policy.json", paths)
        for value in ("tools/audit/user.py", "docs/unknown.json", "resources/unknown.json",
                      "special_kibo_outputs/private.py", "frontend/public/apap.svg", "LICENSES/unindexed.json"):
            self.assertNotIn(value, paths)
        old = {e["path"]: e for e in self.policy["files"]}
        for entry in new["files"]:
            self.assertEqual(entry["license"], old[entry["path"]]["license"] if entry["path"] in old else "NOASSERTION")
        self.assertEqual(new["commercial_status"], self.policy["commercial_status"])
        self.assertEqual(new["approved_policy_sha256"], self.policy["approved_policy_sha256"])
        self.assertEqual(approvals.read_bytes(), before)
        self.assertIn("src/retired.py", {e["path"] for e in report["removed"]})
        self.assertIn("LICENSES/unindexed.json", report["inventory"]["unknown_files"])
        self.assertNotIn("special_kibo_outputs/private.py", report["inventory"]["unknown_files"])

    def test_refresh_backup_idempotency_and_read_only_check_detects_drift(self):
        tool = self.prepare_refresh()
        old_raw = (self.root / "release-policy.json").read_bytes()
        destination = self.root / "out/refresh-01"
        result = tool.apply_refresh(self.root, destination)
        self.assertEqual((destination / "release-policy.before.json").read_bytes(), old_raw)
        self.assertTrue((destination / "refresh-report.json").is_file())
        saved = (self.root / "release-policy.json").read_bytes()
        preview, report = tool.refresh(self.root)
        self.assertFalse(report["added"] or report["changed"] or report["removed"])
        self.assertEqual(saved, (json.dumps(preview, ensure_ascii=False, indent=2) + "\n").encode())
        self.assertTrue(self.audit()["ok"])
        self.put("src/new.py", b"# added after refresh")
        self.assertFalse(self.audit()["ok"])
        self.assertEqual((self.root / "release-policy.json").read_bytes(), saved)
        (self.root / "src/new.py").unlink()
        self.put("src/core/safe.py", b"# changed")
        with self.assertRaisesRegex(release.PolicyError, "hash mismatch"):
            self.audit()
        (self.root / "src/core/safe.py").unlink()
        with self.assertRaisesRegex(release.PolicyError, "Missing"):
            self.audit()
        with self.assertRaisesRegex(tool.release.PolicyError, "new directory"):
            tool.apply_refresh(self.root, destination)
        self.assertFalse(result["approval_digests_rebound"])

    def test_exact_refresh_pins_sizes_and_preserves_approval_fields(self):
        tool = self.prepare_refresh()
        policy, _ = tool.refresh(self.root)
        for entry in policy["files"]:
            self.assertEqual(entry["size"], (self.root / entry["path"]).stat().st_size)
        self.assertEqual({k: v for k, v in policy.items() if k not in {"files", "inventory_contract"}},
                         {k: v for k, v in self.policy.items() if k not in {"files", "inventory_contract"}})
        policy["files"][0]["size"] += 1
        with self.assertRaisesRegex(release.PolicyError, "size mismatch"):
            release.collect_files(self.root, policy)

    def test_license_catalog_integrity_and_baseline_exact_exception(self):
        tool = self.prepare_refresh()
        self.assertIsNone(release.denied_reason(release.BASELINE_FILE))
        for value in ("special_kibo_outputs/other.json", "special_kibo_outputs/nested/patrol_routes_baseline.json",
                      "tools/audit/private.py", "audit/tools/audit_public_source.py"):
            self.assertIsNotNone(release.denied_reason(value))
        self.put("LICENSES/python/demo/LICENSE", b"tampered")
        with self.assertRaisesRegex(tool.release.PolicyError, "License catalog hash/size"):
            tool.refresh(self.root)
        (self.root / "NOTICE").unlink()
        with self.assertRaisesRegex(tool.release.PolicyError, "Missing"):
            tool.refresh(self.root)


if __name__ == "__main__":
    unittest.main()
