"""Offline, standard-library-only release audit; never imports the application.

The default command is read-only and prints JSON. Only build-staging writes,
only to an explicitly named new directory. This is NOT a release packager or
legal approval service; installed dependencies are inventoried, not copied.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
# These exclusions cannot be relaxed by an edited policy or approval record.
DENIED_PARTS = frozenset({
    "logs", "log", "audit", "originals", "original", "vendor-source", "legacy-framework",
    "checkpoints", "configs", "configurations",
    "user_configs", "user-configs", "output", "outputs", "special_kibo_outputs",
    "cache", ".cache", "venv", ".venv", "__pycache__", "screenshots", ".git",
    "node_modules", "out", ".playwright-cli", "backup", "backups", "history", "historical",
})
DENIED_SUFFIXES = (".pyc", ".pyo", ".bak", ".orig", ".tmp", ".log", ".tsbuildinfo")
# 本项目原创线稿标识（exe图标与网页favicon）；仅精确路径，不开放任意图片目录，也不代表已清权。
BRAND_FILES = frozenset({"assets/brand/kibo-scan.ico", "frontend/dist/favicon.svg"})
BASELINE_FILE = "special_kibo_outputs/patrol_routes_baseline.json"
ROOT_LICENSE_FILES = frozenset({"LICENSE", "NOTICE", "LICENSE_SCOPE.md"})
LICENSE_CATALOG = "LICENSES/collection-manifest.json"
LICENSES_PREFIX = "LICENSES/"
ENGINEERING_FILES = frozenset({
    # G36–G43 镜头巡航诊断/回归与回读文档。
    "docs/frontend/207_CORNER_AND_SPEED_G43.md", "docs/frontend/ARROW_ALGORITHM_REFERENCES.md", "docs/frontend/ARROW_AND_TURN_G40.md", "docs/frontend/CAMERA_201_LIVE_REVIEW.md", "docs/frontend/CAMERA_G37_LIVE_REVIEW.md", "docs/frontend/CAMERA_NAVIGATION_REFACTOR.md", "docs/frontend/CAMERA_NAVIGATION_REVIEW.md", "docs/frontend/G41_SHORT_TEST_RESULTS.md", "docs/frontend/TURN_AND_207_G41.md", "tests/test_arrival_heading_policy.py", "tests/test_bigmap_arrow.py", "tests/test_camera_evidence_replay.py", "tests/test_camera_g40_regressions.py", "tests/test_camera_g41_regressions.py", "tests/test_camera_g43_regressions.py", "tests/test_camera_g43_speed.py", "tests/test_camera_g45_brake_endpoint.py", "tests/test_camera_g46_arc.py", "tests/test_camera_navigation.py", "tests/test_camera_navigation_integration.py", "tests/test_camera_patrol_regressions.py", "tests/test_camera_patrol_runner.py", "tests/test_camera_yaw_timing.py", "tests/test_character_heading.py", "tests/test_flight_hud.py", "tests/test_flight_satiety.py", "tests/test_flight_speed_model.py", "tests/test_hud_capture_time.py", "tests/test_minimap_heading.py", "tests/test_minimap_structure.py", "tests/test_motion_feedback.py", "tests/test_patrol_sprint.py", "tests/test_prepare_camera_test.py", "tests/test_screen_state.py", "tests/test_speed_calibration.py", "tests/test_teleport_arrival_retry.py", "tools/camera_live_calibration.py", "tools/camera_navigation_sim.py", "tools/prepare_camera_test.py", "tools/replay_camera_evidence.py",
    "tools/check_release.py", "tools/check_offline.py", "tools/offline_resources.py", "tests/test_release_policy.py",
    "tests/test_canvas_contracts.py", "tests/test_localization_quality.py",
    "tests/test_map_contracts.py", "tests/test_recognition_contracts.py",
    "tests/test_runtime_contracts.py", "tests/test_capture_backends.py", "tests/test_mock_runtime.py", "tests/test_live_readiness.py", "tests/test_live_setup.py", "tests/test_engine_boot.py", "tests/test_window_chrome.py", "tests/test_session_logging.py", "tests/test_detection_assets.py", "tests/test_ui_contracts.py", "tests/test_viewer_contracts.py",
    "docs/THIRD_PARTY.md", "docs/COMMERCIAL_RELEASE.md", "docs/UI_POLISH.md", "tests/test_ui_polish.py", "release-policy.json",
    "pyproject.toml", "requirements.txt", "uv.lock",
    "tools/build_desktop.py", "tools/check_live_setup.py", "tools/prepare_live_test.py", "tools/check_desktop_artifact.py", "tools/frontend.ps1", "tools/preview_frontend.py",
    "tools/build_map_tiles.py", "tools/check_frontend_dependencies.py", "tests/test_desktop_contracts.py", "tests/test_server_contracts.py", "tests/test_engine_signals.py",
    "docs/frontend/INCREMENTAL_FOLLOWUP.md",
    "docs/frontend/FUNCTIONAL_BACKLOG.md", "docs/frontend/CAPTURE_AND_NAV_REVIEW.md",
    "tests/test_map_upload.py", "tests/test_data_root.py",
    "docs/frontend/UI_PARITY_MATRIX.json",
    "frontend/scripts/check-config-writes.mjs",
    "frontend/scripts/check-patrol-state.mjs",
    "frontend/scripts/check-live-state.mjs",
    "frontend/scripts/check-coverage-mask.mjs",
    "frontend/scripts/check-desktop-close.mjs",
    "tests/test_native_close.py",
    "tools/check_native_close.py",
    "tools/desktop_fixture.py", "tests/test_desktop_artifact.py",
    "tools/check_frontend_ui.py",
    "tools/frontend_ui_fixture.py",
    "tests/test_frontend_ui.py",
    "frontend/scripts/check-ui-flows.mjs",
    "frontend/scripts/ui-flows.mjs",
    "frontend/scripts/check-refresh-cycle.mjs",
    "frontend/scripts/check-renderer-lifetime.mjs",
    "frontend/scripts/check-coordinate-guides.mjs",
    "frontend/scripts/map-aids-flows.mjs",
    "frontend/scripts/check-discovery-evidence.mjs",
    "frontend/scripts/discovery-evidence-flows.mjs",
    "tests/test_discovery_evidence.py",
    "tools/check_map_performance.py",
    "tools/map_performance_fixture.py",
    "tools/map_performance_metrics.py",
    "tests/test_map_performance.py",
    "frontend/scripts/map-performance-flows.mjs",
    "frontend/scripts/check-map-performance.mjs",
    "frontend/scripts/check-map-readiness.mjs",
    "frontend/scripts/check-map-display.mjs",
    "frontend/scripts/check-takeoff-start.mjs",
    "frontend/scripts/map-display-helpers.mjs",
    "frontend/scripts/check-layer-profiles.mjs", "frontend/scripts/workspace-polish-flows.mjs",
    "frontend/scripts/check-dialogs.mjs",
    "frontend/scripts/route-workbench-flows.mjs",
    "frontend/scripts/route-editing-flows.mjs", "tests/test_route_diagnostics.py",
    "frontend/scripts/environment-flows.mjs", "tests/test_runtime_identity.py",
    "frontend/scripts/map-startup-flows.mjs", "frontend/scripts/check-name-layout.mjs", "frontend/scripts/name-label-flows.mjs",
    "docs/frontend/DESIGN.md", "docs/frontend/PLAN.md", "docs/frontend/TASKS.md", "docs/frontend/PACKAGING.md", "docs/frontend/LIVE_TEST.md",
    "docs/frontend/F7-licenses.json", "docs/frontend/PRODUCTION-licenses.json", "docs/frontend/PYTHON-licenses.json",
    "packaging/desktop.spec", "frontend/package.json", "frontend/package-lock.json", "frontend/tsconfig.json",
    "frontend/vite.config.ts", "frontend/eslint.config.mjs", "frontend/.gitignore", "frontend/.prettierignore",
    "frontend/.prettierrc.json", "frontend/index.html", "frontend/scripts/check-map-data.mjs", "frontend/scripts/check-route-draft.mjs",
})
# 仅这些已存在的审计工具源码获精确文件名豁免，不豁免目录。
AUDIT_SOURCE_FILES = frozenset({"tools/audit_public_source.py", "tools/audit_unused_defs.py",
                                "tests/test_public_source_audit.py"})
EXTRA_ENGINEERING_FILES = frozenset({
    "README.md", "AGENTS.md", "CONTRIBUTING.md", "SECURITY.md", "MAP_POLICY.md",
    ".gitignore", ".gitattributes", "resources/setup-catalog.json",
    "tools/refresh_release_policy.py", "frontend/tsconfig.app.json", "frontend/tsconfig.node.json",
    "assets/lang/patrol.json", "assets/lang/home.json", "assets/lang/example.json",
})
NATIVE_SUFFIXES = (".dll", ".pyd", ".so", ".dylib", ".a", ".lib", ".exe")
REQUIRED_GATES = {
    "source_agpl": "Source provenance, required notices and independent rights still require verification; similarity scores are not clearance.",
    "game_assets": "Game screenshots, maps, points, localization, OCR fixes and application artwork have no verified redistribution rights; they are omitted, with functionality unavailable.",
    "ocr_weights": "Exact shipped OCR weights, conversion provenance and source/redistribution terms have not been verified; wrapper Apache metadata is not model clearance.",
    "lgpl_compliance": "Shipped copyleft components including pynput, FFmpeg and GEOS need exact license selection, corresponding source, replacement/relinking tests and compatible terms.",
    "native_components": "Bundled native/codecs/runtime third-party notices, exact versions/build options and component-level rights remain to be reviewed.",
    "final_artifact": "No reviewed final executable/installer, final-artifact SBOM, dependency files/hashes, EULA or actual release sign-off exists; source staging is not a commercial release.",
}


class PolicyError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def safe_relative(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or any(c in value for c in '\\:*?"<>|'):
        raise PolicyError(f"Invalid relative path: {value!r}")
    parts = value.split("/")
    if value.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise PolicyError(f"Non-canonical or escaping path: {value!r}")
    if any(any(ord(c) < 32 for c in p) or p.endswith((" ", ".")) for p in parts):
        raise PolicyError(f"Unsafe path spelling: {value!r}")
    if any(re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", p) for p in parts):
        raise PolicyError(f"Reserved Windows path: {value!r}")
    return PurePosixPath(value)


def denied_reason(value: str) -> str | None:
    # The approved default route baseline is the sole exact exception under the
    # otherwise private/user-data directory.  A similarly named file elsewhere
    # remains denied.
    if value == BASELINE_FILE:
        return None
    parts = safe_relative(value).parts
    for part in parts:
        lower = part.lower()
        # 新前端 history 是功能页源码，不是用户历史记录；只豁免已审查的精确路径。
        history_source = value in {"frontend/src/features/history", "frontend/src/features/history/HistoryPanel.tsx"} and lower == "history"
        audit_source = value in AUDIT_SOURCE_FILES and part == parts[-1]
        if ((lower in DENIED_PARTS and not history_source) or re.search(r"(^|[_.-])(backup|originals?|audit|historical)([_.-]|$)", lower)) and not audit_source:
            return "historical/private/development path"
    if value.lower().endswith(DENIED_SUFFIXES):
        return "bytecode/backup/log/temporary file"
    return None


def permitted_family(value: str, category: str) -> bool:
    parts = PurePosixPath(value).parts
    if category == "project-source":
        return value in {"app.py", "app_desktop.py"} or (parts[0] in {"src", "skibo", "viewer"} and value.endswith(".py"))
    if category == "fluent-mit":
        return len(parts) == 4 and parts[:3] == ("assets", "icons", "fluent") and (value.endswith(".svg") or parts[-1] == "LICENSE")
    if category == "frontend-source":
        return value.startswith("frontend/src/") and Path(value).suffix in {".ts", ".tsx", ".css"}
    if category == "frontend-build":
        return value.startswith("frontend/dist/") and Path(value).suffix in {".js", ".css", ".html"}
    if category == "brand-original":
        return value in BRAND_FILES
    if category == "default-route-baseline":
        return value == BASELINE_FILE
    if category == "license-evidence":
        return value in ROOT_LICENSE_FILES or value.startswith(LICENSES_PREFIX)
    if category == "engineering":
        return (value in ENGINEERING_FILES | EXTRA_ENGINEERING_FILES | AUDIT_SOURCE_FILES
                or (len(parts) >= 2 and parts[0] in {"tools", "tests"} and value.endswith(".py")))
    return False


def selected_category(value: str) -> str | None:
    """固定工程族的候选选择；不是对扫描结果或授权的推断。"""
    if denied_reason(value) or value == "release-policy.json":
        return None
    for category in ("project-source", "frontend-source", "engineering", "default-route-baseline"):
        if permitted_family(value, category):
            return category
    return None


def checked_path(root: Path, value: str, must_exist: bool = True) -> Path:
    relative = safe_relative(value)
    root = root.resolve(strict=True)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or (current.exists() and getattr(current, "is_junction", lambda: False)()):
            raise PolicyError(f"Symlink/junction is forbidden: {value}")
        if current.exists() and getattr(current.lstat(), "st_file_attributes", 0) & 0x400:
            raise PolicyError(f"Reparse point is forbidden: {value}")
    if not current.resolve().is_relative_to(root):
        raise PolicyError(f"Path escapes root: {value}")
    if must_exist and not current.is_file():
        raise PolicyError(f"Missing/non-regular file: {value}")
    if current.exists() and not stat.S_ISREG(current.stat().st_mode):
        raise PolicyError(f"Non-regular file: {value}")
    return current


def load_policy(root: Path, policy_path: Path | None = None) -> dict:
    path = policy_path or checked_path(root, "release-policy.json")
    policy = json.loads(path.read_text(encoding="utf-8"))
    return validate_policy(policy)


def validate_policy(policy: dict) -> dict:
    if not isinstance(policy, dict) or type(policy.get("schema")) is not int or policy["schema"] != 1:
        raise PolicyError("Expected policy schema 1")
    entries = policy.get("files")
    if not isinstance(entries, list) or not entries:
        raise PolicyError("A nonempty exact file whitelist is required")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise PolicyError("Whitelist entries must be objects")
        value, category = entry.get("path"), entry.get("category")
        safe_relative(value)
        reason = denied_reason(value)
        if reason or not permitted_family(value, category):
            raise PolicyError(f"Forbidden whitelist entry {value!r}: {reason or 'unreviewed file family'}")
        if value.casefold() in seen:
            raise PolicyError(f"Duplicate/case-colliding whitelist entry: {value}")
        seen.add(value.casefold())
        expected = entry.get("sha256")
        if policy.get("inventory_contract") == "exact-engineering-v1" and (value == "release-policy.json" or expected is None):
            raise PolicyError(f"Exact inventory requires payload hashes and excludes policy self-reference: {value}")
        if expected is not None and not re.fullmatch(r"[0-9a-f]{64}", str(expected)):
            raise PolicyError(f"Invalid pinned sha256: {value}")
        if policy.get("inventory_contract") == "exact-engineering-v1" and (
                type(entry.get("size")) is not int or entry["size"] < 0):
            raise PolicyError(f"Exact inventory requires a nonnegative file size: {value}")
        if category in {"fluent-mit", "frontend-build", "brand-original"} and expected is None:
            raise PolicyError(f"图标证据与前端构建必须固定精确字节哈希：{value}")
        if not isinstance(entry.get("license"), str) or not entry["license"]:
            raise PolicyError(f"Missing license metadata: {value}")
    if any(e["category"] == "fluent-mit" and e["path"].endswith(".svg") for e in entries):
        if not any(e["path"] == "assets/icons/fluent/LICENSE" and e["category"] == "fluent-mit" for e in entries):
            raise PolicyError("Fluent MIT SVG files require the pinned bundled LICENSE")
    # No wildcard/directory entries, no arbitrary 'self-owned' escape hatch.
    return policy


def collect_files(root: Path, policy: dict) -> list[dict]:
    result = []
    for entry in sorted(policy["files"], key=lambda x: x["path"]):
        path = checked_path(root, entry["path"])
        digest = sha256_file(path)
        if entry.get("sha256") is not None and entry["sha256"] != digest:
            raise PolicyError(f"Pinned resource hash mismatch: {entry['path']}")
        if "size" in entry and path.stat().st_size != entry["size"]:
            raise PolicyError(f"Pinned resource size mismatch: {entry['path']}")
        result.append({"path": entry["path"], "sha256": digest, "size": path.stat().st_size,
                       "category": entry["category"], "license": entry["license"],
                       "rights_status": "mit-notice-preserved" if entry["category"] == "fluent-mit" else "not-legally-cleared"})
    return result


def walk_project(root: Path):
    """不进入用户目录；为已批准基线只枚举一个精确文件。"""
    for parent, directories, filenames in os.walk(root, followlinks=False):
        directories.sort()
        for name in directories[:]:
            path = Path(parent) / name
            relative = path.relative_to(root).as_posix()
            linked = (path.is_symlink() or getattr(path, "is_junction", lambda: False)()
                      or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400))
            if denied_reason(relative) or linked:
                yield "excluded_directory_entries", relative
                directories.remove(name)
                if relative == "special_kibo_outputs" and not linked:
                    baseline = root / BASELINE_FILE
                    if baseline.exists() or baseline.is_symlink():
                        checked_path(root, BASELINE_FILE)
                        yield "file", BASELINE_FILE
        for name in sorted(filenames):
            relative = (Path(parent) / name).relative_to(root).as_posix()
            yield "file", relative


def inventory_project(root: Path, policy: dict) -> dict:
    allowed = {e["path"] for e in policy["files"]}
    # Policy is control metadata, not part of the hashed payload (no hash fixed point).
    control = {"release-policy.json"}
    result = {"unknown_files": [], "excluded_files": [], "excluded_directory_entries": [],
              "control_files": []}
    for kind, relative in walk_project(root):
        if kind == "excluded_directory_entries":
            result[kind].append(relative)
        elif relative in control and relative not in allowed:
            result["control_files"].append(relative)
        elif relative not in allowed:
            target = "excluded_files" if denied_reason(relative) else "unknown_files"
            result[target].append(relative)
    return {key: sorted(values) for key, values in result.items()}


def license_scope(root: Path) -> set[str]:
    """保留目录内全部已登记许可正文，不执行或改写外部证据。"""
    required = set(ROOT_LICENSE_FILES) | {LICENSE_CATALOG, "LICENSES/README.md"}
    for value in required:
        checked_path(root, value)
    catalog = json.loads(checked_path(root, LICENSE_CATALOG).read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or not isinstance(catalog.get("files"), list):
        raise PolicyError("Invalid license catalog")
    seen = set()
    for row in catalog["files"]:
        if not isinstance(row, dict):
            raise PolicyError("Invalid license catalog row")
        relative = safe_relative(row.get("path"))
        value = "LICENSES/" + relative.as_posix()
        if denied_reason(value) or value.casefold() in seen or value in required:
            raise PolicyError(f"Unsafe/duplicate license catalog path: {value}")
        seen.add(value.casefold())
        path = checked_path(root, value)
        if type(row.get("bytes")) is not int or path.stat().st_size != row["bytes"] or sha256_file(path) != row.get("sha256"):
            raise PolicyError(f"License catalog hash/size mismatch: {value}")
        required.add(value)
    # 不把LICENSES目录中新出现的未知文件自动当许可正文。
    return required


def policy_scope_status(root: Path, policy: dict) -> dict:
    """新合同检测新增/变化/移除，旧测试的显式子集合同保持兼容。"""
    if policy.get("inventory_contract") != "exact-engineering-v1":
        return {"ok": True, "errors": [], "added": [], "removed": []}
    selected = license_scope(root)
    selected.add(BASELINE_FILE)
    checked_path(root, BASELINE_FILE)
    for kind, value in walk_project(root):
        if kind == "file" and selected_category(value):
            selected.add(value)
    paths = {e["path"] for e in policy["files"]}
    # 旧明确资源条目允许保留；不通过扫描扩张资源/品牌目录。
    retained = {e["path"] for e in policy["files"]
                if e["category"] in {"fluent-mit", "frontend-build", "brand-original"}}
    selected.update(retained)
    added, removed = sorted(selected - paths), sorted(paths - selected)
    errors = ([f"Engineering inventory added: {v}" for v in added]
              + [f"Engineering inventory removed/out of scope: {v}" for v in removed])
    return {"ok": not errors, "errors": errors, "added": added, "removed": removed}


def normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def distribution_inventory(distributions=None) -> dict:
    """Enumerate EVERY distribution and EVERY recorded native binary, without imports.

    License metadata is evidence, not a legal conclusion. Static libraries and
    executables are included; embedded/static third parties need further review.
    """
    distributions = metadata.distributions() if distributions is None else distributions
    rows, errors = [], []
    for distribution in distributions:
        name = distribution.metadata.get("Name") or "UNKNOWN"
        row = {
            "name": name, "version": distribution.version,
            "purl": f"pkg:pypi/{normalized_name(name)}@{distribution.version}",
            "license_expression": distribution.metadata.get("License-Expression") or "NOASSERTION",
            "license_metadata": distribution.metadata.get("License") or "NOASSERTION",
            "license_classifiers": [x for x in distribution.metadata.get_all("Classifier", []) if x.startswith("License")],
            "license_file_metadata": distribution.metadata.get_all("License-File", []),
            "project_urls": distribution.metadata.get_all("Project-URL", []),
            "requires_dist": distribution.metadata.get_all("Requires-Dist", []),
            "distribution_files_recorded": distribution.files is not None,
            "native_binaries": [], "license_notices": [], "model_weights": [],
            "scope": "current-python-environment; NOT copied to source staging",
            "rights_status": "metadata-only; component review required",
        }
        if distribution.files is None:
            errors.append(f"No file record for {name}; native inventory incomplete")
        for file in sorted(distribution.files or [], key=str):
            value = str(file).replace("\\", "/")
            lower = value.lower()
            is_native = lower.endswith(NATIVE_SUFFIXES) or ".so." in lower
            is_notice = any(token in PurePosixPath(lower).name for token in ("license", "copying", "notice", "third-party")) and lower.endswith((".txt", ".md", ".rst", "license", "copying", "notice", "copying.lgpl", "license_geos", "license_win32"))
            is_model = lower.endswith((".onnx", ".pt", ".pth", ".tflite", ".safetensors"))
            if not (is_native or is_notice or is_model):
                continue
            path = Path(distribution.locate_file(file))
            evidence = {"path": value, "sha256": None, "size": None,
                        "license": "NOASSERTION", "rights_status": "unreviewed"}
            try:
                evidence.update(sha256=sha256_file(path), size=path.stat().st_size)
            except OSError as exc:
                errors.append(f"Cannot read {name}/{value}: {exc}")
            if is_native:
                row["native_binaries"].append(evidence.copy())
            if is_notice:
                row["license_notices"].append(evidence.copy())
            if is_model:
                row["model_weights"].append(evidence.copy())
        rows.append(row)
    rows.sort(key=lambda x: (normalized_name(x["name"]), x["version"]))
    components = []
    specifications = [
        ("Qt", "pyside6-essentials", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only; exact Qt modules need review", "qt"),
        ("PySide6", "pyside6-essentials", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", ""),
        ("shiboken6", "shiboken6", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", ""),
        ("pynput", "pynput", "LGPL-3.0 (distribution metadata)", ""),
        ("FFmpeg", "opencv-python", "LGPL-2.1 text in wheel notice; exact applicable license/build/options must be verified", "ffmpeg"),
        ("GEOS", "shapely", "LGPL-2.1 (wheel LICENSE_GEOS); exact version must be verified", "geos"),
        ("OpenBLAS", "numpy", "BSD-3-Clause; bundled LAPACK/compiler runtime terms need separate review", "openblas"),
        ("oneTBB/oneDNN and OpenVINO runtime", "openvino", "Apache-2.0 outer package; bundled third-party notices require review", ""),
        ("Pillow codecs", "pillow", "MIT-CMU outer package; embedded codec licenses NOASSERTION until reviewed", ""),
        ("OpenCV embedded components/codecs", "opencv-python", "Apache-2.0 outer package; LICENSE-3RD-PARTY.txt has distinct component licenses", ""),
        ("Microsoft runtime", "shiboken6", "Microsoft redistributable terms; not Qt LGPL", "140"),
    ]
    for component, owner, license_evidence, token in specifications:
        matching = [r for r in rows if normalized_name(r["name"]) == owner]
        if owner in ('pyside6-essentials', 'shiboken6') and not matching:
            continue  # 已退役组件仅在实际环境仍存在时登记，不混入当前依赖清单。
        components.append({"name": component, "distribution": owner,
                           "distribution_version": matching[0]["version"] if matching else None,
                           "component_version": "NOASSERTION (outer distribution version is not component version)",
                           "license_evidence": license_evidence,
                           "presence": "recorded" if matching else "not installed in this interpreter; not verified absent from future artifact",
                           "binary_paths": [b["path"] for r in matching for b in r["native_binaries"] if token in b["path"].lower()],
                           "rights_status": "unapproved; component-specific obligations must be reviewed"})
    runtime = {"name": "CPython", "version": sys.version, "license": "PSF-2.0 and bundled component terms",
               "executable_sha256": sha256_file(Path(sys.executable)),
               "scope": "current interpreter, not staged", "native_binaries": [],
               "rights_status": "runtime/bundled components require final-artifact review"}
    for directory in (Path(sys.base_prefix), Path(sys.base_prefix) / "DLLs"):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix.lower() in {".dll", ".pyd"}:
                    runtime["native_binaries"].append({"path": path.relative_to(Path(sys.base_prefix)).as_posix(),
                                                        "sha256": sha256_file(path), "size": path.stat().st_size,
                                                        "license": "NOASSERTION"})
    return {"schema": "skibo-environment-inventory-1 (not SPDX/CycloneDX certification)",
            "distributions": rows, "components": components, "python_runtime": runtime,
            "errors": errors, "limitations": [
                "All recorded distribution native binaries are hashed, including unknown components; no metadata-only clearance.",
                "Static/embedded codec and dependency component versions/terms require manual review of notices and final binaries.",
                "Environment inventory is not a final executable/installer SBOM; no dependency or model binaries are copied."]}


def lock_status(root: Path, sbom: dict) -> dict:
    errors, locked = [], {}
    try:
        lock_path = checked_path(root, "uv.lock")
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        for package in lock.get("package", []):
            locked.setdefault(normalized_name(package["name"]), set()).add(package["version"])
        project = tomllib.loads(checked_path(root, "pyproject.toml").read_text(encoding="utf-8"))
        installed = {normalized_name(d["name"]): d["version"] for d in sbom["distributions"]}
        for dependency in project.get("project", {}).get("dependencies", []):
            name = normalized_name(re.match(r"[A-Za-z0-9_.-]+", dependency).group())
            if name not in installed:
                errors.append(f"Missing direct dependency: {name}")
        for name, version in installed.items():
            if version not in locked.get(name, set()):
                errors.append(f"Installed distribution not pinned by lock: {name}=={version}")
        return {"sha256": sha256_file(lock_path), "installed_match_lock": not errors, "errors": errors,
                "verification_scope": "installed names/versions only; offline wheel/RECORD verification and reproducibility not established"}
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        return {"installed_match_lock": False, "errors": [str(exc)]}


def inspect_approvals(root: Path, policy: dict, files: list[dict], approvals_path: Path | None) -> dict:
    result = {"status": "unapproved", "records": [], "errors": [],
              "policy_sha256": canonical_digest(policy), "subset_sha256": canonical_digest(files),
              "legal_effect": "none: local records are not verified rights-holder grants"}
    if approvals_path is None:
        relative = policy.get("approval_file", "docs/release-approvals.json")
        try:
            approvals_path = checked_path(root, relative)
        except PolicyError:
            result["errors"].append("No approval evidence file; all rights gates remain unapproved")
            return result
    try:
        # Evidence always remains under root; approvals are read, never executed.
        approvals_path = Path(os.path.abspath(approvals_path))
        if not approvals_path.is_relative_to(root.resolve()) or approvals_path.is_symlink():
            raise PolicyError("Approval file must be a regular file within root")
        checked_path(root, approvals_path.relative_to(root.resolve()).as_posix())
        data = json.loads(approvals_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != 1:
            raise PolicyError("Invalid approval schema")
        records = data.get("approvals")
        if not isinstance(records, list):
            raise PolicyError("Approval records must be a list")
        seen = set()
        for record in records:
            if not isinstance(record, dict) or record.get("gate") not in REQUIRED_GATES:
                raise PolicyError("Unknown/malformed approval gate")
            gate = record["gate"]
            if gate in seen:
                raise PolicyError(f"Duplicate approval gate: {gate}")
            seen.add(gate)
            if record.get("status") != "approved":
                result["records"].append({"gate": gate, "status": "unapproved"})
                continue
            for field in ("reviewer", "basis", "scope", "evidence", "evidence_sha256"):
                if not isinstance(record.get(field), str) or not record[field].strip():
                    raise PolicyError(f"Approved record lacks {field}: {gate}")
            if record["scope"] != "exact-subset-and-policy":
                raise PolicyError(f"Unsupported approval scope: {gate}")
            if record.get("policy_sha256") != result["policy_sha256"] or record.get("subset_sha256") != result["subset_sha256"]:
                raise PolicyError(f"Stale/unbound approval evidence: {gate}")
            evidence = checked_path(root, record["evidence"])
            if sha256_file(evidence) != record["evidence_sha256"]:
                raise PolicyError(f"Approval evidence hash mismatch: {gate}")
            result["records"].append({"gate": gate, "status": "recorded-not-verified", "evidence": record["evidence"]})
    except (OSError, ValueError, TypeError) as exc:
        result["errors"].append(str(exc))
    # Do not make JSON assertions or generic license metadata into authorization.
    return result


def audit_release(root: Path, policy: dict | None = None, commercial: bool = False,
                  approvals_path: Path | None = None, distributions=None) -> dict:
    root = root.resolve(strict=True)
    # Revalidate even injected policies, not just CLI-loaded JSON.
    policy = load_policy(root) if policy is None else validate_policy(policy)
    files = collect_files(root, policy)
    scope = policy_scope_status(root, policy)
    sbom = distribution_inventory(distributions)
    approvals = inspect_approvals(root, policy, files, approvals_path)
    inventory = inventory_project(root, policy)
    subset_sha = canonical_digest(files)
    report = {
        "schema": 1, "mode": "commercial-check" if commercial else "engineering-subset-check",
        "read_only": True, "engineering_subset_ok": True, "commercial_ok": False,
        "ok": not commercial, "policy_sha256": canonical_digest(policy),
        "subset_sha256": subset_sha, "files": files, "sbom": sbom,
        "lock": lock_status(root, sbom), "approvals": approvals, "inventory": inventory,
        "scope_status": scope,
        "rights_gaps": [{"gate": gate, "status": "unapproved", "reason": reason} for gate, reason in REQUIRED_GATES.items()],
        "unavailable_features": policy.get("unavailable_features", []),
        "limitations": [
            "Only exact whitelist files are eligible; unknown and denied files are never staged.",
            "Engineering subset exists but is not a complete runnable application or a legally approved artifact.",
            "No actual game/capture/input task, network request, installation, upload or publication was performed.",
            "SIM UI/capture testing belongs to the main agent, not these tools.",
            "Commercial checking intentionally fails until real rights review and final-artifact compliance are implemented."]}
    if sbom["errors"] or not scope["ok"]:
        report["engineering_subset_ok"] = False
        report["ok"] = False
    return report


def build_staging(root: Path, output: Path, report: dict) -> dict:
    if not report.get("engineering_subset_ok") or report.get("mode") == "commercial-check":
        raise PolicyError("Only a passing engineering subset may be staged; commercial release remains blocked")
    if not output.is_absolute():
        raise PolicyError("--output must be an absolute path to a new temp/out directory")
    if output.exists() or output.is_symlink():
        raise PolicyError("Output already exists; refusing to overwrite")
    for parent in (output.parent, *output.parent.parents):
        if parent.is_symlink() or getattr(parent, "is_junction", lambda: False)():
            raise PolicyError("Output parent may not be a symlink/junction")
    destination = output.resolve()
    root = root.resolve()
    if destination == root or root.is_relative_to(destination):
        raise PolicyError("Output cannot contain or replace the source root")
    if destination.is_relative_to(root):
        relative = destination.relative_to(root)
        if relative.parts[0] not in {"out", "temp"}:
            raise PolicyError("Inside root, output is allowed only below new temp/ or out/ paths")
    else:
        import tempfile
        temp_root = Path(tempfile.gettempdir()).resolve()
        # External staging is restricted to OS temp or a caller-created out/temp parent.
        if not destination.is_relative_to(temp_root) and output.parent.name.lower() not in {"out", "temp"}:
            raise PolicyError("External output must be below OS temp or an existing out/temp parent")
    if not output.parent.is_dir():
        raise PolicyError("Output parent must already exist (no implicit parent creation)")
    # Validate everything before creating any output. No copytree, no directory glob.
    for entry in report["files"]:
        if denied_reason(entry["path"]) or not permitted_family(entry["path"], entry["category"]):
            raise PolicyError(f"Forbidden staging entry: {entry['path']}")
        if sha256_file(checked_path(root, entry["path"])) != entry["sha256"]:
            raise PolicyError(f"Source changed since check: {entry['path']}")
    output.mkdir(exist_ok=False)
    try:
        for entry in report["files"]:
            source = checked_path(root, entry["path"])
            target = output.joinpath(*safe_relative(entry["path"]).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            # New files only. Stream reads do not alter originals or preserve hard links.
            with source.open("rb") as reader, target.open("xb") as writer:
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(block)
            if sha256_file(target) != entry["sha256"]:
                raise PolicyError(f"Copied bytes changed: {entry['path']}")
        manifest = dict(report)
        manifest.update(mode="engineering-source-staging", read_only=False,
                        output=str(output), staging_status="verified-subset-only")
        with (output / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=True, indent=2)
            stream.write("\n")
        validation = verify_staging(output)
        if not validation["ok"]:
            raise PolicyError(f"Staging verification failed: {validation['errors']}")
        return {"output": str(output), "manifest": str(output / "manifest.json"), **validation}
    except Exception:
        # Do not delete or overwrite a failed directory. Report it and require a NEW target.
        raise


def verify_staging(output: Path) -> dict:
    errors = []
    manifest_path = checked_path(output, "manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected, seen = {"manifest.json"}, set()
    for entry in manifest["files"]:
        value = entry["path"]
        if denied_reason(value) or not permitted_family(value, entry["category"]):
            errors.append(f"Forbidden manifest entry: {value}")
            continue
        if value.casefold() in seen:
            errors.append(f"Duplicate manifest entry: {value}")
        seen.add(value.casefold())
        expected.add(value)
        try:
            path = checked_path(output, value)
            if sha256_file(path) != entry["sha256"] or path.stat().st_size != entry["size"]:
                errors.append(f"Hash/size mismatch: {value}")
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    if canonical_digest(manifest["files"]) != manifest.get("subset_sha256"):
        errors.append("Subset digest mismatch")
    actual = set()
    for parent, directories, filenames in os.walk(output, followlinks=False):
        for name in directories:
            path = Path(parent) / name
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                errors.append(f"Linked staging directory: {path.relative_to(output).as_posix()}")
        for name in filenames:
            actual.add((Path(parent) / name).relative_to(output).as_posix())
    for value in sorted(actual - expected):
        errors.append(f"Unknown staging file: {value}")
    if expected - actual:
        errors.append(f"Missing staging files: {sorted(expected - actual)}")
    return {"ok": not errors, "errors": errors, "file_count": len(manifest["files"]),
            "commercial_ok": False}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="check", choices=("check", "build-staging", "verify-staging"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--approvals", type=Path, help="Read-only local evidence file (never authorization)")
    parser.add_argument("--commercial", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-staging":
            if args.output is None or args.commercial:
                raise PolicyError("verify-staging requires --output and is engineering-only")
            result = verify_staging(args.output)
        else:
            if args.output is not None and args.command != "build-staging":
                raise PolicyError("Default check never writes; --output is only for staging commands")
            if args.command == "build-staging" and args.output is None:
                raise PolicyError("build-staging requires explicit --output")
            result = audit_release(args.root, commercial=args.commercial, approvals_path=args.approvals)
            if args.command == "build-staging":
                result["staging"] = build_staging(args.root, args.output, result)
                result["read_only"] = False
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0 if result["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "commercial_ok": False, "error": str(exc), "read_only": args.command != "build-staging"}, ensure_ascii=True, indent=2))
        return 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
