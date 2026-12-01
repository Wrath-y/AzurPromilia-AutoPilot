"""确定性刷新精确工程清单；默认只报告，--write 先备份到 out 新目录。

不修改批准字段或外部证据，不重新绑定旧批准摘要，不推断授权。
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys

# 按确切路径加载兄弟工具，-I 下也不依赖当前工作目录。
_spec = importlib.util.spec_from_file_location("release_policy_checker", Path(__file__).with_name("check_release.py"))
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)
ROOT = Path(__file__).resolve().parents[1]


def refresh(root: Path) -> tuple[dict, dict]:
    root = Path(root).resolve(strict=True)
    old = release.load_policy(root)
    selected = {value: "license-evidence" for value in release.license_scope(root)}
    release.checked_path(root, release.BASELINE_FILE)
    baseline = json.loads((root / release.BASELINE_FILE).read_text(encoding="utf-8"))
    maps = baseline.get("maps", {}) if isinstance(baseline, dict) else {}
    if not isinstance(maps, dict) or sum(len(m.get("routes", [])) for m in maps.values() if isinstance(m, dict)) != 24:
        raise release.PolicyError("Default route baseline must contain exactly 24 routes")
    selected[release.BASELINE_FILE] = "default-route-baseline"
    for kind, value in release.walk_project(root):
        if kind == "file":
            category = release.selected_category(value)
            if category:
                selected[value] = category
    previous = {entry["path"]: entry for entry in old["files"]}
    # 已批准范围内旧资源只保留原有精确路径，不扫描或新增品牌/第三方资源。
    for value, entry in previous.items():
        if entry["category"] in {"fluent-mit", "frontend-build", "brand-original"} and (root / value).exists():
            selected[value] = entry["category"]
    entries = []
    for value in sorted(selected):
        path = release.checked_path(root, value)
        entry = copy.deepcopy(previous.get(value, {"path": value, "category": selected[value], "license": "NOASSERTION"}))
        entry.update(sha256=release.sha256_file(path), size=path.stat().st_size)
        entries.append(entry)
    policy = copy.deepcopy(old)
    policy["files"] = entries
    policy["inventory_contract"] = "exact-engineering-v1"
    release.validate_policy(policy)
    scope = release.policy_scope_status(root, policy)
    if not scope["ok"]:
        raise release.PolicyError(str(scope["errors"]))
    current = {entry["path"]: entry for entry in entries}
    report = {
        "schema": 1, "read_only": True, "commercial_ok": False,
        "old_policy_sha256": release.canonical_digest(old),
        "new_policy_sha256": release.canonical_digest(policy),
        "added": [current[v] for v in sorted(current.keys() - previous.keys())],
        "changed": [{"path": v, "before": previous[v], "after": current[v]}
                    for v in sorted(current.keys() & previous.keys()) if current[v] != previous[v]],
        "removed": [previous[v] for v in sorted(previous.keys() - current.keys())],
        "removed_source_files_deleted": False, "approval_evidence_modified": False,
        "approval_digests_rebound": False, "file_count": len(entries),
        "inventory": release.inventory_project(root, policy),
        "notes": ["新增条目均NOASSERTION；保留旧条目许可证据，不推断品牌原创或AGPL覆盖第三方。",
                  "所有源码稳定后再次刷新，再运行只读check；旧批准摘要不重新绑定。"],
    }
    return policy, report


def apply_refresh(root: Path, output: Path) -> dict:
    root = Path(root).resolve(strict=True)
    output = Path(output).absolute()
    try:
        relative = output.relative_to(root).as_posix()
    except ValueError as exc:
        raise release.PolicyError("Refresh output must be a new directory below root/out") from exc
    release.safe_relative(relative)
    if not relative.startswith("out/") or output.exists() or output.is_symlink():
        raise release.PolicyError("Refresh output must be a new directory below root/out")
    # 验证所有现存父目录，阻止junction/symlink写出工程树。
    for parent in (output.parent, *output.parent.parents):
        if parent.is_symlink() or getattr(parent, "is_junction", lambda: False)() or (parent.exists() and getattr(parent.lstat(), "st_file_attributes", 0) & 0x400):
            raise release.PolicyError("Linked refresh output parent")
    policy_path = release.checked_path(root, "release-policy.json")
    old_raw = policy_path.read_bytes()
    policy, report = refresh(root)
    encoded = (json.dumps(policy, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if policy_path.read_bytes() != old_raw:
        raise release.PolicyError("Policy changed during refresh")
    # 在改写policy之前先完整保存旧字节和变化报告。
    output.mkdir(parents=True, exist_ok=False)
    (output / "release-policy.before.json").write_bytes(old_raw)
    report.update(read_only=False, backup=str(output / "release-policy.before.json"))
    (output / "refresh-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 在落盘前再次检查全部payload，防止并行代理刚好改动已读取文件。
    release.collect_files(root, policy)
    policy_path.write_bytes(encoded)
    return report


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, help="--write必需：root/out下新目录，保存旧policy及报告")
    args = parser.parse_args(argv)
    try:
        if args.write:
            if args.output is None:
                raise release.PolicyError("--write requires --output")
            report = apply_refresh(args.root, args.output)
        else:
            if args.output is not None:
                raise release.PolicyError("Read-only preview does not write --output")
            _, report = refresh(args.root)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "read_only": not args.write, "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
