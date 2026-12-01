"""独立离线数据集导入、复核和分组工具；从不采集画面或发送输入。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.perception.dataset import (
    DatasetError, MAX_OUTPUT_BYTES, MAX_SAMPLES, apply_labels, export_dataset,
    import_candidates, import_sampler, read_dataset, review_sheet, split_dataset, validate_dataset,
)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name, help_text in (("import-sampler", "只读导入指定采样 summary"),
                            ("import-candidates", "只读导入指定候选 JSONL/失败证据 JSON")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--source", type=Path, required=True,
                             action="append" if name == "import-candidates" else "store",
                             help="显式清单；候选导入可重复指定，不扫描目录")
        command.add_argument("--source-root", type=Path, required=True, help="允许读取来源的显式根目录")
        command.add_argument("--output", type=Path, required=True, help="全新目录；父目录须已存在")
        command.add_argument("--label-review", type=Path, help="显式人工复核 JSON；默认所有标签 pending")
        command.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help="样本/记录上限，只能降低，最大 5000")
        command.add_argument("--max-output-mb", type=int, default=MAX_OUTPUT_BYTES // (1024 * 1024),
                             help="总输出预算 MiB，最大 1024")
    command = commands.add_parser("validate", help="核验来源、哈希、裁剪、标签及 split 泄漏")
    command.add_argument("--dataset", type=Path, required=True, help="数据集目录或 manifest.json")
    command.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    command.add_argument("--metadata-only", action="store_true", help="跳过图像解码/哈希核验，仍检查路径和清单")
    for name, help_text in (("review-sheet", "按清单生成带 ID/bbox 的分页复核图"),
                            ("apply-labels", "用显式复核文件生成新的自包含数据集"),
                            ("split", "按种子分配不可拆分的独立组")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--max-output-mb", type=int, default=MAX_OUTPUT_BYTES // (1024 * 1024))
        if name == "apply-labels":
            command.add_argument("--label-review", type=Path, required=True)
        if name == "split":
            command.add_argument("--seed", type=int, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "validate":
            report = validate_dataset(args.dataset, verify=not args.metadata_only, max_samples=args.max_samples)
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
            return 0 if report["ok"] else 2
        budget = args.max_output_mb * 1024 * 1024
        if args.command in ("import-sampler", "import-candidates"):
            importer = import_sampler if args.command == "import-sampler" else import_candidates
            document = importer(args.source, args.output, source_root=args.source_root,
                                label_review=args.label_review, max_samples=args.max_samples, max_output_bytes=budget)
        elif args.command == "apply-labels":
            document = apply_labels(args.dataset, args.label_review, args.output, max_output_bytes=budget)
        elif args.command == "split":
            document = read_dataset(args.dataset)
            source_root = args.dataset if args.dataset.is_dir() else args.dataset.parent
            document = export_dataset(split_dataset(document, args.seed), source_root, args.output, max_output_bytes=budget)
        else:
            report = review_sheet(args.dataset, args.output, max_output_bytes=budget)
            print(json.dumps({"output": str(args.output), "pages": len(report["pages"]),
                              "samples": len(report["samples"])}, ensure_ascii=False))
            return 0
        diagnostics = validate_dataset(document, verify=False)
        print(json.dumps({"output": str(args.output), "dataset_id": document["dataset_id"],
                          "counts": diagnostics["counts"], "feasibility": diagnostics["feasibility"],
                          "warnings": diagnostics["warnings"]}, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (DatasetError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
