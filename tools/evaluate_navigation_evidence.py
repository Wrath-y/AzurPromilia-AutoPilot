"""离线评价已记录的 heading/localization JSON，只向全新目录写报告。

输入格式见 src.perception.navigation_evaluation；本入口不运行模型、训练、图像回放、
采集或游戏输入，不读取其他数据集。示例命令仅说明接口，不构成真实基准结果：
  python -B tools/evaluate_navigation_evidence.py --report recorded-heading.json --output out/heading-new
  python -B tools/evaluate_navigation_evidence.py --report recorded-position.json --output out/position-new --max-position-error-m 5
localization 的米制误接受阈值必须显式声明；没有比例尺或独立真值时报告未知，
不根据置信度补真值。退出码 0 表示报告完成，2 表示证据无效或缺少独立审核标签。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_evaluation(report_path, output, *, max_position_error_m=None):
    """验证完整输入后才独占创建输出；不覆盖原记录或已有输出目录。"""
    from src.perception.navigation_evaluation import read_navigation_evidence, evaluate_navigation_evidence

    source_path = Path(report_path)
    document = read_navigation_evidence(source_path)
    report = evaluate_navigation_evidence(document, max_position_error_m=max_position_error_m)
    report["source_report"] = str(source_path.resolve())
    # 公共写盘助手由实验工具维护；评价模块自身只依赖标准库。
    from src.perception.lab_io import new_output, write_json

    destination = new_output(output)
    write_json(destination / "evaluation.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="显式记录的 JSON 文件（至多 8 MiB / 10000 行）")
    parser.add_argument("--output", type=Path, required=True, help="尚不存在的独占新目录")
    parser.add_argument("--max-position-error-m", type=float, default=None,
                        help="localization 必填；非负米制阈值，误接受定义为严格超过该值")
    args = parser.parse_args(argv)
    try:
        report = run_evaluation(args.report, args.output, max_position_error_m=args.max_position_error_m)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"output": str(args.output / "evaluation.json"), "status": report["status"],
                      "task": report["task"], "labeled_count": report["overall"]["labeled_count"],
                      "insufficient_labels": report["insufficient_labels"]}, ensure_ascii=False, allow_nan=False))
    return 2 if report["insufficient_labels"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
