"""安装显式指定的本地开发蛋模型或白壳影子模板；不修改识别配置或模块选择。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _shell_resources() -> dict:
    """在图像库导入前沿用离线工具的单线程与进程内存预算。"""
    import os
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        os.environ[key] = "1"
    os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = '16000000'
    import psutil
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:1])
    if os.name == 'nt':
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from tools.offline_resources import limit_process_memory
    result = limit_process_memory(768)
    import cv2
    cv2.setNumThreads(1)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="已审核的本地 manifest.json")
    parser.add_argument("--data-root", type=Path, required=True, help="显式用户数据根目录")
    parser.add_argument("--kind", choices=("model", "shell"), default="model",
                        help="model：原分类模型安装；shell：固定白壳开发影子模板")
    parser.add_argument("--id", dest="artifact_id", help="仅 model 可指定；默认由模型、版本和清单哈希生成。shell 禁用此参数")
    args = parser.parse_args(argv)
    if args.kind == "shell" and args.artifact_id is not None:
        parser.error("shell 固定安装为 egg-shell-v1，不能使用分类模型的 --id")

    from src.inference.local_models import ModelSelectionError, install_model

    try:
        if args.kind == "shell":
            try:
                resources = _shell_resources()
            except OSError:
                raise ModelSelectionError("无法设置白壳安装进程资源限制", reason="resource_limit_failed") from None
            from src.perception.icons.install import install_shell_template
            result = install_shell_template(args.source, args.data_root)
            result["resource_limit"] = resources
        else:
            result = install_model(args.source, args.data_root, artifact_id=args.artifact_id)
    except ModelSelectionError as exc:
        print(json.dumps({"ok": False, "reason": exc.reason, "error": str(exc)},
                         ensure_ascii=False, allow_nan=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
