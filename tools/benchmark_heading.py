"""只读同帧朝向比较；结果仅写新建系统临时目录，不修改样本/用户历史。

用法：python -B tools/benchmark_heading.py --replay <指定 stop_last_world.png>
可重复 --replay；--resource-root 必须显式指定历史 data-root 才使用其素材。
标签仅是人工视觉方向，不是独立实机真值；无标签回放不计算准确率。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.image.character_heading import CharacterHeadingReader
from src.image.character_heading_experimental import ExperimentalCharacterHeadingReader
from src.image.detection_assets import read_image
from src.image.heading_manager import CharacterHeadingFacade
from src.image.minimap_locator import minimap_frame


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_frame(crop):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x, y = minimap_frame(1920, 1080).center_px
    frame[y-32:y+33, x-32:x+33] = crop
    return frame


class CountedReader:
    def __init__(self, reader):
        self.reader = reader
        self.calls = 0

    def read(self, *args, **kwargs):
        self.calls += 1
        return self.reader.read(*args, **kwargs)

    def __getattr__(self, key):
        return getattr(self.reader, key)


def compare_frame(frame, *, resource_root=ROOT, name="frame", captured_at=1., label=None):
    """三个模式使用同一个 ndarray；各自独立实验状态，避免处理速度混入回放。"""
    rows = {}
    for mode in ("legacy", "shadow", "experimental"):
        facade = CharacterHeadingFacade(resource_root, mode=mode)
        facade._legacy_reader = CountedReader(CharacterHeadingReader(resource_root))
        facade._exp_reader = CountedReader(ExperimentalCharacterHeadingReader(resource_root))
        facade.set_context(run_id="offline-heading", route_id=name, frame_id=name, captured_at=captured_at)
        tick = time.perf_counter()
        result = facade.read(frame, source="minimap_arrow")
        read_elapsed_ms = (time.perf_counter()-tick)*1000.
        # shadow 是有界采样而非每帧同步比较；统计 raw 前必须显式等尾部完成。
        # 离线单帧允许更长等待，不能把等待时间混入控制 read 延迟。
        try:
            if not facade.flush(timeout=10.):
                raise RuntimeError(f"{mode}: heading benchmark flush timed out")
            rows[mode] = {"result": asdict(result), "diagnostics": facade.diagnostics,
                          "legacy_calls": facade._legacy_reader.calls,
                          "experimental_calls": facade._exp_reader.calls,
                          "total_elapsed_ms": read_elapsed_ms,
                          "read_elapsed_ms": read_elapsed_ms,
                          "read_and_flush_elapsed_ms": (time.perf_counter()-tick)*1000.}
        finally:
            if not facade.close(timeout=10.):
                raise RuntimeError(f"{mode}: heading benchmark close timed out")
    legacy = rows["legacy"]["result"]
    raw = rows["shadow"]["diagnostics"]["experimental"]
    raw_error = (abs((raw["heading"]-label+180.)%360.-180.)
                 if label is not None and raw["heading"] is not None else None)
    legacy_error = (abs((legacy["heading"]-label+180.)%360.-180.)
                    if label is not None and legacy["heading"] is not None else None)
    return {"name": name, "shape": list(frame.shape), "visual_label_deg": label,
            "label_status": "visual_fixture_not_independent_ground_truth" if label is not None else "unlabeled",
            "legacy": legacy, "raw_experimental": raw,
            "legacy_visual_error_deg": legacy_error, "raw_visual_error_deg": raw_error,
            "shadow_control_equals_legacy": rows["shadow"]["result"] == legacy,
            "formal_fallback": rows["experimental"]["diagnostics"]["fallback"],
            "modes": rows}


def run(resource_root=ROOT, replay=()):
    resource_root = Path(resource_root).resolve()
    output = Path(tempfile.mkdtemp(prefix="heading-benchmark-"))
    resources = []
    for name in ("minimap_arrow_south.png", "bigmap_arrow_south.png", "bigmap_arrow_south_mask.png"):
        path = resource_root/"assets/map"/name
        project = ROOT/"assets/map"/name
        resources.append({"path": str(path), "exists": path.is_file(),
                          "sha256": sha256(path) if path.is_file() else None,
                          "matches_project": path.is_file() and project.is_file() and sha256(path) == sha256(project)})
    rows = []
    provenance = json.loads((ROOT/"tests/fixtures/character_heading/provenance.json").read_text(encoding="utf-8"))
    for item in provenance:
        path = ROOT/"tests/fixtures/character_heading"/(item["name"]+".png")
        crop = read_image(path, cv2.IMREAD_COLOR)
        row = compare_frame(fixture_frame(crop), resource_root=resource_root, name=item["name"],
                            label=item.get("expected_visual_heading"))
        row.update({"input_path": str(path), "input_sha256": sha256(path), "provenance": item,
                    "negative": item.get("negative", False)})
        rows.append(row)
    for index, value in enumerate(replay):
        path = Path(value).resolve()
        before = sha256(path)
        frame = read_image(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法解码回放图像: {path}")
        row = compare_frame(frame, resource_root=resource_root, name=f"replay-{index}-{path.parent.name}")
        row.update({"input_path": str(path), "input_sha256": before, "unchanged_after": before == sha256(path),
                    "negative": False})
        summary = path.with_name("summary.json")
        if summary.is_file():
            data = json.loads(summary.read_text(encoding="utf-8-sig"))
            row["historical_evidence"] = {"summary_path": str(summary), "summary_sha256": sha256(summary),
                                          "stop_frame": data.get("stop_frame"),
                                          "camera_W_heading_deg": data.get("camera_W_heading_deg"),
                                          "heading_resolution": data.get("heading_resolution"),
                                          "warning": "历史镜头/控制推断不是本帧角色箭头独立真值"}
        rows.append(row)
    labeled = [row for row in rows if row["visual_label_deg"] is not None]
    negatives = [row for row in rows if row["negative"]]
    unlabeled = [row for row in rows if row["label_status"] == "unlabeled" and not row["negative"]]
    summary = {
        "frames": len(rows), "visual_labeled_positive_frames": len(labeled), "negative_frames": len(negatives),
        "unlabeled_replay_frames": len(unlabeled),
        "raw_experimental_available": sum(row["raw_experimental"]["heading"] is not None for row in rows),
        "legacy_available": sum(row["legacy"]["heading"] is not None for row in rows),
        "formal_fallback_count": sum(row["formal_fallback"] for row in rows),
        "raw_negative_false_accepts": sum(row["raw_experimental"]["heading"] is not None for row in negatives),
        "shadow_control_all_equal_legacy": all(row["shadow_control_equals_legacy"] for row in rows),
    }
    report = {"schema": 1, "resource_root": str(resource_root), "resources": resources,
              "summary": summary, "frames": rows,
              "limitations": ["小样本视觉标签和模板自检，不是实机准确率或已标定置信度",
                              "无标签回放只报告可用性/差异，不能从分数断言哪个角更准确",
                              "每张独立静态帧重置时序，时间序列门控由采集时间单元测试覆盖",
                              "每模式新建读取器；read_elapsed_ms是首次read含热身，shadow不等后台；另报read_and_flush_elapsed_ms，非热态吞吐基准",
                              "shadow日志是有界采样非全量；此工具每帧flush完成再统计raw，不把正式fallback算raw成功",
                              "后台实验仍可能争用CPU，但shadow主线程不串行等待实验或日志I/O",
                              "不执行历史脚本、不捕获屏幕、不发送输入；日志仅系统临时目录",
                              "只使用显式 resource_root，不静默覆盖到项目素材"]}
    path = output/"heading_comparison.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    parser.add_argument("--replay", type=Path, action="append", default=[])
    options = parser.parse_args()
    path, report = run(options.resource_root, options.replay)
    print(json.dumps({"output": str(path), "summary": report["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
