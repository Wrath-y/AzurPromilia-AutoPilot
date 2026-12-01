"""巡航运行报告落盘：``summary.json`` 检查点、中断快照与异常停机帧。

从 ``SpecialKiboScanTask`` 拆出。报告内容由任务组装，这里只负责写文件，
并保证任何写盘失败都不会掀翻正在进行的巡航。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

from src.image.detection_assets import write_image

SUMMARY = "summary.json"
INTERRUPTION = "interruption.json"
STOP_FRAME = "stop_last_world.png"
#: summary.json 被网页读取时 Windows 的 os.replace 会报 WinError 5；按指数退避重试。
REPLACE_ATTEMPTS = 6


def write_summary(out_dir, report, *, log, sleep=time.sleep, retry=True) -> bool:
    """原子写 ``summary.json``；停键时有界重试，飞行中可选单次无等待尝试。

    失败时报告留在内存，下一个检查点再写；retry=False 不在控制线程退避等待。
    """
    out_dir = Path(out_dir)
    # 紧凑格式：2MB 报告 indent=2 序列化约 0.13s，飞行中每次刷盘都压在控制环上。
    payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    temporary = out_dir / "summary.tmp"
    temporary.write_text(payload, encoding="utf-8")
    attempts = REPLACE_ATTEMPTS if retry else 1
    for attempt in range(attempts):
        try:
            temporary.replace(out_dir / SUMMARY)
            return True
        except PermissionError:
            if attempt == attempts-1:
                if retry:
                    log("checkpoint write skipped (file held by viewer); summary stays in memory")
                return False
            sleep(.05 * (2 ** attempt))
    return False


def write_interruption(out_dir, payload):
    """暂停/停止时的快照；在看门线程里写，不经过任务线程。"""
    (Path(out_dir) / INTERRUPTION).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                                         allow_nan=False), encoding="utf-8")


def save_stop_frame(out_dir, status, frame, stamp, report, *, log, clock=time):
    """异常停机时留最后一张世界帧（含帧龄），用于复盘撞墙/偏航；正常完成或失败都不影响收尾。"""
    if not out_dir or str(status).endswith("complete") or frame is None or stamp is None:
        return
    try:
        if write_image(Path(out_dir) / STOP_FRAME, frame):
            report["stop_frame"] = {"file": STOP_FRAME, "age_seconds": round(clock.perf_counter()-stamp, 3)}
    except Exception as exc:
        log(f"stop frame save skipped: {exc}")
