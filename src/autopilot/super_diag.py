"""超级诊断模式截图记录器：在关键巡航节点与异常瞬间通过现有 WGC/截图帧留存关键画面。

特性：
- 直接复用当前帧或 APAP 自身 WGC 截图缓存（游戏内注入式坐标浮窗已随画面一并捕获），
  不触发前台桌面录屏/BitBlt。
- 所有写盘与截屏异常均内部隔离，绝不阻塞或中断正常巡航。
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np


def _safe_slug(text: str, limit: int = 36) -> str:
    return re.sub(r"[^0-9A-Za-z_-]+", "_", str(text or "event")).strip("_")[:limit] or "event"


class SuperDiagRecorder:
    """轻量、异常隔离的超级诊断关键帧记录器（纯 WGC / 现有帧）。"""

    def __init__(self, out_dir: str | Path, *, max_images: int = 800):
        self.root = Path(out_dir) / "super_diag"
        self.max_images = int(max_images)
        self.seq = 0
        self.errors = 0
        self._last_tag_at: dict[str, float] = {}
        self._index_path = self.root / "index.jsonl"

    def capture(
        self,
        tag: str,
        *,
        task: Any = None,
        frame: np.ndarray | None = None,
        route_id: str | None = None,
        cursor: int | None = None,
        est_z: float | None = None,
        pos: tuple[float, float] | list[float] | None = None,
        heading: float | None = None,
        min_interval_s: float = 0.0,
        fresh: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        """抓取并落盘一张超级诊断截图（直接用 WGC / 现有游戏帧），返回文件名。"""
        if self.seq >= self.max_images:
            return None
        now = time.perf_counter()
        if min_interval_s > 0.0:
            prev = self._last_tag_at.get(tag, -1e9)
            if now - prev < min_interval_s:
                return None
        self._last_tag_at[tag] = now

        img = None
        source = "none"
        if frame is not None and isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.size > 0:
            img = frame
            source = "game_frame"
        elif task is not None:
            cap = getattr(task, "_capture", None)
            if cap is not None:
                if fresh and hasattr(cap, "capture_frame"):
                    try:
                        cur_f, _ = cap.capture_frame()
                        if cur_f is not None and cur_f.ndim == 3 and cur_f.size > 0:
                            img = cur_f
                            source = f"wgc_fresh({getattr(cap, 'backend_name', 'capture')})"
                    except Exception:
                        pass
                # 优先取最新一帧 WGC 截图；若缓存为空则尝试现采一帧
                if img is None and hasattr(cap, "get_last_frame"):
                    try:
                        last_f, _ = cap.get_last_frame()
                        if last_f is not None and last_f.ndim == 3 and last_f.size > 0:
                            img = last_f
                            source = f"wgc_last({getattr(cap, 'backend_name', 'capture')})"
                    except Exception:
                        pass
                if img is None and hasattr(cap, "capture_frame"):
                    try:
                        cur_f, _ = cap.capture_frame()
                        if cur_f is not None and cur_f.ndim == 3 and cur_f.size > 0:
                            img = cur_f
                            source = f"wgc_live({getattr(cap, 'backend_name', 'capture')})"
                    except Exception:
                        pass
        if img is None:
            return None

        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.seq += 1
            r_slug = _safe_slug(route_id or getattr(task, "_patrol_active_route_id", "") or "run", 20)
            t_slug = _safe_slug(tag, 32)
            w_part = f"_w{cursor}" if cursor is not None else ""
            fname = f"{self.seq:04d}_{r_slug}_{t_slug}{w_part}.png"
            target = self.root / fname
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                self.errors += 1
                return None
            target.write_bytes(buf.tobytes())
            rec = {
                "seq": self.seq,
                "wall_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "perf_t": round(now, 3),
                "tag": tag,
                "route_id": route_id or getattr(task, "_patrol_active_route_id", None),
                "cursor": cursor,
                "est_z": round(float(est_z), 2) if est_z is not None else None,
                "pos": [round(float(pos[0]), 2), round(float(pos[1]), 2)] if pos is not None else None,
                "heading": round(float(heading), 2) if heading is not None else None,
                "capture_source": source,
                "image": fname,
                "extra": extra or {},
            }
            with self._index_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return fname
        except Exception:
            self.errors += 1
            return None
