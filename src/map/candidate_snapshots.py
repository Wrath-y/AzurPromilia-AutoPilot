"""特殊奇波候选快照：把每个候选（含被否决的）的小地图截图和元数据留档。

目的是在正式服巡航中积累真实样本（贴边、呼吸闪烁、遮挡、boss/谜题/蛋旁边），
用来复查漏检/误检和后续调阈值。快照只是原始证据，不参与判定。

- ``add`` 只在内存里裁一块小地图（约 300x260，1080p），不做磁盘 IO；
- ``flush`` 写 PNG 和 ``candidates.jsonl``（追加），由调用方在没按住移动键时调用；
- 限流：同一 (原因, 约 16px 网格位置) 在 ``SAME_KEY_SECONDS`` 内只留一张；每个原因
  最多 ``PER_REASON_LIMIT`` 张、整次运行最多 ``RUN_LIMIT`` 张；待写队列有上限，
  溢出只计数，不囤帧。
"""
from __future__ import annotations

import json
import math

import cv2

from src.image.detection_assets import write_image

from src.image.minimap_special_icon import minimap_icon_geometry

SAME_KEY_SECONDS = 5.
PER_REASON_LIMIT = 80
RUN_LIMIT = 300
PENDING_LIMIT = 40


class CandidateSnapshots:
    def __init__(self, directory):
        self.directory = directory
        self.saved = 0
        self.queued = 0          # 已排队的截图总数（文件名序号，不复用）
        self.dropped = 0
        self.per_reason = {}
        self._last_key = {}
        self._pending = []
        self.write_error = None

    def add(self, frame, center, *, status, reason, timestamp, mode=None, track=None,
            pose=None, pose_verified=False):
        """排队一张候选快照；返回快照文件名，限流跳过时返回 None。"""
        if self.directory is None or frame is None or getattr(frame, "ndim", 0) != 3:
            return None
        try:
            cx, cy = map(float, center)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return None
        height, width = frame.shape[:2]
        scale = height / 1080.
        key = (reason, round(cx / (16 * scale)), round(cy / (16 * scale)))
        if timestamp - self._last_key.get(key, -1e18) < SAME_KEY_SECONDS:
            return None
        if (self.queued >= RUN_LIMIT
                or self.per_reason.get(reason, 0) >= PER_REASON_LIMIT):
            return None
        if len(self._pending) >= PENDING_LIMIT:
            self.dropped += 1
            return None
        self._last_key[key] = timestamp
        try:
            pose = tuple(map(float, pose)) if pose is not None else None
        except (TypeError, ValueError):
            pose = None
        if pose is not None and not all(math.isfinite(v) for v in pose):
            pose = None
        self.per_reason[reason] = self.per_reason.get(reason, 0) + 1
        (mx, my), radius = minimap_icon_geometry(width, height)
        x0, y0 = max(0, int(mx - radius - 60 * scale)), max(0, int(my - radius - 40 * scale))
        x1, y1 = min(width, math.ceil(mx + radius + 60 * scale)), min(height, math.ceil(my + radius + 40 * scale))
        self.queued += 1
        name = f"cand_{self.queued:04d}_{status}_{reason}.png"
        offset = (cx - mx, cy - my)
        meta = {"image": name, "timestamp": timestamp, "status": status, "reason": reason,
                "mode": mode, "center": [round(cx, 2), round(cy, 2)],
                "crop_origin": [x0, y0], "frame_size": [width, height],
                "pixel_offset": [round(offset[0], 2), round(offset[1], 2)],
                "radial_px_1080": round(math.hypot(*offset) / scale, 2),
                "bearing_deg": round(math.degrees(math.atan2(offset[0], -offset[1])) % 360, 2),
                "track": track, "player_pose": list(pose) if pose is not None else None,
                "player_pose_verified": bool(pose is not None and pose_verified)}
        self._pending.append((name, frame[y0:y1, x0:x1].copy(), meta))
        return name

    def note(self, meta):
        """不带截图的事件（例如轨迹过期未确认），引用之前的快照文件名。"""
        if self.directory is None:
            return
        if len(self._pending) >= PENDING_LIMIT:
            self.dropped += 1
            return
        self._pending.append((None, None, meta))

    def flush(self):
        if self.directory is None or not self._pending:
            return True
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            lines = []
            for name, crop, meta in self._pending:
                if crop is not None and not write_image(self.directory / name, crop):
                    raise OSError(f"候选快照写入失败: {name}")
                lines.append(json.dumps(meta, ensure_ascii=False, allow_nan=False))
            with open(self.directory / "candidates.jsonl", "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except (OSError, ValueError, cv2.error) as exc:
            self.write_error = str(exc)
            return False
        self.saved += sum(1 for name, _, _ in self._pending if name is not None)
        self._pending = []
        self.write_error = None
        return True
