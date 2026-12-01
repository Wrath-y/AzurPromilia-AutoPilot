"""旋转地图实验同帧合同；原A的Fix/ArrowReading语义保持不变。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class FrameIdentity:
    frame_id: str
    captured_at: float
    run_id: str
    route_id: str
    map_id: str
    epoch: int
    orientation_mode: str = 'camera_up'

    def __post_init__(self):
        for value in (self.frame_id, self.run_id, self.route_id, self.map_id):
            if not isinstance(value, str) or not 0 < len(value) <= 256:
                raise ValueError('帧/运行/路线/地图标识必须为有界字符串')
        if not _finite(self.captured_at) or self.captured_at < 0:
            raise ValueError('源时间必须为非负有限原始数值')
        if type(self.epoch) is not int or not 0 <= self.epoch <= 2**53-1:
            raise ValueError('代次必须为非负整数')
        if self.orientation_mode != 'camera_up':
            raise ValueError('D实验只接受明确camera_up来源')

    @property
    def context(self):
        return self.run_id, self.route_id, self.map_id, self.epoch, self.orientation_mode

    def to_dict(self):
        return dict(frame_id=self.frame_id, captured_at=self.captured_at, run_id=self.run_id,
                    route_id=self.route_id, map_id=self.map_id, epoch=self.epoch,
                    orientation_mode=self.orientation_mode)


@dataclass(frozen=True)
class CameraUpFix:
    identity: FrameIdentity
    position: tuple[float, float] | None
    camera_yaw: float | None
    matrix: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    position_sigma: float | None
    angle_sigma: float | None
    accepted: bool
    method: str
    reason: str = ''
    inliers: int = 0
    matches: int = 0
    residual_px: float | None = None
    elapsed: float = 0.
    absolute_verified: bool = False
    reference_frame_id: str | None = None
    diagnostics: dict = field(default_factory=dict, compare=False)

    def to_dict(self):
        def number(value):
            return float(value) if value is not None and math.isfinite(float(value)) else None
        return dict(source=self.identity.to_dict(), position=None if self.position is None else list(self.position),
                    camera_yaw=number(self.camera_yaw), matrix=None if self.matrix is None else [list(r) for r in self.matrix],
                    position_sigma=number(self.position_sigma), angle_sigma=number(self.angle_sigma),
                    accepted=bool(self.accepted), method=self.method, reason=self.reason,
                    inliers=int(self.inliers), matches=int(self.matches), residual_px=number(self.residual_px),
                    elapsed_ms=number(self.elapsed*1000), absolute_verified=bool(self.absolute_verified),
                    reference_frame_id=self.reference_frame_id, diagnostics=dict(self.diagnostics))
