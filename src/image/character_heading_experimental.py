"""实验轨原始证据：颜色与中心/方向/背景门控，不在内部调用 legacy。

分数只是形状相似度，非准确率。时序门控拒绝不合理角跳，不把限幅产生的
中间角伪装成实测；采集时间可注入，缺失/倒序/长间隔会清除连续性状态。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time

import cv2
import numpy as np

from src.image.character_heading import CharacterHeading, SilhouetteHeading
from src.image.detection_assets import read_image
from src.image.minimap_locator import ARROW_HSV_RANGE, minimap_frame


class ExperimentalCharacterHeadingReader:
    """只读单帧实验轨；大地图明确拒识，由 Facade 决定是否回退。"""

    def __init__(self, resource_root: str | Path, *, clock=time.monotonic):
        self.resource_root = Path(resource_root)
        self._clock = clock
        self._captured_at = None
        self._last_heading: float | None = None
        self._last_heading_at: float | None = None
        self._max_angular_velocity = 240.  # 度/秒；不是度/帧。
        self._max_gap = 1.
        self.last_diagnostics: dict = {}
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        ref = read_image(self.resource_root / "assets/map/minimap_arrow_south.png", cv2.IMREAD_UNCHANGED)
        self._matcher = (SilhouetteHeading(ref, min_score=.80, min_margin=.04)
                         if ref is not None and ref.ndim == 3 and ref.shape[2] == 4 else None)

    def set_context(self, *, captured_at=None, **_context):
        self._captured_at = captured_at

    def reset_temporal_state(self):
        self._last_heading = None
        self._last_heading_at = None
        self._captured_at = None

    def reset(self, reason="explicit"):
        self.reset_temporal_state()
        self.last_diagnostics = {}

    def _record_diagnostics(self, result, diagnostics):
        # 共享核的字典属于该次原始观测；只复制，不向其写入实验轨门控。
        snapshot = deepcopy(getattr(result, "diagnostics", {}))
        snapshot.update(deepcopy(diagnostics))
        candidate = getattr(result, "candidate_heading", None)
        snapshot.setdefault("candidate_heading", result.heading if candidate is None else candidate)
        snapshot.update(accepted=result.heading is not None, heading=result.heading,
                        source=result.source, method=result.method, reason=result.reason)
        self.last_diagnostics = snapshot
        if hasattr(result, "diagnostics"):
            return replace(result, diagnostics=deepcopy(snapshot))
        return result

    def read(self, frame: np.ndarray, *, source: str, center=None) -> CharacterHeading:
        if (frame is None or getattr(frame, "ndim", 0) != 3 or frame.dtype != np.uint8
                or frame.shape[2] != 3):
            self.reset_temporal_state()
            return self._record_diagnostics(
                CharacterHeading(source=source, reason="实验轨输入帧非法", method="experimental_invalid_frame"),
                {"failed_gate": "invalid_frame", "failure_source": "input"})
        if source != "minimap_arrow":
            self.reset_temporal_state()
            return self._record_diagnostics(
                CharacterHeading(source=source, reason="实验轨不支持此 UI 来源", method="experimental_unsupported_source"),
                {"failed_gate": "unsupported_source", "failure_source": "input"})
        h, w = frame.shape[:2]
        if center is None:
            center = minimap_frame(w, h).center_px
        radius = max(12, round(32 * h / 1080.))
        x, y = int(round(center[0])), int(round(center[1]))
        if x-radius < 0 or y-radius < 0 or x+radius >= w or y+radius >= h:
            self.reset_temporal_state()
            return self._record_diagnostics(
                CharacterHeading(source=source, reason="小地图裁图不完整", method="experimental_clipped"),
                {"failed_gate": "clipped", "failure_source": "input", "center": center})
        crop = frame[y-radius:y+radius+1, x-radius:x+radius+1]
        if crop.shape[:2] != (65, 65):
            crop = cv2.resize(crop, (65, 65), interpolation=cv2.INTER_LINEAR)
        measured = replace(self._extract_heading_experimental(crop), source=source)
        return self._gate_temporal(measured, diagnostics=self.last_diagnostics)

    def _color_mask(self, crop):
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        low, high = ARROW_HSV_RANGE
        gold = cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8)) > 0
        b, g, r = (crop[:, :, index].astype(np.float32) for index in range(3))
        # 高频绝不可 OR 绕开颜色：白/蓝地标、绿色植被也可能具有强边缘。
        # 有标签模板 R-G 范围为 16..73，不能以旧的 <36 误删箭尾。
        # 范围仍受原 HSV 约束；此处不是为了让单张黄底样本过分数而放宽。
        color = gold & (r-g <= 80.) & (b >= g*.24) & (r > 110.) & (g > 95.)
        return color, hsv[:, :, 2]

    def _extract_heading_experimental(self, crop: np.ndarray) -> CharacterHeading:
        if self._matcher is None:
            return self._record_diagnostics(
                CharacterHeading(reason="实验轨小地图模板缺失", method="experimental_missing_template"),
                {"failed_gate": "missing_template", "failure_source": "template"})
        color, value = self._color_mask(crop)
        # 同帧各层掩码/像素只算一次；高频支持复用 v220，不能扩大颜色候选。
        masks = {f"v{threshold}": color & (value >= threshold) for threshold in (220, 235)}
        layers = {}
        for name, mask in masks.items():
            pixels = int(np.count_nonzero(mask))
            gate = "background_contamination" if pixels > 750 else "foreground_pixels" if pixels < 12 else None
            layers[name] = dict(candidate_heading=None, heading=None, accepted=False,
                                score=None, direction_margin=None, foreground_pixels=pixels,
                                center=None, failed_gate=gate, matcher_called=False,
                                min_score=self._matcher.min_score, min_margin=self._matcher.min_margin,
                                center_tolerance_px=4., center_target_px=(32., 32.))
        diagnostics = dict(layers=layers, failed_gate=None, failure_source=None,
                           failed_layer=None, highlight_difference_deg=None,
                           high_frequency=dict(evaluated=False, support=None, min_support=.35))
        failed = [name for name, layer in layers.items() if layer["failed_gate"] is not None]
        if failed:
            # 任一层必拒就不搜索整帧；保留污染为真实原因，不能被另层低分覆盖。
            name = next((name for name in failed if layers[name]["failed_gate"] == "background_contamination"), failed[0])
            gate = layers[name]["failed_gate"]
            for layer in layers.values():
                if layer["failed_gate"] is None:
                    layer["skipped_reason"] = "other_layer_rejected"
            diagnostics.update(failed_gate=gate, failure_source=name, failed_layer=name)
            reason = "实验轨背景同色污染过多" if gate == "background_contamination" else "实验轨亮度层前景不足"
            return self._record_diagnostics(
                CharacterHeading(source="minimap_arrow", reason=reason, method="experimental_shape_rejected",
                                 foreground_pixels=layers[name]["foreground_pixels"]), diagnostics)

        results = []
        for name, mask in masks.items():
            reused = bool(results) and np.array_equal(mask, masks["v220"])
            if reused:
                result = replace(results[0], method=f"experimental_color_{name}")
                layers[name]["reused_from"] = "v220"
            else:
                result = self._matcher._match_foreground(mask.astype(np.float32), center_tolerance=4.,
                           source="minimap_arrow", method=f"experimental_color_{name}")
            raw = deepcopy(getattr(result, "diagnostics", {}))
            candidate = raw.get("candidate_heading", getattr(result, "candidate_heading", result.heading))
            gate = raw.get("failed_gate")
            if result.heading is None and gate is None:
                # 兼容尚无详细诊断的共享核；不凭低分推断未经测量的中心偏移。
                gate = ("score" if result.score < self._matcher.min_score else
                        "direction_margin" if result.direction_margin < self._matcher.min_margin else "no_candidate")
            layers[name].update(candidate_heading=candidate, heading=result.heading,
                                accepted=result.heading is not None, score=result.score,
                                direction_margin=result.direction_margin, center=result.center,
                                failed_gate=gate, matcher_called=not reused, reason=result.reason, matcher=raw)
            results.append(result)
        weakest = min(results, key=lambda item: item.score)
        failed = [name for name, result in zip(layers, results) if result.heading is None]
        if failed:
            name = failed[0]
            diagnostics.update(failed_gate=layers[name]["failed_gate"], failure_source=name, failed_layer=name)
            reason = f"实验轨 {name} 门控未通过: {layers[name]['reason']}"
            return self._record_diagnostics(replace(weakest, heading=None, reason=reason,
                                                    method="experimental_shape_rejected"), diagnostics)
        difference = abs((results[0].heading-results[1].heading+180.) % 360.-180.)
        diagnostics["highlight_difference_deg"] = difference
        diagnostics["candidate_heading"] = results[0].heading
        if difference > 10.:
            diagnostics.update(failed_gate="direction_conflict", failure_source="v220/v235")
            return self._record_diagnostics(
                replace(weakest, heading=None, reason="实验轨双亮度方向冲突",
                        method="experimental_direction_conflict"), diagnostics)
        # 昂贵形态学只在双层形状和方向都通过后做，不改变支持门槛。
        tophat = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, self._tophat_kernel)
        highpass = cv2.cvtColor(tophat, cv2.COLOR_BGR2GRAY) > 20
        support = float(np.count_nonzero(highpass & masks["v220"])) / layers["v220"]["foreground_pixels"]
        diagnostics["high_frequency"].update(evaluated=True, support=support, layer="v220")
        if support < .35:
            diagnostics.update(failed_gate="high_frequency", failure_source="v220")
            return self._record_diagnostics(
                replace(weakest, heading=None, reason="实验轨局部高频支持不足",
                        method="experimental_highpass_rejected"), diagnostics)
        # 5°搜索步长、亮度层分歧及非相邻方向竞争共同给出保守的不确定度。
        uncertainty = max(12., 12.+difference/2.+max(0., .15-weakest.direction_margin)*80.)
        return self._record_diagnostics(
            replace(weakest, heading=results[0].heading, uncertainty_deg=uncertainty,
                    reason="实验轨颜色、中心、非相邻方向竞争和双亮度门控通过",
                    method="experimental_color_shape_dual_highlight"), diagnostics)

    def _gate_temporal(self, measured: CharacterHeading, *, diagnostics=None) -> CharacterHeading:
        diagnostics = deepcopy(getattr(measured, "diagnostics", {}) if diagnostics is None else diagnostics)
        candidate = getattr(measured, "candidate_heading", None)
        diagnostics.setdefault("candidate_heading", measured.heading if candidate is None else candidate)
        temporal = dict(evaluated=False, failed_gate=None, measured_heading=measured.heading)
        diagnostics["temporal"] = temporal
        timestamp, self._captured_at = self._captured_at, None
        if measured.heading is None:
            self.reset_temporal_state()
            temporal["skipped_reason"] = "measurement_rejected"
            return self._record_diagnostics(measured, diagnostics)
        now = self._clock() if timestamp is None else timestamp
        temporal["evaluated"] = True
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not np.isfinite(now):
            self.reset_temporal_state()
            temporal["failed_gate"] = "invalid_time"
            diagnostics.update(failed_gate="invalid_time", failure_source="temporal")
            return self._record_diagnostics(
                replace(measured, heading=None, reason="实验轨采集时间非法", method="experimental_invalid_time"), diagnostics)
        now = float(now)
        temporal["captured_at"] = now
        if self._last_heading is not None:
            dt = now - self._last_heading_at
            temporal.update(previous_heading=self._last_heading, previous_captured_at=self._last_heading_at,
                            dt_s=dt)
            if dt <= 0.:
                self.reset_temporal_state()
                temporal["failed_gate"] = "out_of_order"
                diagnostics.update(failed_gate="out_of_order", failure_source="temporal")
                return self._record_diagnostics(
                    replace(measured, heading=None, reason="实验轨采集时间重复或倒序",
                            method="experimental_out_of_order"), diagnostics)
            if dt <= self._max_gap:
                delta = abs((measured.heading-self._last_heading+180.) % 360.-180.)
                temporal.update(delta_deg=delta, max_delta_deg=12. + self._max_angular_velocity * dt)
                if delta > 12. + self._max_angular_velocity * dt:
                    # 保留最后可信角，孤立异常不能推进状态；也不输出虚构中间角。
                    temporal["failed_gate"] = "temporal_jump"
                    diagnostics.update(failed_gate="temporal_jump", failure_source="temporal")
                    return self._record_diagnostics(
                        replace(measured, heading=None,
                                reason=f"实验轨角跳拒识: {delta:.1f}度/{dt:.3f}秒",
                                method="experimental_temporal_jump",
                                uncertainty_deg=max(measured.uncertainty_deg, delta)), diagnostics)
        self._last_heading = measured.heading
        self._last_heading_at = now
        return self._record_diagnostics(measured, diagnostics)
