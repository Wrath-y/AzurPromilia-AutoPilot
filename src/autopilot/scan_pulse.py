"""v77 快速扫描脉冲控制器：纯水平巡航门控切人（1/2/3）+ 三重防抖 + 100m 三维球面解算。

设计要点：
1. 保留「边飞边调」：仅在纯水平巡航（非升降、非刹车、非恢复态）触发 1/2/3 切人重置 15s 扫描 CD；
   升降期间静默挂起，升降结束后下一拍立刻补切一次，避免打断 Space/Ctrl 吃起停死区。
2. 默认 4.5s 间隔（硬下限 1.8s > 1.5s 切人 CD）：步距 ~40m 下 100m 球面连续走廊半宽达 75–91m，
   同时在光圈扩散 (~0.75s) 后留足 3.5s+ 清晰无遮挡识别窗口。
3. 三重防抖窗口：
   - in_loc_grace (0.35s)：容忍切人瞬间的 1 帧地图微卡，不误触发定位连击/重锚；
   - in_hud_debounce (0.85s)：容忍切人时飞行 HUD 下方浮现动画闪烁，不误判落地；
   - in_ripple_window (0.75s)：标记新刷新图标黄色光圈扩散期，供感知层错峰确认。
4. 3D 浮标距离解算：结合小地图贴边方位角 + 3D 浮标精确距离 + 玩家估算高度 Z + 地形高程场，
   2 步迭代反算精确水平距离与世界坐标，直接支持 60–100m 贴边目标单帧定标。
"""
from __future__ import annotations

import math
import threading
import time
from typing import Callable, Sequence

SCAN_SPHERE_RADIUS_M = 100.0
QUICK_SCAN_RADIUS_M = 78.0       # 激进实测走廊半宽（全宽 156m）
MIN_SWITCH_CD_S = 1.8            # 大于游戏 1.5s 切人 CD 的安全下限
DEFAULT_INTERVAL_S = 4.5
LOC_GRACE_S = 0.35
HUD_DEBOUNCE_S = 0.85
RIPPLE_WINDOW_S = 0.75


def parse_party_keys(raw: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """解析角色切换键列表（仅保留 '1'~'4'，去重保序，至少 2 个键才可轮切）。"""
    if raw is None:
        return ("1", "2", "3")
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.replace("，", ",").replace(" ", ",").split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in raw if str(t).strip()]
    out: list[str] = []
    for tok in tokens:
        if tok in ("1", "2", "3", "4") and tok not in out:
            out.append(tok)
    return tuple(out) if len(out) >= 2 else ("1", "2", "3")


def effective_sphere_ground_radius(agl_m: float, *, sphere_radius_m: float = SCAN_SPHERE_RADIUS_M) -> float:
    """给定离地高度 agl_m，计算 100m 三维探测球与地面的有效水平切圆半径（米）。"""
    h = max(0.0, float(agl_m))
    if h >= sphere_radius_m:
        return 0.0
    return math.sqrt(sphere_radius_m * sphere_radius_m - h * h)


def corridor_half_width(agl_m: float, step_m: float = 40.5, *, sphere_radius_m: float = SCAN_SPHERE_RADIUS_M) -> float:
    """给定离地高度与两次扫描脉冲的水平步距，计算无盲区连续走廊半宽（米）。"""
    rg = effective_sphere_ground_radius(agl_m, sphere_radius_m=sphere_radius_m)
    half_step = 0.5 * max(0.0, float(step_m))
    if rg <= half_step:
        return 0.0
    return math.sqrt(rg * rg - half_step * half_step)


def project_3d_distance_to_horizontal(
    d_3d_m: float,
    player_z: float,
    ground_z_fn: Callable[[tuple[float, float]], float | None] | None,
    player_xy: tuple[float, float],
    bearing_deg: float,
    *,
    upm: float = 3.2768,
    candidate_points_3d: Sequence[tuple[float, float, float]] | None = None,
) -> tuple[float, tuple[float, float]]:
    """用 3D 浮标精确距离 + 方位角 + 玩家高度 Z 反算水平距离与目标 2D 坐标。

    优先匹配方位射线附近（<=18°）已知刷新点/Boss 的真实 3D 坐标 Z（含空中/洞穴/高台分布），
    用玩家当前 Z 与目标刷新点 Z 的实际高度差反算水平距离；
    若射线上无匹配目录点，再回退到目标落点地表高程迭代估算（避免直接拿玩家脚下离地高度硬减）。
    bearing_deg 沿用 APAP 世界航向约定（0°=东/+x，90°=北/+y，逆时针递增）。
    """
    d3 = max(0.0, float(d_3d_m))
    rad = math.radians(float(bearing_deg))
    ux, uy = math.cos(rad), math.sin(rad)
    px, py = float(player_xy[0]), float(player_xy[1])
    pz = float(player_z)

    # 1. 优先用方位射线附近已知 3D 刷新点（含 Boss）自身的 Z 坐标匹配
    # 按距离动态收窄扇区半角：近处兜住游走与位姿抖动（上限 16°），远处自动收窄到 10°~12°
    if candidate_points_3d and d3 > 0.5:
        best_score = float("inf")
        best_tz: float | None = None
        tol_m = max(14.0, 0.25 * d3)
        max_ang_deg = max(10.0, min(16.0, math.degrees(math.atan2(10.0, d3)) + 4.5))
        for cx, cy, cz in candidate_points_3d:
            dx_m = (float(cx) - px) / upm
            dy_m = (float(cy) - py) / upm
            horiz_c = math.hypot(dx_m, dy_m)
            if horiz_c < 1.0 or horiz_c > d3 + tol_m:
                continue
            cand_brg = math.degrees(math.atan2(dy_m, dx_m)) % 360.0
            ang_err = abs((cand_brg - float(bearing_deg) + 180.0) % 360.0 - 180.0)
            if ang_err > max_ang_deg:
                continue
            cand_d3 = math.hypot(horiz_c, pz - float(cz))
            dist_err = abs(cand_d3 - d3)
            if dist_err > tol_m:
                continue
            score = dist_err + 0.6 * ang_err
            if score < best_score:
                best_score = score
                best_tz = float(cz)
        if best_tz is not None:
            dz = pz - best_tz
            d_horiz = math.sqrt(max(0.0, d3 * d3 - dz * dz))
            tx = px + ux * d_horiz * upm
            ty = py + uy * d_horiz * upm
            return d_horiz, (tx, ty)

    # 2. 回退：用目标落点位置的地表高程 3 步迭代估算目标 Z（限制地面回退最大倾角，防止高空或高度漂移把水平距离钳为 0）
    gz = ground_z_fn((px, py)) if callable(ground_z_fn) else None
    d_horiz = d3
    tx, ty = px, py
    for _ in range(3):
        dz = (pz - float(gz)) if gz is not None else 0.0
        if abs(dz) > 0.85 * d3:
            dz = math.copysign(0.85 * d3, dz)
        d_horiz = math.sqrt(max(0.0, d3 * d3 - dz * dz))
        tx = px + ux * d_horiz * upm
        ty = py + uy * d_horiz * upm
        if callable(ground_z_fn):
            nxt_gz = ground_z_fn((tx, ty))
            if nxt_gz is not None and math.isfinite(nxt_gz):
                gz = float(nxt_gz)
    return d_horiz, (tx, ty)


class ScanPulseController:
    """纯水平巡航脉冲切人控制器（不打断 W 前进，升降期间自动挂起）。"""

    def __init__(
        self,
        *,
        enabled: bool = False,
        interval_s: float = DEFAULT_INTERVAL_S,
        party_keys: str | list[str] | tuple[str, ...] = ("1", "2"),
        tap_fn: Callable[[str], bool] | None = None,
    ):
        self.enabled = bool(enabled)
        self.interval_s = max(MIN_SWITCH_CD_S, float(interval_s or DEFAULT_INTERVAL_S))
        self.party_keys = parse_party_keys(party_keys)
        self._tap_fn = tap_fn
        self._key_idx = 0
        self.last_switch_at: float = -1e9
        self._pending_after_vertical = False
        self.pulse_count = 0
        self.last_key: str | None = None

    def in_loc_grace(self, now: float) -> bool:
        return self.enabled and 0.0 <= (now - self.last_switch_at) <= LOC_GRACE_S

    def in_hud_debounce(self, now: float) -> bool:
        return self.enabled and 0.0 <= (now - self.last_switch_at) <= HUD_DEBOUNCE_S

    def in_ripple_window(self, now: float) -> bool:
        return self.enabled and 0.0 <= (now - self.last_switch_at) <= RIPPLE_WINDOW_S

    def on_vertical_active(self, now: float):
        """升降期间调用：若已到刷新间隔则挂起标记，待升降结束后立刻补切。"""
        if self.enabled and (now - self.last_switch_at) >= self.interval_s:
            self._pending_after_vertical = True

    def maybe_pulse(
        self,
        now: float,
        *,
        is_horizontal_cruise: bool,
        vertical_active: bool,
    ) -> str | None:
        """在满足纯水平巡航且无升降时触发一次切人按键；返回按下的键名或 None。"""
        if not self.enabled:
            return None
        if vertical_active:
            self.on_vertical_active(now)
            return None
        if not is_horizontal_cruise:
            return None
        elapsed = now - self.last_switch_at
        if elapsed < MIN_SWITCH_CD_S:
            return None
        if not self._pending_after_vertical and elapsed < self.interval_s:
            return None

        key = self.party_keys[self._key_idx % len(self.party_keys)]
        self._key_idx = (self._key_idx + 1) % len(self.party_keys)
        ok = True
        if callable(self._tap_fn):
            try:
                ok = bool(self._tap_fn(key))
            except Exception:
                ok = False
        if not ok:
            return None
        self.last_switch_at = now
        self._pending_after_vertical = False
        self.pulse_count += 1
        self.last_key = key
        return key

    def summary(self) -> dict:
        return dict(
            enabled=self.enabled,
            interval_s=self.interval_s,
            party_keys=list(self.party_keys),
            pulse_count=self.pulse_count,
            last_key=self.last_key,
        )


def make_nonblocking_key_tap(task) -> Callable[[str], bool]:
    """构造异步短按（30ms）函数，复用 APAP 现有交互后端且不干扰 W 长按。"""
    def _tap(key: str) -> bool:
        interaction = getattr(getattr(task, "executor", None), "interaction", None)
        if interaction is None:
            return False
        def _worker():
            try:
                if interaction.send_key_down(key, activate=False) is True:
                    time.sleep(0.035)
                    interaction.send_key_up(key)
            except Exception:
                pass
        threading.Thread(target=_worker, daemon=True, name=f"scan-pulse-{key}").start()
        return True
    return _tap
