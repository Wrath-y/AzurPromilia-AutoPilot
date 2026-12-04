"""纯按键+鼠标时间轴宏执行器（100% 自研）：
- 绝对时钟 + 1ms Windows 定时器精度（timeBeginPeriod(1)），消除高频鼠标事件累积时漂；
- 回放前将 Windows 指针加速还原为录制时快照（finally 自动恢复），整包复现 Raw Input 位移；旧宏无快照时退化为线性小步；
- 启动前逐帧闭环对齐录制起始朝向，后台 4Hz 世界画面守卫防弹菜单盲发键，超大鼠标位移按总位移不变拆分；
- 纯只读前台检测（绝不抢前台）：切出游戏窗口、失去世界画面、按急停热键或点击停止后立即松开全部按键并安全退出；
- 后台异步小地图被动定位线程，实时绘制「实际航线」与「实际覆盖」带，完全不阻塞宏时间轴。
"""
from __future__ import annotations

import ctypes
import math
import threading
import time

from src.interaction.flight import game_input_allowed


_KEY_MAP = {
    'W': 'w',
    'A': 'a',
    'S': 's',
    'D': 'd',
    'Space': 'space',
    'Ctrl': 'ctrl',
    'Shift': 'shift',
    'T': 't',
    'F': 'f',
}

_MOUSE_EVENT_CAP = 360
_ALIGN_TOLERANCE_DEG = 8.0
_ALIGN_HARD_REJECT_DEG = 25.0
_ALIGN_PIXEL_CAP = 360


def _macro_can_continue(task) -> bool:
    """只读检查：任务未停止/未暂停 且 游戏窗口仍在前台（绝不抢前台）。"""
    return bool(game_input_allowed(task))


def _split_oversized(dx: int, dy: int, *, cap: int = _MOUSE_EVENT_CAP):
    """把超过单事件上限的位移按总位移不变原则拆成若干等份；(0, 0) 返回空元组。"""
    if not dx and not dy:
        return ()
    span = max(abs(dx), abs(dy))
    n = max(1, (span + cap - 1) // cap)
    if n == 1:
        return ((dx, dy),)
    px = py = 0
    out = []
    for i in range(1, n + 1):
        tx = int(round(dx * i / n))
        ty = int(round(dy * i / n))
        sx, sy = tx - px, ty - py
        px, py = tx, ty
        if sx or sy:
            out.append((sx, sy))
    return tuple(out)


def _macro_speed_mismatch(macro_track: dict, task) -> str:
    """检查录制参考速度与当前面板速度是否一致；不一致返回可读拒跑原因，旧宏无参考速度时放行。"""
    checks = (
        ('reference_flight_speed', '飞行速度(单位)', '空中'),
        ('reference_ground_speed', '地面速度(单位)', '地面'),
    )
    for ref_key, cfg_key, label in checks:
        ref = macro_track.get(ref_key)
        cur = task.config.get(cfg_key) if hasattr(task, 'config') and isinstance(task.config, dict) else None
        if not isinstance(ref, (int, float)) or isinstance(ref, bool):
            continue
        if not isinstance(cur, (int, float)) or isinstance(cur, bool):
            continue
        if not (math.isfinite(ref) and math.isfinite(cur)) or ref <= 0 or cur <= 0:
            continue
        if abs(float(cur) - float(ref)) > 0.5:
            return (
                f'该按键宏录制时{label}速度 {float(ref):.0f}，当前 {float(cur):.0f}。'
                f'时间轴宏在改变速度后会导致直线与转弯错位，请把速度改回录制值，或重新录制。'
            )
    return ''


def _fresh_world_frame(task):
    """取一张当前世界帧；任何失败或非世界画面返回 None。绝不抢前台、不抛异常。"""
    try:
        task._patrol_budget()
    except Exception:
        return None
    try:
        frame = task.next_frame()
    except Exception:
        return None
    if frame is None:
        return None
    try:
        if task._diagnostic_screen(frame) != 'world':
            return None
    except Exception:
        return None
    return frame


def _resolve_expected_start_heading(route, start_heading: float | None) -> tuple[float | None, str]:
    """优先取起点 departure_ref 对应的官方 TP 落地朝向（0 误差），未命中再回退到录制记录值。"""
    if isinstance(route, (list, tuple)) and route and isinstance(route[0], dict):
        dep_ref = route[0].get('departure_ref')
        if dep_ref is not None:
            from src.map.tp_baseline import official_heading_for_departure_ref
            official = official_heading_for_departure_ref(dep_ref)
            if official is not None:
                return official, 'official_table'
    if start_heading is not None and not isinstance(start_heading, bool):
        try:
            val = float(start_heading)
            if math.isfinite(val):
                return val, 'recorded'
        except (TypeError, ValueError):
            pass
    return None, 'none'


def _align_start_heading(task, start_heading: float | None, *, route=None) -> dict:
    """一次性核对起始朝向（锚定官方 TP 落地朝向）：
    - |diff| <= 8°：在箭头识别噪声内，直接放行、不发任何鼠标转动；
    - |diff| > 25°：直接拒跑（录制起点与本次传送点不符）；
    - 8° < |diff| <= 25°：仅在转镜头模式且具备标定灵敏度时发单次修正并复核，固定镜头模式直接拒跑。
    """
    expected, expected_source = _resolve_expected_start_heading(route, start_heading)
    row = dict(
        requested=expected,
        expected_source=expected_source,
        status='skipped',
        reason='',
        control_mode=None,
        pulses=[],
        final_heading=None,
        final_error=None,
    )
    if expected is None:
        row['reason'] = 'no_start_heading'
        task.log_info('跳过宏起始朝向核对：该线路既无官方传送点基准也无录制起始朝向')
        return row

    from src.autopilot.arrow import ArrowReader
    reader = ArrowReader(asset_dir=task.storage_root / 'assets/map')
    cfg = task._patrol_control_config()
    mode = cfg.get('mode') if isinstance(cfg, dict) else None
    row['control_mode'] = mode

    task._patrol_budget()
    if not _macro_can_continue(task):
        row['status'] = 'rejected'
        row['reason'] = 'focus_lost'
        raise RuntimeError('按键宏未启动：起始朝向核对失败（focus_lost）')
    frame = _fresh_world_frame(task)
    if frame is None:
        row['status'] = 'rejected'
        row['reason'] = 'no_world_frame'
        raise RuntimeError('按键宏未启动：起始朝向核对失败（no_world_frame）')
    arr = reader.read_robust_frame(frame)
    if not arr.accepted or arr.heading is None:
        row['status'] = 'rejected'
        row['reason'] = 'arrow_unreadable'
        raise RuntimeError('按键宏未启动：起始朝向核对失败（arrow_unreadable）')

    diff = ((float(arr.heading) - float(expected) + 180.0) % 360.0) - 180.0
    row['final_heading'] = float(arr.heading)
    row['final_error'] = float(diff)

    if abs(diff) <= _ALIGN_TOLERANCE_DEG:
        row['status'] = 'already_aligned'
        return row

    if abs(diff) > _ALIGN_HARD_REJECT_DEG:
        row['status'] = 'rejected'
        row['reason'] = 'heading_mismatch'
        raise RuntimeError(
            f'按键宏未启动：录制起点与本次传送点不符（实测 {float(arr.heading):.1f}°，期望 {float(expected):.1f}°，偏差 {diff:+.1f}°）'
        )

    raw_ppd = cfg.get('pixels_per_degree') if isinstance(cfg, dict) else None
    has_calibrated_ppd = (
        mode is not None
        and mode != 'fixed_wasd'
        and isinstance(raw_ppd, (int, float))
        and not isinstance(raw_ppd, bool)
        and math.isfinite(float(raw_ppd))
        and 0.1 <= float(raw_ppd) <= 50.0
    )
    if not has_calibrated_ppd:
        row['status'] = 'rejected'
        row['reason'] = 'fixed_camera_heading_drift'
        raise RuntimeError(
            f'按键宏未启动：固定镜头模式下初始朝向偏离 {diff:+.1f}°（超过 {_ALIGN_TOLERANCE_DEG:.0f}° 容差且无标定灵敏度，拒绝盲转）'
        )

    px_per_deg = float(raw_ppd)
    dx = max(-_ALIGN_PIXEL_CAP, min(_ALIGN_PIXEL_CAP, int(round(diff * px_per_deg))))
    if not dx:
        row['status'] = 'rejected'
        row['reason'] = 'pixel_rounding_zero'
        raise RuntimeError('按键宏未启动：起始朝向修正像素为零（pixel_rounding_zero）')
    if task.active_and_send_mouse_delta(dx, 0, activate=False, steps=3, delay=0.005) is False:
        row['status'] = 'rejected'
        row['reason'] = 'yaw_dispatch_denied'
        raise RuntimeError('按键宏未启动：起始朝向修正派发失败（yaw_dispatch_denied）')
    row['pulses'].append(dict(
        attempt=0,
        heading=round(float(arr.heading), 2),
        error=round(diff, 2),
        pixels=dx,
    ))
    if hasattr(task, 'sleep'):
        task.sleep(0.06)
    else:
        time.sleep(0.06)

    task._patrol_budget()
    if not _macro_can_continue(task):
        row['status'] = 'rejected'
        row['reason'] = 'focus_lost'
        raise RuntimeError('按键宏未启动：起始朝向复核失败（focus_lost）')
    frame2 = _fresh_world_frame(task)
    if frame2 is None:
        row['status'] = 'rejected'
        row['reason'] = 'no_world_frame'
        raise RuntimeError('按键宏未启动：起始朝向复核失败（no_world_frame）')
    arr2 = reader.read_robust_frame(frame2)
    if not arr2.accepted or arr2.heading is None:
        row['status'] = 'rejected'
        row['reason'] = 'arrow_unreadable'
        raise RuntimeError('按键宏未启动：起始朝向复核失败（arrow_unreadable）')
    diff2 = ((float(arr2.heading) - float(expected) + 180.0) % 360.0) - 180.0
    row['final_heading'] = float(arr2.heading)
    row['final_error'] = float(diff2)
    if abs(diff2) <= _ALIGN_TOLERANCE_DEG:
        row['status'] = 'aligned'
        return row

    row['status'] = 'rejected'
    row['reason'] = 'correction_unconverged'
    raise RuntimeError(
        f'按键宏未启动：单次朝向修正后仍偏离 {diff2:+.1f}°（correction_unconverged）'
    )


class _WorldGuardProbe:
    """独立线程 4Hz 采样是否仍在游戏世界画面；回放线程只读布尔状态，零阻塞时间轴。"""

    def __init__(self, task, *, period: float = 0.25, stale_limit: float = 1.5):
        self.task = task
        self.period = period
        self.stale_limit = stale_limit
        self._stop = threading.Event()
        self._ok_at = time.perf_counter()
        self._checked = 0
        self._failed = 0
        self._thread: threading.Thread | None = None
        self.last_reason = ''

    def start(self):
        def _worker():
            while not self._stop.wait(self.period):
                if not _macro_can_continue(self.task):
                    return
                try:
                    ok = bool(self.task._patrol_ground_guard())
                except Exception as exc:
                    self.last_reason = f'{type(exc).__name__}: {exc}'
                    ok = False
                self._checked += 1
                if ok:
                    self._ok_at = time.perf_counter()
                else:
                    self._failed += 1
                    failure = getattr(self.task, '_patrol_guard_failure', None)
                    if isinstance(failure, dict) and failure.get('reason'):
                        self.last_reason = str(failure['reason'])
                    elif not self.last_reason:
                        self.last_reason = 'world_guard_rejected'
        self._thread = threading.Thread(target=_worker, name='macro-world-guard', daemon=True)
        self._thread.start()
        return self

    def alive(self) -> bool:
        if not self._checked:
            return True
        return (time.perf_counter() - self._ok_at) <= self.stale_limit

    def summary(self) -> dict:
        return dict(
            checked=self._checked,
            failed=self._failed,
            period=self.period,
            stale_limit=self.stale_limit,
            last_reason=self.last_reason,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.6)


def _schedule_async_loot_ocr(task, *, expected_item: str, gather_seconds: float,
                             seq_num: int, stop_event: threading.Event) -> None:
    """在后台异步读取左侧收获区 OCR 并记入采集统计，完全不阻塞宏时间轴。"""
    def _worker():
        try:
            from src.tasks.gathering import GatherStore, _extract_ocr_texts, crop_roi, parse_loot_lines
            store = GatherStore(task.storage_root)
            cfg = store.load_config()
            delay = float(cfg.get('loot_read_delay', 0.6) or 0.6)
            if stop_event.wait(delay):
                return
            frame = getattr(task, '_patrol_last_world_frame', None)
            if frame is None:
                return
            patch = crop_roi(frame, cfg['loot_roi'])
            if patch is None:
                return
            texts = _extract_ocr_texts(task.ocr(x=0.0, y=0.0, to_x=1.0, to_y=1.0, frame=patch) or [])
            parsed = parse_loot_lines(texts)
            if not parsed:
                return
            route_id = str(getattr(task, '_patrol_active_route_id', '') or '')
            route_name = str(getattr(task, '_patrol_active_route_name', '') or route_id)
            map_id = str(getattr(task, '_patrol_map_id', '') or '')
            store.append_record(
                map_id=map_id,
                route_id=route_id,
                route_name=route_name,
                waypoint_name=expected_item or f'宏采集{seq_num}',
                items=parsed,
                gather_seconds=max(0.1, float(gather_seconds)),
                prompt_found=True,
            )
            desc = '、'.join(f"{it['item']}×{it['count']}" for it in parsed)
            task.log_info(f"按键宏收获统计：{desc}")
        except Exception:
            pass
    threading.Thread(target=_worker, name=f'macro-loot-ocr-{seq_num}', daemon=True).start()


def _send_linear_mouse_delta(task, dx: int, dy: int, *, split: bool = True) -> None:
    """split=False 时整包发送（与录制加速曲线 1:1）；split=True 时拆成 <=4 计数小步（旧宏兼容）。"""
    from src.interaction.mouse import send_relative_mouse_batch
    can = lambda: _macro_can_continue(task)
    if not split:
        send_relative_mouse_batch([(dx, dy)], can)
        return
    step_cap = 4
    n = max(1, (max(abs(dx), abs(dy)) + step_cap - 1) // step_cap)
    chunks = []
    px, py = 0, 0
    for i in range(1, n + 1):
        tx = int(round(dx * i / n))
        ty = int(round(dy * i / n))
        sx, sy = tx - px, ty - py
        px, py = tx, ty
        if sx or sy:
            chunks.append((sx, sy))
    for i in range(0, len(chunks), 24):
        send_relative_mouse_batch(chunks[i:i + 24], can)


def _start_passive_tracker(task, route, stop_event: threading.Event) -> threading.Thread | None:
    """后台只读小地图定位线程：边跑按键宏边绘制「实际航线」与「实际覆盖」，绝不抢前台、绝不阻塞宏时间轴。"""
    matcher = getattr(task, '_minimap_matcher', None)
    if matcher is None or not hasattr(task, '_patrol_trace'):
        task.log_info("按键宏后台定位未启动：当前路线无小地图匹配器")
        return None
    # 优先使用 TP 实测落点作为起点先验，其次取首个非 departure_ref 航点（绝不用 Boss 图标坐标！）
    start_pt = None
    traj = getattr(task, '_first_report', {}).get('trajectory') or ()
    if traj and isinstance(traj[-1], dict):
        tx, ty = traj[-1].get('x'), traj[-1].get('y')
        if isinstance(tx, (int, float)) and isinstance(ty, (int, float)):
            start_pt = (float(tx), float(ty))
    if start_pt is None and route:
        pts = [
            (float(wp['x']), float(wp['y']), wp)
            for wp in route
            if isinstance(wp, dict)
            and not wp.get('departure_ref')
            and isinstance(wp.get('x'), (int, float))
            and isinstance(wp.get('y'), (int, float))
        ]
        if len(pts) >= 2 and math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) > 80.0 and not pts[0][2].get('after_actions'):
            # Boss 传送点首航点常为 Boss 图标坐标，实际 TP 落点在第 2 个航点（相差 100~300 单位），优先从真实落点起搜。
            start_pt = (pts[1][0], pts[1][1])
        elif pts:
            start_pt = (pts[0][0], pts[0][1])

    def _worker():
        prior = start_pt
        last_ok = time.perf_counter()
        hits = 0
        logged_err = False
        while not stop_event.is_set():
            try:
                if not _macro_can_continue(task):
                    break
                frame = None
                cap = getattr(task, 'capture', None) or getattr(getattr(task, 'executor', None), 'capture', None)
                if cap is not None and hasattr(cap, 'capture_frame'):
                    try:
                        frame, _ts = cap.capture_frame()
                    except Exception:
                        frame = None
                if frame is None:
                    frame = getattr(task, '_patrol_last_world_frame', None)
                if frame is not None:
                    now = time.perf_counter()
                    task._patrol_last_world_frame = frame
                    stale = now - last_ok
                    radius = 650.0 if stale > 3.0 else 420.0
                    res = matcher.locate(frame, prior_world=prior, max_distance_units=radius)
                    if (res is None or not isinstance(res, tuple) or len(res) < 2 or res[0] is None) and hits == 0:
                        # 首次尚未锁定：立刻扩大搜索半径或全图搜索，避免前几秒不显示实际位置。
                        res = matcher.locate(frame, prior_world=prior, max_distance_units=950.0)
                        if res is None or not isinstance(res, tuple) or len(res) < 2 or res[0] is None:
                            res = matcher.locate(frame, prior_world=None)
                    if res is not None and isinstance(res, tuple) and len(res) >= 2 and res[0] is not None:
                        px, py = float(res[0][0]), float(res[0][1])
                        if math.isfinite(px) and math.isfinite(py):
                            prior = (px, py)
                            last_ok = now
                            hits += 1
                            from types import SimpleNamespace
                            task._patrol_trace(SimpleNamespace(x=px, y=py), 18.0, 'estimated',
                                               label='macro_live', captured_at=now)
                            if hasattr(task, '_patrol_checkpoint'):
                                task._patrol_checkpoint('macro_live')
            except Exception as exc:
                if not logged_err:
                    logged_err = True
                    task.log_info(f"按键宏后台定位异常：{type(exc).__name__}: {exc}")
            stop_event.wait(0.35)
        task.log_info(f"按键宏后台定位结束：共记录 {hits} 个实际航线点")

    t = threading.Thread(target=_worker, name='macro-passive-tracker', daemon=True)
    t.start()
    return t


def run_macro_route(task, route, macro_track: dict, report: dict) -> dict:
    """执行已保存的纯按键+鼠标宏路线（绝对时钟无漂移、加速快照还原、后台世界守卫与实时轨迹）。"""
    events = list(macro_track.get('events') or ())
    start_heading = macro_track.get('start_heading')
    interaction = task.executor.interaction

    report['motion_model'] = 'macro_track_v5: absolute-clock accel-restored key+mouse macro + world guard + passive trace'
    task._first_stage(f"按键宏回放：共 {len(events)} 条输入事件（切出游戏窗口或按急停热键立即停止）")
    task._flight.release_all()
    if not _macro_can_continue(task):
        raise RuntimeError('按键宏未启动：游戏窗口不在前台或任务已停止')

    mismatch = _macro_speed_mismatch(macro_track, task)
    if mismatch:
        report['macro_rejected'] = dict(reason='speed_mismatch', detail=mismatch)
        raise RuntimeError(mismatch)

    # 1) 1ms 定时器精度；若宏包含录制时指针加速快照则临时还原（finally 自动恢复），确保鼠标响应曲线 1:1 一致。
    from src.interaction.flight import FlightController
    recorded_accel = macro_track.get('pointer_acceleration')
    has_snapshot = isinstance(recorded_accel, (list, tuple)) and len(recorded_accel) == 3
    accel_saved: list[int] | None = None
    accel_set = False
    accel_ok = False
    winmm = None
    timer_set = False
    try:
        winmm = ctypes.WinDLL('winmm')
        if winmm.timeBeginPeriod(1) == 0:
            timer_set = True
    except Exception:
        winmm = None
    if has_snapshot:
        try:
            if any(isinstance(v, bool) or v is None for v in recorded_accel):
                raise ValueError('pointer_acceleration contains invalid element')
            want = [int(v) for v in recorded_accel]
            current = FlightController._read_pointer_acceleration()
            if current == want:
                accel_ok = True
            elif isinstance(current, list) and len(current) == 3:
                accel_saved = list(current)
                if FlightController._write_pointer_acceleration(want) is not True:
                    raise RuntimeError('按键宏未启动：无法把指针加速还原成录制时的设置')
                accel_set = True
                accel_ok = True
            else:
                accel_ok = False
                task.log_info('无法读取当前系统指针加速，回放退化为线性小步模式')
        except RuntimeError:
            raise
        except Exception as exc:
            accel_ok = False
            task.log_info(f'指针加速还原失败，回放退化为线性小步模式：{type(exc).__name__}: {exc}')
    else:
        report['legacy_macro_acceleration'] = True
        task.log_info('该按键宏没有录制时的指针加速快照（旧版本保存）；本次按线性小步回放，大角度转向可能与录制存在差异')
    report['acceleration'] = dict(
        snapshot=list(recorded_accel) if has_snapshot else None,
        applied=accel_set,
        ok=accel_ok,
    )

    executed = 0
    f_presses = 0
    f_down_at: float | None = None
    held_now: set[str] = set()
    stop_event = threading.Event()
    tracker = None
    guard: _WorldGuardProbe | None = None

    def _release_local():
        for k in list(held_now):
            try:
                interaction.send_key_up(k)
            except Exception:
                pass
        held_now.clear()
        try:
            task._flight.release_all()
        except Exception:
            pass

    try:
        report['start_alignment'] = _align_start_heading(task, start_heading, route=route)
        guard = _WorldGuardProbe(task).start()
        tracker = _start_passive_tracker(task, route, stop_event)

        run_start = time.perf_counter()

        # 优先走独立原生 C# 高精度回放主机（彻底脱离 Python GIL / GC，微秒级守时）
        game_hwnd = int(getattr(getattr(task, 'executor', None), 'hwnd', 0) or 0)
        if not game_hwnd:
            game_hwnd = int(getattr(interaction, 'hwnd', 0) or 0)
        if not game_hwnd:
            try:
                game_hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            except Exception:
                game_hwnd = 0

        from src.interaction.native_input import find_native_input_host, run_native_macro_playback
        if game_hwnd and find_native_input_host() is not None:
            scaled_rows = []
            st_prev = 0.0
            for ev in events:
                ev_t = max(st_prev, float(ev.get('t', st_prev) or st_prev))
                st_prev = ev_t
                knd = ev.get('kind')
                if knd == 'key_down' and str(ev.get('key') or '') in _KEY_MAP:
                    scaled_rows.append((f'{ev_t:.6f}', 'D', str(ev.get('key')), str(ev.get('item') or '').replace('\t', ' ')))
                elif knd == 'key_up' and str(ev.get('key') or '') in _KEY_MAP:
                    scaled_rows.append((f'{ev_t:.6f}', 'U', str(ev.get('key')), str(ev.get('item') or '').replace('\t', ' ')))
                elif knd == 'mouse':
                    dx = int(ev.get('dx', 0) or 0)
                    dy = int(ev.get('dy', 0) or 0)
                    if dx or dy:
                        scaled_rows.append((f'{ev_t:.6f}', 'M', dx, dy))
                elif knd == 'gather':
                    dur = max(0.1, min(3.0, float(ev.get('seconds', 0.2) or 0.2)))
                    scaled_rows.append((f'{ev_t:.6f}', 'G', f'{dur:.3f}', str(ev.get('item') or '').replace('\t', ' ')))

            def _guard_ok() -> bool:
                task._patrol_budget()
                return _macro_can_continue(task) and guard.alive()

            def _on_loot(seq_num: int, dur: float, item_name: str):
                _schedule_async_loot_ocr(
                    task,
                    expected_item=item_name,
                    gather_seconds=dur,
                    seq_num=seq_num,
                    stop_event=stop_event,
                )

            report['motion_model'] = 'macro_track_v5: native-csharp-host accel-restored + world guard + passive trace'
            ok, n_exec, n_f, n_elapsed, abort_reason = run_native_macro_playback(
                game_hwnd, scaled_rows, _guard_ok, on_loot=_on_loot, split=not accel_ok,
            )
            if not ok:
                if abort_reason != 'unavailable':
                    if not guard.alive():
                        raise RuntimeError('按键宏回放失去游戏世界画面，已安全松键停止')
                    raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
            else:
                task.log_info(f"按键宏原生回放完成：执行 {n_exec} 条事件、{n_f} 次按 F，用时 {n_elapsed:.2f}s", notify=True)
                return {
                    'status': 'complete',
                    'pulses': n_exec,
                    'passed': [{'point_id': w.get('point_id', f'w{i+1}'), 'kind': 'macro'} for i, w in enumerate(route)],
                    'waypoints': len(route),
                    'macro_elapsed_seconds': round(n_elapsed, 2),
                }

        prev_t = 0.0
        for ev in events:
            task._patrol_budget()
            if not _macro_can_continue(task):
                raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
            if not guard.alive():
                raise RuntimeError('按键宏回放失去游戏世界画面，已安全松键停止')
            ev_t = max(prev_t, float(ev.get('t', prev_t) or prev_t))
            if ev_t > prev_t:
                deadline = run_start + ev_t
                while True:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    task._patrol_budget()
                    if not _macro_can_continue(task):
                        raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
                    if not guard.alive():
                        raise RuntimeError('按键宏回放失去游戏世界画面，已安全松键停止')
                    if rem > 0.004:
                        time.sleep(min(0.015, rem - 0.002))
                    else:
                        time.sleep(0.0)
            prev_t = ev_t
            kind = ev.get('kind')
            if kind == 'key_down':
                raw_k = str(ev.get('key') or '')
                mapped = _KEY_MAP.get(raw_k)
                if mapped and mapped not in held_now:
                    if not _macro_can_continue(task):
                        raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
                    if not guard.alive():
                        raise RuntimeError('按键宏回放失去游戏世界画面，已安全松键停止')
                    if interaction.send_key_down(mapped, activate=False) is not False:
                        held_now.add(mapped)
                        if mapped == 'f':
                            f_down_at = ev_t
                    executed += 1
            elif kind == 'key_up':
                raw_k = str(ev.get('key') or '')
                mapped = _KEY_MAP.get(raw_k)
                if mapped and mapped in held_now:
                    interaction.send_key_up(mapped)
                    held_now.discard(mapped)
                    executed += 1
                    if mapped == 'f':
                        f_presses += 1
                        dur = max(0.1, ev_t - f_down_at) if f_down_at is not None else 0.5
                        f_down_at = None
                        _schedule_async_loot_ocr(
                            task,
                            expected_item=str(ev.get('item') or ''),
                            gather_seconds=dur,
                            seq_num=f_presses,
                            stop_event=stop_event,
                        )
            elif kind == 'mouse':
                dx = int(ev.get('dx', 0) or 0)
                dy = int(ev.get('dy', 0) or 0)
                if dx or dy:
                    if not _macro_can_continue(task):
                        raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
                    if not guard.alive():
                        raise RuntimeError('按键宏回放失去游戏世界画面，已安全松键停止')
                    for part_dx, part_dy in _split_oversized(dx, dy, cap=_MOUSE_EVENT_CAP):
                        _send_linear_mouse_delta(task, part_dx, part_dy, split=not accel_ok)
                    executed += 1
            elif kind == 'gather':
                dur = max(0.1, min(3.0, float(ev.get('seconds', 0.2) or 0.2)))
                if not guard.alive():
                    raise RuntimeError('按键宏回放失去游戏世界画面，已安全松键停止')
                if _macro_can_continue(task) and interaction.send_key_down('f', activate=False) is not False:
                    held_now.add('f')
                    time.sleep(min(0.15, dur))
                    interaction.send_key_up('f')
                    held_now.discard('f')
                    f_presses += 1
                    executed += 1
                    _schedule_async_loot_ocr(
                        task,
                        expected_item=str(ev.get('item') or ''),
                        gather_seconds=dur,
                        seq_num=f_presses,
                        stop_event=stop_event,
                    )
    finally:
        stop_event.set()
        _release_local()
        if accel_set and accel_saved is not None:
            try:
                accel_restored = FlightController._write_pointer_acceleration(accel_saved) is True
            except Exception:
                accel_restored = False
            if not accel_restored:
                task.log_info('按键宏结束时指针加速未能恢复；请手动检查「设置→鼠标→指针精度」', notify=True)
        if guard is not None:
            report['world_guard'] = guard.summary()
            guard.stop()
        if timer_set and winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass
        if tracker is not None:
            tracker.join(timeout=1.0)

    elapsed = round(time.perf_counter() - run_start, 2)
    task.log_info(f"按键宏回放完成：执行 {executed} 条事件、{f_presses} 次按 F，用时 {elapsed}s", notify=True)
    return {
        'status': 'complete',
        'pulses': executed,
        'passed': [{'point_id': w.get('point_id', f'w{i+1}'), 'kind': 'macro'} for i, w in enumerate(route)],
        'waypoints': len(route),
        'macro_elapsed_seconds': elapsed,
    }
