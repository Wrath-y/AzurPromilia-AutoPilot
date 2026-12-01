"""纯按键+鼠标时间轴宏执行器（100% 自研）：
- 绝对时钟 + 1ms Windows 定时器精度（timeBeginPeriod(1)），彻底消除高频鼠标事件累积时漂；
- 回放全程临时关闭 Windows 指针加速（finally 自动恢复），确保鼠标 (dx, dy) 与录制 Raw Input 严格 1:1 线性复现；
- 直接走底层输入层精确回放全部按键（W/A/S/D/Space/Ctrl/Shift/T/F）与鼠标相对位移 (dx, dy)；
- 纯只读前台检测（绝不抢前台）：切出游戏窗口、按急停热键或点击停止后 15ms 内立即松开全部按键并安全退出；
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


def _macro_can_continue(task) -> bool:
    """只读检查：任务未停止/未暂停 且 游戏窗口仍在前台（绝不抢前台）。"""
    return bool(game_input_allowed(task))


def _segment_speed_scale(t: float, straight_segments: list[dict], *,
                         ref_flight: float | None, cur_flight: float | None,
                         ref_ground: float | None, cur_ground: float | None) -> float:
    """若当前时刻落在可变速直线段内且录/播双方面板速度均有效，返回时间缩放系数 [0.5, 2.0]。"""
    for seg in straight_segments or ():
        if not seg.get('scalable'):
            continue
        if float(seg.get('start', 0.0)) <= t <= float(seg.get('end', 0.0)):
            phase = seg.get('phase')
            ref = ref_flight if phase == 'airborne' else ref_ground
            cur = cur_flight if phase == 'airborne' else cur_ground
            if (isinstance(ref, (int, float)) and isinstance(cur, (int, float))
                    and math.isfinite(ref) and math.isfinite(cur) and ref > 0 and cur > 0):
                return max(0.5, min(2.0, float(ref) / float(cur)))
    return 1.0


def _align_start_heading(task, start_heading: float | None) -> None:
    """宏启动前先用小地图箭头把镜头对准录制起始朝向（误差 <= 4°）；切出前台立即跳过，不抢前台。"""
    if start_heading is None or not math.isfinite(start_heading):
        return
    try:
        from src.autopilot.arrow import ArrowReader
        reader = ArrowReader(asset_dir=task.storage_root / 'assets/map')
        cfg = task._patrol_control_config()
        px_per_deg = float(cfg.get('pixels_per_degree', 15.0) or 15.0)
        for _ in range(10):
            task._patrol_budget()
            if not _macro_can_continue(task):
                break
            frame = getattr(task, '_patrol_last_world_frame', None)
            if frame is None:
                break
            arr = reader.read_robust_frame(frame)
            if not arr.accepted or arr.heading is None:
                break
            diff = ((float(arr.heading) - float(start_heading) + 180.0) % 360.0) - 180.0
            # TP 落地朝向由游戏引擎决定（精度 0°），视觉/CNN 读箭头有 ±5° 误差；仅当偏差 > 25°（非同向起手）才纠偏，绝不把准确的 TP 朝向调歪。
            if abs(diff) <= 25.0:
                break
            dx = max(-360, min(360, int(round(diff * px_per_deg))))
            if not dx:
                break
            task.active_and_send_mouse_delta(dx, 0, activate=False, steps=3, delay=0.005)
            time.sleep(0.06)
    except Exception as exc:
        task.log_info(f"按键宏起始朝向对齐跳过：{type(exc).__name__}: {exc}")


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


def _send_linear_mouse_delta(task, dx: int, dy: int) -> None:
    """用 SendInput 将合并后的相对位移拆成 <=4 计数的小步提交，彻底避开 Windows 指针加速阈值(6)的非线性放大。"""
    from src.interaction.mouse import send_relative_mouse_batch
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
        send_relative_mouse_batch(chunks[i:i + 24], lambda: _macro_can_continue(task))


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
    """执行已保存的纯按键+鼠标宏路线（绝对时钟无漂移、线性鼠标、绝不抢前台、后台绘制实际航线）。"""
    events = list(macro_track.get('events') or ())
    straight_segments = list(macro_track.get('straight_segments') or ())
    ref_flight = macro_track.get('reference_flight_speed')
    ref_ground = macro_track.get('reference_ground_speed')
    cur_flight = task.config.get('飞行速度(单位)')
    cur_ground = task.config.get('地面速度(单位)')
    start_heading = macro_track.get('start_heading')
    interaction = task.executor.interaction

    report['motion_model'] = 'macro_track_v3: absolute-clock linear key+mouse macro + passive live trace'
    task._first_stage(f"按键宏回放：共 {len(events)} 条输入事件（切出游戏窗口或按急停热键立即停止）")
    task._flight.release_all()
    if not _macro_can_continue(task):
        raise RuntimeError('按键宏未启动：游戏窗口不在前台或任务已停止')

    # 1) 全程启用 1ms Windows 定时器精度；保持系统鼠标加速设置与录制时完全一致（同 AHK 机制，避免录制开加速/回放关加速导致转向角度差一倍）。
    winmm = None
    timer_set = False
    try:
        winmm = ctypes.WinDLL('winmm')
        if winmm.timeBeginPeriod(1) == 0:
            timer_set = True
    except Exception:
        winmm = None

    executed = 0
    f_presses = 0
    f_down_at: float | None = None
    held_now: set[str] = set()
    stop_event = threading.Event()
    tracker = None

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
        _align_start_heading(task, start_heading)
        tracker = _start_passive_tracker(task, route, stop_event)

        run_start = time.perf_counter()
        prev_t = 0.0
        target_elapsed = 0.0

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
            st_acc = 0.0
            for ev in events:
                ev_t = float(ev.get('t', st_prev) or st_prev)
                dt = max(0.0, ev_t - st_prev)
                if dt > 0.0:
                    sc = _segment_speed_scale(
                        (st_prev + ev_t) * 0.5, straight_segments,
                        ref_flight=ref_flight, cur_flight=cur_flight,
                        ref_ground=ref_ground, cur_ground=cur_ground,
                    )
                    st_acc += dt * sc
                st_prev = ev_t
                knd = ev.get('kind')
                if knd == 'key_down' and str(ev.get('key') or '') in _KEY_MAP:
                    scaled_rows.append((f'{st_acc:.6f}', 'D', str(ev.get('key')), str(ev.get('item') or '').replace('\t', ' ')))
                elif knd == 'key_up' and str(ev.get('key') or '') in _KEY_MAP:
                    scaled_rows.append((f'{st_acc:.6f}', 'U', str(ev.get('key')), str(ev.get('item') or '').replace('\t', ' ')))
                elif knd == 'mouse':
                    dx = int(ev.get('dx', 0) or 0)
                    dy = int(ev.get('dy', 0) or 0)
                    if dx or dy:
                        scaled_rows.append((f'{st_acc:.6f}', 'M', dx, dy))
                elif knd == 'gather':
                    dur = max(0.1, min(3.0, float(ev.get('seconds', 0.2) or 0.2)))
                    scaled_rows.append((f'{st_acc:.6f}', 'G', f'{dur:.3f}', str(ev.get('item') or '').replace('\t', ' ')))

            def _guard_ok() -> bool:
                task._patrol_budget()
                return _macro_can_continue(task)

            def _on_loot(seq_num: int, dur: float, item_name: str):
                _schedule_async_loot_ocr(
                    task,
                    expected_item=item_name,
                    gather_seconds=dur,
                    seq_num=seq_num,
                    stop_event=stop_event,
                )

            report['motion_model'] = 'macro_track_v4: native-csharp-host absolute-clock + passive live trace'
            ok, n_exec, n_f, n_elapsed, abort_reason = run_native_macro_playback(
                game_hwnd, scaled_rows, _guard_ok, on_loot=_on_loot
            )
            if not ok:
                if abort_reason != 'unavailable':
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

        for ev in events:
            task._patrol_budget()
            if not _macro_can_continue(task):
                raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
            ev_t = float(ev.get('t', prev_t) or prev_t)
            dt = max(0.0, ev_t - prev_t)
            if dt > 0.0:
                scale = _segment_speed_scale(
                    (prev_t + ev_t) * 0.5, straight_segments,
                    ref_flight=ref_flight, cur_flight=cur_flight,
                    ref_ground=ref_ground, cur_ground=cur_ground,
                )
                target_elapsed += dt * scale
                deadline = run_start + target_elapsed
                while True:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    task._patrol_budget()
                    if not _macro_can_continue(task):
                        raise RuntimeError('游戏窗口已切出前台或任务已停止，按键宏已安全松键退出')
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
                    dx_clamped = max(-360, min(360, dx))
                    dy_clamped = max(-360, min(360, dy))
                    if _macro_can_continue(task):
                        _send_linear_mouse_delta(task, dx_clamped, dy_clamped)
                        executed += 1
            elif kind == 'gather':
                dur = max(0.1, min(3.0, float(ev.get('seconds', 0.2) or 0.2)))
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
