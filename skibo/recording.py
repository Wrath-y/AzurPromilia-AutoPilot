"""用户启动的单会话录制服务。一个采样线程、一个无积压视觉工作器，全部数据只在内存。"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

from skibo.recording_observer import POSITION_TTL, RecordingError
from skibo.recording_trace import FIX_GAP, KEY_GAP, MAX_TIME, FullTrace, Trace, idle


STOP_TIMEOUT = 2.5
STOP_QUIET = .18
_STOP_COVER_TTL = 1.5
_STOP_TIMEOUT = '停录收尾超时：未确认松键、鼠标静止及末次定位，输入轨仅供复核。'
_STOP_FOCUS = '停录收尾时游戏失去前台，无法确认末尾输入覆盖，输入轨仅供复核。'
_STOP_GAP = '停录收尾时连续定位或输入采样中断，无法确认末尾输入覆盖，输入轨仅供复核。'


@dataclass
class _StopTail:
    deadline: float
    window: tuple | None
    epoch: int
    segment: int
    held: bool
    quiet_since: float | None = None
    quiet_through: float | None = None
    covered_at: float | None = None

    def observe(self, stamp, keys, packets):
        # 以两路只读轮询均已完成的时刻计静止；迟到的 raw 包也会重置短窗。
        self.held = bool(keys)
        if keys or packets is None or packets:
            self.quiet_since = self.quiet_through = self.covered_at = None
        elif self.quiet_since is None:
            self.quiet_since = stamp
        elif self.quiet_through is None and stamp - self.quiet_since >= STOP_QUIET:
            self.quiet_through = stamp


class _Ended(Exception):
    pass


class _Session:
    def __init__(self, mid, mode, world, **speeds):
        self.trace = Trace(mid, mode, time.perf_counter(), **speeds)
        self.world = world
        self.done = threading.Event()
        self.window = None
        self.epoch = 0
        self.pending = deque(maxlen=2048)
        self.turn_queue = deque()
        self.mouse_segment = self.mouse_after = None
        self.macro_window = self.macro_mouse_after = None
        self.native_capture = None
        self.last_sample = None
        self.poll_lock = threading.Lock()
        self.preview_lock = threading.Lock()
        self.previews = {}
        self.current = None
        self.substep = 'focus_window'
        self.stop_tail = None
        self.last_gather_key_at = -math.inf
        self.wall_offset = time.time() - time.perf_counter()

    def guide(self, now):
        # 只从已采到的时钟/状态派生 UI 提示；不读设备，不改变录制或回放准入。
        tr = self.trace
        tail = self.stop_tail
        stale = now-tr.origin-tr.world_at > FIX_GAP
        if tr.end is not None:
            phase = 'stopped'
        elif tail is not None:
            phase = 'finishing'
        elif not tr.live_segment:
            phase = 'gap' if tr.points else 'origin' if tr.frame_at >= 0 else 'anchor'
        elif tr.early_control or tr.relative_ok is False:
            phase = 'review'
        elif stale:
            phase = 'gap'
        elif not tr.armed or tr.relative_ok is not True or tr.origin_window.origin is None:
            phase = 'origin'
        else:
            phase = 'ready' if tr.first_control == math.inf else 'recording'
        end_state = 'none'
        if phase == 'finishing':
            end_state = 'held' if tail.held else 'settling' if tail.quiet_through is None else 'pending_fix'
        elif phase == 'recording':
            if self.latest_keys():
                end_state = 'held'
            elif tr.open or any(keys for _, keys, _ in self.pending) or self.turn_queue:
                end_state = 'pending_fix'
            else:
                end_state = 'covered'
        observed = tr.phase(tr.segment, tr.world_at) if phase in ('ready','recording','finishing') else None
        substep = (phase if phase in ('ready', 'recording', 'review', 'finishing', 'stopped') else
                   self.substep if self.substep in ('focus_window', 'open_map', 'expose_arrow', 'close_map') else
                   'relocalize' if phase == 'gap' else self.substep or 'wait_still')
        text = {
            'focus_window': '请切换到 1920×1080 游戏前台',
            'open_map': '按 M 打开所选冒险地图',
            'expose_arrow': '移开鼠标，露出玩家箭头',
            'close_map': '按 Esc 关闭大地图',
            'wait_still': '松开按键，保持鼠标静止',
            'ready': '原点已就绪，可以开始操作',
            'recording': '停稳后按住 Alt 点「停录」',
            'finishing': '正在收尾，请松开按键并保持鼠标静止',
            'review': '本段需复核，请重新录制',
            'relocalize': '定位中断，按 M 重新确认位置',
            'stopped': tr.stage,
        }.get(substep, '松开按键，保持鼠标静止')
        if phase == 'finishing' and end_state == 'pending_fix':
            text = '保持游戏前台，等待末次定位覆盖输入'
        return dict(phase=phase, substep=substep, text=text, end_state=end_state,
                    phase_name={'airborne':'air','ground':'ground'}.get(observed))

    def latest_keys(self):
        return self.pending[-1][1] if self.pending else self.trace.open

    def checkpoint(self):
        if self.done.is_set():
            raise _Ended

    def discard_pending(self):
        # 末定位帧后的按住/松开/转向若未获下一世界帧确认，不把这段当作无动作等待剪掉。
        if any(keys for _, keys, *_ in self.pending) or self.turn_queue:
            self.trace.segment_issues[self.trace.segment].add('定位覆盖外尚有输入，不能确认完整动作。')
        if any(not available for _, _, available in self.pending):
            self.trace.segment_issues[self.trace.segment].add('缺少可靠相对转向来源。')
        self.pending.clear()
        self.turn_queue.clear()

    def gap(self, why):
        self.discard_pending()
        self.last_sample = self.current = None
        self.trace.gap(why)


class RecordingService:
    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = threading.RLock()
        self.session = self.worker = None
        self.closed = False
        self._handoff = False
        self._cleanup_failed = False

    def status(self):
        with self.lock:
            s = self.session
            now = time.perf_counter()
            state = s.trace.snapshot(now) if s else idle()
            state['guide'] = s.guide(now) if s else dict(phase='idle', substep='idle', text='', end_state='none', phase_name=None)
            current = s.current if s and not s.done.is_set() else None
            state['current'] = dict(current) if current and current['captured_at'] <= now < current['expires'] else None
            return dict(ok=True, recording=state)

    def window(self):
        with self.lock:
            s = self.session
            return s.window if s and not s.done.is_set() else None

    @staticmethod
    def _cancel(s):
        # 所有调用已持服务锁；仅撤销提交资格，租约仍由采样线程持有。
        s.done.set()
        s.current = None
        s.stop_tail = None

    def _finish(self, s, reason='已停止，可按分段预览', *, issue=False):
        with self.lock:
            if not s.done.is_set():
                self._cancel(s)
                if issue:
                    s.trace.issue(reason)
                    s.trace.track_issues.add(reason)
                s.discard_pending()
                s.trace.finish(time.perf_counter(), reason)
                s.trace.preview_issues()

    def _interrupt(self, s):
        with self.lock:
            self._finish(s, '引擎已结束录制' if s.stop_tail is None else
                         '录制收尾被中止，末尾输入未确认，输入轨仅供复核。', issue=s.stop_tail is not None)

    @staticmethod
    def _try_clean_settle(s):
        """用户已松开所有移动键、仅差末帧 SIFT 确认时，将未闭合按键干净收口到末次世界帧。"""
        tr = s.trace
        if not (bool(tr.points) and tr.armed and tr.relative_ok is True
                and not tr.track_issues and not tr.segment_issues.get(tr.segment)):
            return False
        # 必须已观测到松键（pending 末尾为空，或 tr.open 本身已空且无待确认按键）。
        if s.latest_keys():
            return False
        if tr.open:
            if not math.isfinite(tr.world_at):
                return False
            for group in list(tr.open):
                tr._end_group(group, tr.world_at, True)
        # 既然用户已停稳松键，清空收尾期间残留的空键采样与微抖动转向，避免误报覆盖外输入。
        s.pending.clear()
        s.turn_queue.clear()
        return True

    def _expire(self, s, now):
        if s.stop_tail is not None and now >= s.stop_tail.deadline:
            if self._try_clean_settle(s):
                self._finish(s, '已完成录制，可预览线路')
                return True
            self._finish(s, _STOP_TIMEOUT, issue=True)
            return True
        return False

    def _expire_session(self, s, tail):
        # 截图/识别或前台查询卡住时仍可终止收尾；旧会话的定时等待不能动新会话。
        while not s.done.wait(max(0., tail.deadline - time.perf_counter())):
            with self.lock:
                if self.session is not s or s.stop_tail is not tail or self._expire(s, time.perf_counter()):
                    return

    def start(self, mid, mode, world, source_factory, observer_factory, *, reference_speed=None,
              ground_reference_speed=None, units_per_meter=3.2768):
        with self.lock:
            if self.closed or self.worker is not None or self._handoff or self._cleanup_failed:
                raise RecordingError('录制正在进行或尚未完成清理')
            self._handoff = True
        lease = None
        try:
            s = _Session(mid, mode, world, reference_speed=reference_speed, ground_reference_speed=ground_reference_speed,
                         units_per_meter=units_per_meter)
            # 交接可能等 manual worker 退出；不持录制锁，急停仍可读取/取消既有会话。
            lease = self.runtime.acquire_recording(lambda: self._interrupt(s))
            with self.lock:
                if self.closed or s.done.is_set():
                    raise RecordingError('录制启动已取消' if not self.closed else '录制服务已关闭')
                old = self.session
                try:
                    self.session = s
                    self.worker = threading.Thread(target=self._run, args=(s, lease, source_factory, observer_factory),
                                                   name='recording-keys', daemon=True)
                    self.worker.start()
                except BaseException:
                    self.session, self.worker = old, None
                    raise
                lease = None  # 工作器拥有租约直到 source.close。
                return self.status()
        finally:
            if lease is not None:
                self.runtime.release_recording(lease)
            with self.lock:
                self._handoff = False

    def _require(self, session_id):
        if not self.session or session_id != self.session.trace.id:
            raise RecordingError('录制会话已变化，请刷新后重试')
        return self.session

    def end(self, session_id, *, discard=False):
        with self.lock:
            s = self._require(session_id)
            if discard:
                self._cancel(s)
                self.session = None
            elif not s.done.is_set() and s.stop_tail is None:
                # 用户飞完松键停稳后切回软件点击结束录制时，若已松键且轨迹完整，直接正常收尾不再报失去前台。
                if s.window is None and self._try_clean_settle(s):
                    self._finish(s, '已完成录制，可预览线路')
                    return self.status()
                deadline = time.perf_counter() + STOP_TIMEOUT
                tail = _StopTail(deadline, s.window, s.epoch, s.trace.segment, bool(s.latest_keys()))
                timer = threading.Thread(target=self._expire_session, args=(s, tail), name='recording-stop', daemon=True)
                s.stop_tail = tail
                s.trace.seq += 1
                try:
                    timer.start()
                except RuntimeError:
                    self._finish(s, _STOP_GAP, issue=True)
            # HUD/HTTP 只提交请求；重复点击不续期，且不等待图像工作器退出。
            return self.status()

    def draft(self, session_id, segment=None, smoothing=None):
        if segment is not None and (type(segment) is not int or segment <= 0 or smoothing is not None):
            raise RecordingError('请选择有效的录制分段，或单独指定整场平滑度')
        strength = 50 if smoothing is None else smoothing
        if type(strength) is not int or not 0 <= strength <= 100:
            raise RecordingError('平滑与精简强度须为 0～100 的整数')
        with self.lock:
            s = self._require(session_id)
            if not s.done.is_set():
                raise RecordingError('请先结束录制')
        if segment is not None:
            return s.trace.draft(segment, s.world)
        # 停录后原始观测不变。避免滑轨反复预览同一档时重算；不占用开始/取消所需的锁。
        with s.preview_lock:
            with self.lock:
                self._require(session_id)
            result = s.previews.get(strength)
            if result is None:
                result = s.trace.full_draft(s.world, smoothing=strength)
                if len(s.previews) >= 4:
                    del s.previews[next(iter(s.previews))]
                s.previews[strength] = result
            with self.lock:
                self._require(session_id)
            return result

    def macro_draft(self, session_id, smoothing=None):
        strength = 50 if smoothing is None else smoothing
        if type(strength) is not int or not 0 <= strength <= 100:
            raise RecordingError('平滑与精简强度须为 0～100 的整数')
        with self.lock:
            s = self._require(session_id)
            if not s.done.is_set():
                raise RecordingError('请先结束录制')
            map_id = s.trace.map_id
        with s.preview_lock:
            with self.lock:
                self._require(session_id)
            result = s.trace.macro_draft(s.world, smoothing=strength)
            with self.lock:
                self._require(session_id)
            return map_id, result

    def close(self):
        with self.lock:
            self.closed = True
            if self.session:
                self._cancel(self.session)
            self.session = None
            worker = self.worker
        # 只等待所有者退场，不等待收尾取证；卡住时不能宣称已释放。
        if worker and worker is not threading.current_thread():
            worker.join(1.)
        with self.lock:
            return not self._handoff and not self._cleanup_failed and (not worker or not worker.is_alive())

    def _failure(self, s, exc):
        try:
            from src.core.logger import Logger
            Logger.get_logger(__name__).warning(f'录制中止：{type(exc).__name__}: {exc}')
        except Exception:
            pass
        if isinstance(exc, FullTrace):
            self._finish(s, '已达到录制容量上限，请预览已有分段', issue=True)
        elif isinstance(exc, RecordingError):
            self._finish(s, str(exc), issue=True)
        elif not isinstance(exc, _Ended):
            self._finish(s, f'只读观测失败（{type(exc).__name__}），请检查游戏窗口、地图和识别资源后重新录制', issue=True)

    def _run(self, s, lease, source_factory, observer_factory):
        source = vision = None
        cleaned = False
        try:
            s.checkpoint()
            source = source_factory()
            vision = threading.Thread(target=self._vision, args=(s, source, observer_factory),
                                      name='recording-vision', daemon=True)
            vision.start()
            import ctypes
            winmm = None
            timer_set = False
            try:
                winmm = ctypes.WinDLL('winmm')
                if winmm.timeBeginPeriod(1) == 0:
                    timer_set = True
            except Exception:
                winmm = None
            try:
                while not s.done.is_set():
                    self._sample(s, source)
                    s.done.wait(.008)
            finally:
                if timer_set and winmm is not None:
                    try:
                        winmm.timeEndPeriod(1)
                    except Exception:
                        pass
        except Exception as exc:
            self._failure(s, exc)
        finally:
            self._finish(s)
            try:
                nc = getattr(s, 'native_capture', None)
                s.native_capture = None
                if nc is not None:
                    nc.stop()
            except Exception:
                pass
            try:
                # 原始鼠标注册属于采样线程；停录后先释放，不能等阻塞的视觉识别收尾。
                pause = getattr(source, 'pause_relative', None)
                try:
                    if pause:
                        pause()
                finally:
                    if vision and vision.ident is not None:
                        vision.join()  # 只在后台收尾；不能提前释放仍在使用的截图器。
                    if source:
                        source.close()
                    cleaned = True
            finally:
                with self.lock:
                    if cleaned:
                        self.runtime.release_recording(lease)
                    else:
                        self._cleanup_failed = True
                        s.trace.issue('录制观察源未完成清理，请重启软件')
                    self.worker = None

    def _lose_focus(self, s, reason):
        if s.stop_tail is not None:
            self._finish(s, _STOP_FOCUS, issue=True)
        else:
            s.window, s.epoch = None, s.epoch + 1
            s.gap(reason)

    def _sample(self, s, source):
        trace = s.trace
        window = source.foreground()
        # 只把轮询与视觉提交串行；耗时的原生读取不能持有状态锁，挡住 HUD、取消或绝对时限。
        with s.poll_lock:
            with self.lock:
                s.checkpoint()
                now = time.perf_counter()
                if self._expire(s, now):
                    return
                if now - trace.origin >= MAX_TIME:
                    raise FullTrace
                tail = s.stop_tail
                if tail is not None:
                    if window is None or (window, s.epoch) != (tail.window, tail.epoch):
                        self._finish(s, _STOP_FOCUS, issue=True)
                        return
                    if trace.segment != tail.segment:
                        self._finish(s, _STOP_GAP, issue=True)
                        return
                if window != s.window:
                    s.window, s.epoch = window, s.epoch + 1
                    s.substep = 'open_map' if window else 'focus_window'
                    s.gap('请手动打开所选冒险地图定位' if window else '请切换到 1920×1080 游戏前台')
                if window != s.macro_window:
                    s.macro_window = window
                    s.macro_mouse_after = now if window is not None else None
                    old_nc = s.native_capture
                    s.native_capture = None
                    if old_nc is not None:
                        old_nc.stop()
                    if window is None:
                        trace.flush_macro_open(now)
                    else:
                        # 启动独立原生 C# 高频采集进程，彻底避开 Python GIL / OCR / SIFT 卡顿。
                        try:
                            from src.interaction.native_input import NativeMacroCapture
                            nc = NativeMacroCapture(int(window), trace)
                            if nc.start():
                                s.native_capture = nc
                        except Exception:
                            s.native_capture = None
                native_active = bool(s.native_capture is not None and s.native_capture.active)
                if s.mouse_segment != trace.segment or window is None or trace.world_at == -math.inf:
                    s.mouse_segment, s.mouse_after = trace.segment, None
                sample = window is not None and trace.world_at != -math.inf
                if sample and (now - trace.origin - trace.world_at > FIX_GAP or
                               (s.last_sample is not None and now-s.last_sample > KEY_GAP)):
                    if tail is not None:
                        self._finish(s, _STOP_GAP, issue=True)
                        return
                    s.gap('观测不连续，请松开按键并等待重新定位')
                    sample = False
                if sample and s.mouse_after is None:
                    s.mouse_after = trace.origin + trace.world_at
                macro_after = s.macro_mouse_after
            if window is None:
                pause_relative = getattr(source, 'pause_relative', None)
                if pause_relative:
                    pause_relative()
                return
            s.checkpoint()
            keys = source.keys(window)
            key_stamp = time.perf_counter()
            s.checkpoint()
            stable, packets = keys is not None, None
            relative = getattr(source, 'relative', None)
            if stable and relative:
                # 仅在游戏切出前台时才暂停 Raw Input；定位缺口/分段绝不刷新清空鼠标队列，确保按键宏 0 丢包。
                stable, packets = relative(window, macro_after, key_stamp)
            sampled_at = time.perf_counter()
            with self.lock:
                s.checkpoint()
                now = time.perf_counter()
                if self._expire(s, now):
                    return
                if not stable:
                    s.macro_window = s.macro_mouse_after = None
                    trace.flush_macro_open(now)
                    self._lose_focus(s, '游戏已失去前台，暂停采样' if keys is None else
                                     '前台或相对输入不连续，暂停采样并重新定位')
                    return
                if packets:
                    # 同一轮询窗内的高回报率鼠标包合并为 1 条总位移，防止 1000Hz~8000Hz 游戏鼠标撑爆上限。
                    dx_sum = sum(p[1] for p in packets)
                    dy_sum = sum(p[2] for p in packets)
                    if dx_sum or dy_sum:
                        packets = [(packets[-1][0], dx_sum, dy_sum)]
                    else:
                        packets = []
                # 原生 C# 采集进程已独立高精写入纯按键宏时间轴；仅在未启用原生采集时走 Python 兜底写入。
                if not native_active:
                    trace.record_macro_sample(key_stamp, keys, packets)
                if not sample:
                    return
                if len(s.pending) >= s.pending.maxlen or len(s.turn_queue) + len(packets or ()) > 16384:
                    raise FullTrace
                if s.mouse_after is not None and packets:
                    s.turn_queue.extend(p for p in packets if p[0] >= s.mouse_after)
                if 'F' in keys:
                    s.last_gather_key_at = key_stamp
                previous_sample, s.last_sample = s.last_sample, key_stamp
                s.pending.append((key_stamp, keys, packets is not None))
                tail = s.stop_tail  # 请求可能在本轮读取期间到达；首次静止仍以本轮完成时间为准。
                if tail is None:
                    return
                if (sampled_at - trace.origin - trace.world_at > FIX_GAP
                        or (previous_sample is not None and key_stamp - previous_sample > KEY_GAP)):
                    self._finish(s, _STOP_GAP, issue=True)
                    return
                tail.observe(sampled_at, keys, packets)
                # 再做一次真实轮询，避免在视觉发布和 Raw Input 消息队列之间漏掉尾包或切焦。
                if tail.covered_at is not None and key_stamp > tail.covered_at and now - tail.covered_at < _STOP_COVER_TTL:
                    self._finish(s, '已完成录制收尾，可预览航线')

    def _vision(self, s, source, observer_factory):
        try:
            s.checkpoint()
            observer = observer_factory(s.checkpoint)
            previous_epoch = -1
            while not s.done.is_set():
                with self.lock:
                    window, epoch, segment = s.window, s.epoch, s.trace.segment
                if epoch != previous_epoch:
                    observer.reset()
                    previous_epoch = epoch
                if window:
                    s.checkpoint()
                    frame, stamp = source.frame(window)
                    s.checkpoint()
                    result = None
                    if frame is not None and stamp is not None and 0 <= time.perf_counter()-stamp <= FIX_GAP:
                        if getattr(observer, 'interact_reader', None) is not None:
                            with self.lock:
                                force_interact = (time.perf_counter() - s.last_gather_key_at) <= 1.5
                            result = observer.observe(frame, stamp, force_interact_ocr=force_interact)
                        else:
                            result = observer.observe(frame, stamp)
                        if not result.anchor and time.perf_counter()-stamp > FIX_GAP:
                            result = None
                    del frame
                    with s.poll_lock:
                        s.checkpoint()
                        valid_window = source.foreground() == window
                        with self.lock:
                            s.checkpoint()
                            now = time.perf_counter()
                            if self._expire(s, now):
                                return
                            if (s.window, s.epoch) != (window, epoch):
                                continue  # 下轮 reset；不能用上一个 epoch 的识别收尾。
                            if not valid_window:
                                self._lose_focus(s, '游戏已失去前台，暂停采样')
                                continue
                            tail = s.stop_tail
                            if tail is not None and ((window, epoch) != (tail.window, tail.epoch) or
                                    segment != tail.segment or s.trace.segment != tail.segment or
                                    result is None or result.anchor or result.waiting
                                    or (result.position is None and not result.world_verified)):
                                self._finish(s, _STOP_GAP, issue=True)
                                return
                            self._publish(s, stamp, result)
                            if tail is not None and s.trace.segment != tail.segment:
                                self._finish(s, _STOP_GAP, issue=True)
                                return
                s.done.wait(.10)
        except Exception as exc:
            self._failure(s, exc)

    @staticmethod
    def _publish(s, stamp, result):
        trace = s.trace
        if result is not None:
            if result.substep:
                s.substep = result.substep
            elif result.position is not None:
                s.substep = 'close_map' if result.anchor else 'wait_still'
        if result is None or stamp is None:
            s.gap('未取得有效的游戏客户区画面')
        elif result.waiting:
            trace._stage(result.stage)
        elif result.position is None:
            if s.stop_tail is not None:
                s.stop_tail.covered_at = None  # 仅有 HUD、缺绝对坐标的更新不能作为末次定位。
            t = stamp-trace.origin
            if result.world_verified and trace.live_segment and 0 < t-trace.world_at <= FIX_GAP and t > trace.frame_at:
                # 世界 HUD 仍可信，飞行中途短时定位缺失不断段、不丢键；恢复定位后在同段直接连上。
                trace.frame_at = t
                trace.note_flight(t, result.flight)
                trace.heading = None
                trace._stage(result.stage)
            else:
                s.gap(result.stage)
        else:
            t = stamp - trace.origin
            if not math.isfinite(t) or t <= trace.frame_at or t < 0 or stamp > time.perf_counter():
                return
            # 键组合仅在两个连续的绝对定位世界帧之间确认；不能用上帧续写失焦、菜单或丢帧区间。
            segment = trace.segment
            continuous = (not result.anchor and trace.live_segment and 0 < t-trace.world_at <= FIX_GAP
                          and trace.points and all(math.isfinite(v) and abs(v) <= 1e5 for v in result.position)
                          and math.dist(result.position, (trace.points[-1]['x'], trace.points[-1]['y']))
                          <= 20.+100.*(t-trace.points[-1]['t']))
            if continuous:
                while s.pending and s.pending[0][0] <= stamp:
                    ts, keys, available = s.pending.popleft()
                    trace.keys(ts, keys)
                    trace.turns(() if available else None)
                while s.turn_queue and s.turn_queue[0][0] <= stamp:
                    packet = s.turn_queue.popleft()
                    # 消息时钟精度不同：连续段内可稍晚收到前一世界帧时刻的包。
                    # 队列在每次失焦、换图、定位失效时已清空，绝不跨段回填。
                    if s.mouse_after is not None and packet[0] >= s.mouse_after:
                        trace.turns((packet,))
                    else:
                        trace.segment_issues[trace.segment].add('相对转向时序不连续。')
            else:
                s.discard_pending()
            trace.frame(stamp, result.position, result.heading, result.flight, anchor=result.anchor)
            if getattr(result, 'interact_text', ''):
                trace.note_interact(stamp, result.interact_text)
            now = time.perf_counter()
            tail = s.stop_tail
            if tail is not None and continuous and trace.segment == segment == tail.segment and (
                    tail.quiet_through is not None and tail.quiet_through <= stamp <= now < stamp + _STOP_COVER_TTL
                    and trace.world_at == t and trace.armed and trace.relative_ok is True and not trace.open
                    and not s.turn_queue and not any(keys or not available for _, keys, available in s.pending)):
                tail.covered_at = stamp
            if (stamp <= now < stamp + POSITION_TTL
                    and (result.anchor or trace.live_segment)):
                s.current = dict(source='recording_bigmap' if result.anchor else 'recording_sift',
                    map_id=trace.map_id, session_id=trace.id, frame_seq=trace.seq,
                    x=float(result.position[0]), y=float(result.position[1]),
                    heading=trace.heading if not result.anchor else None, captured_at=stamp,
                    expires=stamp + POSITION_TTL,
                    expires_at_ms=int((s.wall_offset + stamp + POSITION_TTL) * 1000))
            else:
                s.current = None
