"""原生 C# 高精度输入主机（apap_input_host.exe）Python 桥接层。

将对时序最敏感的两大实时模块（高频键鼠 Raw Input 录制 + 绝对时钟微秒级宏回放）
隔离到独立原生进程运行，彻底摆脱 Python GIL 与 GC 偶发停顿。
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path


_CREATE_NO_WINDOW = 0x08000000


def find_native_input_host() -> Path | None:
    """定位同代码树下的 native/apap_input_host.exe。"""
    here = Path(__file__).resolve()
    cand = here.parents[2] / 'native' / 'apap_input_host.exe'
    return cand if cand.is_file() else None


class NativeMacroCapture:
    """独立原生 C# 进程捕获游戏前台的 250Hz 按键 + 1000Hz Raw Input 鼠标，直写 Trace 纯按键宏时间轴。"""

    def __init__(self, hwnd: int, trace):
        self.hwnd = int(hwnd)
        self.trace = trace
        self.proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.active = False

    def start(self) -> bool:
        exe = find_native_input_host()
        if exe is None or not self.hwnd:
            return False
        try:
            self.proc = subprocess.Popen(
                [str(exe), 'capture', str(self.hwnd)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
                creationflags=_CREATE_NO_WINDOW,
            )
            ready = self.proc.stdout.readline().strip() if self.proc.stdout else ''
            if ready != 'READY':
                self.stop()
                return False
            self.active = True
            self._thread = threading.Thread(target=self._reader, name='native-macro-capture', daemon=True)
            self._thread.start()
            return True
        except Exception:
            self.stop()
            return False

    def _reader(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        cur_keys: tuple[str, ...] = ()
        t_base = time.perf_counter()
        try:
            for raw in proc.stdout:
                if self._stop.is_set():
                    break
                line = raw.strip()
                if not line:
                    continue
                parts = line.split('\t')
                kind = parts[0]
                if len(parts) < 2:
                    continue
                ts = t_base + float(parts[1])
                if kind == 'F':
                    fg = (len(parts) >= 3 and parts[2] == '1')
                    if not fg:
                        cur_keys = ()
                        self.trace.flush_macro_open(ts)
                elif kind == 'K':
                    raw_k = parts[2] if len(parts) >= 3 else ''
                    cur_keys = tuple(k for k in raw_k.split(',') if k)
                    self.trace.record_macro_sample(ts, cur_keys, ())
                elif kind == 'M' and len(parts) >= 4:
                    dx = int(parts[2])
                    dy = int(parts[3])
                    if dx or dy:
                        self.trace.record_macro_sample(ts, cur_keys, ((ts, dx, dy),))
        except Exception:
            pass
        finally:
            self.active = False

    def stop(self) -> None:
        self._stop.set()
        self.active = False
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.write('STOP\n')
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.5)
        self._thread = None


def run_native_macro_playback(
    hwnd: int,
    scaled_events: list[tuple],
    can_continue,
    on_loot=None,
    *,
    split: bool = True,
) -> tuple[bool, int, int, float, str]:
    """用原生 C# 进程回放预缩放时间轴。返回 (ok, executed, f_presses, elapsed_s, abort_reason)。"""
    exe = find_native_input_host()
    if exe is None or not hwnd:
        return (False, 0, 0, 0.0, 'unavailable')

    fd, tsv_path = tempfile.mkstemp(prefix='apap_macro_', suffix='.tsv')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            for item in scaled_events:
                f.write('\t'.join(str(x) for x in item) + '\n')

        proc = subprocess.Popen(
            [str(exe), 'play', str(int(hwnd)), tsv_path, '1' if split else '0'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
            creationflags=_CREATE_NO_WINDOW,
        )

        stop_watch = threading.Event()
        aborted_by_guard = [False]

        def _guard():
            while not stop_watch.is_set() and proc.poll() is None:
                try:
                    if not can_continue():
                        aborted_by_guard[0] = True
                        if proc.stdin:
                            proc.stdin.write('STOP\n')
                            proc.stdin.flush()
                        break
                except Exception:
                    aborted_by_guard[0] = True
                    try:
                        if proc.stdin:
                            proc.stdin.write('STOP\n')
                            proc.stdin.flush()
                    except Exception:
                        pass
                    break
                stop_watch.wait(0.015)

        gt = threading.Thread(target=_guard, name='native-macro-guard', daemon=True)
        gt.start()

        executed = 0
        f_presses = 0
        elapsed = 0.0
        abort_reason = ''
        try:
            if proc.stdout:
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    parts = line.split('\t')
                    tag = parts[0]
                    if tag == 'LOOT' and on_loot is not None and len(parts) >= 3:
                        seq = int(parts[1])
                        dur = float(parts[2])
                        item_name = parts[3] if len(parts) >= 4 else ''
                        on_loot(seq, dur, item_name)
                    elif tag == 'DONE' and len(parts) >= 4:
                        executed = int(parts[1])
                        f_presses = int(parts[2])
                        elapsed = float(parts[3])
                    elif tag == 'ABORT':
                        abort_reason = parts[1] if len(parts) >= 2 else 'aborted'
                        if len(parts) >= 4:
                            executed = int(parts[2])
                            elapsed = float(parts[3])
        finally:
            stop_watch.set()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            gt.join(timeout=0.3)

        if aborted_by_guard[0] or abort_reason or proc.returncode != 0:
            return (False, executed, f_presses, elapsed, abort_reason or 'focus_or_stop')
        return (True, executed, f_presses, elapsed, '')
    finally:
        try:
            os.remove(tsv_path)
        except OSError:
            pass
