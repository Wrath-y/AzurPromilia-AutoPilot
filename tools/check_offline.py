"""Read-only AST/history checks plus guarded python -B unittest execution.

Never imports app, starts a GUI/capture channel, or executes historical scripts.
Tests run with temporary cwd/home and Python audit guards. This is an offline
engineering check, NOT an OS sandbox or actual capture/input/UI validation.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORIES = ("src", "skibo", "viewer", "tools", "tests")
SKIP_DIRECTORIES = {"__pycache__", ".venv", "venv", "cache", ".git", "originals", "audit", "backup"}
MAX_JSON_BYTES = 32 * 1024 * 1024


def safe_walk(directory: Path):
    if not directory.is_dir() or directory.is_symlink() or getattr(directory, "is_junction", lambda: False)():
        return
    for parent, directories, filenames in os.walk(directory, followlinks=False):
        directories[:] = sorted(name for name in directories
                                if name not in SKIP_DIRECTORIES
                                and not (Path(parent) / name).is_symlink()
                                and not getattr(Path(parent) / name, "is_junction", lambda: False)())
        for name in sorted(filenames):
            path = Path(parent) / name
            if path.is_file() and not path.is_symlink():
                yield path


def ast_check(root: Path) -> dict:
    paths = [root / name for name in ('app_desktop.py', 'app.py')
             if (root / name).is_file() and not (root / name).is_symlink()]
    for name in SOURCE_DIRECTORIES:
        paths.extend(path for path in safe_walk(root / name) if path.suffix == ".py")
    errors = []
    for path in paths:
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
            if path.is_relative_to(root / "tests"):
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "app" for alias in node.names):
                        errors.append({"path": path.relative_to(root).as_posix(), "error": "Tests must not import app"})
                    if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "app":
                        errors.append({"path": path.relative_to(root).as_posix(), "error": "Tests must not import app"})
        except (OSError, SyntaxError, ValueError) as exc:
            errors.append({"path": path.relative_to(root).as_posix(), "error": str(exc)})
    return {"ok": not errors and bool(paths), "files_checked": len(paths), "errors": errors,
            "scope": "parse only; desktop/legacy launchers are not imported or executed"}


def history_check(root: Path) -> dict:
    records, errors = [], []
    # Only summaries are read; never execute old audit tests or instantiate data stores.
    for name in ("checkpoints", "special_kibo_outputs", "logs"):
        for path in safe_walk(root / name):
            if "summary" not in path.stem.lower() or path.suffix.lower() != ".json":
                continue
            relative = path.relative_to(root).as_posix()
            try:
                if path.stat().st_size > MAX_JSON_BYTES:
                    raise ValueError("Historical summary exceeds 32 MiB read limit")
                raw = path.read_bytes()
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("Historical summary is not a JSON object")
                records.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                                "size": len(raw), "field_count": len(data),
                                "status": "readable historical evidence, not rerun or correctness proof"})
            except (OSError, ValueError, UnicodeError) as exc:
                errors.append({"path": relative, "error": str(exc)})
    return {"ok": not errors, "count": len(records), "summaries": records, "errors": errors,
            "scope": "read-only JSON shape/hash; no original data values reproduced, no writes or historical script execution"}


# Running discovery rather than importing app. The subprocess enforces -B and
# refuses project/user-file writes, app imports, subprocess/network/input startup.
TEST_RUNNER = r'''
import importlib.abc
import io
import os
from pathlib import Path
import sys
import unittest

root = Path(sys.argv[1]).resolve()
allowed = Path(sys.argv[2]).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(root))
from tools.offline_resources import limit_process_memory
print('__SKIBO_RESOURCE_LIMIT__' + __import__('json').dumps(limit_process_memory(int(sys.argv[4]))))

class BlockRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'app' or fullname.startswith('app.'):
            raise RuntimeError('Offline tests must not import app')
        return None

sys.meta_path.insert(0, BlockRuntimeImports())

def writable(path):
    if isinstance(path, int):
        return
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    target = Path(path).resolve()
    if not target.is_relative_to(allowed):
        raise PermissionError('Offline test write outside isolated temporary root: ' + str(target))

# asyncio 跨线程唤醒依赖标准库 socketpair；Windows 用内部回环 TCP 对模拟。
# 只放行标准库 _make_self_pipe 的直接调用，应用自行建 socket/socketpair 仍被拦截。
import asyncio
import socket
import threading
from asyncio.selector_events import BaseSelectorEventLoop

self_pipe_codes = {BaseSelectorEventLoop._make_self_pipe.__code__}
if sys.platform == 'win32':
    from asyncio.proactor_events import BaseProactorEventLoop
    self_pipe_codes.add(BaseProactorEventLoop._make_self_pipe.__code__)
stdlib_socketpair = socket.socketpair
self_pipe_scope = threading.local()

def guarded_socketpair(*args, **kwargs):
    trusted = not args and not kwargs and sys._getframe(1).f_code in self_pipe_codes
    if not trusted:
        return stdlib_socketpair(*args, **kwargs)
    self_pipe_scope.active = True
    try:
        return stdlib_socketpair()
    finally:
        self_pipe_scope.active = False

socket.socketpair = guarded_socketpair

mutations = {'os.remove', 'os.rmdir', 'os.mkdir', 'os.chmod', 'os.utime', 'os.truncate'}

def audit(event, args):
    if event == 'open':
        path, mode, flags = args
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)):
            writable(path)
    elif event in mutations:
        writable(args[0])
    elif event in {'os.rename', 'os.link', 'os.symlink'}:
        writable(args[0])
        writable(args[1])
    elif event in {'os.chdir', 'os.chroot'}:
        writable(args[0])
    elif event in {'socket.__new__', 'socket.bind', 'socket.connect'} and getattr(self_pipe_scope, 'active', False):
        return  # 仅在同步创建标准库事件循环唤醒对期间生效。
    elif event.startswith(('socket.', 'subprocess.')) or event in {'os.system', 'os.startfile', 'os.posix_spawn', 'os.fork', 'os.exec', 'winreg.SetValue', 'winreg.SetValueEx', 'winreg.CreateKey', 'winreg.DeleteKey', 'winreg.DeleteValue'}:
        raise PermissionError('Offline test blocked external side effect: ' + event)

sys.addaudithook(audit)

class BlockNativeCapture:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'windows_capture' or fullname.startswith('windows_capture.'):
            raise RuntimeError('Offline tests must not import native WGC capture channels')
        return None

sys.meta_path.insert(0, BlockNativeCapture())

# Permit genuine neutral Key/KeyCode definitions while denying live channels.
# Patch before test discovery so even 'from ... import Controller' gets guarded.
def no_real_input(*args, **kwargs):
    raise RuntimeError('Offline tests must not instantiate live input channels or send real OS input')

if sys.platform == 'win32':
    import ctypes
    input_exports = {
        'SendInput', 'keybd_event', 'mouse_event', 'SetCursorPos', 'SetPhysicalCursorPos',
        'PostMessageA', 'PostMessageW', 'SendMessageA', 'SendMessageW',
        'SendMessageTimeoutA', 'SendMessageTimeoutW', 'SendNotifyMessageA',
        'SendNotifyMessageW', 'SendMessageCallbackA', 'SendMessageCallbackW',
        'SetForegroundWindow', 'SetActiveWindow', 'SetFocus', 'ClipCursor',
        'SetWindowsHookExA', 'SetWindowsHookExW', 'SystemParametersInfoA',
        'SystemParametersInfoW', 'RegisterHotKey', 'AttachThreadInput',
    }
    original_getattr = ctypes.WinDLL.__getattr__
    original_getitem = ctypes.WinDLL.__getitem__

    def guarded_export(self, name):
        export = name[0] if isinstance(name, tuple) else name
        if export in input_exports:
            return no_real_input
        return original_getitem(self, name)

    def guarded_attribute(self, name):
        if name in input_exports:
            return no_real_input
        return original_getattr(self, name)

    ctypes.WinDLL.__getitem__ = guarded_export
    ctypes.WinDLL.__getattr__ = guarded_attribute
    # Already cached user32 exports must be guarded too; neutral queries stay real.
    for export in input_exports:
        setattr(ctypes.windll.user32, export, no_real_input)

    import win32api
    import win32gui
    for module, names in ((win32api, ('keybd_event', 'mouse_event', 'SetCursorPos', 'SendMessage', 'PostMessage')),
                          (win32gui, ('PostMessage', 'SendMessage', 'SendMessageTimeout', 'SendNotifyMessage',
                                      'SetForegroundWindow', 'SetActiveWindow', 'SetFocus'))):
        for name in names:
            if hasattr(module, name):
                setattr(module, name, no_real_input)

    from pynput import keyboard, mouse
    for module in (keyboard, mouse):
        for name in ('Controller', 'Listener'):
            # Modify the class itself, including aliases in backend modules.
            channel = getattr(module, name)
            channel.__init__ = no_real_input
            for action in ('press', 'release', 'type', 'tap', 'click', 'scroll', 'move', 'start', 'run'):
                if hasattr(channel, action):
                    setattr(channel, action, no_real_input)
    import pynput._util.win32 as pynput_win32
    pynput_win32.SendInput = no_real_input
else:
    # Windows-only input tests are not assumed safe on other backends.
    class BlockForeignInput(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'pynput' or fullname.startswith('pynput.'):
                raise RuntimeError('Offline input guards only implemented for Windows backends')
            return None
    sys.meta_path.insert(0, BlockForeignInput())

suite = unittest.defaultTestLoader.discover(str(root / 'tests'), pattern=sys.argv[3])
result = unittest.TextTestRunner(verbosity=2).run(suite)
print('__SKIBO_UNITTEST_RESULT__' + __import__('json').dumps({'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped)}))
raise SystemExit(0 if result.wasSuccessful() and result.testsRun else 1)
'''


def run_tests(root: Path, timeout: float = 180, pattern: str = "test_*.py", memory_mb: int = 768) -> dict:
    files = sorted(p.name for p in (root / 'tests').glob(pattern) if p.is_file())
    if not files:
        return {"ok": False, "error": "No matching unittest files"}
    if len(files) > 1:
        batches = []
        for name in files:
            batch = run_tests(root, timeout, name, memory_mb)
            batches.append(batch)
            if not batch.get('ok'):
                break
        counters = {key: sum((b.get('counters') or {}).get(key, 0) for b in batches)
                    for key in ('tests_run', 'failures', 'errors', 'skipped')}
        return {'ok': len(batches) == len(files) and all(b.get('ok') for b in batches),
                'mode': 'sequential fresh process per test file', 'memory_mb': memory_mb,
                'counters': counters, 'batches': batches}
    pattern = files[0]
    with tempfile.TemporaryDirectory(prefix="skibo-offline-") as isolated:
        env = os.environ.copy()
        for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR"):
            env[name] = isolated
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONPATH=str(root),
                   QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8", SKIBO_OFFLINE_CHECK="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1")
        command = [sys.executable, "-B", "-c", TEST_RUNNER, str(root), isolated, pattern, str(memory_mb)]
        try:
            process = subprocess.run(command, cwd=isolated, env=env, capture_output=True,
                                     text=True, encoding="utf-8", errors="replace", timeout=timeout)
            marker = "__SKIBO_UNITTEST_RESULT__"
            counters = None
            for line in process.stdout.splitlines():
                if line.startswith(marker):
                    counters = json.loads(line[len(marker):])
            return {"ok": process.returncode == 0 and counters is not None,
                    "returncode": process.returncode, "counters": counters,
                    "stdout": process.stdout, "stderr": process.stderr,
                    "command": f"python -B -c <guarded unittest discover -s tests -p {pattern} -v>",
                    "pattern": pattern,
                    "isolation": "Temporary cwd/home/config environment; audit denies writes outside temp, launcher import and application network/subprocess events; only stdlib asyncio wakeup socketpairs are allowed. Windows pynput neutral Key/KeyCode import is permitted, but Controller/Listener construction and OS input APIs are guarded"}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Unittest timeout after {timeout}s; child terminated"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--skip-tests", action="store_true", help="Read-only AST/history only; not full offline acceptance")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--memory-mb", type=int, default=768,
                        help="Windows 单个测试进程的提交内存上限 MiB（默认 768）")
    parser.add_argument("--pattern", default="test_*.py", help="Optional targeted unittest filename pattern; report labels restricted coverage")
    args = parser.parse_args(argv)
    if args.memory_mb < 128:
        parser.error('--memory-mb must be at least 128')
    root = args.root.resolve()
    static = ast_check(root)
    history = history_check(root)
    tests = ({"ok": False, "status": "skipped by request"} if args.skip_tests
             else run_tests(root, args.timeout, args.pattern, args.memory_mb) if static["ok"]
             else {"ok": False, "status": "blocked by AST/import policy errors"})
    report = {"schema": 1, "ok": static["ok"] and history["ok"] and tests["ok"],
              "read_only_project": True, "coverage": "full test discovery" if args.pattern == "test_*.py" else "targeted tests only; NOT full offline acceptance",
              "ast": static, "history": history, "unittest": tests,
              "limitations": [
                  "不导入桌面启动器、不启动真实游戏任务或输入/截图通道；TestClient 的 HTTP/WS 仅进程内运行。",
                  "SIM UI/capture, screenshot backend, device and in-game navigation validation must be completed separately by the main agent.",
                  "History summaries are existing records, not freshly validated game results.",
                  "Python audit guards are defense in depth, not a security boundary for malicious native code or unreviewed tests.",
                  "Unittest can write only to isolated temporary test data; no user configurations, logs, caches or source files should change.",
                  "Offline pass is not commercial authorization or real-game acceptance."]}
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
