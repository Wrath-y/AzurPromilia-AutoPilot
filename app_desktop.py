"""新桌面端入口：FastAPI 后端 + pywebview（WebView2）窗口 + frontend/dist 界面。

    python app_desktop.py                  # 契约替身引擎（不发游戏输入），打开窗口
    python app_desktop.py --real           # 接真 EngineRuntime（需管理员、游戏窗口、OCR）
    python app_desktop.py --dev            # 窗口指向 Vite 开发服务器（先在 frontend/ 跑 npm run dev）
    python app_desktop.py --serve-only     # 只起后端，不开窗口（配合浏览器调试）
    python app_desktop.py --port 8765      # 固定端口（--dev / --serve-only 默认 8765）

开发期固定令牌：设置环境变量 KIBO_TOKEN=dev，前端就能用 http://localhost:5173/?t=dev 访问。
当前唯一桌面入口；历史Qt和旧Web界面已退役。
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import sys
import threading
import time
from pathlib import Path


def _configure_compute_threads() -> int:
    """限制 OpenCV / BLAS / OpenMP 底层线程池上限，防止与游戏及 WGC 抢占全部 CPU 核心。"""
    raw = os.environ.get('APAP_CV_THREADS', '').strip()
    if raw.isdigit() and int(raw) > 0:
        limit = int(raw)
    else:
        cpus = os.cpu_count() or 8
        limit = min(4, max(2, cpus // 4))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM', 'BLIS_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(name, str(limit))
    try:
        import cv2
        cv2.setNumThreads(limit)
    except Exception:
        pass
    return limit


_configure_compute_threads()

from skibo.desktop import (WEBVIEW2_DOWNLOAD, DesktopInstance, StartupFeedback, StartupTrace,
                           data_root, is_admin, notify_error, resource_root, webview2_version)

ROOT = resource_root()
DIST = ROOT / 'frontend' / 'dist'
VITE_URL = 'http://localhost:5173'
TITLE = 'AzurPromilia-AutoPilot · APAP'


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, help='配置、地图和记录目录；打包后默认在可执行文件旁')
    p.add_argument('--smoke-test', action='store_true', help='仅默认替身：窗口载入并检查页面后自动退出，禁止与 --real 同用')
    p.add_argument('--smoke-case', choices=['basic', 'close-guard'], default='basic', help='替身窗口验收场景')
    p.add_argument('--smoke-result', type=Path, help='写入窗口验收结果（须与 --smoke-test 同用）')
    p.add_argument('--prepare-local-resources', action='store_true', help='显式安装完整包内离线资源并准备首次配置；不启动游戏通道')
    p.add_argument('--setup-result', type=Path, help='仅离线准备：在数据目录中新建结果报告')
    p.add_argument('--preflight', action='store_true', help='只读核对实机前置文件，不启动引擎/截图/输入')
    p.add_argument('--probe-logging', action='store_true', help='仅与--preflight一起，在临时目录验证Uvicorn重配置后的日志写入')
    p.add_argument('--probe-task', action='store_true', help='仅与--preflight一起，构造无图标/无输入捕获通道的扫描任务')
    p.add_argument('--probe-ocr', action='store_true', help='仅与--preflight一起，对合成空白图推理；不截屏')
    p.add_argument('--preflight-output', type=Path, help='仅与--preflight一起，新建测试目录内的JSON报告')
    p.add_argument('--ocr-model-dir', type=Path, help='本机自备PP-OCRv5目录（det/、rec/、ppocrv5_dict.txt）')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--real', action='store_true', default=None, help='进入实机界面，手动开始后执行任务')
    mode.add_argument('--simulate', dest='real', action='store_false', help='仅演示界面，不连接游戏')
    p.add_argument('--dev', action='store_true', help='窗口加载 Vite 开发服务器')
    p.add_argument('--serve-only', action='store_true', help='只起后端，不开窗口')
    p.add_argument('--browser', action='store_true', help='使用系统浏览器工作台，保留后端控制台；不加载原生窗口CLR')
    p.add_argument('--port', type=int, default=0, help='后端端口（默认随机；--dev/--serve-only 默认 8765）')
    p.add_argument('--debug', action='store_true', help='打开 WebView2 开发者工具')
    p.add_argument('--token', default='', help='固定会话令牌（仅开发调试用；默认随机，也可设 KIBO_TOKEN）')
    args = p.parse_args()
    if args.real is None:
        # 只有名称明确的实机EXE默认真实；源码、演示和各验证入口保持无游戏输入。
        passive = any((args.preflight, args.prepare_local_resources, args.smoke_test,
                       args.serve_only, args.dev))
        args.real = bool(getattr(sys, 'frozen', False)
                         and Path(sys.executable).stem == 'APAP-实机'
                         and not passive)
    return args


def _free_port(preferred: int = 18765) -> int:
    # 优先绑定固定本地端口，使 WebView2 内嵌线路库 iframe 的存储分区与登录态可跨重启持久保留；冲突时回退随机端口。
    if preferred:
        try:
            with socket.socket() as s:
                s.bind(('127.0.0.1', preferred))
                return s.getsockname()[1]
        except OSError:
            pass
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _make_runtime(real: bool, root: Path):
    if real:
        from skibo.engine import EngineRuntime
        return EngineRuntime(root), False
    from skibo.server.mock_runtime import MockRuntime
    return MockRuntime(root), True


def _start_server(app, port: int):
    import uvicorn
    from skibo.server.event_loop import LOOP_FACTORY
    config = uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning', access_log=False, loop=LOOP_FACTORY)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name='kibo-api', daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        server.should_exit = True
        thread.join(3)
        raise RuntimeError('后端启动失败或超时')
    server._kibo_thread = thread
    return server


def _restart_shutdown(window, runtime, server, *, grace_seconds=0.5, deadline_seconds=3.0):
    """重启的受控关闭；仅由 request_app_restart 在后台线程调用（用户显式重启才触发）。

    新实例已由 Api.restart_app 先行启动。有原生窗口时直接销毁——用户主动重启，
    无需再经 close_guard 的草稿确认——main() 的 finally 会停止 runtime/server 并让
    进程自然退出；无窗口的 serve-only/浏览器工作台则在此显式停机。
    超过时限仍未退出时以 os._exit(0) 兜底，避免新旧实例同时驻留。
    """
    watchdog = threading.Timer(grace_seconds + deadline_seconds, lambda: os._exit(0))
    watchdog.daemon = True
    if grace_seconds + deadline_seconds > 0:
        watchdog.start()
    try:
        time.sleep(grace_seconds)  # 让 /api/app/restart 的响应先送达界面。
        if window is not None:
            try:
                window.destroy()
            except Exception:
                pass
        else:
            try:
                runtime.shutdown()
            except Exception:
                pass
            try:
                server.should_exit = True
            except Exception:
                pass
        deadline = time.monotonic() + deadline_seconds
        while time.monotonic() < deadline:
            time.sleep(0.1)
        os._exit(0)  # 兜底：受控关闭超时，强制结束当前进程。
    except Exception:
        os._exit(0)


def request_app_restart(window_ref, runtime, server):
    """构造 api.on_restart 钩子：仅由用户在界面显式点击“重启软件”触发。

    与验收专用的 force_mock_test_close 同样直接销毁窗口，但本钩子只来自用户的
    显式重启操作；在后台线程执行受控关闭，保证重启响应先送达前端。
    """
    requested = threading.Event()
    lock = threading.Lock()

    def hook():
        with lock:
            if requested.is_set():
                return
            guard = window_ref.get('close_guard')
            if guard is not None:
                with guard._lock:
                    guard.allowed = True
            try:
                threading.Thread(target=_restart_shutdown, args=(window_ref.get('window'), runtime, server),
                                 name='kibo-app-restart', daemon=True).start()
            except Exception:
                if guard is not None:
                    with guard._lock:
                        guard.allowed = False
                raise
            requested.set()
    return hook


def _cleanup_startup(startup):
    if startup.cleaned:
        return
    startup.cleaned = True
    startup.feedback.close()
    if startup.hud is not None:
        try:
            startup.hud.close()
        except Exception as exc:
            startup.trace.event('hud_shutdown', 'failed', error=exc)
    if startup.server is not None:
        startup.server.should_exit = True
    if startup.runtime is not None:
        try:
            startup.runtime.shutdown()
        except Exception as exc:
            startup.trace.event('runtime_shutdown', 'failed', error=exc)
    if startup.server is not None:
        thread = getattr(startup.server, '_kibo_thread', None)
        if thread is not None:
            thread.join(3)


def _startup_lifetime(run):
    from functools import wraps
    from types import SimpleNamespace

    @wraps(run)
    def launch():
        args = _parse_args()
        passive = args.preflight or getattr(args, 'prepare_local_resources', False)
        root = data_root(args.data_root)
        trace = StartupTrace(root, enabled=not passive and root.is_dir())
        feedback = StartupFeedback(enabled=bool(getattr(sys, 'frozen', False) and not passive
                                   and not args.serve_only and not args.browser), trace=trace)
        startup = SimpleNamespace(trace=trace, feedback=feedback, runtime=None, server=None,
                                  hud=None, cleaned=False)
        instance = None
        try:
            feedback.start()
            if getattr(sys, 'frozen', False) and sys.platform == 'win32' and not passive:
                with trace.phase('instance_wait'):
                    feedback.update('APAP 正在等待已有实例退出，请勿重复打开…')
                    instance = DesktopInstance(root)
                    if not instance.acquire():
                        trace.event('instance_wait', 'already_running')
                        return 0
            return run(args, startup)
        except Exception as exc:
            trace.event('startup', 'failed', error=exc)
            feedback.close()
            notify_error('启动失败（' + type(exc).__name__ + '），请查看本次启动阶段日志。',
                         show_dialog=not args.serve_only and not passive)
            return 1
        finally:
            _cleanup_startup(startup)
            if instance is not None:
                instance.close()
            trace.close()
    return launch


@_startup_lifetime
def main(args, startup):
    trace, feedback = startup.trace, startup.feedback
    # 无控制台 EXE 的标准流为 None；uvicorn 日志格式器仍需要 isatty 接口。
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    if args.smoke_test and (args.real or args.browser):
        raise SystemExit('窗口验收禁止使用真实引擎或浏览器入口。')
    if args.browser and args.serve_only:
        raise SystemExit('--browser和--serve-only不能同时使用。')
    use_browser = args.browser
    if args.smoke_case != 'basic' and not args.smoke_test:
        raise SystemExit('--smoke-case 仅供 --smoke-test 使用。')
    if args.smoke_result and not args.smoke_test:
        raise SystemExit('--smoke-result 仅供 --smoke-test 使用。')
    if (args.probe_logging or args.probe_task or args.probe_ocr or args.preflight_output) and not args.preflight:
        raise SystemExit('--probe-ocr/--preflight-output仅供--preflight使用。')
    if args.preflight and args.real:
        raise SystemExit('--preflight与--real不能同时使用；自检不会启动引擎。')
    root = data_root(args.data_root)
    if not root.is_dir():
        raise SystemExit(f'数据目录不存在：{root}')
    if getattr(args, 'setup_result', None) and not getattr(args, 'prepare_local_resources', False):
        raise SystemExit('--setup-result 仅用于离线资源准备。')
    if getattr(args, 'prepare_local_resources', False):
        if any((args.real, args.preflight, args.smoke_test, args.browser, args.serve_only, args.dev)):
            raise SystemExit('离线准备不能与运行、实机自检或窗口验收同时使用。')
        target = args.setup_result.resolve() if args.setup_result else None
        if target is not None and (not target.is_relative_to(root) or target.exists()):
            raise SystemExit('准备报告只能新建在数据目录内，不能覆盖已有文件。')
        from skibo.desktop_setup import prepare_local_resources
        report = prepare_local_resources(root, ROOT)
        if target is not None:
            with target.open('x', encoding='utf-8') as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
        text = ('资源与首次配置已准备完成。请使用“启动巡航”入口；进入软件后仍须手动开始任务。'
                if report['ok'] else '准备未完成：' + report.get('error', '请检查完整资源包。'))
        print(text, flush=True)
        notify_error(text, show_dialog=target is None)
        return 0 if report['ok'] else 1
    if getattr(sys, 'frozen', False) and not args.preflight:
        feedback.update('APAP 正在校验随包资源，首次启动可能较慢…')
        try:
            with trace.phase('builtin_resources'):
                from skibo.builtin_resources import ensure_builtin_resources
                ensure_builtin_resources(root, ROOT)
        except (ValueError, OSError) as exc:
            notify_error(f'随包资源检查或部署失败，尚未启动引擎：{exc}', show_dialog=not args.serve_only)
            return 1
    if args.ocr_model_dir:
        os.environ['SKIBO_OCR_MODEL_DIR'] = str(args.ocr_model_dir.expanduser().resolve())
    elif not os.environ.get('SKIBO_OCR_MODEL_DIR'):
        local_models = root / 'local-ocr'
        if all((local_models / value).is_file() for value in ('det/det.onnx', 'rec/rec.onnx', 'ppocrv5_dict.txt')):
            os.environ['SKIBO_OCR_MODEL_DIR'] = str(local_models)
    # 自检仍是严格只读命令；真实入口的缺图状态交给引擎和UI，不能窗口前退出。
    if args.preflight:
        from skibo.live_setup import inspect_setup
        report = inspect_setup(root, ROOT, model_dir=args.ocr_model_dir)
        passed = report['offline_prerequisites_ok']
        if args.probe_ocr and passed:
            from skibo.live_setup import ocr_smoke
            report['ocr_smoke'] = ocr_smoke(root, args.ocr_model_dir)
            passed = bool(report['ocr_smoke']['ok'])
        if args.probe_task and passed:
            from skibo.live_setup import task_setup_smoke
            try:
                report['task_smoke'] = task_setup_smoke(root)
            except BaseException as exc:
                report['task_smoke'] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'no_game_io': True}
            passed = bool(report['task_smoke']['ok'])
        if args.probe_logging and passed:
            from src.core.logger import session_logging_smoke
            report['logging_smoke'] = session_logging_smoke()
            passed = bool(report['logging_smoke']['ok'])
        report['ok'] = passed
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.preflight_output:
            target = args.preflight_output.resolve()
            if not target.is_relative_to(root):
                raise SystemExit('自检报告只能新建在指定测试data-root内。')
            with target.open('x', encoding='utf-8') as handle:
                handle.write(text + '\n')
        print(text)
        if not passed and not args.preflight_output:
            failed = '\n'.join(row['key'] + '：' + row['detail'] for row in report['checks'] if not row['ok'])
            notify_error('启动自检未通过：\n' + (failed or '合成推理或任务构造失败，请查看自检报告。'), show_dialog=not args.serve_only)
        return 0 if passed else 1
    os.chdir(root)
    if args.real and not is_admin():
        notify_error('真实引擎需要管理员权限。请显式使用管理员入口并添加 --real；默认入口始终为无游戏输入的演示模式。')
        return 1
    if not args.serve_only and not use_browser and not webview2_version():
        notify_error(f'未检测到 Microsoft Edge WebView2 Runtime。\n请安装官方 Evergreen Runtime 后重试：\n{WEBVIEW2_DOWNLOAD}\n也可显式使用 --browser 备用入口。')
        return 1
    if not args.dev and not (DIST / 'index.html').is_file():
        notify_error('前端构建缺失。请运行 tools/frontend.ps1 run build 或重新解压完整目录包。', show_dialog=not args.serve_only)
        return 1
    if not args.serve_only and not use_browser:
        from skibo.desktop_network import configure_loopback_proxy_bypass
        configure_loopback_proxy_bypass()
        from skibo.desktop_clr import prepare_desktop_clr
        feedback.update('APAP 正在准备原生桌面组件…')
        try:
            with trace.phase('desktop_clr'):
                desktop_runtime = prepare_desktop_clr()
            print(f'原生桌面组件已就绪：{desktop_runtime["backend"]}。正在启动独立窗口。', flush=True)
        except Exception as exc:
            notify_error(f'桌面窗口初始化失败，尚未启动引擎：{exc}')
            return 1
    port = args.port or (8765 if (args.dev or args.serve_only) else _free_port())
    token = args.token or os.environ.get('KIBO_TOKEN') or secrets.token_urlsafe(24)

    feedback.update('APAP 正在初始化桌面服务…')
    started = time.perf_counter()
    trace.event('runtime_construct', 'begin')
    runtime, readonly = _make_runtime(args.real, root)
    startup.runtime = runtime
    trace.event('runtime_construct', 'ready', duration=time.perf_counter()-started)
    with trace.phase('api_construct'):
        from skibo.server.app import create_app
        app = create_app(runtime, root, token=token, readonly=readonly,
                         static_dir=None if args.dev else DIST, allow_resource_install=True)
    with trace.phase('server_start'):
        server = _start_server(app, port)
        startup.server = server
    # 重启钩子：仅由用户在界面显式点击“重启软件”触发；窗口稍后创建，用引用占位延迟绑定。
    window_ref = {'window': None}
    app.state.api.on_restart = request_app_restart(window_ref, runtime, server)
    if args.real:
        from src.core.logger import configure_session_log
        try:
            # Uvicorn先完成dictConfig，之后再安装本次会话的文件处理器。
            _handler, session_log = configure_session_log(root)
        except OSError as exc:
            trace.event('session_logging', 'failed', error=exc)
            notify_error(f'无法创建会话日志，真实引擎尚未启动：{exc}', show_dialog=not args.serve_only)
            return 1
        print(f'本次会话日志：{session_log}', flush=True)
    with trace.phase('runtime_boot_dispatch'):
        runtime.boot_async()

    base = VITE_URL if args.dev else f'http://127.0.0.1:{port}'
    url = f'{base}/?t={token}'
    print('=' * 64)
    print(f"  AzurPromilia-AutoPilot 桌面端（{'真引擎' if args.real else '契约替身 · 不发游戏输入'}）")
    print(f'  后端：http://127.0.0.1:{port}/docs')
    print(f'  界面：{base}/（会话令牌不写入日志）')
    print('=' * 64, flush=True)

    smoke = {'ok': False, 'mode': 'mock', 'reason': '窗口尚未完成载入'}
    hud_host = None
    try:
        with trace.phase('hud_host'):
            from skibo.hud_host import HudHost
            hud_host = HudHost(runtime, app.state.api).start()
            startup.hud = hud_host
        if args.serve_only or use_browser:
            feedback.close()
            trace.event('service_ready', 'ready')
            if use_browser:
                import webbrowser
                try:
                    opened = webbrowser.open(url, new=2)
                except Exception as exc:
                    opened = False
                    trace.event('browser_open', 'failed', error=exc)
                if not opened:
                    print('浏览器未打开；请使用原生桌面入口，或通过开发时显式设置的令牌访问。', flush=True)
                print('浏览器工作台不会自动开始巡航。保持本控制台打开；Ctrl+C停止后端。', flush=True)
            while True:
                time.sleep(1)
        else:
            icon = ROOT / 'assets/brand/apap.ico'
            webview_storage = root / 'desktop-profile' / 'webview2'
            webview_storage.mkdir(parents=True, exist_ok=True)
            native_host = ROOT / 'native' / 'apap_desktop_host.exe'
            use_native_host = (
                not args.smoke_test
                and os.environ.get('APAP_NATIVE_DESKTOP', '1').strip() != '0'
                and native_host.is_file()
            )
            if use_native_host:
                import subprocess
                feedback.update('APAP 正在打开原生 C# 桌面窗口…')
                cmd = [
                    str(native_host),
                    '--url', url,
                    '--storage', str(webview_storage),
                    '--title', TITLE,
                    '--parent-pid', str(os.getpid()),
                ]
                if icon.is_file():
                    cmd.extend(['--icon', str(icon)])
                if args.debug:
                    cmd.append('--debug')
                trace.event('native_desktop_host', 'spawn')
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    bufsize=1,
                )
                hwnd = 0
                try:
                    line = proc.stdout.readline().strip() if proc.stdout else ''
                    if line.startswith('HWND:'):
                        hwnd = int(line[5:].strip())
                except Exception:
                    hwnd = 0
                from skibo.desktop_chrome import NativeDesktopChrome
                app.state.api.desktop_chrome = NativeDesktopChrome(proc, hwnd)
                feedback.close()
                try:
                    proc.wait()
                finally:
                    app.state.api.desktop_chrome = None
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=2)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                trace.event('native_desktop_host', 'end')
                return 0
            feedback.update('APAP 正在打开桌面窗口…')
            with trace.phase('webview_create'):
                import webview
                window = webview.create_window(TITLE, url, width=1440, height=900, min_size=(1100, 700),
                                               background_color='#0b0f14', frameless=True, easy_drag=False, shadow=True)
            window_ref['window'] = window

            def window_shown():
                trace.event('window_shown', 'ready')
                feedback.close()

            def window_loaded():
                trace.event('window_loaded', 'ready')
                feedback.close()

            window.events.shown += window_shown
            window.events.loaded += window_loaded
            from skibo.desktop_chrome import DesktopChrome
            app.state.api.desktop_chrome = DesktopChrome(window)
            from skibo.desktop_close import DesktopCloseGuard
            close_guard = DesktopCloseGuard(window, runtime)
            window_ref['close_guard'] = close_guard
            window.events.closing += close_guard
            if args.smoke_test:
                def verify_window():
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        try:
                            result = window.evaluate_js("JSON.stringify({title:document.title,nav:!!document.querySelector('nav'),headings:[...document.querySelectorAll('h1')].map(e=>e.textContent),map:!!document.querySelector('.leaflet-container'),body:document.body.textContent})")
                            result = json.loads(result) if isinstance(result, str) else result
                            if result and result.get('nav') and result.get('headings') and (result.get('map') or '尚未导入地图' in result.get('body', '')):
                                smoke.update(ok=True, reason='页面与地图状态已完成载入', renderer=webview.renderer, title=result.get('title'),
                                             headings=result.get('headings'), map_empty='尚未导入地图' in result.get('body', ''))
                                break
                        except Exception as exc:
                            smoke['reason'] = type(exc).__name__
                        time.sleep(0.1)
                    close_guard.force_mock_test_close()

                def verify_close_guard():
                    def wait_for(script, label, timeout_seconds=30):
                        deadline = time.monotonic() + timeout_seconds
                        while time.monotonic() < deadline:
                            try:
                                if window.evaluate_js(script):
                                    return
                            except Exception:
                                pass
                            time.sleep(0.1)
                        raise RuntimeError(f'原生关闭验收等待超时：{label}')

                    def answers(values):
                        window.evaluate_js(
                            f"window.__closeAnswers={json.dumps(values)};window.__closePrompts=[];"
                            "window.__closeSeen=window.__closeSeen||new WeakSet();"
                            "window.__closeAnswer=()=>{const dialog=document.querySelector('[data-themed-dialog]');"
                            "if(!dialog||window.__closeSeen.has(dialog)||!window.__closeAnswers.length)return;"
                            "window.__closeSeen.add(dialog);window.__closePrompts.push(dialog.textContent);"
                            "const yes=window.__closeAnswers.shift();requestAnimationFrame(()=>dialog.querySelector(yes?'[data-dialog-confirm]':'[data-dialog-cancel]')?.click())};"
                            "if(!window.__closeObserver){window.__closeObserver=new MutationObserver(()=>window.__closeAnswer());"
                            "window.__closeObserver.observe(document,{childList:true,subtree:true})};window.__closeAnswer()")

                    def attempt(values, expected_cancelled):
                        answers(values)
                        # 首次取消通过用户可见的自定义关闭按钮，复验令牌POST→原生closing保护。
                        if expected_cancelled == 1:
                            window.evaluate_js("document.querySelector('[aria-label=\"关闭窗口\"]').click()")
                        else:
                            window.destroy()
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            if close_guard.cancelled == expected_cancelled and not close_guard.pending:
                                break
                            time.sleep(0.05)
                        if close_guard.cancelled != expected_cancelled or close_guard.pending:
                            raise RuntimeError('原生取消次数或握手状态不符')
                        if not window.evaluate_js("document.body.textContent.includes('草稿 · 未保存') && !document.body.inert && window.__closeAnswers.length===0"):
                            raise RuntimeError('取消关闭后草稿或页面交互被清除，或未完成预期确认')
                        if not runtime.snapshot().get('running'):
                            raise RuntimeError('取消关闭后替身任务没有保持运行')

                    try:
                        wait_for("typeof window.__kiboDesktopCloseCheck==='function' && !!document.querySelector('nav') && !!document.querySelector('[data-desktop-titlebar]')", '导航、无边框标题栏与关窗桥接')
                        # 默认演示门控会拒绝巡航；只直接启动本进程的Mock，不放宽UI/API门控。
                        from skibo.server.mock_runtime import MockRuntime
                        if not isinstance(runtime, MockRuntime):
                            raise RuntimeError('原生关窗验收仅允许MockRuntime')
                        runtime.start()
                        wait_for("!!document.querySelector('[aria-label=\"全局停止\"]')", '替身运行状态')
                        window.evaluate_js("[...document.querySelectorAll('nav button')].find(e=>e.textContent.trim()==='航线').click()")
                        wait_for("[...document.querySelectorAll('button')].some(e=>e.textContent.trim()==='新建' && !e.disabled)", '航线工坊')
                        window.evaluate_js("[...document.querySelectorAll('button')].find(e=>e.textContent.trim()==='新建').click()")
                        wait_for("document.body.textContent.includes('草稿 · 未保存')", '未保存草稿')
                        attempt([False], 1)
                        attempt([True, False], 2)
                        smoke.update(ok=True, reason='原生取消丢稿/取消停机均保留窗口、草稿与运行，最终确认退出',
                                     renderer=webview.renderer, cancelled=close_guard.cancelled,
                                     running_after_cancel=runtime.snapshot().get('running') is True)
                        answers([True, True])
                        window.destroy()
                    except Exception as exc:
                        smoke.update(ok=False, reason=str(exc))
                        try:
                            smoke['page'] = window.evaluate_js("({bridge:typeof window.__kiboDesktopCloseCheck,nav:!!document.querySelector('nav'),body:document.body.innerText})")
                        except Exception:
                            pass
                        close_guard.force_mock_test_close()

                def verify_native_window():
                    # 请求 edgechromium 不等于实际使用它；验收已载入页面的真实宿主及控件。
                    try:
                        from System.Windows.Forms import Form
                        from Microsoft.Web.WebView2.WinForms import WebView2
                        form = window.native
                        smoke.update(renderer=webview.renderer, clr_backend=desktop_runtime['backend'])
                        if webview.renderer != 'edgechromium' or not isinstance(form, Form) or not isinstance(form.webview, WebView2):
                            raise RuntimeError('窗口不是 WinForms / WebView2，不能通过原生验收')
                        smoke.update(native_form=str(form.GetType().FullName), native_control=str(form.webview.GetType().FullName))
                    except Exception as exc:
                        smoke.update(ok=False, reason=str(exc))
                        close_guard.force_mock_test_close()
                        return
                    (verify_close_guard if args.smoke_case == 'close-guard' else verify_window)()

                window.events.loaded += verify_native_window

                def timeout():
                    time.sleep(60)
                    # 超时清理只适用于本进程的Mock验收；不借此跳过成功判定。
                    if not close_guard.allowed:
                        smoke.update(ok=False, reason='原生窗口验收超时')
                        close_guard.force_mock_test_close()

                threading.Thread(target=timeout, daemon=True).start()
            icon = ROOT / 'assets/brand/apap.ico'
            webview_storage = root / 'desktop-profile' / 'webview2'
            webview_storage.mkdir(parents=True, exist_ok=True)
            trace.event('webview_loop', 'begin')
            webview.start(
                gui='edgechromium',
                debug=args.debug,
                private_mode=bool(args.smoke_test),
                storage_path=str(webview_storage),
                icon=str(icon) if icon.is_file() else None,
            )
            trace.event('webview_loop', 'end')
    except KeyboardInterrupt:
        pass
    finally:
        _cleanup_startup(startup)
        if args.smoke_test and args.smoke_case == 'close-guard':
            stopped = not any(runtime.snapshot().get(key) for key in ('running', 'enabled', 'paused'))
            confirmed = close_guard.confirmed if 'close_guard' in locals() else 0
            stopped_before_close = close_guard.stop_confirmed if 'close_guard' in locals() else False
            forced_cleanup = close_guard.forced_cleanup if 'close_guard' in locals() else True
            smoke.update(engine_stopped=stopped, close_confirmed=confirmed,
                         engine_stopped_before_close=stopped_before_close, forced_cleanup=forced_cleanup)
            smoke['ok'] = bool(smoke['ok'] and stopped and stopped_before_close and confirmed == 1 and not forced_cleanup)
        if args.smoke_result:
            from src.core.file_util import atomic_write_json
            atomic_write_json(args.smoke_result.resolve(), smoke)
    return 0 if not args.smoke_test or smoke['ok'] else 1


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    raise SystemExit(main())
