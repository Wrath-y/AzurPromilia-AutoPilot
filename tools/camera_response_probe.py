"""独立单轮响应采样：默认纯 Mock。实机需人工起飞、--real 和精确输入 REAL。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.map.camera_response_probe import (ProbeConfig, ProbeStopped, analyze_response, plain,
                                           run_probe, simulate, summarize_responses)


def prepared_root(path):
    """只接受 prepare_camera_test 已生成的隔离副本；不复制、不更新配置。"""
    root = Path(path).resolve()
    manifest = json.loads((root/'准备说明.json').read_text(encoding='utf-8-sig'))
    source = Path(manifest['source']).resolve()
    if (root == ROOT/'out' or not root.is_relative_to(ROOT/'out')
            or Path(manifest['output']).resolve() != root
            or manifest.get('scope') != '新建隔离短实测目录；未运行游戏输入'
            or root.is_relative_to(source) or source.is_relative_to(root)):
        raise ValueError('data-root 必须是 prepare_camera_test 创建且与来源隔离的 out 子目录')
    # 拒绝链接/联接目录，防止写回来源或从来源偷偷加载资源。
    for item in (Path(path).absolute(), *root.parents, *root.rglob('*')):
        if item.is_symlink() or getattr(item, 'is_junction', lambda: False)():
            raise ValueError('隔离目录不能含符号链接或目录联接')
    for name in ('assets', 'local-ocr', 'configs'):
        if not (root/name).is_dir():
            raise ValueError(f'隔离资源目录缺失：{name}')
    return root


def output_path(path, data_root=None):
    target = Path(path).absolute()
    if target.exists() or target.is_symlink() or not target.parent.is_dir():
        raise ValueError('output 须为已有父目录下尚不存在的新 run；拒绝覆盖')
    if any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)() for p in target.parents):
        raise ValueError('output 不能经由链接或联接目录')
    target = target.resolve()
    if data_root is not None and (target.parent != data_root or not target.name.startswith('response-')):
        raise ValueError('实机 output 须为 data-root 直属的新 response-* 目录')
    if target.is_relative_to(ROOT) and not target.is_relative_to(ROOT/'out'):
        raise ValueError('项目内输出只接受 out 下的新目录，不能写用户数据目录')
    if any(p.name in ('configs', 'logs', 'cache', 'checkpoints', 'special_kibo_outputs') for p in target.parents):
        raise ValueError('output 不能写用户运行数据目录')
    return target


def save_run(target, report, frames):
    target = output_path(target)
    target.mkdir(exist_ok=False)
    for index, image in frames:
        # 原始无损 BGR 数组；只在 flight 和 TaskRunner 释放后写盘。
        import numpy as np
        name = f'frame-{index:03d}.npy'
        with (target/name).open('xb') as stream:
            np.save(stream, image, allow_pickle=False)
        report['observations'][index]['image'] = name
    with (target/'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


def run_real(config, data_root):
    """仅由手动 REAL 分支调用；不创建 EngineRuntime/UI/生产巡航。"""
    result = dict(simulation=False, automatic_calibration=False, case=config.case,
                  stop_reason='setup_failed', observations=[], forward_receipts=[], pulses=[], events=[])
    frames, runner, flight = [], None, None
    try:
        from skibo.desktop import is_admin
        if not is_admin():
            raise ProbeStopped('请用户自行在管理员 PowerShell 运行；本工具不自动提权')
        from src.core.task_engine import TaskRunner
        from src.core.ocr import OCREngine
        from src.core.template_matcher import TemplateMatcher
        from src.data.main_hud import MAIN_HUD_FEATURE
        from src.image.character_heading import CharacterHeadingReader
        from src.image.flight_pixel_detector import detect_flight_pixels
        from src.image.world_frame_guard import check_world_hud, world_frame_allowed
        from src.interaction.flight import FlightController, game_input_allowed
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask

        def retain(report, images):
            nonlocal result, frames
            result, frames = report, images

        class ResponseProbeTask(SpecialKiboScanTask):
            def _config_path(self):
                return str(data_root/'configs'/'SpecialKiboScanTask.json')

            def _wait_if_paused(self):
                if not game_input_allowed(self) or self.paused or self.exit_event.is_set():
                    raise ProbeStopped('foreground_or_cancelled')

            def run(self):
                run_probe(config, flight, observe, time, sleep=time.sleep, storage=retain)

        ocr = OCREngine(assets_dir=str(data_root/'assets'), model_dir=data_root/'local-ocr')
        if not ocr.initialize():
            raise ProbeStopped('OCR 未就绪：'+str(ocr.status))
        matcher = TemplateMatcher(str(data_root/'assets'))
        reader = CharacterHeadingReader(data_root)
        task = ResponseProbeTask(data_root=data_root, ui_icons=False, ocr_engine=ocr, template_matcher=matcher)
        task.config.auto_save = False  # 无需生产 after_init 的配置迁移/写回。
        hud_template, hud_bbox = matcher.get_template(task.get_feature_by_resolution(MAIN_HUD_FEATURE))
        if reader.minimap is None or hud_template is None:
            raise ProbeStopped('缺少 legacy 角色素材或世界画面模板')
        runner, flight = TaskRunner(task), FlightController(task)

        def observe():
            task._wait_if_paused()  # 只检查前台/取消；绝不抢前台或等待恢复。
            image = task.next_frame()
            metadata = task.metadata_for_frame(image)
            if image is None or metadata is None or image.shape != (1080, 1920, 3):
                raise ProbeStopped('没有带原始时间的1920x1080世界帧')
            tick = time.perf_counter()
            screen = task._classify_screen(image, force=True)
            screen_done = time.perf_counter()
            score = task._world_hud_score(image)
            structure = check_world_hud(image, hud_template, hud_bbox)
            template_done = time.perf_counter()
            role = reader.read(image, source='minimap_arrow').to_dict()
            role_done = time.perf_counter()
            airborne = detect_flight_pixels(image).status == 'airborne'
            return dict(sequence=metadata.sequence, captured_at=metadata.timestamp,
                        processed_at=time.perf_counter(), image=image, role=role,
                        recognition_seconds=dict(screen=screen_done-tick, template=template_done-screen_done,
                                                 role=role_done-template_done),
                        foreground=game_input_allowed(task), cancelled=task.exit_event.is_set() or task.paused,
                        world=world_frame_allowed(screen.kind, screen.source, ocr.status['last_call'], score, structure),
                        airborne=airborne, world_template_score=score,
                        world_evidence=dict(screen_kind=screen.kind, screen_source=screen.source,
                            ocr_last_call=ocr.status['last_call'], white_template_score=score,
                            structure=structure.to_dict()),
                        position=dict(status='unavailable', reason='未建立定位锚点；原帧供离线分析'))

        print('资源就绪。请切回已人工起飞的游戏并保持开阔；5秒后仅检查一次，不自动聚焦。', flush=True)
        for remaining in range(5, 0, -1):
            print(f'{remaining} 秒', flush=True)
            time.sleep(1)
        limit = time.perf_counter()+config.wall_seconds
        if not runner.start():
            raise ProbeStopped('TaskRunner 拒绝启动')
        while runner.thread.is_alive():
            runner.thread.join(.05)
            if time.perf_counter() >= limit and runner.thread.is_alive():
                raise ProbeStopped('wall_deadline')
    except (Exception, KeyboardInterrupt) as exc:
        result['stop_reason'] = 'cancelled' if isinstance(exc, KeyboardInterrupt) else f'{type(exc).__name__}: {exc}'
    finally:
        cleanup = {}
        if flight is not None:
            for name in ('release_all', 'close'):
                try:
                    cleanup[name] = getattr(flight, name)() is True
                except Exception as exc:
                    cleanup[name] = str(exc)
        if runner is not None:
            cleanup['task_runner_stopped'] = runner.stop(timeout=.5)
            cleanup['task_runner_error'] = runner.cleanup_error
        if flight is not None and not result['forward_receipts']:
            forward = plain(flight.forward_authorization_snapshot())
            if forward is not None:
                result['forward_receipts'] = [forward]
            result['yaw_dispatch'] = plain(getattr(flight, 'last_yaw_dispatch', None))
        result['task_cleanup'] = cleanup
        if cleanup.get('task_runner_stopped') is False:
            # 阻塞端口未返回时只导出主线程失败回执；后台关闭后也不能继续输入。
            return dict(simulation=False, automatic_calibration=False, case=config.case, incomplete=True,
                        stop_reason='cleanup_pending: '+result['stop_reason'], task_cleanup=dict(cleanup),
                        forward_receipts=[plain(flight.forward_authorization_snapshot())], observations=[],
                        yaw_dispatch=plain(getattr(flight, 'last_yaw_dispatch', None))), []
    return result, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('coast', 'brake', 'yaw'), help='一次只选一个动作轮')
    parser.add_argument('--analyze', nargs='+', type=Path, help='只读复评报告文件或response目录，不启动采样')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--simulate', action='store_true', help='默认：纯Mock，不加载OCR/引擎')
    modes.add_argument('--real', action='store_true', help='手动确认REAL后真实单轮；须提前人工起飞')
    parser.add_argument('--data-root', type=Path, help='prepare_camera_test 创建的隔离副本（实机必需）')
    parser.add_argument('--output', type=Path, help='新run目录；模拟缺省只打印，实机缺省response-UUID')
    parser.add_argument('--w-seconds', type=float, help='独立绝对W授权，最多2秒；yaw默认2，其余1.6')
    parser.add_argument('--observe-seconds', type=float, default=6., help='W释放后的观察窗，最多6秒')
    parser.add_argument('--yaw-degrees', type=float, default=30., help='单次请求幅度，建议30/60；非实测角色角')
    parser.add_argument('--direction', choices=('left', 'right'), help='显式左右方向；与正的yaw-degrees配合')
    parser.add_argument('--pixels-per-degree', type=float, default=15., help='显式像素换算先验，非已标定值')
    args = parser.parse_args(argv)
    try:
        if args.analyze:
            if args.real or args.case or args.output or args.data_root or args.simulate:
                parser.error('--analyze 只读模式不能与采样/输出参数混用')
            reports = []
            for path in args.analyze:
                path = path/'report.json' if path.is_dir() else path
                reports.append((str(path.resolve()), json.loads(path.read_text(encoding='utf-8-sig'))))
            print(json.dumps(summarize_responses(reports), ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.case is None:
            parser.error('请选择 --case 或 --analyze')
        if args.direction and args.yaw_degrees <= 0:
            parser.error('--direction 需配合正的 --yaw-degrees 幅度')
        yaw = args.yaw_degrees * (-1 if args.direction == 'right' else 1)
        duration = args.w_seconds if args.w_seconds is not None else (2. if args.case == 'yaw' else 1.6)
        config = ProbeConfig(args.case, duration, args.observe_seconds, yaw,
                             args.pixels_per_degree, simulation=not args.real)
        if args.real and args.data_root is None:
            parser.error('--real 必须提供隔离 --data-root')
        data = prepared_root(args.data_root) if args.data_root is not None else None
        target = args.output or (data/('response-'+uuid4().hex) if args.real else None)
        target = output_path(target, data if args.real else None) if target is not None else None
        if args.real:
            if input('请先人工起飞到开阔处。此命令只做一个case；输入 REAL 确认，初始化后倒计时5秒：') != 'REAL':
                return 2
            report, frames = run_real(config, data)
        else:
            report, frames = simulate(config), []
        report['measurement'] = analyze_response(report)
        report['execution_status'] = report['measurement']['execution_status']
        report['measurement_status'] = report['measurement']['measurement_status']
        if target is not None:
            save_run(target, report, frames)
        print(json.dumps(dict(simulation=report['simulation'], case=report['case'],
                              execution_status=report['execution_status'],
                              measurement_status=report['measurement_status'],
                              measurement=report['measurement'],
                              stop_reason=report['stop_reason'], automatic_calibration=False,
                              output=str(target) if target else None, report=report if target is None else None),
                         ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report['stop_reason'] == 'completed' else 1
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    except (EOFError, KeyboardInterrupt):
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
