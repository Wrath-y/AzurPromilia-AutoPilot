"""实机前置检查：仅检查本地文件/发行包元数据，不创建引擎、输入或截图。"""
from __future__ import annotations

import json
from importlib import metadata
import os
from pathlib import Path
import platform
import struct
import sys

REQUIRED = {'windows-capture': '2.0.1', 'onnxocr-ppocrv5': '0.0.14', 'openvino': '2026.0.0',
            'pywin32': '311', 'opencv-python': '4.12.0.88', 'numpy': None, 'pynput': None, 'comtypes': None}
MODEL_FILES = ('det/det.onnx', 'rec/rec.onnx', 'ppocrv5_dict.txt')


def default_model_dir():
    explicit = os.environ.get('SKIBO_OCR_MODEL_DIR')
    if explicit:
        return Path(explicit).expanduser().resolve()
    try:
        return Path(metadata.distribution('onnxocr-ppocrv5').locate_file('onnxocr/models/ppocrv5')).resolve()
    except metadata.PackageNotFoundError:
        return None


class MapDownloadRequired(ValueError):
    """地图定义或有效底图尚未就绪；允许进入界面下载，不能构造运行任务。"""


def navigation_image_shape(world, *, load=None):
    """检查真实导航使用的彩色底图；任务就绪后可复用其解码缓存。"""
    try:
        path = world.base_image_path
        if path is None:
            return None
        if load is None:
            from src.image.detection_assets import read_image
            import cv2

            image = read_image(path, cv2.IMREAD_COLOR)
        else:
            image = load(world)
    except (OSError, TypeError, ValueError):
        # 文件也可能在检查路径以后、读图以前被移走。
        return None
    shape = image.shape if image is not None else ()
    return shape if len(shape) == 3 and shape[2] == 3 and min(shape[:2]) > 0 else None


def navigation_map(root):
    """只读选择一张可解码底图；已保存的选择不静默替换为另一张地图。"""
    from src.map.map_data import MapRegistry

    root = Path(root)
    path = root/'configs/SpecialKiboScanTask.json'
    config = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError('任务配置必须是对象')
    registry = MapRegistry(root/'assets/map')
    selected = config.get('地图')
    if selected and selected not in registry:
        raise MapDownloadRequired(f'所选地图“{selected}”的定义或底图未安装；请准备该地图，完成后重启软件。')
    candidates = [registry.get(selected)] if selected else registry.first_run_candidates()
    for world in candidates:
        shape = navigation_image_shape(world)
        if shape is not None:
            return world, shape
        if selected:
            raise MapDownloadRequired(f'所选地图“{world.name}”的底图缺失或无法解码；请下载该地图，完成后重启软件。')
    raise MapDownloadRequired('尚无已安装的有效底图。请在“下载地图”中至少准备一张地图，完成后重启软件；不会自动开始巡航。')


def inspect_setup(root, resources, *, model_dir=None, distribution=metadata.distribution,
                  system=None, python_version=None, bits=None, map_selection=None):
    root, resources = Path(root).resolve(), Path(resources).resolve()
    checks = []
    def add(key, ok, detail):
        checks.append({'key': key, 'ok': bool(ok), 'detail': str(detail)})
    version = python_version or sys.version_info[:2]
    add('python', tuple(version) == (3, 12), f'Python {version[0]}.{version[1]}；要求3.12')
    add('windows_x64', (system or platform.system()) == 'Windows' and (bits or struct.calcsize('P') * 8) == 64,
        '要求Windows x64；本检查不连接游戏')
    add('data_root', root.is_dir(), root)
    add('frontend', (resources/'frontend/dist/index.html').is_file(), resources/'frontend/dist')
    versions = {}
    for name, expected in REQUIRED.items():
        try:
            installed = distribution(name).version
            versions[name] = installed
            add('package:'+name, expected is None or installed == expected, f'{installed}；锁定{expected or "已安装"}')
        except metadata.PackageNotFoundError:
            add('package:'+name, False, '未安装；请使用锁定运行环境')
    models = Path(model_dir).expanduser().resolve() if model_dir else default_model_dir()
    for relative in MODEL_FILES:
        path = models/relative if models else None
        add('model:'+relative, path is not None and path.is_file() and path.stat().st_size > 0,
            path or '没有可用本地模型目录')
    config = {}
    path = root/'configs/SpecialKiboScanTask.json'
    try:
        if path.is_file():
            config = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(config, dict):raise ValueError('任务配置必须是对象')
        add('task_config', True, '已读取任务配置' if config else '首次启动，进入界面后直接选择地图和航线')
        selected, shape = map_selection if map_selection is not None else navigation_map(root)
        add('selected_map', True, selected.name)
        add('map_image', True, f'{selected.base_image_path}；已解码{shape[1]}×{shape[0]}')
    except MapDownloadRequired as exc:
        add('selected_map', False, exc)
        add('map_image', False, exc)
    except Exception as exc:
        add('selected_map', False, f'{type(exc).__name__}: {exc}')
    try:
        assets = root/'assets'
        annotation = json.loads((assets/'coco_annotations.json').read_text(encoding='utf-8-sig'))
        images = annotation.get('images', [])
        missing = []
        for image in images:
            path = (assets/str(image.get('file_name', ''))).resolve()
            if not path.is_relative_to(assets.resolve()) or not path.is_file():missing.append(image.get('id'))
        add('templates', bool(images) and bool(annotation.get('annotations')) and not missing,
            f'{len(images)}张本地模板图，缺失/越界{len(missing)}张')
    except Exception as exc:
        add('templates', False, f'模板标注不可用：{exc}')
    # 模块相对读取的程序资产随程序打包（arrow.py/bigmap_marker.py/
    # minimap_special_icon.py）；缺失只会在起飞后崩溃，预检必须提前拦住。
    program_assets = ('arrow_sprite_bgr.png', 'arrow_sprite_alpha.png',
                      'egg_icon_rgba.png', 'special_kibo_core8_source.png',
                      'bigmap_arrow_south.png', 'bigmap_arrow_south_mask.png')
    missing = [name for name in program_assets
               if not (resources / 'assets/map' / name).is_file()]
    add('program_assets', not missing,
        '程序识别资产齐全（箭头精灵/蛋图标/南方箭头参考）' if not missing
        else '程序识别资产缺失：' + '、'.join(missing) + '；请重新解压完整安装包')
    from src.image.detection_assets import inspect_detection_assets
    checks.extend(inspect_detection_assets(root))
    return {'schema': 1, 'offline_prerequisites_ok': all(row['ok'] for row in checks),
            'no_game_io': True, 'data_root': str(root), 'model_dir': str(models) if models else None,
            'versions': versions, 'checks': checks, 'manual_checks': [
                '管理员环境与游戏窗口身份/分辨率由实测确认', '截图/OCR/定位内容正确性未由文件检查证明',
                '先单条短航线验证暂停/停止，再扩大范围；不会自动启动任务'],
            'commercial_status': 'unapproved'}


def ocr_smoke(root, model_dir=None, *, factory=None):
    """仅合成空白图推理；不创建EngineRuntime或读取屏幕。"""
    import numpy as np
    from src.core.ocr import OCREngine
    engine = (factory or OCREngine)(assets_dir=str(Path(root)/'assets'), model_dir=model_dir)
    if not engine.initialize():
        return {'ok': False, 'scope': 'synthetic_blank_only', 'status': engine.status}
    result = engine.ocr(np.full((96, 320, 3), 255, dtype=np.uint8))
    status = engine.status
    return {'ok': status.get('last_call') in ('ok', 'empty'), 'scope': 'synthetic_blank_only',
            'boxes': len(result), 'status': status, 'no_game_io': True}



def task_setup_smoke(root):
    """只构造无通道扫描任务，不创建EngineRuntime、不初始化输入或截图。"""
    world, _shape = navigation_map(root)
    from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
    task = SpecialKiboScanTask(data_root=Path(root), ui_icons=False, navigation_map_name=world.name)
    # 不运行after_init/load_config，避免只读自检触发旧配置迁移写盘。
    task.validate_detection_assets()
    from src.image.actual_special_kibo import ActualSpecialKiboDetector
    from src.image.bigmap_marker import _compact_bank, _mask_key
    icon = ActualSpecialKiboDetector(Path(root)/'assets/map/special_kibo_core8_source.png')
    arrow = _compact_bank((1.0,), 30, _mask_key(Path(root)/'assets/map/bigmap_arrow_south_mask.png'))
    # 调用巡航真正使用的底图函数，不再只凭文件存在判断导航资源可用。
    maps = []
    base = task._patrol_load_base_image(world)
    if base is None:
        raise ValueError('导航底图无法解码：' + world.name)
    maps.append({'name': world.name, 'shape': list(base.shape)})
    del base
    channels = any(value is not None for value in (task._capture, task._interaction, task._ocr_engine))
    return {'ok': bool(maps) and not channels and task.icon is None, 'no_game_io': not channels,
            'scope': 'task_construction_templates_and_navigation_map_decode', 'task': task.name,
            'navigation_maps': maps,
            'special_icon_shape': list(icon.template.shape) if icon.template is not None else None,
            'special_icon_detector': icon.status, 'arrow_templates': len(arrow),
            'note': '未运行run、未创建TaskRunner、未初始化游戏通道'}
