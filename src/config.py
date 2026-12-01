"""SPECIAL-Kibo-Scan 引擎配置。

引擎启动读取的全部配置：任务注册、OCR、窗口匹配、截图预处理、
模板匹配参数与地图目录。界面全部由 skibo 包负责。
"""

import os

version = "v0.2.1-75.5"

# 左下角 UID 区域（相对坐标），截图进识别管线前打码
_UID_REGION = (0.0859, 0.9778, 0.1297, 0.9981)


def make_bottom_left_black(frame):
    """把左下角 UID 区域涂黑；出现任何异常时原样返回帧。"""
    try:
        if frame.ndim < 3:
            return frame
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = _UID_REGION
        region_w = int((x2 - x1) * width)
        region_h = int((y2 - y1) * height)
        origin_x = int(x1 * width)
        origin_y = height - region_h
        frame[origin_y:height, origin_x:origin_x + region_w] = 0
        return frame
    except Exception:
        return frame


config = {
    "custom_tasks": True,
    "debug": False,
    "config_folder": "configs",
    "screenshot_processor": make_bottom_left_black,
    "wait_until_before_delay": 0,
    "wait_until_check_delay": 0,
    "wait_until_settle_time": 0,
    'ocr': {
        'lib': 'onnxocr',
        'params': {
            'use_openvino': True,
            'use_npu': True,
        }
    },
    'world_map': {
        # 大世界地图定义目录（特殊奇波扫描任务用）
        'map_dir': os.path.join('assets', 'map'),
    },
    "windows": {
        "exe": ["AzurPromilia.exe"],  # 蓝色星原：旅谣 (Azur Promilia)
        "args": ["-start=azurpromilia_launcher"],
        'hwnd_class': 'UnityWndClass',
        "capture_method": ["WGC", "ForegroundBitBlt", "BitBlt", "BitBlt_RenderFull"],
        "check_hdr": False,
        "force_no_hdr": False,
        "require_bg": True,
    },
    "start_timeout": 60,
    "supported_resolution": {
        "ratio": "16:9",
        "min_size": (1920, 1080),
    },
    "screenshots_folder": "screenshots",
    "gui_title": "AzurPromilia-AutoPilot",
    "template_matching": {
        "coco_feature_json": os.path.join("assets", "coco_annotations.json"),
        "default_horizontal_variance": 0.002,
        "default_vertical_variance": 0.002,
        "default_threshold": 0.8,
    },
    "version": version,
    "onetime_tasks": [
        ["src.tasks.onetime.special_kibo_scan_task", "SpecialKiboScanTask"],
    ],
}
