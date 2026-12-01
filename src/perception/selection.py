"""发现识别试验配置；与导航方案身份分开，导入不加载图像或模型。"""
from __future__ import annotations

MODE_KEY = '发现识别方式'
MODEL_KEY = '发现识别模型'
EXISTING = 'existing'
SHADOW = 'shadow'
EGG_TRIAL = 'eggtrial'
MODES = (EXISTING, SHADOW, EGG_TRIAL)
LABELS = {EXISTING: '现有识别', SHADOW: '同帧对照', EGG_TRIAL: '蛋模型试用'}
POLICY = {
    'version': 'egg-trial-v2-shell-witness', 'backend': 'openvino', 'device': 'CPU',
    'min_score': .80, 'min_margin': .10, 'calibrated': False,
    'max_candidates': 32, 'cadence_seconds': .35, 'max_source_age': .75,
    'min_unique_frames': 2, 'confirmation_window': 3., 'association_radius_px': 12.,
    'max_tracks': 32, 'max_events': 256, 'max_evidence_images': 12,
    'max_job_seconds': .15,
}


def selection(config):
    mode = config.get(MODE_KEY, EXISTING)
    reference = config.get(MODEL_KEY, '')
    if mode not in MODES:
        raise ValueError('未知的发现识别方式')
    if not isinstance(reference, str):
        raise ValueError('发现识别模型必须为本地模型标识')
    return mode, reference
