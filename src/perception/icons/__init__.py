"""独立 CPU 图标候选基线；导入时不加载旧探测器、素材或运行时服务。"""
from .baseline import (
    BASELINE_VERSION,
    MANIFEST_SCHEMA,
    SCORE_TYPE,
    IconTemplate,
    LegacyIconBaseline,
    MatchCalibration,
    TemplateSpec,
    load_template,
    match_candidates,
    resize_template,
)
from .masks import MaskBuildError, MaskPolicy, ShellMasks, derive_shell_masks
from .temporal import TemporalConfirmer, TemporalPolicy

__all__ = [
    "BASELINE_VERSION", "MANIFEST_SCHEMA", "SCORE_TYPE", "IconTemplate", "TemplateSpec",
    "LegacyIconBaseline", "MatchCalibration", "load_template", "match_candidates",
    "resize_template", "MaskBuildError", "MaskPolicy", "ShellMasks", "derive_shell_masks",
    "TemporalConfirmer", "TemporalPolicy",
]
