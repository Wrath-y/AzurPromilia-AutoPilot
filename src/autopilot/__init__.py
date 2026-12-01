"""方案 A（DEFAULT-SIFT）：箭头朝向 + 小地图定位 + 转镜头导航。

旧版方案 C 使用 ``src/map/camera_patrol.py`` / ``camera_navigation.py``。
感知/估计/决策层只依赖 numpy/cv2，可脱离游戏单独测试。
方案 B 的 LoFTR 后端保留为尚未实现的选项。
"""

SCHEME_CONFIG_KEY = "镜头导航方案"
TWO_STAGE_CONFIG_KEY = "B大角两阶段转向"
RECOVERY_CONFIG_KEY = "B预测偏航恢复"
CAMERA_COURSE_CONFIG_KEY = "B实测航迹镜头纠正"
PIVOT_TAP_SCALE_CONFIG_KEY = "B转身点按时长倍率"

# 持久值也是历史报告标识，绝不可按新显示名称交换或覆盖。
SCHEME_A = "现行方案 A（稳定）"
SCHEME_B = "全新方案 B Autopilot（实验）"
SCHEME_C = "方案 C Autopilot+LoFTR（需 NVIDIA CUDA，预留）"
SCHEME_AA = "方案 AA Autopilot（及时领取实验）"
SCHEME_DEFAULT = SCHEME_B
SCHEME_RESERVED = SCHEME_C
SCHEME_LEGACY = SCHEME_A
SCHEME_OPTIONS = (SCHEME_DEFAULT, SCHEME_AA, SCHEME_RESERVED, SCHEME_LEGACY)
SCHEME_LABELS = {
    SCHEME_DEFAULT: "基准导航",
    SCHEME_AA: "推荐导航",
    SCHEME_RESERVED: "预留导航",
    SCHEME_LEGACY: "已停用导航",
}
SCHEME_LETTERS = {SCHEME_DEFAULT: "A", SCHEME_AA: "AA", SCHEME_RESERVED: "B", SCHEME_LEGACY: "C"}
SCHEME_IDS = {SCHEME_DEFAULT: "autopilot_sift", SCHEME_AA: "autopilot_aa",
              SCHEME_RESERVED: "autopilot_loftr", SCHEME_LEGACY: "legacy"}
SCHEME_LABEL_VERSION = 2
LEGACY_SCHEME_CONFIG_KEY = "启用旧版方案C"
MAP_EXPLORATION_CONFIG_KEY = "地图探索偏好"
MINIMAP_MASK_CONFIG_KEY = "小地图图标遮挡掩膜"
HUD_CONFIG_KEY = "游戏内巡航HUD"
BACKGROUND_CONFIG_KEY = "后台运行（实验）"
CONFIG_LABELS = {
    "A大角快速转向": "旧导航大角快速转向",
    "A跟随宽容恢复": "旧导航跟随宽容恢复",
    TWO_STAGE_CONFIG_KEY: "大角两阶段转向",
    RECOVERY_CONFIG_KEY: "预测偏航恢复",
    CAMERA_COURSE_CONFIG_KEY: "实测航迹镜头纠正",
    PIVOT_TAP_SCALE_CONFIG_KEY: "转身点按时长倍率",
    SCHEME_CONFIG_KEY: "导航方式",
    LEGACY_SCHEME_CONFIG_KEY: "旧导航兼容开关（已停用）",
    HUD_CONFIG_KEY: "游戏内巡航HUD",
}


def scheme_id(raw):
    """跨显示版本稳定的算法身份；不改变历史 raw 值。"""
    return SCHEME_IDS.get(raw, "unknown") if isinstance(raw, str) else "unknown"


def scheme_letter(raw):
    return SCHEME_LETTERS.get(raw, "未知") if isinstance(raw, str) else "未知"


def scheme_label(raw):
    """只投影显示，调用方仍须保存和比较 raw 值。"""
    return SCHEME_LABELS.get(raw, "未知导航") if isinstance(raw, str) else "未知导航"


def config_label(key):
    return CONFIG_LABELS.get(key, key.lstrip("_"))


__all__ = [
    "SCHEME_A", "SCHEME_B", "SCHEME_C", "SCHEME_AA", "SCHEME_DEFAULT", "SCHEME_RESERVED", "SCHEME_LEGACY",
    "SCHEME_CONFIG_KEY", "SCHEME_OPTIONS", "SCHEME_LABELS", "SCHEME_IDS", "scheme_id", "scheme_label",
    "SCHEME_LETTERS", "SCHEME_LABEL_VERSION", "scheme_letter",
    "LEGACY_SCHEME_CONFIG_KEY", "MAP_EXPLORATION_CONFIG_KEY", "MINIMAP_MASK_CONFIG_KEY",
    "HUD_CONFIG_KEY", "BACKGROUND_CONFIG_KEY", "CONFIG_LABELS", "config_label",
    "TWO_STAGE_CONFIG_KEY", "RECOVERY_CONFIG_KEY", "CAMERA_COURSE_CONFIG_KEY", "PIVOT_TAP_SCALE_CONFIG_KEY",
]
