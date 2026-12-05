"""特殊奇波全图扫描（一次性任务）。

手动起飞后接管飞行：按蛇形（或螺旋）航线覆盖整张地图，逐帧从小地图检测
特殊奇波图标 → 换算世界坐标 → 去重记录，结束时输出坐标清单（JSON）与
底图标注（PNG）。

状态机（跨 ``run_interruptible`` 调用保持；一次性任务单次 ``run()`` 跑完）::

    TAKEOFF_WAIT ──确认飞行中──> REGISTERING ──配准成功──> SCANNING
        ^                            │                        │
        │                            └─配准失败─重试/放弃       │ 航点走完
        │                                                     ↓
    FINISHED <── 输出清单/标注图 ── FINISHING <────────────────┘

关键决策与降级
--------------
* **配准失败**：连续 N 帧配准置信度低于阈值 → 停止前进、原地重试；
  超过重试上限则终止任务（不盲飞，避免把记录打上错误坐标）。
* **朝向不可得**：立即释放前进键；禁止用盲飞反推朝向。
* **默认诊断，WASD 独立入口**：全图玩家标记检测器未验证时拒绝校准与移动；
  固定镜头短脉冲后必须重新测量，不使用旧的朝向导航路径。
* **图标出现在雷达边缘**：发现和消失带滞回，外圈只记录感知；特殊奇波与蛋
  均需图标进入 45m 内且同帧玩家位置可信，才生成坐标锚。

素材占位声明
------------
小地图 ROI/半径、奇波图标模板与 HSV、底图均为占位（素材待提供），
校准清单见 :mod:`src.image.minimap_locator`。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from functools import wraps
from datetime import datetime, timezone
import math
import os
import time
import threading
from pathlib import Path
from uuid import uuid4

from src.map.daily_patrol import (DailyPatrolStore, PatrolError, load_patrol_point_asset,
                                  load_patrol_points, map_identity,
                                  plan_short_patrol, segment_allowed, SCAN_RADIUS_METERS)
from src.core.config_migration import _NO_MIGRATION, _NO_MIGRATION as _NO_MIGRATION_SENTINEL
from src.interaction.mouse import click_down, click_up
from src.map.geometry import Point
from src.map.localization_quality import minimap_localization_quality
from src.map.camera_steering import CameraSteeringController
from src.map.wasd_navigation import (
    Context, Measurement, NavigationError, CruiseTestController, SmoothAltitudeInterrupted,
)

import cv2
import numpy as np
import win32gui

from src.core.base_game_task import BaseGameTask
from src.core.capture import ScreenCapture, normalize_capture_backend
from src.image.minimap_local import minimap_motion_sample, minimap_terrain_unchanged
from src.map.patrol_motion import fast_bigmap, arrival_heading, TPObservationStore, MotionLearning
from src.tasks.screen_state import (ADVENTURE_MAP, ADVENTURE_TITLES, ScreenClassifier,
                                    WORLD_MAP, name_matches, read_adventure_identity, read_texts,
                                    unique_ground_landmarks, BOTTOM_RIGHT, MIDDLE)
from src.image.bigmap_marker import BigMapMarkerDetector
from src.image.detection_assets import write_image
from src.interaction.flight import TAKEOFF_DOUBLE_PRESS, TAKEOFF_HOLD, FlightController, \
    CardinalPulse, game_input_allowed
from src.map.map_data import MapDataError, MapRegistry
from src.map.bigmap_registrar import BigMapRegistrar
from src.map.planner import PlanError, plan_cruise
from src.map.patrol_routes import LANDING_SECONDS_MAX, consume_departure, effective_altitude_mode, plan_authored_departure
from src.map.patrol_recovery import (Candidate, POLICY_KEY, POLICY_LABELS, Policy, RouteExecutionFailure,
                                     policy_for)
from src.autopilot import (BACKGROUND_CONFIG_KEY, CAMERA_COURSE_CONFIG_KEY, HUD_CONFIG_KEY,
                           LEGACY_SCHEME_CONFIG_KEY, MAP_EXPLORATION_CONFIG_KEY, PIVOT_TAP_SCALE_CONFIG_KEY,
                           RECOVERY_CONFIG_KEY, SCHEME_A, SCHEME_AA, SCHEME_DEFAULT, SCHEME_LEGACY, SCHEME_RESERVED,
                           SCHEME_CONFIG_KEY, SCHEME_LABELS, SCHEME_OPTIONS, TWO_STAGE_CONFIG_KEY,
                           MINIMAP_MASK_CONFIG_KEY, SCHEME_LABEL_VERSION, scheme_id,
                           config_label, scheme_label)
from src import experiment_registry
from src.perception.selection import (MODE_KEY as PERCEPTION_MODE_KEY, MODEL_KEY as PERCEPTION_MODEL_KEY,
                                      EXISTING as PERCEPTION_EXISTING, MODES as PERCEPTION_MODES,
                                      LABELS as PERCEPTION_LABELS)

# ── 状态 ──────────────────────────────────────────────────

#: 输出目录（仓库根下），坐标清单与标注图写在这里
OUTPUT_DIR = "special_kibo_outputs"
PROJECT_ROOT = Path(__file__).resolve().parents[3]

def _migrate_trusted_score(config, key):
    """灰度 NCC 时代的 0.975 在梯度域中会让全部定位被判低分（实测 0.53-0.71）。"""
    v = config.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0.9:
        return 0.35
    return _NO_MIGRATION_SENTINEL


def _migrate_watch_score(config, key):
    v = config.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0.9:
        return 0.25
    return _NO_MIGRATION_SENTINEL

# 用户 2026-10-02 框选的大地图 UI 矩形（1920x1080 坐标，从框选图实测提取）
# 加屏幕四周 30px：投影点落在这些区域内时点击会误触 UI。
MAP_UI_RECTS_1080P = (
    (0, 0, 1920, 130),       # 顶部通栏屏蔽区（大地图名称与顶部栏，防止起滑或点击误触）
    (27, 28, 386, 86),       # 左上菜单区
    (47, 136, 335, 203),     # 左上第二行按钮
    (1520, 18, 1915, 270),   # 右上按钮组 + 汐变圜影 0层 入口区
    (1784, 573, 1902, 862),  # 右侧边栏（含筛选文本，向左扩展 20px 防误触）
    (72, 820, 165, 934),     # 左下角图标
    (1310, 860, 1915, 1075), # 右下按钮 + 探索度 lv6 向左延伸约 400px 弹窗区
    (601, 984, 1317, 1052),  # 底部信息条
)
MAP_CLICK_EDGE_MARGIN_PX = 30
#: UI 矩形四周的安全缓冲带（像素）：投影落进缓冲带不当"可点击"处理。
MAP_UI_CLEARANCE_PX = 60
#: 拖图起点候选（1080p 客户端坐标）：默认屏幕中心 + 备用中部安全点
#: （均不在 MAP_UI_RECTS_1080P 上、避开四周 30px）。起点恰落在地图可点
#: 按钮上时按下拖动会被 UI 吞掉，失败重试按序轮换备用起点。
MAP_DRAG_START_CANDIDATES_1080P = (
    (960, 540),
    (700, 400),
    (1200, 650),
    (700, 650),
    (1200, 400),
)


def _without_patrol_hud(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        config = getattr(self, 'config', {})
        if config.get(HUD_CONFIG_KEY, False) is not True:
            return method(self, *args, **kwargs)
        from skibo.patrol_hud import suspend_for_input
        with suspend_for_input(self.get_game_hwnd()):
            return method(self, *args, **kwargs)
    return run


def _map_clickable(x, y):
    """1920x1080 投影像素是否落在可安全点击的大地图区域。"""
    if not (MAP_CLICK_EDGE_MARGIN_PX <= x <= 1920-MAP_CLICK_EDGE_MARGIN_PX
            and MAP_CLICK_EDGE_MARGIN_PX <= y <= 1080-MAP_CLICK_EDGE_MARGIN_PX):
        return False
    return not any(x0 <= x <= x1 and y0 <= y <= y1
                   for x0, y0, x1, y1 in MAP_UI_RECTS_1080P)


def _map_drag_start_ok(x, y):
    """拖动起点可用性：与点击安全（_map_clickable 另有 60px 缓冲带）不同，
    拖动起点的要求是"按下即拖"——不得落在任何 UI 矩形上（否则手势被 UI
    吞掉），另保持四周 30px 边距。"""
    if not (MAP_CLICK_EDGE_MARGIN_PX <= x <= 1920-MAP_CLICK_EDGE_MARGIN_PX
            and MAP_CLICK_EDGE_MARGIN_PX <= y <= 1080-MAP_CLICK_EDGE_MARGIN_PX):
        return False
    return not any(x0 <= x <= x1 and y0 <= y <= y1
                   for x0, y0, x1, y1 in MAP_UI_RECTS_1080P)


#: 弗利斯城·星脉节点（route 203 起点）的世界坐标判定键：felis.json 中 4 个
#: 同名"星脉节点"(-554.7,2033.8 / -1177.1,694.5 / -1646.2,-938.1 / 159.9,-1671.2)
#: 只有这一个在大地图选中后会弹出多选项列表，需先补点选"弗利斯城"再点传送。
#: 按坐标精确匹配（±2 世界单位）而非屏幕文字，避免误伤 202/206/207 星脉航线。
FELIS_CITY_TP_WORLD_XY = (-1177.1, 694.5)
FELIS_CITY_TP_MATCH_UNITS = 2.0
#: 选中该节点后、传送按钮出现前需补点的选项坐标（1080p 客户端坐标，
#: _patrol_map_input 即客户端坐标系）。
FELIS_CITY_SELECT_PIXEL_1080P = (1285, 570)
MAP_NAME_TO_ADVENTURE_MAP = {
    "felis": "弗利斯城邦",
    "弗利斯": "弗利斯城邦",
    "弗利斯城邦": "弗利斯城邦",
    "sprout_valley": "新芽山谷",
    "新芽山谷": "新芽山谷",
}


#: 点世界地图按钮/区域后等切图动画的时长；期间读不出层级不按 M、不重新导航。
MAP_SWITCH_SETTLE_SECONDS = 3.0

#: 旧版“奇波点位巡航”站点规划没有航线升降数据，起飞后沿用固定爬升。
STATION_PLAN_ASCENT_SECONDS = 7.0

#: 航点“落地等待(秒)”上限，与航线校验同一常量。

# 校准策略选项值（default_config 与 config_type 必须引用同一组常量）。
#: 默认：小地图连续定位 + 低分连击/间隔触发大地图绝对锚点。
CALIBRATION_STRATEGY_HYBRID = "大地图+小地图"
#: 旧行为等价：仅按 _特殊巡航校准间隔秒 开大地图校准，中途不用小地图。
CALIBRATION_STRATEGY_BIGMAP_ONLY = "仅大地图"
#: 纯小地图：中途绝不打开大地图；低分连击超限直接停机（无大地图回退）。
CALIBRATION_STRATEGY_MINIMAP_ONLY = "仅小地图"
CALIBRATION_STRATEGY_OPTIONS = (CALIBRATION_STRATEGY_HYBRID, CALIBRATION_STRATEGY_BIGMAP_ONLY,
                                CALIBRATION_STRATEGY_MINIMAP_ONLY)
#: 旧值 → 新值映射（config_value_migrations 使用）。
CALIBRATION_STRATEGY_VALUE_MIGRATIONS = {
    "定期开大地图": CALIBRATION_STRATEGY_BIGMAP_ONLY,
    "仅关键点": CALIBRATION_STRATEGY_BIGMAP_ONLY,
}

PATROL_CONTROL_FIXED = "固定镜头 WASD"
PATROL_CONTROL_CAMERA = "转镜头 + W（实验）"
PATROL_CONTROL_OPTIONS = (PATROL_CONTROL_CAMERA, PATROL_CONTROL_FIXED)

#: 小地图可信分数（含）以上：位置直接可用（实测 0.975+ 误差中位数 ~3 米）。
MINIMAP_TRUSTED_SCORE_DEFAULT = 0.35
#: 小地图警戒分数：[警戒, 可信) 区间只作粗略游标推进，并按半票计入低分连击；
#: 低于警戒分数整票计入低分连击（实测 0.96 以下大多偏差 >100 米）。
MINIMAP_WATCH_SCORE_DEFAULT = 0.25
#: 低分连击达到该次数（0.35s 节奏 ≈ 10.5 秒盲推冗余）后：仅小地图模式停机；
#: 混合模式打开大地图。识别失败 ≠ 卡住——角色在飞时位置估计照常前进，
#: 只有位置真停滞（卡住判定）才会触发脱困/重锚/传送恢复链。
MINIMAP_LOW_STREAK_DEFAULT = 30
#: 混合模式下两次大地图绝对锚点之间的实际按键移动秒数（默认 60，钳 30-120）。
BIG_MAP_FIX_INTERVAL_DEFAULT = 60.0
#: 「必须到达」航点：到位半径（地图单位，默认 26 ≈ 8 米，钳 [8, 60]）。
#: 实机 201：3.7 米+必须实测远小于定位能力，勾选点原地打转（用户实测）；
#: 8 米配合"实测或可信小地图"双证据可稳定收敛，仍比普通航点 12 米更严。
#: 普通航点使用独立到达半径；must_reach 航点（用户为绕山/绕楼/绕
#: 地图边缘设置的绕行顶点）必须把融合位姿送进该紧半径才算到达，避免
#: 扫描圈切角撞上山体等碰撞体。
MUST_REACH_RADIUS_UNITS_DEFAULT = 26.
#: 普通航点到达半径（米）。用户实测 8m 手感良好、仅勾选"精确到达"的航点
#: 打转；12m = 在用户认可的手感上留定位抖动余量，逼近预算仅作兜底。
WAYPOINT_ARRIVAL_RADIUS_M = 12.0
#: 逼近预算耗尽后的宽限倍数：20s/30 段内没进主半径，按 2× 半径（24m）收点。
WAYPOINT_RELAXED_SCALE = 2.0
WAYPOINT_APPROACH_SECONDS = 20.0
WAYPOINT_APPROACH_SEGMENTS = 30
#: must-reach 精确逼近的微步上限（与旧 final-approach 相同的 8 步上限；
#: 起步坡道下每步 ~0.07×速度，一轮覆盖有限，故另有接敌带与两轮裁决）。
MUST_REACH_MAX_MICRO_STEPS = 8
#: must-reach 逼近的接敌带：紧半径之外再乘的裕量倍数。主转向（扫描圈直通）
#: 先把融合位姿送进 紧半径×接敌带；进入接敌带后才切微步精确收敛——8 个
#: 0.35s 微步按起步坡道只能覆盖 ~0.5×速度×8 的距离，从远处直接微步必然
#: 「不可达」，那是接敌语义错误而非航点真不可达。
MUST_REACH_ENGAGE_SCALE = 3.0


def migrate_calibration_strategy_value(config, key):
    """把旧校准策略值迁移为新三选值（供 config_value_migrations 使用）。

    旧「定期开大地图」/「仅关键点」→「仅大地图」（旧语义=大地图定期校准，
    无小地图参与）。已是新值 → 无需迁移；键缺失/非字符串 → 沿用默认。
    """
    value = config.get(key)
    if not isinstance(value, str):
        return _NO_MIGRATION
    if value in CALIBRATION_STRATEGY_OPTIONS:
        return _NO_MIGRATION
    return CALIBRATION_STRATEGY_VALUE_MIGRATIONS.get(value, _NO_MIGRATION)




def migrate_run_mode_value(config, key):
    """旧运行模式值迁移：保留全地图巡航与录制（原短程全流程巡航），其余弃用。"""
    value = config.get(key)
    if not isinstance(value, str):
        return _NO_MIGRATION
    if value in ("全地图巡航", "录制模式"):
        return _NO_MIGRATION
    if value == "短程全流程巡航":
        return "录制模式"
    return "全地图巡航"


def migrate_map_name_value(config, key):
    """地图名改全称后迁移旧值。"""
    value = config.get(key)
    if value == "弗利斯":
        return "弗利斯城邦"
    return _NO_MIGRATION


def migrate_scan_mode_value(config, key):
    """仅迁移废弃扫描方式；仍可读取的旧站点模式不在加载时静默改跑航线。"""
    value = config.get(key)
    if not isinstance(value, str):
        return _NO_MIGRATION
    if value in ("航点位巡航", "奇波点位巡航"):
        return _NO_MIGRATION
    return "航点位巡航"


def migrate_takeoff_mode_value(config, key):
    """旧起飞方式名称迁移：双击空格 -> 连续跳跃，长按空格 -> 长按跳跃。"""
    value = config.get(key)
    if value == "长按空格":
        return "长按跳跃"
    if value == "双击空格":
        return "连续跳跃"
    if value in ("连续跳跃", "长按跳跃"):
        return _NO_MIGRATION
    return "连续跳跃"


class SpecialKiboScanTask(BaseGameTask):
    """特殊奇波全图扫描：自动飞行 + 小地图检测 + 坐标记录。"""

    # 巡航航线多选曾以隐藏键 _巡航航线选择 存在；重命名前必须先登记迁移。
    config_key_migrations = {"_巡航航线选择": "巡航航线"}
    # 校准策略旧值（定期开大地图/仅关键点）迁移到新三选值；见 docs/dev/wasd_navigation.md。
    config_value_migrations = {"校准策略": migrate_calibration_strategy_value,
                               "小地图可信分数": _migrate_trusted_score,
                               "小地图警戒分数": _migrate_watch_score,
                               "运行模式": migrate_run_mode_value,
                               "扫描方式": migrate_scan_mode_value,
                               "地图": migrate_map_name_value,
                               "起飞方式": migrate_takeoff_mode_value}

    def __init__(self, *args, navigation_map_name: str | None = None, **kwargs):
        # 兼容旧调用参数；当前任务元数据不加载界面图标。
        kwargs.pop('ui_icons', None)
        super().__init__(*args, **kwargs)
        self.name = "特殊奇波扫描"
        self.description = self.tr(
            "全地图巡航：按航线库 ID 顺序逐条巡航已存航线（可在地图工作台编辑）；"
            "无已存航线时退回短程规划；单条航线失败即停。"
        )
        self.description += self.tr("录制模式：保守巡航（最多 5 站、10 分钟），"
                                 "运行报告可在地图工作台『从报告载入』为航线草稿。"
                                 "世界画面记录全部特殊图标；边缘仅方向，内部坐标为估算，不确认奇波身份。")
        self.icon = None

        self.data_root = self._config_root or PROJECT_ROOT
        self._registry = MapRegistry(self.data_root / 'assets/map') if self._config_root is not None else MapRegistry()
        map_names = self._registry.names()
        default_world = self._registry.metadata_default() if navigation_map_name is None else None
        first_map = default_world.name if default_world is not None else navigation_map_name or ""
        route_options = self._route_options_for_ui(first_map)

        self.default_config = {
            "地图": first_map,
            "截图后端": "auto",
            "运行模式": "全地图巡航",
            "固定镜头标识": "manual-fixed-camera",
            "巡航控制方式": PATROL_CONTROL_CAMERA,
            "镜头转向灵敏度(像素/度)": 15.0,
            "镜头灵敏度在线标定": True,
            "镜头转向反向": False,
            "镜头转向死区(度)": 6.0,
            "镜头单次转向上限(像素)": 360,
            "停键点按S刹车": True,
            "刹车点按时长(秒)": 0.12,
            "终点允许小地图确认": True,
            "镜头弧线过点": True,
            "A大角快速转向": False,
            "A跟随宽容恢复": False,
            TWO_STAGE_CONFIG_KEY: False,
            RECOVERY_CONFIG_KEY: False,
            CAMERA_COURSE_CONFIG_KEY: True,
            PIVOT_TAP_SCALE_CONFIG_KEY: 1.0,
            SCHEME_CONFIG_KEY: SCHEME_AA,
            PERCEPTION_MODE_KEY: PERCEPTION_EXISTING,
            PERCEPTION_MODEL_KEY: '',
            LEGACY_SCHEME_CONFIG_KEY: False,
            MAP_EXPLORATION_CONFIG_KEY: {},
            HUD_CONFIG_KEY: True,
            BACKGROUND_CONFIG_KEY: False,
            "巡航测试按键时长(秒)": 2.0,
            "扫描方式": "航点位巡航",
            "校准策略": CALIBRATION_STRATEGY_HYBRID,
            "小地图可信分数": 0.2,
            "小地图警戒分数": 0.2,
            "小地图watch融合权重": 0.3,
            "小地图低分连击上限": MINIMAP_LOW_STREAK_DEFAULT,
            "小地图图标遮挡掩膜": False,
            "盲推额度倍率": 1.5,
            "大地图校准间隔(秒)": BIG_MAP_FIX_INTERVAL_DEFAULT,
            "飞行速度(单位)": 900,
            "地面速度(单位)": 0,
            "米↔单位换算": 3.2768,
            "_速度增益(实测)": 1.00,
            "饱食度采样间隔(秒)": 0.5,
            "速度采样间隔(秒)": 10.0,
            "TP落地朝向覆盖": {},
            "起飞方式": "连续跳跃",
            "_起飞方式已确认": True,
            "3D地形防触底抬升": False,
            "F替代键": "i",
            "陆行镜头灵敏度自校准": False,
            "冲刺加速": True,
            "冲刺时长(秒)": 1.5,
            "冲刺冷却(秒)": 8.0,
            "输出坐标清单": True,
            "输出标注图": True,
            "画调试框": True,
            "失败截图调试": True,
            "诊断模式": False,
            "超级诊断模式": False,
            "快速扫描刷新": True,
            "快速扫描间隔(秒)": 4.5,
            "快速扫描角色键": "1,2,3",
            "_多图巡航航线": {},
            "识别框叠加显示": False,
            "直线冲刺加速（实验）": False,
            "_配准置信度阈值": 0.5,
            "_配准重试时限(秒)": 10.0,
            "_图标聚类距离(米)": 30,
            "_最少观测次数": 2,
            "_到点容差(米)": 15,
            "_校准间隔站数": 10,
            "_特殊巡航校准间隔秒": 25.0,
            "_转向增益": 0.66,
            "_转向死区(度)": 2.0,
            "_转向校正间隔(秒)": 1.5,
            "_单次转向限幅(像素)": 20,
            "_单次运行时长上限(秒)": 7200,
            "_检测间隔(秒)": 0.12,
            "巡航航线": [],
            "_全图巡航时长上限(秒)": 3600,
            "急停热键": "",
            POLICY_KEY: '',  # 空值只用于兼容旧保存；没有旧选择时默认停下等待手动重跑。
            "小地图朝向算法": "legacy",
        }
        self.config_description = {
            "3D地形防触底抬升": "巡航期间根据 3D 地形高度预判贴地时自动边飞边抬升；默认关闭，避免经过山洞或贴地低空航段时被误抬升。",
            "截图后端": "默认自动（WGC 优先，Win10 等环境不支持时自动回退 PrintWindow 实时截图）；也可手动指定 WGC 或兼容模式。停止后修改，下次运行生效。",
            "巡航测试按键时长(秒)": '固定镜头模式单次按键时长上限，范围0.05～2秒；镜头连续飞行不使用此项。',
            "运行模式": self.tr("全地图巡航：自动按规划航线扫描全图并记录目标；录制模式：用于测试或生成新航线的录制模式。"),
            "固定镜头标识": self.tr("视角控制模式标识。飞行巡航期间请勿手动拖拽鼠标旋转镜头，以免偏航。"),
            "巡航控制方式": self.tr("选择飞行转向方式。转镜头 + W（推荐）：平滑转动视角朝向目标并向前飞行；固定镜头 WASD：保持镜头不变，通过八向移动键飞行。"),
            "镜头转向灵敏度(像素/度)": '每度转向对应的鼠标像素，默认15；在线标定只调整本次运行。',
            "镜头灵敏度在线标定": '按有效飞行观测调整本次镜头灵敏度，不自动保存。',
            "镜头转向反向": self.tr("若自动调整视角时的水平左右方向相反，开启此项反转。"),
            "停键点按S刹车": self.tr("松开前进键时自动点按后退键刹车，消除飞行滑行惯性，提升悬停定位精度。"),
            "刹车点按时长(秒)": self.tr("自动刹车点按的时长（默认 0.12 秒）。过长会导致角色后退，过短可能刹车不充分。"),
            "镜头弧线过点": self.tr("航点之间平滑切线飞行，无需每到一点都停顿转向，使巡航飞行更加流畅自然。"),
            "A大角快速转向": '旧导航兼容参数，当前无法启用旧导航。',
            "A跟随宽容恢复": '旧导航兼容参数，当前无法启用旧导航。',
            TWO_STAGE_CONFIG_KEY: '基准导航的转身试验，需开启刹车；推荐导航不支持此项。',
            RECOVERY_CONFIG_KEY: '基准导航的偏航恢复试验，需开启刹车；推荐导航不支持此项。',
            CAMERA_COURSE_CONFIG_KEY: '按稳定飞行航迹纠正镜头方向偏差，不修改已保存的灵敏度。',
            PIVOT_TAP_SCALE_CONFIG_KEY: '历史试验兼容参数，当前巡航不使用。',
            SCHEME_CONFIG_KEY: '推荐导航用于前台镜头＋W，小地图需锁定方向；基准导航保留用于实验，预留及已停用导航不可启动。',
            PERCEPTION_MODE_KEY: '默认使用现有识别；同帧对照只记录差异。蛋模型试用在AA连续识别中与规则同帧融合，失败明确降级规则；特殊奇波仍使用现有识别。',
            PERCEPTION_MODEL_KEY: '选择已安装的本地蛋识别试用模型；默认留空。',
            LEGACY_SCHEME_CONFIG_KEY: '仅保留历史配置兼容；旧导航已停止支持，请选择推荐导航。',
            MAP_EXPLORATION_CONFIG_KEY: '保存每张地图的探索度和图标掩膜偏好。',
            HUD_CONFIG_KEY: '显示游戏内巡航状态；停止后修改，下次运行生效。',
            BACKGROUND_CONFIG_KEY: '实验性后台运行，仅支持固定镜头模式，需自行验证当前环境是否可用。',
            "终点允许小地图确认": '普通终点可用连续新鲜的小地图位置确认；精确到达点及带动作终点仍使用严格检查。',
            "镜头转向死区(度)": '旧导航兼容参数，当前无法启用旧导航。',
            "镜头单次转向上限(像素)": '限制单次鼠标转向距离，默认360像素；固定镜头模式不使用。',
            "地图": "选择当前巡航扫描的目标地图区域。",
            "扫描方式": "选择巡航模式。航点位巡航：沿规划航线逐点飞行；奇波点位巡航：按点位分布规划全局巡航。",
            "校准策略": '选择巡航定位方式；推荐导航和基准导航需要混合或小地图校准。',
            "小地图图标遮挡掩膜": "在小地图定位时过滤掉雷达上高亮 UI 图标（金色/蓝色/红色/白色）的遮挡干扰。当航线经过密集图标区域定位异常时建议开启。",
            "盲推额度倍率": '旧导航兼容参数，当前无法启用旧导航。',
            "小地图可信分数": '位置候选的可信分数门槛，最低0.2；仍需通过定位质量检查。',
            "小地图警戒分数": '位置候选的最低分数门槛，最低0.2，且不高于可信分数。',
            "小地图watch融合权重": '次级定位参与位置估计的权重，数值越高越依赖次级定位。',
            "小地图低分连击上限": '固定镜头模式连续低分的次数上限；超限后按校准策略恢复或停止。',
            "大地图校准间隔(秒)": '固定镜头混合定位的基准校准间隔，范围30～120秒。',
            "飞行速度(单位)": '坐骑面板速度，默认900；请按游戏中的当前属性填写，观测值不会自动覆盖。',
            "米↔单位换算": "游戏世界距离与地图坐标的换算比率（默认 3.2768）。用于速度换算与航程距离估算。",
            "_速度增益(实测)": self.tr("飞行移速微调系数（默认 1.00）。程序会根据实际位移自动进行轻微自适应修正。"),
            "饱食度采样间隔(秒)": "HUD饱食度检查间隔，默认0.5秒；停止后修改，下次运行生效。只采样和提示，不自动喂食。",
            "速度采样间隔(秒)": "HUD面板速度识别间隔，默认10秒，内部最多30秒；停止后修改，下次运行生效。不是实际位移速度的直接测量。",
            "TP落地朝向覆盖": self.tr("人工设置的TP朝向覆盖：地图ID → 精确坐标字符串 → 角度。优先于历史缓存和现场识别；通常留空，不是自动学习缓存。"),
            "起飞方式": "游戏内召唤坐骑起飞的操作方式：连续跳跃（2次短按空格+1次0.5秒长按空格，默认）或长按跳跃（长按空格）。",
            "F替代键": "录制采集路线时替代 F 键的触发按键（默认 i）。按 F 或此键都会录为按 F 采集动作，方便不消耗采集物反复测试。",
            "陆行镜头灵敏度自校准": "实验项（默认关闭）：开启后陆行边走边转向时，会结合小地图箭头实际转角在线微调镜头像素/度灵敏度，适配不同电脑的游戏鼠标灵敏度。",
            "直线冲刺加速（实验）": "实验项（默认关闭，不保证稳定）：纯水平安全直线巡航（无需升降、已对准且距下一航点≥55m）时按6秒冷却自动点按Shift冲刺，独立异步触发且与1/2/3切人错峰，不卡切人。",
            "_起飞方式已确认": "兼容历史配置的内部标记，现已默认启用连续跳跃，不再弹窗询问。",
            "冲刺加速": '保留冲刺偏好；当前推荐导航和基准导航暂不执行冲刺。',
            "冲刺时长(秒)": '单次冲刺时长上限1.5秒；当前推荐导航和基准导航暂不使用。',
            "冲刺冷却(秒)": '冲刺冷却至少8秒；当前推荐导航和基准导航暂不使用。',
            "输出坐标清单": "扫描完成后自动导出发现结果的坐标数据列表（JSON）。",
            "输出标注图": "扫描完成后在全景地图底图上生成带有标记点的高清全景概览图。",
            "失败截图调试": '巡航失败时保存最近截图和失败原因，仅保存在本机。',
            "诊断模式": '开启后保存巡航过程调试图（起飞/升降/重锚/小地图ROI/候选快照），默认关闭以节省磁盘空间。',
            "超级诊断模式": '开启后通过WGC在TP结束、起飞前后、航点到达、边飞边调起止、原地升降起止及异常瞬间留存关键帧截图，用于Z轴校准与箭头CNN采样。',
            "快速扫描刷新": 'v77 实验特性：纯水平巡航期间按间隔轮切角色（1/2/3）重置15秒扫描CD，将有效扫描走廊半宽拉宽至75~80m；升降期间自动挂起绝不打断边飞边调。',
            "快速扫描间隔(秒)": '快速扫描轮切角色间隔（默认4.5秒，最低1.8秒以避开1.5秒切人CD，同时为黄色光圈散开留足清晰识别窗口）。',
            "快速扫描角色键": '快速扫描轮切的角色按键列表（默认 1,2，可改为 1,2,3）。',
            "识别框叠加显示": '排查模式开关（默认关闭）：开启后在游戏画面顶层以透明鼠标穿透红框实时标注小地图与3D浮标命中位置及置信度（已启用防截屏排除，不污染识别与训练图），并在软件发现截图预览同步叠加命中框。',
            "_配准置信度阈值": '历史兼容参数，当前巡航不使用。',
            "_配准重试时限(秒)": '历史兼容参数，当前巡航不使用。',
            "_图标聚类距离(米)": "连续检测到多个图标时，判断属于同一个目标的距离合并阈值（米）。",
            "_最少观测次数": "目标被连续或累计捕获的最少观测次数，达到后才确认为有效发现，有效过滤杂色误报。",
            "_到点容差(米)": "航点到达判定半径。飞机进入该距离范围内即判定已到达当前航点并飞向下一站。",
            "_校准间隔站数": "巡航模式下每飞过多少个航点执行一次大地图校准。",
            "_特殊巡航校准间隔秒": '固定镜头仅大地图定位或回退校准的间隔，实际限制在20～30秒。',
            "_转向增益": '历史兼容参数，当前巡航不使用。',
            "_转向死区(度)": "视角转向微调的最小忽略角度。",
            "_转向校正间隔(秒)": "飞行过程中两次航向调整之间的最小时间间隔。",
            "_单次转向限幅(像素)": "单次视角平滑转动的最大限制幅度，避免视角突然大幅度旋转。",
            "_单次运行时长上限(秒)": "单次全图巡航扫描的最大保护时长，超时将自动停止任务防挂起。",
            "_检测间隔(秒)": "巡航过程中小地图雷达画面的检测采样间隔。",
            "_巡航航线选择": self.tr("选择本次巡航需要飞行的航线。留空则按默认顺序依次执行当前地图的所有航线。"),
            "巡航航线": self.tr("选择本次巡航需要飞行的航线。留空则按默认顺序依次执行当前地图的所有航线。"),
            "_全图巡航时长上限(秒)": self.tr("全地图连续巡航的总执行时间保护上限。"),
            "急停热键": self.tr("全局紧急停止快捷键。按下后立即停止飞行并释放所有按键（建议设置为常用空闲功能键如 Pause 或 F8）。"),
            POLICY_KEY: '仅对停稳且输入释放已确认的航线取证失败生效。前两项停止后手动继续；近场接回未获安全验证时改走起点传送。第三项先执行剩余计划，失败项不记完成。',
            "小地图朝向算法": '选择现有朝向识别、实验识别或仅记录差异的影子对照。',
        }
        self.config_type = {
            "截图后端": {"type": "drop_down", "options": ["auto", "wgc", "bitblt"],
                         "option_labels": {"auto": "自动（WGC 优先，异常自动回退）", "wgc": "WGC（强制）", "bitblt": "兼容模式（PrintWindow）"}},
            "运行模式": {"type": "drop_down", "options": ["全地图巡航", "录制模式"]},
            "地图": {"type": "drop_down", "options": map_names or ["（无地图定义）"]},
            "巡航控制方式": {"type": "drop_down", "options": list(PATROL_CONTROL_OPTIONS)},
            SCHEME_CONFIG_KEY: {"type": "drop_down", "options": list(SCHEME_OPTIONS), "option_labels": SCHEME_LABELS},
            PERCEPTION_MODE_KEY: {"type": "drop_down", "options": list(PERCEPTION_MODES), "option_labels": PERCEPTION_LABELS},
            PERCEPTION_MODEL_KEY: {"type": "str"},
            LEGACY_SCHEME_CONFIG_KEY: {"type": "bool"},
            MAP_EXPLORATION_CONFIG_KEY: {"type": "json", "hidden": True},
            HUD_CONFIG_KEY: {"type": "bool"},
            BACKGROUND_CONFIG_KEY: {"type": "bool"},
            TWO_STAGE_CONFIG_KEY: {"type": "bool"},
            RECOVERY_CONFIG_KEY: {"type": "bool"},
            CAMERA_COURSE_CONFIG_KEY: {"type": "bool"},
            PIVOT_TAP_SCALE_CONFIG_KEY: {"type": "float", "min": 0.60, "max": 1.60, "step": 0.05},
            POLICY_KEY: {'type': 'drop_down', 'options': list(POLICY_LABELS), 'option_labels': POLICY_LABELS},
            "小地图朝向算法": {"type": "drop_down", "options": ["legacy", "experimental", "shadow"]},
            "镜头转向灵敏度(像素/度)": {"min": 0.1, "max": 50., "step": 0.1},
            "镜头转向死区(度)": {"min": 2., "max": 20., "step": 1.},
            "镜头单次转向上限(像素)": {"min": 5, "max": 900, "step": 5},
            "刹车点按时长(秒)": {"min": 0.05, "max": 0.3, "step": 0.01},
            "扫描方式": {"type": "drop_down", "options": ["航点位巡航", "奇波点位巡航"]},
            "校准策略": {"type": "drop_down", "options": list(CALIBRATION_STRATEGY_OPTIONS)},
            "小地图可信分数": {"min": 0.2, "max": 1.0, "step": 0.005},
            "小地图警戒分数": {"min": 0.2, "max": 1.0, "step": 0.005},
            "小地图watch融合权重": {"min": 0.0, "max": 1.0, "step": 0.05},
            "小地图低分连击上限": {"min": 1, "max": 120, "step": 1},
            "盲推额度倍率": {"min": 1.0, "max": 2.0, "step": 0.1},
            "大地图校准间隔(秒)": {"min": 30, "max": 120, "step": 5},
            "起飞方式": {"type": "drop_down", "options": ["连续跳跃", "长按跳跃"]},
            '_起飞方式已确认': {"hidden": True},
            "巡航航线": {"type": "multi_selection", "options": route_options or ["（航线库为空）"]},
            "急停热键": {"type": "hotkey"},
            '_配准置信度阈值': {"hidden": True},
            '_配准重试时限(秒)': {"hidden": True},
            '_转向增益': {"hidden": True},
            "巡航测试按键时长(秒)": {"min": 0.05, "max": 2.0, "step": 0.05},
            "冲刺时长(秒)": {"min": 0.05, "max": 1.5, "step": 0.05},
            "冲刺冷却(秒)": {"min": 8.0, "step": 0.5},
            "快速扫描间隔(秒)": {"type": "float", "min": 1.8, "max": 12.0, "step": 0.1},
        }

        experiment_desc, experiment_types = experiment_registry.config_metadata()
        self.default_config.update(experiment_registry.DEFAULTS)
        self.config_description.update(experiment_desc)
        self.config_type.update(experiment_types)

        # ── 运行时状态 ──
        self._foreground_capture = None  # 只管理本任务自建实例；注入替身和后台绑定不归此处替换。
        self._capture_backend_snapshot = None
        self._flight: FlightController | None = None
        self._last_pose = None
        self._heading_probe = None  # (起点x, 起点y, 起始active_time)
        self._scan_started_at = 0.0
        self._first_future_wait_logged = False
        self._patrol_deadline = None
        self._cruise_deadline = None
        self._first_report = {}
        #: 界面判定（左上角 OCR 权威 + 像素签名快速路径 + 按帧缓存）。
        self._screen = ScreenClassifier()

    # ── 主入口 ────────────────────────────────────────────────

    def _selected_capture_backend(self):
        if self.config.get(BACKGROUND_CONFIG_KEY, False) is True:
            return 'wgc'
        override = os.environ.get('SKIBO_CAPTURE_BACKEND')
        if override is not None:
            return normalize_capture_backend(override)
        value = self.config.get('截图后端', 'auto')
        if not isinstance(value, str) or value not in ('auto', 'wgc', 'bitblt', 'gdi'):
            raise ValueError('截图后端必须为 auto、wgc、bitblt 或 gdi')
        return value

    def _create_capture(self):
        # BaseTask的依赖锁保证仅首次取帧创建，单轮运行不重新读取设置或环境。
        backend = self._capture_backend_snapshot or self._selected_capture_backend()
        pin = getattr(self, '_recorded_follow_window', None)
        if pin is None:
            capture = ScreenCapture(backend=backend)
        else:
            from src.tasks.recorded_follow import identify_game_window
            capture = ScreenCapture(pin[0], backend=backend,
                target_guard=lambda hwnd: identify_game_window(hwnd) == pin and win32gui.GetForegroundWindow() == hwnd)
        self._capture_backend_snapshot = backend
        self._foreground_capture = capture
        return capture

    def prepare_capture(self):
        """仅在上一轮线程结束后准备；不动全局单例或调用方注入的截图器。"""
        with self._dependency_lock:
            if self.metadata_only:
                raise RuntimeError('离线元数据任务没有运行时通道')
            if self.enabled or self.paused:
                raise RuntimeError('任务运行或暂停期间不能切换截图后端')
            if getattr(self, '_background_interaction', None) is not None:
                from src.interaction.background_runtime import close_background
                if not close_background(self):
                    raise RuntimeError('上次后台输入或截图清理未确认，不能重新开始')
            backend = self._selected_capture_backend()
            if self.config.get(BACKGROUND_CONFIG_KEY, False) is not True:
                previous = self._foreground_capture
                if previous is not None:
                    if previous.close() is not True:
                        raise RuntimeError('原截图通道关闭未确认，不能切换截图后端')
                    if self._capture is previous:
                        self._capture = None
                    self._foreground_capture = None
            # 后台仍由install_background/close_background绑定和恢复，强制WGC。
            self._capture_backend_snapshot = backend

    @property
    def storage_root(self):
        """用户数据与打包资源分离；兼容旧版未注入目录的调用和离线替身。"""
        return Path(getattr(self, 'data_root', PROJECT_ROOT))

    #: 巡航TP链必须可用的语言条目；缺失会让OCR匹配退化为"区域有字即命中"。
    REQUIRED_LANG_KEYS = ('teleport_button', 'custom_marker_panel')

    def validate_detection_assets(self):
        from src.image.detection_assets import require_detection_assets
        missing = []
        for key in self.REQUIRED_LANG_KEYS:
            if getattr(self.lang.patrol, key, None) is None:
                missing.append(key)
        if missing:
            raise ValueError('语言资源缺失（assets/lang/patrol.json）：'
                             + '、'.join(missing)
                             + '；请使用完整安装包，不要只复制EXE。')
        return require_detection_assets(self.storage_root)

    def validate_patrol_resolution(self):
        """只读检查目标客户区；不创建输入通道、不聚焦或缩放窗口。"""
        from skibo.gates import game_gate
        interaction = getattr(self, '_interaction', None)
        hwnd = getattr(interaction, 'hwnd', None) if interaction is not None else None
        result = game_gate(hwnd)
        if not result.get('connected'):
            raise NavigationError('无法确认游戏画面分辨率：未找到可用游戏窗口；需要1920×1080')
        if not result.get('resolution_ok'):
            width, height = result.get('width', 0), result.get('height', 0)
            raise NavigationError(f'游戏画面分辨率不符合要求：当前{width}×{height}，需要1920×1080；'
                                  '请在游戏设置中修改分辨率并应用后重新开始巡航')
        return result

    def _patrol_check_frame_resolution(self, frame):
        if isinstance(frame, np.ndarray) and frame.size and frame.ndim >= 2:
            height, width = frame.shape[:2]
            if (height, width) != (1080, 1920):
                message = (f'游戏截图分辨率不符合要求：当前{width}×{height}，需要1920×1080；'
                           '请在游戏设置中修改分辨率并应用后重新开始巡航')
                flight = getattr(self, '_flight', None)
                if flight is not None:
                    flight.release_all()
                report = getattr(self, '_first_report', None)
                if isinstance(report, dict):
                    report['resolution_failure'] = dict(actual=[width, height], expected=[1920, 1080],
                                                       reason=message)
                self._patrol_resolution_failure = message
                raise NavigationError(message)

    def _patrol_preflight_resolution(self):
        """首次新鲜截图尺寸必须通过后才允许开图、TP、起飞等动作。"""
        self._patrol_resolution_required = True
        for frame in self.loop(time_out=4.5, raise_if_time_out=False):
            self._patrol_check_frame_resolution(frame)
            if frame is None:
                continue
            stamp = self.timestamp_for_frame(frame)
            if (isinstance(stamp, (int, float)) and not isinstance(stamp, bool)
                    and math.isfinite(stamp) and 0 <= time.perf_counter()-stamp <= 1.5):
                self._first_report['resolution_preflight'] = dict(actual=[1920, 1080],
                                                                 captured_at=stamp, ok=True)
                self._patrol_resolution_checked = True
                return
        raise NavigationError('无法确认游戏截图分辨率：没有新鲜截图；需要1920×1080，未开始巡航')

    def _route_options_for_ui(self, name=None):
        """当前地图的航线 ID；不借用其他地图的航线填补空列表。"""
        from src.map.patrol_routes import list_routes

        try:
            world = self._registry.get(self.config.get('地图', self.default_config.get('地图')) if name is None else name)
            listing = list_routes(world, self.storage_root / OUTPUT_DIR / 'patrol_routes.json')
            return sorted(entry['id'] for entry in listing['routes'])
        except (KeyError, OSError, TypeError, ValueError):
            return []

    def validate_perception_selection(self, expected=None):
        """启动时只读冻结发现识别身份，不构造模型或游戏通道。"""
        from src.inference.local_models import resolve_selection
        from src.autopilot import SCHEME_AA
        snapshot = resolve_selection(self.storage_root, self.config)
        if (snapshot['mode'] != PERCEPTION_EXISTING
                and self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) not in (SCHEME_DEFAULT, SCHEME_AA)):
            raise NavigationError('发现识别试验支持基准导航；推荐导航仅支持前台镜头＋W')
        if expected is not None and snapshot['fingerprint'] != expected:
            raise NavigationError('发现识别方式或模型文件已变化，请重新开始')
        return snapshot

    def _prepare_perception_trial(self):
        from src import experiment_registry
        expected = getattr(self, '_perception_expected', None)
        if self.config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING) == PERCEPTION_EXISTING:
            if expected is not None and expected.get('mode') != PERCEPTION_EXISTING:
                raise NavigationError('启动期间发现识别方式已变化')
            self._perception_run_snapshot = expected
            return
        if (getattr(self, '_perception_trial', None) is not None
                or getattr(self, '_perception_initialization_residue', None) is not None):
            raise NavigationError('上一轮发现识别资源尚未退出，不能创建新试验')
        if getattr(self, 'metadata_only', False):
            raise NavigationError('元数据任务不能初始化实机识别模型')
        snapshot = self.validate_perception_selection(
            expected=expected.get('fingerprint') if isinstance(expected, dict) else None)
        self._perception_preparing = True
        resource = None

        def check_active():
            if (not self.enabled or getattr(self, 'paused', False) or self.executor.paused
                    or self.executor.exit_event.is_set() or self.exit_event.is_set()):
                raise NavigationError('模型准备已取消，未开始巡航')

        try:
            self.info_set('发现识别', '准备蛋模型（CPU）')
            from src.perception.egg_trial import EggTrialProcessor, EggTrialProvider
            from src.perception.trial_session import EggTrialSession
            resource = processor = EggTrialProcessor(snapshot['model_path'], policy=snapshot['policy'])
            initialized = processor.initialize()
            if not initialized:
                self.info_set('发现识别', f"CNN 未加载，已降级规则识别：{processor.status.get('reason')}")
            if initialized and processor.status.get('manifest_sha256') != snapshot['model_identity']['manifest_sha256']:
                raise NavigationError('已加载模型与冻结的选择不一致，请重新开始')
            check_active()
            self.validate_perception_selection(expected=snapshot['fingerprint'])
            check_active()  # 文件复验也可能阻塞；取消后不能再创建工作器。
            from src.autopilot import SCHEME_AA
            if (self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) == SCHEME_AA
                    and experiment_registry.selection(self.config)['intake'] == 'timely'):
                from src.perception.aa_provider import AATimedProvider
                from src.perception.aa_session import AATrialSession
                resource = provider = AATimedProvider(processor, run_id=self._first_out.name)
                def active():
                    return (self.enabled and not getattr(self, 'paused', False) and not self.executor.paused
                            and not self.executor.exit_event.is_set() and not self.exit_event.is_set()
                            and self.config.get(SCHEME_CONFIG_KEY) == SCHEME_AA)
                resource = session = AATrialSession(snapshot, provider, run_id=self._first_out.name,
                                                    state_active=active)
            else:
                resource = provider = EggTrialProvider(processor, run_id=self._first_out.name)
                resource = session = EggTrialSession(snapshot, provider, run_id=self._first_out.name)
            diagnostics = session.diagnostics()
            self.info_set('发现识别', (PERCEPTION_LABELS[snapshot['mode']]+' · CPU开发候选')
                          if initialized else 'CNN 未加载 · 已降级规则识别')
            check_active()  # 构造/诊断完成后、正式挂载前最后复核；迟到结果不能开始试验。
            self._perception_trial = session
            self._perception_close_pending = False
            self._perception_run_snapshot = snapshot
            self._first_report['perception_trial'] = diagnostics
            resource = None  # 生命周期移交session，急停不取得模型推理锁。
        finally:
            try:
                if resource is not None:
                    try:
                        if resource.close() is False:
                            self._perception_initialization_residue = resource
                            self._first_report.setdefault('perception_cleanup_error', '初始化模型关闭未确认')
                    except Exception as exc:
                        self._perception_initialization_residue = resource
                        self._first_report.setdefault('perception_cleanup_error', str(exc))
            finally:
                self._perception_preparing = False

    def _perception_reset(self, reason):
        journal = getattr(self, '_discoveries', None)
        if journal is not None:
            journal.reset_shared_icon_tracking(reason)
        trial = getattr(self, '_perception_trial', None)
        if trial is not None:
            trial.reset(getattr(self, '_patrol_active_route_id', None), reason=reason)

    def _close_perception_trial(self):
        report = getattr(self, '_first_report', None)
        failure = None
        clean = True
        residue = getattr(self, '_perception_initialization_residue', None)
        if residue is not None:
            try:
                if residue.close() is False:
                    clean = False
                    failure = '初始化模型关闭未确认'
                else:
                    self._perception_initialization_residue = None
            except Exception as exc:
                clean = False
                failure = str(exc)
        trial = getattr(self, '_perception_trial', None)
        if trial is not None:
            self._perception_close_pending = True
            try:
                stopped = trial.close(timeout=.5) is not False
            except Exception as exc:
                stopped = False
                failure = failure or str(exc)
            if not stopped:
                clean = False
                failure = failure or '发现识别工作器尚未退出'
                if isinstance(report, dict):
                    report.setdefault('perception_trial', {})['closed_cleanly'] = False
                # 关闭未确认可能表示协调锁仍被占用；不能再阻塞到 diagnostics/flush。
            else:
                aa = False
                if callable(getattr(type(trial), 'quiesce', None)):
                    from src.perception.aa_session import AATrialSession
                    aa = isinstance(trial, AATrialSession)
                if aa:
                    try:
                        if getattr(getattr(self, '_flight', None), '_held_keys', set()):
                            raise NavigationError('推荐导航最终发现记录等待按键释放')
                        journal = getattr(self, '_discoveries', None)
                        if journal is not None:
                            journal.flush()
                            if (getattr(journal, '_egg_dirty', False)
                                    or getattr(getattr(journal, 'snapshots', None), 'write_error', None)
                                    or getattr(getattr(journal, 'sightings', None), 'write_error', None)):
                                raise NavigationError('推荐导航最终发现记录写入未确认')
                        if trial.flush(self._first_out) is False:
                            raise NavigationError('推荐导航最终试验证据写入未确认')
                    except Exception as exc:
                        clean = False
                        failure = failure or str(exc)
                        if isinstance(report, dict):
                            report.setdefault('perception_trial_write_error', str(exc))
                        # 已关闭的会话仍保留，下一次清理可重试刷盘；禁止直接开始新运行。
                        if isinstance(report, dict):
                            report.setdefault('perception_cleanup_error', failure)
                        return False
                self._perception_trial = None
                self._perception_close_pending = False
                if isinstance(report, dict):
                    try:
                        report['perception_trial'] = trial.diagnostics()
                    except Exception as exc:
                        clean = False
                        failure = failure or str(exc)
                    report.setdefault('perception_trial', {})['closed_cleanly'] = True
                if not aa and not getattr(getattr(self, '_flight', None), '_held_keys', set()):
                    try:
                        if trial.flush(self._first_out) is False:
                            raise NavigationError('发现识别最终证据写入未确认')
                    except Exception as exc:
                        if isinstance(report, dict):
                            report.setdefault('perception_trial_write_error', str(exc))
        if failure is not None and isinstance(report, dict):
            report.setdefault('perception_cleanup_error', failure)
        return clean

    def _finish_perception_trial_resources(self):
        """试验收尾逐项尝试；先释放输入，保留首错，未释放不恢复后台绑定。"""
        failure = None
        released = True
        report = getattr(self, '_first_report', None)

        def attempt(close, message):
            nonlocal failure
            try:
                if close() is False:
                    raise NavigationError(message)
                return True
            except Exception as exc:
                failure = failure or exc
                return False

        flight = getattr(self, '_flight', None)
        if flight is not None:
            released = attempt(flight.close, '输入释放未确认；禁止重新启动')
        attempt(self._patrol_close_wasd_b, 'WASD 感知工作器关闭未确认')
        attempt(self._close_perception_trial, '发现识别工作器关闭未确认')
        attempt(lambda: self._patrol_flush_heading_reader(close=True), '朝向工作器关闭未确认')
        if released:
            def close_input():
                from src.interaction.background_runtime import close_background
                return close_background(self)
            attempt(close_input, '后台输入或截图释放未确认')
        if failure is not None and isinstance(report, dict):
            report.setdefault('cleanup_error', f'{type(failure).__name__}: {failure}')
        return failure

    def _reset_run(self):
        self._patrol_failure_evidence = None
        self._patrol_game_focused_once = False
        self._hud_monitor = None
        self._speed_mismatch_warned = False
        self._hud_source_fixes = ()
        self._cleanup()
        if getattr(self, '_perception_trial', None) is not None:
            raise NavigationError('发现识别试验线程尚未退出，不能开始新运行')
        self._perception_run_snapshot = None
        self._perception_preparing = False
        if getattr(self, '_wasd_b_perception', None) is not None:
            raise NavigationError('固定镜头基准导航 上次定位线程尚未退出；不能开始新运行')
        self._wasd_b_arrow_reader = None
        self._wasd_b_character = None
        self._patrol_scheme_snapshot = None
        self._patrol_two_stage_snapshot = None
        self._patrol_recovery_snapshot = None
        self._patrol_camera_course_snapshot = None
        self._patrol_mask_snapshot = None
        self._patrol_tap_scale_snapshot = None
        self._patrol_resolution_failure = None
        self._patrol_resolution_required = False
        self._patrol_resolution_checked = False
        self._patrol_deadline = None
        self._patrol_control_settings = None
        self._flight = FlightController(self)
        self._position_verified = False
        self._last_pose = None
        self._first_future_wait_logged = False
        # 小地图校准策略运行时状态（_run_short_patrol 重建，见 _patrol_minimap_reset）。
        self._minimap_matcher = None
        self._patrol_strategy_cfg = {"strategy": CALIBRATION_STRATEGY_BIGMAP_ONLY,
                                     "trusted": MINIMAP_TRUSTED_SCORE_DEFAULT,
                                     "watch": MINIMAP_WATCH_SCORE_DEFAULT,
                                     "streak_limit": MINIMAP_LOW_STREAK_DEFAULT,
                                     "fix_interval": BIG_MAP_FIX_INTERVAL_DEFAULT}
        self._patrol_minimap_reset()

    @staticmethod
    def _clamp_float(value, low, high):
        return min(high, max(low, value))

    def _patrol_strategy_config(self):
        """Read and clamp the calibration strategy config values.

        旧默认 25 秒键在仅大地图仍生效（20-30 钳制）；新间隔键只在
        混合模式使用，钳 30-120。分数/连击键在两种小地图参与的模式生效。
        """
        raw = self.config.get("校准策略", CALIBRATION_STRATEGY_HYBRID)
        strategy = raw if raw in CALIBRATION_STRATEGY_OPTIONS else CALIBRATION_STRATEGY_HYBRID
        use_b = getattr(self, '_patrol_wasd_b_selected', lambda: False)()
        if use_b:
            trusted = watch = None  # SIFT 质量只取原生 Fix，不读取 NCC 阈值。
        else:
            trusted = self._clamp_float(float(self.config.get("小地图可信分数",
                                                              MINIMAP_TRUSTED_SCORE_DEFAULT)), .2, 1.)
            watch = self._clamp_float(float(self.config.get("小地图警戒分数",
                                                            MINIMAP_WATCH_SCORE_DEFAULT)), .2, 1.)
            if watch > trusted:
                watch = trusted
        streak = int(self.config.get("小地图低分连击上限", MINIMAP_LOW_STREAK_DEFAULT))
        interval = self._clamp_float(float(self.config.get("大地图校准间隔(秒)",
                                                           BIG_MAP_FIX_INTERVAL_DEFAULT)), 30., 120.)
        return {"strategy": strategy, "trusted": trusted, "watch": watch,
                "streak_limit": streak, "fix_interval": interval}

    def _patrol_control_config(self):
        mode = self.config.get('巡航控制方式', PATROL_CONTROL_FIXED)
        if mode not in PATROL_CONTROL_OPTIONS:
            raise NavigationError('未知的巡航控制方式')
        settings = {'mode': mode}
        if mode == PATROL_CONTROL_FIXED:
            return settings
        for key, field, low, high in (
                ('镜头转向灵敏度(像素/度)', 'pixels_per_degree', .1, 50.),
                ('镜头转向死区(度)', 'deadzone_deg', 2., 20.),
                ('镜头单次转向上限(像素)', 'max_pixels', 5, 2000)):
            # max_pixels 默认 2000（2026-10-27 实机）：起飞后航线首段方位角与
            # TP 缓存朝向常差 100°+（实机 207：朝向 110°、首段 217.9°、差 107.9°），
            # 按 15px/度需要 1619px。旧上限 360 只能一次转 24°，要拆成 5 次
            # "小转几下"，用户明确要求"起飞后直接一步到位转到正确角度"。
            default = {'pixels_per_degree': 15., 'deadzone_deg': 6., 'max_pixels': 2000}[field]
            raw = self.config.get(key, default)
            if isinstance(raw, bool):
                raise NavigationError(f'{key} 必须是数字')
            try:
                value = float(raw)
            except (ValueError, TypeError):
                raise NavigationError(f'{key} 必须是数字') from None
            if not math.isfinite(value) or not low <= value <= high:
                raise NavigationError(f'{key} 必须在 {low} 到 {high} 之间')
            if field == 'max_pixels' and value != int(value):
                raise NavigationError(f'{key} 必须是整数')
            settings[field] = int(value) if field == 'max_pixels' else value
        invert = self.config.get('镜头转向反向', False)
        if not isinstance(invert, bool):
            raise NavigationError('镜头转向反向 must be boolean')
        settings['invert'] = invert
        return settings

    def _patrol_wasd_b_selected(self):
        from src.autopilot import SCHEME_B
        settings = getattr(self, '_patrol_control_settings', None) or {}
        config = getattr(self, 'config', None) or {}
        return (settings.get('mode', config.get('巡航控制方式', PATROL_CONTROL_FIXED))
                == PATROL_CONTROL_FIXED and config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) == SCHEME_B)

    def _patrol_validate_scheme(self):
        """在目录创建、聚焦、TP、起飞及任何移动之前拒绝未实现的方案。"""
        from src.autopilot import SCHEME_B, SCHEME_AA
        scheme = self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)
        if scheme == SCHEME_RESERVED:
            raise NavigationError('预留导航暂不可用，请选择推荐导航')
        if scheme not in (SCHEME_LEGACY, SCHEME_DEFAULT, SCHEME_AA):
            raise NavigationError('未知导航，请选择推荐导航')
        if scheme == SCHEME_LEGACY:
            raise NavigationError('旧导航已停止支持，请选择推荐导航')
        if (scheme == SCHEME_DEFAULT
                and self._patrol_strategy_config()['strategy'] == CALIBRATION_STRATEGY_BIGMAP_ONLY):
            raise NavigationError('基准导航 需要小地图定位；请选择混合或小地图校准')
        if (self.config.get(BACKGROUND_CONFIG_KEY, False) is True
                and self.config.get('巡航控制方式', PATROL_CONTROL_FIXED) != PATROL_CONTROL_FIXED):
            raise NavigationError('后台运行首版仅支持固定镜头 WASD，镜头转向模式不能启动')
        self._patrol_two_stage_snapshot = None
        self._patrol_recovery_snapshot = None
        self._patrol_camera_course_snapshot = None
        self._patrol_tap_scale_snapshot = None
        self._patrol_experiment_selection = None
        settings = getattr(self, '_patrol_control_settings', None) or {}
        mode = settings.get('mode', self.config.get('巡航控制方式', PATROL_CONTROL_FIXED))
        if scheme == SCHEME_AA:
            try:
                self._patrol_experiment_selection = experiment_registry.selection(self.config)
            except ValueError as exc:
                raise NavigationError(str(exc)) from exc
            if mode != PATROL_CONTROL_CAMERA or self.config.get(BACKGROUND_CONFIG_KEY, False) is not False:
                raise NavigationError('推荐导航首版仅支持前台镜头＋W；小地图须为锁定方向，未发送任何移动')
            if self._patrol_strategy_config()['strategy'] not in (CALIBRATION_STRATEGY_HYBRID, CALIBRATION_STRATEGY_MINIMAP_ONLY):
                raise NavigationError('推荐导航需要混合或小地图校准，未发送任何移动')
            if any(self.config.get(key, False) is not False for key in (TWO_STAGE_CONFIG_KEY, RECOVERY_CONFIG_KEY)):
                raise NavigationError('推荐导航本轮不混用两阶段转向或预测恢复，请关闭原实验选项')
        if scheme in (SCHEME_B, SCHEME_AA) and mode == PATROL_CONTROL_CAMERA:
            two_stage = self.config.get(TWO_STAGE_CONFIG_KEY, False)
            if type(two_stage) is not bool:
                raise NavigationError('A大角两阶段转向必须是布尔值；未发送任何移动')
            if two_stage and self.config.get('停键点按S刹车', True) is not True:
                raise NavigationError('A大角两阶段转向需要开启停键点按S刹车；未发送任何移动')
            recovery = self.config.get(RECOVERY_CONFIG_KEY, False)
            if type(recovery) is not bool:
                raise NavigationError('A预测偏航恢复必须是布尔值；未发送任何移动')
            if recovery and self.config.get('停键点按S刹车', True) is not True:
                raise NavigationError('A预测偏航恢复需要开启停键点按S刹车；未发送任何移动')
            camera_course = self.config.get(CAMERA_COURSE_CONFIG_KEY, False)
            if type(camera_course) is not bool:
                raise NavigationError('A实测航迹镜头纠正必须是布尔值；未发送任何移动')
            self._patrol_two_stage_snapshot = two_stage
            self._patrol_recovery_snapshot = recovery
            self._patrol_camera_course_snapshot = camera_course
        self._patrol_scheme_snapshot = scheme

    def _patrol_wasd_b_frame_identity(self, frame):
        """保留框架原始帧身份；测试替身可显式提供 timestamp_for_frame。"""
        getter = getattr(self, 'metadata_for_frame', None)
        if callable(getter):
            metadata = getter(frame)
            return ((metadata.timestamp, (id(frame), metadata.sequence))
                    if metadata is not None else (None, None))
        getter = getattr(self, 'timestamp_for_frame', None)
        stamp = getter(frame) if callable(getter) else None
        return stamp, id(frame) if stamp is not None else None

    def _patrol_wasd_b_arrow_reader(self):
        reader = getattr(self, '_wasd_b_arrow_reader', None)
        if reader is None:
            from src.autopilot.arrow import ArrowReader
            try:
                reader = ArrowReader()
            except (OSError, ValueError, RuntimeError) as exc:
                raise NavigationError(f'固定镜头基准导航 箭头素材不可用：{exc}') from exc
            self._wasd_b_arrow_reader = reader
        return reader

    def _patrol_wasd_b_arrow(self, frame, stamp, frame_id, *, tp=False):
        reading = self._patrol_wasd_b_arrow_reader().read_frame(frame)
        evidence = dict(reading.to_dict(), source='autopilot_arrow', scheme='A',
                        scheme_id='autopilot_sift', label_version=SCHEME_LABEL_VERSION,
                        scheme_raw=SCHEME_DEFAULT,
                        captured_at=stamp, frame_id=frame_id, accepted=reading.accepted)
        self._wasd_b_character = evidence
        report = getattr(self, '_first_report', None)
        if isinstance(report, dict):
            report['wasd_character_heading'] = evidence
            if tp:
                report['tp_character_heading_evidence'] = evidence
        if reading.heading is not None:
            self.info_set('角色箭头朝向', f'{reading.heading:.1f}° / σ {reading.sigma_deg:.1f}°（A）')
        # 角色角仅作诊断和 TP seed，固定镜头 W 基准由 controller 自己保留。
        return reading.heading

    def _patrol_wasd_b_report(self):
        provider = getattr(self, '_wasd_b_perception', None)
        report = getattr(self, '_first_report', None)
        if provider is not None and isinstance(report, dict):
            record = provider.diagnostics()
            record['character'] = getattr(self, '_wasd_b_character', None)
            report['wasd_perception'] = record
            report.setdefault('wasd_perception_routes', {})[str(provider.route_id)] = record

    def _patrol_close_wasd_b(self):
        provider = getattr(self, '_wasd_b_perception', None)
        if provider is None:
            return True
        try:
            stopped = provider.close(timeout=.5)
        except Exception as exc:
            stopped = False
            self.log_info(f'固定镜头基准导航 感知线程收尾失败：{type(exc).__name__}: {exc}')
        self._patrol_wasd_b_report()
        if stopped:
            self._wasd_b_perception = None
        else:
            self.log_info('固定镜头基准导航 感知线程未在 0.5 秒内退出；保留实例，禁止启动另一定位线程')
            report = getattr(self, '_first_report', None)
            if isinstance(report, dict):
                report['wasd_perception_close_error'] = 'worker_not_stopped_within_0.5s'
        return stopped

    def _patrol_minimap_reset(self):
        """Per-route minimap-strategy state; matcher is rebuilt per route."""
        self._hud_source_fixes = ()
        self._minimap_localizations = 0
        self._patrol_minimap_reset_localization_state()
        self._minimap_no_confirm_logged = False

    def run(self):
        self._patrol_recovery_candidates = ()
        self._patrol_no_refocus = False
        self._recorded_follow_window = None
        self._clear_patrol_live_plan()
        self.info.pop('跟飞前台交接', None)
        try:
            self._reset_run()
            mode = self.config.get("运行模式", "全地图巡航")
            if getattr(self, '_patrol_recovery_launch', None) is not None and mode != '全地图巡航':
                raise NavigationError('巡航模式已变化，不能恢复')
            if mode == "录制模式":
                self._run_short_patrol()
                return
            if mode != "全地图巡航":
                raise NavigationError(f"未知的运行模式：{mode}")
            multi_raw = self.config.get("_多图巡航航线")
            is_single_override = (
                getattr(self, '_patrol_recovery_launch', None) is not None
                or getattr(self, '_recorded_follow_once', None) is not None
                or self.config.get("扫描方式") != "航线巡航"
            )
            map_queue: list[tuple[str, list[str]]] = []
            if not is_single_override and isinstance(multi_raw, dict):
                cur_map_name = str(self.config.get("地图") or "")
                cur_routes = list(self.config.get("巡航航线") or [])
                cur_mid = None
                for k, v in MAP_NAME_TO_ADVENTURE_MAP.items():
                    if k == cur_map_name or v == cur_map_name:
                        cur_mid = k if k in ("sprout_valley", "felis") else ("felis" if "弗利斯" in v else "sprout_valley")
                        break
                if cur_routes:
                    map_queue.append((cur_map_name, cur_routes))
                for mid, rids in multi_raw.items():
                    if not isinstance(rids, list) or not rids:
                        continue
                    target_name = MAP_NAME_TO_ADVENTURE_MAP.get(mid, mid)
                    if mid == cur_mid or target_name == cur_map_name:
                        continue
                    map_queue.append((target_name, [str(r) for r in rids if isinstance(r, str) and r]))
            if len(map_queue) >= 2:
                orig_map = self.config.get("地图")
                orig_routes = list(self.config.get("巡航航线") or [])
                try:
                    for idx, (target_map, rids) in enumerate(map_queue):
                        if self.exit_event.is_set() or not getattr(self, 'enabled', True):
                            break
                        if idx > 0:
                            self.log_info(f"跨地图联跑：切换至「{target_map}」（{len(rids)} 条线路）")
                            self._reset_run()
                        self.config["地图"] = target_map
                        self.config["巡航航线"] = list(rids)
                        self._run_short_patrol(full_map=True)
                finally:
                    self.config["地图"] = orig_map
                    self.config["巡航航线"] = orig_routes
            else:
                self._run_short_patrol(full_map=True)
        except NavigationError as exc:
            self._position_verified = False
            self.log_info(f"任务停止: {exc}", notify=True)
        finally:
            self._recorded_follow_once = None
            self._patrol_recovery_launch = None
            self._patrol_recovery_guard = None
            self._patrol_retry_suppress = frozenset()
            try:
                self._cleanup()
            except Exception:
                self._patrol_recovery_candidates = ()
                raise
            finally:
                self._clear_patrol_live_plan()
                self._recorded_follow_window = None
                self._patrol_no_refocus = False

    def _clear_patrol_live_plan(self):
        self._patrol_live_plan = None
        pose_keys = {'当前坐标', '当前朝向', '镜头先验', '位置来源', '定位误差'}
        for key in tuple(self.info):
            if key.split('(', 1)[0] in pose_keys:
                self.info.pop(key, None)

    def _first_stage(self, stage):
        if hasattr(self, "_first_report"):
            self._first_report["stage"] = stage
        self.info_set("WASD", stage)
        self.log_info(f"WASD first-test stage: {stage}")

    def get_game_hwnd(self):
        pinned = getattr(self, '_recorded_follow_window', None)
        if pinned is not None:
            from src.tasks.recorded_follow import identify_game_window
            return pinned[0] if identify_game_window(pinned[0]) == pinned else 0
        background = getattr(self, '_background_interaction', None)
        return background.hwnd if background is not None else super().get_game_hwnd()

    def _force_foreground(self, hwnd):
        """前台模式允许原恢复；后台试验绝不激活窗口。"""
        if (self.config.get(BACKGROUND_CONFIG_KEY, False) is True
                or getattr(self, '_patrol_no_refocus', False)):
            return False
        from src.interaction.foreground import force_foreground
        window = getattr(getattr(self.executor, "device_manager", None), "hwnd_window", None)
        return force_foreground(hwnd, bring_to_front=getattr(window, "bring_to_front", None),
                                sleep=self.sleep)

    def _first_check_input(self, stage):
        guard = getattr(self, '_patrol_recovery_guard', None)
        if guard is not None and not guard():
            raise NavigationError('恢复请求已取消；不发送输入')
        resolution_failure = getattr(self, '_patrol_resolution_failure', None)
        if resolution_failure:
            raise NavigationError(resolution_failure)
        deadline = getattr(self, "_patrol_deadline", None)
        if deadline is not None and time.perf_counter() >= deadline:
            raise NavigationError("短巡航 600 秒时间预算用尽")
        if getattr(self, "_cruise_deadline", None) is not None:
            self._cruise_check_budget()
        pinned = getattr(self, '_recorded_follow_window', None)
        allowed = game_input_allowed(self)
        if pinned is not None and (not allowed or getattr(self.executor.interaction, 'hwnd', None) != pinned[0]):
            raise NavigationError(f'{stage} 期间跟飞失焦或设备绑定变化；不会抢回焦点')
        if allowed:
            self._patrol_game_focused_once = True
            return
        if getattr(self, '_patrol_no_refocus', False):
            raise NavigationError(f'{stage} 期间输入门控拒绝：恢复流程不会抢回游戏焦点')
        if getattr(self, 'config', {}).get(BACKGROUND_CONFIG_KEY, False) is True:
            background = getattr(self, '_background_interaction', None)
            detail = background.status().get('last_error') if background is not None else '通道尚未绑定'
            raise NavigationError(f'{stage} 期间后台输入门控拒绝：{detail}')
        try:
            hwnd = self.get_game_hwnd()
            foreground = win32gui.GetForegroundWindow()
            # 前台被别的应用抢占（用户切走了窗口/行情弹窗等）：先自动把游戏
            # 拉回前台再重验一次。实机 72cd3872 一轮即因 AiCoin 抢前台,
            # 3 次重试全烧在同一个失配状态后整轮报废——门禁本身没错,但
            # 可自愈的状态不该直接判死。
            if hwnd and not self.executor.paused \
                    and not self.executor.exit_event.is_set() and self.enabled:
                from src.interaction.foreground import is_game_process_running, is_own_app_window, is_window_hung_or_ghost
                # 优雅焦点守卫：
                # 0) 刚点开始、本轮尚未切入过游戏时，直接把游戏拉回前台（不能把刚点完开始的 APAP 窗口当成用户中途切回）；
                # 1) 本轮已切入游戏后，用户中途主动切回 APAP 自身窗口（准备点停止/看地图）时绝不抢焦点；
                # 2) 游戏过图加载卡顿/幽灵窗口期不强抢焦点，耐心等待最多 35s 并在恢复后清除残留取消态；
                # 3) 游戏进程仍在运行但被其它无关窗口/桌面抢焦时，每 2.5s 温和拉回前台。
                already_focused = bool(getattr(self, "_patrol_game_focused_once", False))
                is_hung = is_window_hung_or_ghost(hwnd, foreground)
                own_app_front = already_focused and is_own_app_window(foreground)
                wait_cap = 35.0 if is_hung else (6.0 if own_app_front else 20.0)
                refocus_deadline = time.perf_counter() + wait_cap
                logged_wait = False
                last_refocus_at = 0.0
                REFOCUS_INTERVAL_S = 2.5
                while time.perf_counter() < refocus_deadline:
                    if not self.enabled or self.executor.paused or self.executor.exit_event.is_set():
                        break
                    hwnd = self.get_game_hwnd()
                    if not hwnd or not is_game_process_running():
                        break
                    fg_now = win32gui.GetForegroundWindow()
                    if game_input_allowed(self):
                        self._patrol_game_focused_once = True
                        if logged_wait:
                            self.log_info(f"{stage}: 游戏恢复前台响应，继续运行")
                            if getattr(self, "_flight", None) is not None and hasattr(self._flight, "reset_cancel"):
                                self._flight.reset_cancel()
                        return
                    if already_focused and is_own_app_window(fg_now):
                        if not logged_wait:
                            logged_wait = True
                            self.log_info(f"{stage}: 检测到已切回 APAP 窗口，暂不抢回焦点（等待操作或切回游戏）…")
                        time.sleep(0.3)
                        continue
                    if is_window_hung_or_ghost(hwnd, fg_now):
                        if not logged_wait:
                            logged_wait = True
                            self.log_info(f"{stage}: 游戏过图加载短暂卡顿/幽灵窗口，暂停抢焦点并等待恢复（最多 {int(wait_cap)}s）…")
                        time.sleep(0.4)
                        continue
                    now_perf = time.perf_counter()
                    if now_perf - last_refocus_at >= REFOCUS_INTERVAL_S:
                        last_refocus_at = now_perf
                        if self._force_foreground(hwnd) and game_input_allowed(self):
                            self._patrol_game_focused_once = True
                            if getattr(self, "_flight", None) is not None and hasattr(self._flight, "reset_cancel"):
                                self._flight.reset_cancel()
                            if not getattr(self, "_foreground_refocus_logged", False) or logged_wait:
                                self._foreground_refocus_logged = True
                                self.log_info("foreground was taken by another window; "
                                              "refocused the game automatically")
                            return
                    if not logged_wait:
                        logged_wait = True
                        self.log_info(f"{stage}: 游戏短暂失焦/加载转圈，每 {REFOCUS_INTERVAL_S:.1f}s 温和拉回前台（最多 {int(wait_cap)}s）…")
                    time.sleep(0.4)
                foreground = win32gui.GetForegroundWindow()
            reasons = []
            if not self.enabled:
                reasons.append("任务已禁用")
            if self.executor.paused:
                reasons.append("任务已暂停")
            if self.executor.exit_event.is_set():
                reasons.append("执行器正在退出")
            if not hwnd:
                reasons.append("找不到游戏窗口")
            elif foreground != hwnd:
                reasons.append("游戏失去前台")
            detail = (f"{'、'.join(reasons) or '输入状态已变化'}; game_hwnd={hwnd} "
                      f"foreground_hwnd={foreground} enabled={self.enabled} "
                      f"paused={self.executor.paused} exiting={self.executor.exit_event.is_set()}")
        except Exception as exc:
            detail = f"无法读取输入状态：{exc}"
        raise NavigationError(f"{stage} 期间焦点/输入门控拒绝：{detail}")

    def _first_capture(self, frame, previous=0.0):
        if getattr(self, '_patrol_resolution_required', False):
            SpecialKiboScanTask._patrol_check_frame_resolution(self, frame)
        # Native next_frame owns the exact identity registry; no fallback to
        # the current frame_timestamp for unknown/copied images.
        method = self
        getter = self.timestamp_for_frame
        stamp = getter(frame)
        age = time.perf_counter() - stamp if isinstance(stamp, (int, float)) else None
        # Focus/lifecycle denial remains immediate; capture failures alone may wait.
        SpecialKiboScanTask._first_check_input(self, "capture")
        if frame is None or not isinstance(frame, np.ndarray) or not frame.size:
            reason = "截图缺失或为空"
        elif not callable(getter):
            reason = "截图时间戳接口不可用"
        elif stamp is None:
            reason = "该帧/线程没有截图时间戳"
        elif isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            reason = "截图时间戳无效"
        elif stamp <= previous:
            reason = "截图时间戳重复或未递增"
        elif age < 0:
            reason = "截图时钟不一致（QPC 时间在未来）"
            if age >= -.020:
                # Keep this exact frame/stamp: another capture can be ahead again.
                # Observed ~5 ms lead does not establish its OS/clock cause.
                first_wait = not getattr(self, "_first_future_wait_logged", False)
                if first_wait:
                    self._first_future_wait_logged = True
                    self.log_info(f"WASD capture small-future WAIT: method={type(method).__name__} "
                                  f"stamp={stamp!r} age={age!r}; same frame, unchanged timestamp; "
                                  "lead limit=0.020s wait cap=0.050s/25 iterations")
                started = time.monotonic()
                for attempt, _ in enumerate(self.loop(time_out=.050, raise_if_time_out=False,
                                                       yield_frame=False)):
                    if not game_input_allowed(self):
                        raise NavigationError("等待同帧时间戳期间焦点/输入门控拒绝")
                    if attempt >= 25 or time.monotonic() - started >= .050:
                        break
                    age = time.perf_counter() - stamp
                    if not math.isfinite(age) or age < -.020:
                        break
                    if age >= 0:
                        if age <= 1.5:
                            if first_wait:
                                self.log_info(f"WASD capture small-future READY: stamp={stamp!r} "
                                              f"age={age!r}; same frame, unchanged timestamp")
                            return stamp
                        reason = "截图时间戳过旧"
                        break
                    self.sleep(min(.001, -age))
                if not game_input_allowed(self):
                    raise NavigationError("等待同帧时间戳期间焦点/输入门控拒绝")
                if first_wait:
                    self.log_info(f"WASD capture small-future REJECT: stamp={stamp!r} "
                                  f"age={age!r}; {reason}; bounded wait ended")
        elif age > 1.5:
            reason = "截图时间戳过旧"
        else:
            return stamp
        raise NavigationError(f"{reason}; method={type(method).__name__} "
                              f"stamp={stamp!r} previous={previous!r} age={age!r}")

    def _first_fresh_frames(self, time_out=15, previous=0.0):
        """Bounded, pause-aware polling; rejected frames never become evidence."""
        last_reason = None
        accepted = False
        for frame in self.loop(time_out=time_out, raise_if_time_out=False):
            if getattr(self, "_cruise_deadline", None) is not None:
                self._cruise_check_budget()
            try:
                stamp = self._first_capture(frame, previous)
            except NavigationError as exc:
                reason = str(exc)
                if "焦点/输入门控拒绝" in reason or '分辨率不符合要求' in reason:
                    raise
                # Log reason changes, not every identical rejected frame.
                category = reason.split(";")[0]
                if last_reason is None or category != last_reason.split(";")[0]:
                    self.log_info(f"WASD capture WAIT: {reason}")
                last_reason = reason
                self.sleep(.05)
                continue
            accepted = True
            last_reason = None
            previous = stamp
            yield frame, stamp
        if last_reason is not None or not accepted:
            raise NavigationError(f"等待截图超时（{time_out} 秒）：{last_reason or '无帧'}")

    def _first_fresh_frame(self):
        return next(self._first_fresh_frames(time_out=5))

    #: 按下 M/ESC 后等动画结束的固定时长（秒）。
    #:
    #: 2026-10-27 用户决定：**不要在动画过程中做识别**。开/关大地图有 0.5~1s
    #: 的淡入淡出与缩放动画，期间抓到的画面在变（实测两帧相关系数只有
    #: 0.70~0.88，正常应 >0.99），箭头可能还没画到位，识别必然不稳。
    #: 与其做复杂的"画面是否稳定"判据，不如按完键**固定等 1.5 秒**：
    #: 足够覆盖动画，逻辑简单、可预测、不会因为偶发慢帧乱跳。
    MAP_TRANSITION_ANIMATION_SECONDS = 1.5

    def _first_transition_hold_receipt(self):
        """保留 monotonic 回执；用夹取样给出 perf 区间，不假定两时钟同原点。"""
        try:
            receipt = getattr(self._flight, 'last_hold', None)
            if receipt is None:
                return None
            result, invalid = {}, []
            numeric_fields = {'requested', 'pressed_at', 'released_at', 'held_seconds'}
            for name in ('key', 'requested', 'pressed_at', 'released_at',
                         'release_confirmed', 'reason', 'held_seconds'):
                value = getattr(receipt, name, None)
                valid = (value is None or
                         (type(value) in (int, float) and math.isfinite(value)
                          if name in numeric_fields else
                          type(value) is bool if name == 'release_confirmed' else
                          type(value) is str))
                result[name] = value if valid else None
                if not valid:
                    invalid.append(name)
            if invalid:
                result['invalid_fields'] = invalid
            before = time.perf_counter()
            monotonic = time.monotonic()
            after = time.perf_counter()
            if not all(type(value) in (int, float) and math.isfinite(value)
                       for value in (before, monotonic, after)):
                result['clock_error'] = '时钟采样不是原生有限数值'
                return result
            result['clock'] = 'monotonic'
            result['clock_sample'] = dict(perf_before=before, monotonic=monotonic,
                                          perf_after=after)
            for name in ('pressed_at', 'released_at'):
                value = result[name]
                if type(value) in (int, float) and math.isfinite(value):
                    bounds = [value + before - monotonic, value + after - monotonic]
                    result[name + '_perf_bounds'] = (bounds if all(math.isfinite(v) for v in bounds)
                                                     else None)
            return result
        except Exception as exc:
            return {'error': f'{type(exc).__name__}: {exc}'}

    def _first_transition(self, target, *, fatal=True, deadline_perf=None, checkpoint=None):
        """后台只提交一次；每次成功都须来自提交完成后的新鲜源帧。"""
        self._perception_reset('map_transition')
        key = 'm' if target == 'bigmap' else 'esc'
        background = getattr(self, '_background_interaction', None)
        is_background = (background is not None
                         or getattr(self, 'config', {}).get(BACKGROUND_CONFIG_KEY, False) is True)
        started = time.perf_counter()
        deadline = min(started + 15.0, deadline_perf) if deadline_perf is not None else started + 15.0
        wait_seconds = max(0., deadline-started)
        # 旧 _first_fresh_frames 直接使用 _first_capture 的 1.5 秒门；.75 仅用于清理 Esc。
        max_frame_age = 1.5
        diagnostic = dict(target=target, key=key,
                          mode='background' if is_background else 'foreground',
                          status='waiting', timeout_seconds=wait_seconds, started_at_perf=started,
                          deadline_perf=deadline, max_frame_age_seconds=max_frame_age,
                          attempts=[], fresh_post_frames=0, fresh_world_post_frames=0,
                          rejected_frames=0, pre_dispatch_frames=0,
                          last_capture=None, last_post_capture=None, last_capture_error=None)
        self._last_transition_diagnostic = diagnostic
        report = getattr(self, '_first_report', None)
        if isinstance(report, dict):
            history = report.setdefault('map_transitions', [])
            history.append(diagnostic)
            del history[:-32]

        def status_of(resource):
            # 只读已经存在的通道；不触发懒初始化或创建替代后端。
            try:
                status = getattr(resource, 'status', None)
                return status() if callable(status) else None
            except Exception as exc:
                return {'error': f'{type(exc).__name__}: {exc}'}

        diagnostic['transport_before'] = status_of(background)
        previous, source_after = 0.0, None
        last_frame, last_category = None, None
        try:
            # 一个总等待窗口，动画等待也计入；不嵌套另一个五秒取帧循环。
            for frame in self.loop(time_out=wait_seconds, raise_if_time_out=False):
                if checkpoint is not None:
                    checkpoint()
                self._first_check_input(f'stable {target} transition')
                if time.perf_counter() >= deadline:
                    diagnostic['deadline_reached'] = True
                    break
                try:
                    stamp = self._first_capture(frame, previous)
                except NavigationError as exc:
                    # 输入/身份/预算改变须立即终止，不能归类成截图缺失后重试。
                    self._first_check_input(f'stable {target} transition')
                    reason = str(exc)
                    if '输入门控拒绝' in reason or '分辨率不符合要求' in reason:
                        raise
                    diagnostic['rejected_frames'] += 1
                    diagnostic['last_capture_error'] = reason
                    category = reason.split(';')[0]
                    if category != last_category:
                        self.log_info(f'WASD capture WAIT: {reason}')
                    last_category = category
                    self.sleep(min(.05, max(0.0, deadline - time.perf_counter())))
                    continue
                previous, last_frame, last_category = stamp, frame, None
                capture = dict(captured_at=stamp, age_seconds=time.perf_counter() - stamp)
                diagnostic['last_capture'] = capture
                if source_after is not None and stamp <= source_after:
                    diagnostic['pre_dispatch_frames'] += 1
                    continue
                # 转场是精确决策点；不拿上一帧的 TTL 分类冒充本帧结果。
                screen = self._diagnostic_screen(frame, force=True)
                if checkpoint is not None:
                    checkpoint()
                self._first_check_input(f'classified {target} transition')
                classified_at = time.perf_counter()
                capture.update(screen=screen, classified_at_perf=classified_at,
                               classification_age_seconds=classified_at - stamp)
                # OCR 可阻塞；分类完成后再核同一源帧，过期帧既不能放行也不计 fresh。
                if not 0 <= classified_at - stamp <= max_frame_age:
                    diagnostic['rejected_frames'] += 1
                    diagnostic['last_capture_error'] = '界面分类后截图时间戳过旧或时钟不一致'
                    capture['fresh_after_classification'] = False
                    if classified_at >= deadline:
                        diagnostic['deadline_reached'] = True
                        break
                    continue
                if classified_at >= deadline:
                    diagnostic['deadline_reached'] = True
                    break
                capture['fresh_after_classification'] = True
                if source_after is not None:
                    diagnostic['fresh_post_frames'] += 1
                    diagnostic['last_post_capture'] = capture
                    if screen == 'world':
                        diagnostic['fresh_world_post_frames'] += 1
                if screen == target:
                    # 迟到的目标帧也立即接受，绝不再按 M 将已打开的地图关掉。
                    diagnostic['status'] = 'confirmed' if source_after is not None else 'already_target'
                    return
                if source_after is not None and (is_background or checkpoint is not None
                                                 or time.perf_counter() - source_after < 2.0):
                    self.sleep(min(.2, max(0.0, deadline - time.perf_counter())))
                    continue
                self._first_check_input(f'stable {target} transition')
                # 过图加载幽灵窗口恢复后，_flight 内部可能残留先前的 cancel 标记；
                # 此处已通过 _first_check_input 前台与运行状态校验，按 M/Esc 切图前先清掉残留取消态。
                if (checkpoint is None and getattr(self, '_flight', None) is not None
                        and getattr(self._flight, '_cancel', None) is not None
                        and self._flight._cancel.is_set()
                        and game_input_allowed(self)
                        and hasattr(self._flight, 'reset_cancel')):
                    self._flight.reset_cancel()
                # 重试也需留足按键和完整动画；不能在总预算末端再开启一轮等待。
                if deadline - time.perf_counter() < .05 + self.MAP_TRANSITION_ANIMATION_SECONDS:
                    diagnostic['retry_budget_exhausted'] = True
                    break
                attempt = dict(hold_started_at_perf=time.perf_counter(), requested_seconds=.05)
                diagnostic['attempts'].append(attempt)
                try:
                    if checkpoint is None:
                        accepted = self._flight.hold(key, .05)
                    else:
                        # 只读截止/所有权，不等待新截图；按下前再次检查。
                        def transition_guard():
                            checkpoint(transition_key=key)
                            return True
                        accepted = self._flight.hold(key, .05, screen_guard=transition_guard)
                finally:
                    # hold 返回位于实际 down/up 之后；用此更严格的 perf 界限过滤源帧。
                    # 回执 pressed_at 在输入 API 前登记，只作时序诊断，不作新帧下界。
                    source_after = time.perf_counter()
                    attempt['hold_returned_at_perf'] = source_after
                    attempt['source_after_perf'] = source_after
                    attempt['hold_receipt'] = self._first_transition_hold_receipt()
                    attempt['transport_after'] = status_of(background)
                attempt['accepted'] = bool(accepted)
                if not accepted:
                    raise NavigationError('地图切换被中断')
                # 按键后先等动画；意外阻塞已耗尽总预算时只留诊断，不再追加完整等待。
                self.sleep(min(self.MAP_TRANSITION_ANIMATION_SECONDS,
                               max(0.0, deadline - time.perf_counter())))

            if last_frame is not None:
                try:
                    write_image(self._first_out / f'stability_timeout_{target}.png', last_frame)
                except Exception:
                    pass
            probe = (diagnostic['last_post_capture'] or diagnostic['last_capture'] or {}).get('screen', '?')
            if is_background and diagnostic['attempts']:
                count = diagnostic['fresh_post_frames']
                if not count:
                    diagnostic['status'] = 'no_post_dispatch_frame'
                    detail = '截图无新帧：按键后没有通过新鲜度校验的源帧，不能判定游戏是否接收后台窗口消息'
                elif diagnostic['fresh_world_post_frames']:
                    diagnostic['status'] = 'background_response_unverified'
                    detail = '游戏未响应后台窗口消息：新鲜世界帧仍未见目标界面（尚未验证支持）'
                else:
                    diagnostic['status'] = 'target_unconfirmed'
                    detail = '后台窗口消息后的新鲜源帧未确认目标界面（尚未验证支持）'
                message = (f'{detail}；目标 {target}；fresh postframes={count}；'
                           f'world postframes={diagnostic["fresh_world_post_frames"]}；'
                           f'最后探测 {probe}；仅提交一次，可由用户手动重试')
            elif diagnostic['last_capture'] is None:
                diagnostic['status'] = 'no_initial_frame'
                message = '截图无新帧：未取得可验证的初始源帧，地图切换按键未发送'
            else:
                diagnostic['status'] = 'timeout'
                message = (f'画面稳定等待超时（探测读到“{probe}”；按键 {key} '
                           f'{"已提交" if source_after is not None else "未发送"}）')
            if fatal:
                raise NavigationError(message)
            self.log_info(f'{message}；continuing (non-fatal)', notify=True)
        except NavigationError as exc:
            if diagnostic['status'] == 'waiting':
                diagnostic['status'] = 'interrupted'
            diagnostic['error'] = str(exc)
            if fatal:
                raise
            self.log_info(f'screen transition to {target} interrupted: {exc}; continuing (non-fatal)')
        finally:
            diagnostic['transport'] = status_of(background)
            diagnostic['capture_backend'] = status_of(getattr(self, '_capture', None))
            diagnostic['finished_at_perf'] = time.perf_counter()

    def _first_failure_close_map(self):
        """One fresh probe, one optional Esc; never wait for a state transition."""
        try:
            if not game_input_allowed(self):
                self.log_info("WASD map cleanup skipped: input not authorized; no Esc sent")
                return
            for frame, stamp in self._first_fresh_frames(time_out=.5):
                if (self._diagnostic_screen(frame) == "bigmap"
                        and 0 <= time.perf_counter() - stamp <= .75
                        and game_input_allowed(self)):
                    self.log_info("WASD failure cleanup: close map only; observation failed, no movement authorized")
                    self._flight.hold("esc", .05)
                return
        except Exception as exc:
            self.log_info(f"WASD map cleanup skipped: {exc}")

    def _cruise_check_budget(self, reserve=0):
        """巡航墙钟预算：仅当上游显式设定 _cruise_deadline 时生效。"""
        if self._cruise_deadline is None:
            return
        if time.perf_counter() + reserve >= self._cruise_deadline:
            raise NavigationError("巡航总时长预算用尽")

    def _patrol_budget(self):
        resolution_failure = getattr(self, '_patrol_resolution_failure', None)
        if resolution_failure:
            self._flight.release_all()
            raise NavigationError(resolution_failure)
        for key, snapshot in ((MINIMAP_MASK_CONFIG_KEY, getattr(self, '_patrol_mask_snapshot', None)),
                              (BACKGROUND_CONFIG_KEY, getattr(self, '_background_requested', None))):
            if snapshot is not None and self.config.get(key, False) is not snapshot:
                self._flight.release_all()
                raise NavigationError(f'{key}已变更；请停止后重新开始')
        perception = getattr(self, '_perception_run_snapshot', None)
        if perception is not None:
            selected_mode = self.config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING)
            selected_ref = '' if selected_mode == PERCEPTION_EXISTING else self.config.get(PERCEPTION_MODEL_KEY, '')
            if (selected_mode, selected_ref) != (perception['mode'], perception['model_ref']):
                self._flight.release_all()
                raise NavigationError('发现识别方式或模型已变化；请停止后重新开始')
        experiment_selection = getattr(self, '_patrol_experiment_selection', None)
        if experiment_selection is not None:
            try:
                unchanged = experiment_registry.selection(self.config) == experiment_selection
            except ValueError:
                unchanged = False
            if not unchanged:
                self._flight.release_all()
                raise NavigationError('推荐导航模块选项已变更；请停止后重新开始')
        scheme = getattr(self, '_patrol_scheme_snapshot', None)
        if scheme is not None and self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) != scheme:
            self._flight.release_all()
            raise NavigationError('镜头导航方案已变更；请停止后重新开始')
        two_stage = getattr(self, '_patrol_two_stage_snapshot', None)
        if two_stage is not None and self.config.get(TWO_STAGE_CONFIG_KEY, False) is not two_stage:
            self._flight.release_all()
            raise NavigationError(f'{config_label(TWO_STAGE_CONFIG_KEY)}已变更；请停止后重新开始')
        recovery = getattr(self, '_patrol_recovery_snapshot', None)
        if recovery is not None and self.config.get(RECOVERY_CONFIG_KEY, False) is not recovery:
            self._flight.release_all()
            raise NavigationError(f'{config_label(RECOVERY_CONFIG_KEY)}已变更；请停止后重新开始')
        camera_course = getattr(self, '_patrol_camera_course_snapshot', None)
        if camera_course is not None and self.config.get(CAMERA_COURSE_CONFIG_KEY, False) is not camera_course:
            self._flight.release_all()
            raise NavigationError(f'{config_label(CAMERA_COURSE_CONFIG_KEY)}已变更；请停止后重新开始')
        settings = getattr(self, '_patrol_control_settings', None)
        if settings is not None and self._patrol_control_config() != settings:
            self._flight.release_all()
            raise NavigationError('巡航控制设置已变更；请停止后重新开始')
        if getattr(self, "_patrol_interrupted", False):
            raise NavigationError("巡航已暂停/停止；重新开始即可继续今天未完成的点位")
        if time.perf_counter() >= self._patrol_deadline:
            raise NavigationError("巡航总时长预算用尽")
        if (self.config.get("运行模式") not in ("录制模式", "全地图巡航")
                or self._wasd_context_now() != self._wasd_context):
            raise NavigationError("短巡航开关或上下文已变更")
        self._first_check_input("short patrol")

    #: TP 落地主界面按钮的最低匹配分。实测 25 张落地帧 0.88~0.98，加载画面 0.00~0.34。
    TP_ARRIVAL_HUD_MIN_SCORE = 0.7
    #: 没看到加载画面时，点传送后至少等这么久才认落地（防把传送前的旧画面当落地）。
    TP_ARRIVAL_MIN_WAIT_SECONDS = 6.0

    def _world_hud_score(self, frame):
        """主界面按钮匹配分；特征不可用返回 None。"""
        from src.data.main_hud import MAIN_HUD_FEATURE, main_hud_white_mask
        try:
            hit = self.find_one(MAIN_HUD_FEATURE, frame=frame, threshold=0,
                                mask_function=main_hud_white_mask)
        except (ValueError, KeyError, AttributeError, cv2.error) as exc:
            self.log_info(f"world HUD feature unavailable: {exc}")
            return None
        score = getattr(hit, 'confidence', None) if hit is not None else 0.
        try:
            score = float(score)
        except (TypeError, ValueError):
            return None
        return score if math.isfinite(score) else None

    #: 识别回调里完整预算检查的最小间隔（秒）。
    RECOGNITION_BUDGET_INTERVAL_SECONDS = 0.15

    def _patrol_recognition_budget(self, interval=None):
        """给识别内循环用的取消检查：完整 ``_patrol_budget`` 每 0.15 秒最多跑一次。

        完整检查要枚举全部顶层窗口找游戏句柄（实测约 6 毫秒/次，开的窗口越多越慢），
        而大地图定位一帧会回调 4000 多次。实机 2026-10-31：单次开图定位 10~12 秒，
        采集时刻超过 8 秒被判过期，最终重锚被拒、航线停止。暂停/停止标志很便宜，每次都查。
        """
        interval = self.RECOGNITION_BUDGET_INTERVAL_SECONDS if interval is None else interval
        last = [None]

        def check():
            if getattr(self, "_patrol_interrupted", False):
                raise NavigationError("巡航已暂停/停止；重新开始即可继续今天未完成的点位")
            now = time.perf_counter()
            if last[0] is None or now - last[0] >= interval:
                self._patrol_budget()
                last[0] = time.perf_counter()
        return check

    def _patrol_world_guard(self):
        """Fresh world-frame gate; recognition and disk IO run outside the input heartbeat."""
        from src.image.flight_pixel_detector import detect_flight_pixels
        self._patrol_budget()
        self._patrol_guard_flight_status = 'unavailable'
        self._patrol_guard_failure = None
        reason = '没有合格的世界画面'
        for _grace in range(4):
            try:
                frame = self.next_frame()
                stamp = self._first_capture(frame)
            except NavigationError as exc:
                if ('焦点/输入门控拒绝' in str(exc) or '预算用尽' in str(exc)
                        or '分辨率不符合要求' in str(exc)):
                    raise
                reason = str(exc)
                frame, stamp = None, None
            if frame is not None and stamp is not None:
                age_ok = 0 <= time.perf_counter()-stamp <= 1.5
                screen = self._diagnostic_screen(frame) if age_ok else 'stale'
                reason = f'画面状态={screen}'
                if age_ok and screen == "world":
                    self._patrol_last_world_frame = frame
                    self._patrol_last_world_stamp = stamp
                    self._patrol_remember_failure_frame(frame, kind='latest_world', captured_at=stamp,
                                                       details={'screen': 'world'})
                    if frame.shape[:2] == (1080, 1920):
                        self._patrol_guard_flight_status = detect_flight_pixels(frame).status
                    return True
            self.sleep(.05)
        capture = getattr(self, '_capture', None)
        status = getattr(capture, 'status', None)
        diagnostics = {}
        if callable(status):
            try:
                value = status()
                diagnostics = {key: value.get(key) for key in
                               ('requested', 'active', 'last_error', 'read_ms', 'frame_age_ms')}
            except Exception as exc:
                diagnostics = {'status_error': type(exc).__name__}
        self._patrol_guard_failure = dict(at=time.perf_counter(), reason=reason, capture=diagnostics)
        report = getattr(self, '_first_report', None)
        if isinstance(report, dict):
            report['last_world_guard_failure'] = self._patrol_guard_failure
        self.log_info(f'world guard rejected: {reason}; capture={diagnostics}')
        return False

    def _patrol_cruise_guard(self):
        """Horizontal patrol input requires the flight HUD on the same fresh frame."""
        ok = self._patrol_world_guard()
        if not ok:
            return False
        if self._patrol_guard_flight_status != 'airborne':
            self.log_info(f"cruise guard: flight status is {self._patrol_guard_flight_status}")
            return False
        return True

    def _patrol_ground_guard(self):
        """Ground-walk input only needs a fresh world frame; flight HUD is
        expected to be ABSENT in no-fly multiplayer zones, so requiring the
        airborne dots here would deadlock the walk."""
        return self._patrol_world_guard()

    def _special_frame_source(self, frame, stamp=None):
        """在原 ndarray 复制前冻结 registry 身份和运行上下文。"""
        journal = getattr(self, '_discoveries', None)
        if journal is None or not (journal.shared_icon_tracking_enabled or journal.site_binding_enabled):
            return None
        run_id = self._first_out.name
        route_id = getattr(self, '_patrol_active_route_id', None)
        context = (run_id, route_id, str(journal.map_id))
        previous = getattr(self, '_shared_icon_source_context', None)
        if previous is not None and previous != context:
            self._perception_reset('route_or_map_changed')
        self._shared_icon_source_context = context
        metadata = self.metadata_for_frame(frame)
        if stamp is None and metadata is not None:
            stamp = metadata.timestamp
        valid = metadata is not None and metadata.timestamp == stamp
        trial = getattr(self, '_perception_trial', None)
        source = dict(frame_id=f'{run_id}:{metadata.sequence}' if valid else None,
            captured_at=stamp, run_id=run_id, route_id=route_id, map_id=str(journal.map_id),
            epoch=trial.epoch if trial is not None else None, icon_epoch=journal.shared_icon_epoch)
        if valid:
            journal.register_icon_source(source)
        return source

    def _special_capture(self, frame, *, force=False, pose=None, pose_error=None,
                         pose_verified=False, frame_stamp=None, source_context=None):
        """旧模式原路执行；新模块与试验携带来源帧和当时位姿。"""
        journal = getattr(self, '_discoveries', None)
        if journal is None:
            return
        trial = getattr(self, '_perception_trial', None)
        shared = journal.shared_icon_tracking_enabled or journal.site_binding_enabled
        if pose is None:
            if trial is None and not shared:
                pose = getattr(self, '_special_pose', None)
            pose_verified = False
        error = (getattr(self, '_special_pose_error', 0.)
                 if pose_error is None and trial is None and not shared else pose_error)
        if trial is None and not shared:
            journal.capture(frame, force=force, pose=pose, pose_error=error,
                            pose_verified=pose_verified, frame_stamp=frame_stamp)
            return
        if shared and source_context is None:
            source_context = self._special_frame_source(frame, frame_stamp)
            if frame_stamp is None:
                frame_stamp = source_context.get('captured_at')
        frame_id = None
        route_id = getattr(self, '_patrol_active_route_id', None)
        if source_context is not None:
            valid = (source_context.get('captured_at') == frame_stamp
                     and source_context.get('run_id') == self._first_out.name
                     and source_context.get('route_id') == route_id)
            if trial is not None:
                valid = valid and source_context.get('epoch') == trial.epoch
            if shared:
                valid = (valid and source_context.get('icon_epoch') == journal.shared_icon_epoch
                         and source_context.get('map_id') == str(journal.map_id))
            if not valid:
                if shared:
                    key = 'shared_icon_tracking' if journal.shared_icon_tracking_enabled else 'fixed_site_binding'
                    journal.report[key]['diagnostics'] = {'status': 'source_context_mismatch'}
                return
            frame_id = source_context.get('frame_id')
        else:
            metadata = self.metadata_for_frame(frame)
            if metadata is not None:
                frame_id = f'{self._first_out.name}:{metadata.sequence}'
                if frame_stamp is None:
                    frame_stamp = metadata.timestamp
                elif metadata.timestamp != frame_stamp:
                    frame_id = None
        if trial is None:
            journal.capture(frame, force=force, pose=pose, pose_error=error,
                pose_verified=pose_verified, frame_stamp=frame_stamp, frame_id=frame_id,
                run_id=self._first_out.name, route_id=route_id)
            return
        trial.capture(journal, frame, force=force, pose=pose, pose_error=error,
                      pose_verified=pose_verified, frame_stamp=frame_stamp,
                      frame_id=frame_id, route_id=route_id)
        status = trial.diagnostics(full=False)
        self.info_set('发现识别', '试验蛋识别不可用' if status['status'] == 'unavailable'
                      else PERCEPTION_LABELS[trial.mode]+' · CPU开发候选')

    def _special_flush(self):
        held = getattr(self._flight, "_held_keys", set())
        if isinstance(held, set) and held:
            return  # Failed release is not permission for disk IO while moving.
        journal = getattr(self, "_discoveries", None)
        trial = getattr(self, '_perception_trial', None)
        aa = False
        if callable(getattr(type(trial), 'quiesce', None)):
            from src.perception.aa_session import AATrialSession
            aa = isinstance(trial, AATrialSession)
        if aa:
            if getattr(self, '_perception_close_pending', False):
                return
            if getattr(journal, 'site_binding_enabled', False) is True:
                journal.drain_binding_fixes()
            if journal is not None and trial.flush_discoveries(journal, timeout=.5) is False:
                raise NavigationError('推荐导航发现线程未暂停，未刷盘；请停止后检查')
            if trial.flush(self._first_out, timeout=.5) is False:
                raise NavigationError('推荐导航试验证据写入未完成；请停止后检查')
            if trial.resume() is False:
                raise NavigationError('推荐导航发现线程未恢复')
            return
        if journal is not None:
            if getattr(journal, 'site_binding_enabled', False) is True:
                journal.drain_binding_fixes()
            journal.flush()
        if trial is not None and not getattr(self, '_perception_close_pending', False):
            try:
                trial.flush(self._first_out)
            except Exception as exc:
                self._first_report.setdefault('perception_trial_write_error', str(exc))

    def _patrol_ensure_route_corridor(self, world_map, route):
        """Pre-flight corridor image check: reuse the stored crop or re-capture.

        走廊图 = 从本地底图按航线 bbox+margin 裁剪的 PNG（原始像素，不放大），
        网页保存航线时已预生成；这里兜底：缺失 / 底图更新（sha256 变化）/
        航线改动超阈值时现场重裁。**注意这只落盘诊断图，不改变匹配数据**——
        matcher 仍从同一张底图现裁，分数不会因本方法变化。matcher 构造失败
        时本方法不阻断（走廊图是附带产物，不是匹配依赖）。
        """
        import hashlib
        from src.map.route_corridor import (CorridorError, capture_corridor, check_corridor,
                                            corridor_path, prune_corridors)
        waypoints = [(float(entry['x']), float(entry['y'])) for entry in route]
        if not waypoints:
            return None
        route_id = str(getattr(self, '_patrol_active_route_id', '') or '')
        if not route_id:
            # 自动规划航线没有稳定 ID：用航点坐标哈希当 ID，同一天同航线复用。
            digest = hashlib.sha256(
                json.dumps([[round(x, 2), round(y, 2)] for x, y in waypoints],
                           ensure_ascii=False).encode('utf-8')).hexdigest()[:12]
            route_id = f"auto-{digest}"
        out_path = corridor_path(self.storage_root / OUTPUT_DIR, self._patrol_map_id, route_id)
        base_path = world_map.base_image_path
        if base_path is None:
            return None
        status = check_corridor(out_path, base_path, waypoints)
        record = {"route_id": route_id, "status": status["status"], "reason": status["reason"],
                  "path": str(out_path)}
        if status["status"] != "valid":
            try:
                world_size = getattr(world_map, 'world_size', (2048, 2048))
                info = capture_corridor(base_path, world_size, waypoints,
                                        self._patrol_units, out_path)
                record.update(status="captured", captured_from=status["status"],
                              bbox_world=list(info["bbox_world"]),
                              source_sha256=info["source_sha256"],
                              width=info["width"], height=info["height"])
                self.log_info(f"route corridor captured ({record['captured_from']}): "
                              f"{out_path} [{info['width']}x{info['height']}]")
            except (CorridorError, OSError, ValueError, TypeError) as exc:
                record.update(status="capture_failed", reason=str(exc))
                self.log_info(f"route corridor capture failed: {exc}")
            removed = prune_corridors(self.storage_root / OUTPUT_DIR, self._patrol_map_id)
            if removed:
                record["pruned"] = removed
        else:
            self.log_info(f"route corridor valid, reusing stored crop: {out_path}")
        try:
            report = getattr(self, '_first_report', None)
            if isinstance(report, dict):
                report.setdefault('route_corridors', []).append(record)
        except AttributeError:
            pass
        return record

    _base_image_cache_lock = threading.Lock()

    @staticmethod
    def _patrol_load_base_image(world_map):
        """Per-process base-image cache: 8192px PNG costs ~1.9s/201MB per read.

        One full-map run re-reads the same file per route (matcher + corridor
        + registrar); the cache turns ~25 reads into 1. Corridor captures and
        this cache share the same imdecode result; nothing mutates the array
        (matchers crop/resize into private buffers).
        """
        path = Path(world_map.base_image_path).resolve()
        def version():
            stat = path.stat()
            return (str(path), stat.st_mtime_ns, stat.st_ctime_ns,
                    stat.st_size, stat.st_dev, stat.st_ino)
        with SpecialKiboScanTask._base_image_cache_lock:
            try:
                key = version()
            except OSError:
                SpecialKiboScanTask._base_image_cache = None
                return None
            cache = getattr(SpecialKiboScanTask, '_base_image_cache', None)
            if cache is not None and cache[0] == key:
                return cache[1]
            from src.image.detection_assets import read_image
            base = read_image(path, cv2.IMREAD_COLOR)
            try:
                unchanged = version() == key
            except OSError:
                unchanged = False
            # Failed/transitionally replaced images are never sticky cache hits.
            SpecialKiboScanTask._base_image_cache = ((key, base)
                                                      if base is not None and unchanged else None)
            return base if unchanged else None

    def _patrol_build_minimap_matcher(self, world_map, route, *, timeline_only=False):
        """Construct one MinimapLocalMatcher per route; failures disable minimap.

        素材/配置问题（底图缺失、航线为空）不改变策略语义：构造失败时
        ``_minimap_matcher=None``，混合模式表现为仅大地图，仅小地图模式在
        下一次脉冲循环里直接报错（纯模式不静默回退大地图）。
        """
        from src.image.minimap_local import MinimapLocalMatcher
        use_b = not timeline_only and self._patrol_wasd_b_selected()
        if not self._patrol_close_wasd_b():
            raise NavigationError('固定镜头基准导航 上条航线定位线程尚未退出；停止重建')
        self._minimap_matcher = None
        try:
            base = self._patrol_load_base_image(world_map)
            if base is None:
                raise ValueError("小地图底图不可用")
            waypoints = [(float(entry['x']), float(entry['y'])) for entry in route]
            radius_m = float(getattr(getattr(world_map, 'minimap', None), 'radius_m', 60.) or 60.)
            # 图标独立锚定（locate_landmark 的地标表）：世界坐标固定且在小地图
            # 上恒以高饱和色显示的要素 —— 奇波对决 Boss（红圈）与采石场/伐木场
            # 等探索建筑（青蓝水晶图标）。地形匹配在采矿场等区域持续失效时，
            # 图标质心偏移是独立的第二位置证据源（功能早已实现但从未接线）。
            landmarks = [((float(b['x']), float(b['y'])), 'red_ring') for b in world_map.bosses]
            for entry in getattr(self._patrol_catalog, 'excluded', ()):
                source = entry.get('source') or {}
                title = str(source.get('title') or '')
                point = source.get('point')
                if point and any(k in title for k in ('采石场', '伐木场', '采矿场')):
                    landmarks.append(((float(point['x']), float(point['y'])), 'blue_crystal'))
            # 水晶/采矿场等强图标干扰区可开「小地图图标遮挡掩膜」：把小地图上
            # 高饱和 UI 图标（奇波蛋金圈、蓝/红 boss 圈、蓝水晶）从匹配掩膜
            # 挖除。默认关——离线实测对弱纹理帧是净伤害，建议只在干扰区航线开。
            self._minimap_matcher = MinimapLocalMatcher(
                base, waypoints, units_per_meter=self._patrol_units, radius_m=radius_m,
                base_world_size=float(world_map.world_size[0]), landmarks=landmarks,
                occlusion_mask=bool(self.config.get("小地图图标遮挡掩膜", False)))
            if use_b:
                from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer
                from src.autopilot.wasd_perception import WasdBPerception
                self._patrol_wasd_b_arrow_reader()
                self._wasd_b_perception = WasdBPerception(
                    SiftCorridorLocalizer(CorridorImage.from_matcher(self._minimap_matcher, base),
                        icon_mask_enabled=self.config.get(MINIMAP_MASK_CONFIG_KEY, False)),
                    session_id=getattr(self, '_wasd_session', None),
                    route_id=getattr(self, '_patrol_active_route_id', None))
                self._wasd_b_perception.reset(after=time.perf_counter())
                self.log_info('固定镜头基准导航感知：autopilot_arrow + minimap_sift；固定镜头八方向和 MotionLearning')
                self._patrol_wasd_b_report()
        except Exception as exc:
            self._minimap_matcher = None
            if use_b:
                raise NavigationError(f'固定镜头基准导航 感知构造失败：{exc}') from exc
            self.log_info(f"minimap matcher unavailable; minimap strategy disabled: {exc}")
        return self._minimap_matcher

    def _patrol_minimap_locate(self, frame):
        """One reused-frame minimap coarse localization, piggybacking on the
        special-icon capture cadence (~0.35s): no extra capture, no new threads.

        Score tiers describe navigation usability, not absolute accuracy:
        trusted >= 可信分数; [警戒, 可信) = coarse-only, half vote toward the
        low-score streak; below 警戒 = full vote. Neither a high score nor
        stable tracking provides absolute calibration or a zero-error pose.
        Consecutive low scores retain the existing strategy-specific fallback.
        """
        if getattr(self, '_patrol_wasd_b_selected', lambda: False)():
            return self._patrol_wasd_b_locate()
        cfg = self._patrol_strategy_cfg
        matcher = self._minimap_matcher
        self._minimap_pose = None
        self._minimap_pose_stamp = None
        self._minimap_pose_quality = None
        if matcher is None or frame is None or getattr(frame, 'ndim', 0) < 2:
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            return False
        world_visible = self._diagnostic_screen(frame) == "world"
        prediction = getattr(self, '_minimap_prediction', None)
        if prediction is None:
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            return False
        try:
            result = matcher.locate(frame, world_visible=world_visible,
                threshold=cfg['watch'],
                occlusion_mask=bool(self.config.get("小地图图标遮挡掩膜", False)),
                prior_world=prediction,
                max_distance_units=self._minimap_search_radius)
        except Exception as exc:
            self.log_info(f"minimap locate failed: {exc}")
            result = None
        self._minimap_localizations += 1
        if result is None:
            if self._patrol_minimap_landmark_locate(matcher, frame, world_visible):
                return True
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            return False
        (x, y), score, method = result
        if (not all(math.isfinite(v) for v in (x, y, score))
                or math.dist((x, y), prediction) > self._minimap_search_radius):
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            return False
        self.log_info(f"minimap score={score:.3f} method={method} "
                      f"pos=({x:.0f},{y:.0f}) trusted={cfg['trusted']} watch={cfg['watch']}")
        if score >= cfg["trusted"]:
            self._minimap_prior = ((float(x), float(y)), self._minimap_last_attempt_stamp)
            self._minimap_search_radius = 12. * self._patrol_units

        # ── 低分稳定区自适应（用户 202 反馈：全程低分但频繁开大地图）──
        # 关键区分"匹配分低"与"定位不稳"：分数是底图渲染差异的天花板（湖区
        # 0.25-0.5），但定位仍稳定收敛（离线复现同帧同位）。统计连续定位的
        # 空间一致性——相邻两次定位位移是否与持键速度吻合。稳定 → 周期锚定
        # 间隔拉长、盲推预算放宽（dead-reckoning 的漂移被这些帧持续纠正）。
        self._patrol_track_localization_stability(x, y)
        self._minimap_pose_quality = minimap_localization_quality(
            score=score, trusted_score=cfg['trusted'], watch_score=cfg['watch'],
            units_per_meter=self._patrol_units, method=method,
            captured_at=self._minimap_last_attempt_stamp)
        self._minimap_pose_error = self._minimap_pose_quality.uncertainty_units

        if score >= cfg["trusted"]:
            self._minimap_pose = (float(x), float(y))
            self._minimap_low_streak = 0
            self._minimap_watch_only_streak = 0
            return True
        if score >= cfg["watch"]:
            # Coarse-only: usable for cursor advance, never daily confirmation.
            self._minimap_pose = (float(x), float(y))
            # The same uncalibrated allowance applies even to high-score fixes.
            self._minimap_low_streak += .5
            self._minimap_watch_only_streak += .5
            return True
        if self._patrol_minimap_landmark_locate(matcher, frame, world_visible):
            return True
        self._minimap_low_streak += 1
        self._minimap_watch_only_streak += 1
        return False

    def _patrol_wasd_b_locate(self):
        """只领取原生结果；不等待、不调用 NCC，也不把 pending 计为低分。"""
        from src.map.localization_quality import sift_localization_quality
        provider = getattr(self, '_wasd_b_perception', None)
        if provider is None or provider.closed:
            raise NavigationError('固定镜头基准导航 感知器未就绪；不回退已停用导航')
        if (provider.session_id, provider.route_id) != (
                getattr(self, '_wasd_session', None), getattr(self, '_patrol_active_route_id', None)):
            raise NavigationError('固定镜头基准导航 运行/航线已变化；拒绝旧定位结果')
        result = provider.take()
        if result is None:
            return False
        stamp, frame_id = self._patrol_wasd_b_frame_identity(result.frame)
        if (stamp, frame_id) != (result.fix.captured_at, result.frame_id):
            provider.reject('source_frame_mismatch')
            return False
        fix = result.fix
        self._minimap_localizations += 1
        self.log_info(f'WASD A SIFT accepted={fix.accepted} sigma={fix.sigma:.2f} '
                      f'inliers={fix.inliers} second={fix.second} matches={fix.matches} '
                      f'captured_at={fix.captured_at} reason={fix.reason or "accepted"}')
        if not fix.accepted:
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            self._minimap_pose = self._minimap_pose_stamp = self._minimap_pose_quality = None
            self._minimap_pose_frame = None
            return False
        from skibo.hud_evidence import remember_source_fix
        remember_source_fix(self, fix.position, fix.captured_at, source='wasd_sift')
        self._minimap_pose_quality = sift_localization_quality(fix)
        self._minimap_pose = tuple(float(value) for value in fix.position)
        self._minimap_pose_stamp = float(fix.captured_at)
        self._minimap_pose_frame = result.frame
        self._minimap_pose_error = self._minimap_pose_quality.uncertainty_units
        self._minimap_prior = (self._minimap_pose, self._minimap_pose_stamp)
        self._minimap_search_radius = 12. * self._patrol_units
        self._minimap_new_pose = True
        self._minimap_low_streak = self._minimap_watch_only_streak = 0
        self._patrol_track_localization_stability(*self._minimap_pose, captured_at=self._minimap_pose_stamp)
        return True

    def _patrol_wasd_b_frame_hook(self, frame, estimate, *, cadence_seconds):
        provider = getattr(self, '_wasd_b_perception', None)
        # 领取先于 0.35 秒提交节流，避免已完成的结果在节流期间过期。
        self._patrol_minimap_locate(frame)
        now = time.perf_counter()
        pose_stamp = getattr(self, '_minimap_pose_stamp', None)
        if pose_stamp is not None and not 0 <= now - pose_stamp <= .75:
            self._minimap_pose = self._minimap_pose_stamp = self._minimap_pose_quality = None
            self._minimap_pose_frame = None
            self._minimap_new_pose = False
        stamp, frame_id = self._patrol_wasd_b_frame_identity(frame)
        if (stamp is None or stamp != getattr(self, '_patrol_last_world_stamp', None)
                or not 0 <= now - stamp <= .75):
            provider.reject('current_frame_mismatch_or_stale')
        elif self._diagnostic_screen(frame) != 'world':
            provider.reject('screen_not_world')
        else:
            character = getattr(self, '_wasd_b_character', None) or {}
            if stamp != character.get('captured_at'):
                self._patrol_wasd_b_arrow(frame, stamp, frame_id)
            previous = getattr(self, '_minimap_last_check_at', None)
            if previous is None or now - previous >= cadence_seconds:
                if self._minimap_prior is not None and provider.submit(frame, stamp,
                        frame_id=frame_id, prior=estimate.as_tuple(),
                        search_radius=self._minimap_search_radius, now=now):
                    self._minimap_last_check_at = now
                    self._minimap_last_attempt_stamp = stamp
        self._patrol_wasd_b_report()
        # 结果可能对应旧帧；由连续运动消费者按 fix.captured_at 补算位移。
        return estimate

    # ── 低分稳定区自适应（2026-10-05 用户 202 反馈） ──────────────────
    #: 相邻定位允许的最大"非速度位移"（单位）：超过视为空间失配，清空稳定窗。
    #: 相邻定位允许的最大"非速度位移"（米）：超过视为空间失配，清空稳定窗。
    LOC_STABILITY_JUMP_METERS = 12.
    #: 稳定窗内最少样本数：达到后即确认"定位连续"，允许拉长锚定间隔与盲推预算。
    LOC_STABILITY_MIN_SAMPLES = 5
    #: 稳定后的周期锚定间隔上限（秒）：60 → 180。湖区全程低分时减少大地图占空比。
    LOC_STABILITY_MAX_INTERVAL_S = 180.
    #: 稳定后盲推预算放宽（秒 / 米）：dead-reckoning 漂移被稳定定位帧持续纠正。
    LOC_STABILITY_BLIND_SECONDS = 25.
    LOC_STABILITY_BLIND_DISTANCE_METERS = 250.

    def _patrol_track_localization_stability(self, x, y, *, captured_at=None):
        """Record one localization and judge spatial consistency with the last.

        分数低不等于定位差：湖区的底图渲染差异把 NCC 分数压到 0.25-0.5，但
        定位帧仍稳定收敛（离线同帧复现验证）。若相邻两次定位的位移可以用
        当前飞行速度解释（不超速度上限 × 采样间隔 + 跳变余量），说明定位在
        连续跟踪同一条轨迹——这正是"可以少开大地图、多信任盲推"的证据。
        空间跳变（假峰切换）则立即清空窗口，回到保守节奏。
        """
        samples = getattr(self, '_patrol_loc_stability_samples', None)
        if samples is None:
            samples = self._patrol_loc_stability_samples = []
        now = time.perf_counter() if captured_at is None else captured_at
        speed = getattr(self, '_patrol_current_speed', None)
        if speed is None or speed <= 0:
            controller = getattr(self, '_patrol_controller', None)
            speed = getattr(controller, 'speed', 10. * self._patrol_units)
        jump_allowance = self.LOC_STABILITY_JUMP_METERS * self._patrol_units
        if samples:
            last_x, last_y, last_at = samples[-1]
            dt = max(0., now - last_at)
            moved = math.hypot(x-last_x, y-last_y)
            if moved > max(jump_allowance, speed * dt * 1.6 + jump_allowance):
                samples.clear()
        samples.append((x, y, now))
        # 只保留最近 30 秒窗口。
        cutoff = now - 30.
        while samples and samples[0][2] < cutoff:
            samples.pop(0)

    def _patrol_localization_stable(self):
        """True when the recent localization window is spatially consistent."""
        samples = getattr(self, '_patrol_loc_stability_samples', [])
        return len(samples) >= self.LOC_STABILITY_MIN_SAMPLES

    def _patrol_watch_blend_weight(self):
        """watch 档定位在融合估计里的权重（0=全信盲推，1=全信小地图）。

        默认 0.3：小地图噪声把估计往回拽是 2026-10-27 用户实测的主要痛点，
        调低此值（高级设置「小地图watch融合权重」）即可减少回飞；
        调高则更快贴小地图，但假峰伤害也更大。
        """
        raw = self.config.get("小地图watch融合权重", 0.3)
        try:
            w = float(raw)
        except (TypeError, ValueError):
            w = 0.3
        return min(1.0, max(0.0, w))

    def _patrol_periodic_interval_now(self, base_interval):
        """Adaptive periodic-anchor interval: stretch when localization is stable.

        用户 202 的 8 次大地图全部来自 60s 周期到点（低分连击从未触发）——
        大地图锚定在校准残差 23-40 单位间抖动，本身就在污染小地图稳定估计。
        定位空间稳定 ≥5 样本后按比例拉长间隔（最长 180s），把大地图占空比
        从 ~1/3 压到 ~1/10，全程低分区域也能连续飞。

        2026-10-27 上限从 180s 收紧到 90s：实机 206 一条 153s 的航线一批
        飞完、中途零次校准，"今日已访问"绿点全程只有 TP 落点那几个——
        绿点只在校准点写入，间隔无限拉长等于绿点断供。90s 保证任何
        航线中途至少校准 1 次，绿点随之批量增长。
        """
        if not self._patrol_localization_stable():
            return base_interval
        # 稳定窗口 5→20 样本线性拉长：5 样本 = 1.4×，20 样本 = 1.5×（90s 封顶）。
        samples = min(len(self._patrol_loc_stability_samples), 20)
        scale = 1. + (samples - self.LOC_STABILITY_MIN_SAMPLES) / \
            max(1, (20 - self.LOC_STABILITY_MIN_SAMPLES)) * 0.5
        return min(self.LOC_STABILITY_MAX_INTERVAL_S, base_interval * scale)

    def _patrol_blind_budget_now(self):
        """Adaptive blind-dead-reckoning budget: (seconds, distance_units)."""
        if self._patrol_localization_stable():
            return (self.LOC_STABILITY_BLIND_SECONDS,
                    self.LOC_STABILITY_BLIND_DISTANCE_METERS * self._patrol_units)
        # 大地图绝对锚定后给予充足盲推宽限（25s / 250m），支持平稳飞越湖面/水域
        if getattr(self, '_patrol_post_anchor_grace', False):
            return (self.LOC_STABILITY_BLIND_SECONDS,
                    self.LOC_STABILITY_BLIND_DISTANCE_METERS * self._patrol_units)
        return (15., 150. * self._patrol_units)

    def _patrol_minimap_landmark_locate(self, matcher, frame, world_visible):
        """第二证据源：已知固定图标（boss 红圈/采石场·伐木场蓝水晶）质心偏移
        反推玩家位置（locate_landmark 早已实现,2026-10 才接线）。

        地形匹配被采矿场等图标干扰区打断时,图标定位不依赖地形纹理,是独立
        证据。命中按 watch 级采信（质心粗误差 45m）,半票计入低分连击——比
        纯盲推强,但不能替代大地图锚定。位置同样过连续性门控防假。
        """
        if matcher is None or frame is None:
            return False
        try:
            hit = matcher.locate_landmark(frame, world_visible=world_visible)
            if hit is None:
                return False
            (x, y), score, method = hit
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(score)):
                return False
        except Exception as exc:
            # 旧测试桩/异常 matcher 没有 landmark 能力：视为不可用而非失败。
            self.log_info(f"landmark locate unavailable: {type(exc).__name__}: {exc}")
            return False
        anchor = getattr(self, '_minimap_prediction', None)
        if anchor is None or math.dist((x, y), anchor) > self._minimap_search_radius:
            return False
        self._minimap_pose = (float(x), float(y))
        self._minimap_pose_quality = minimap_localization_quality(
            score=score, trusted_score=self._patrol_strategy_cfg['trusted'],
            watch_score=self._patrol_strategy_cfg['watch'], units_per_meter=self._patrol_units,
            method=method, captured_at=self._minimap_last_attempt_stamp,
            source='minimap_landmark')
        self._minimap_pose_error = self._minimap_pose_quality.uncertainty_units
        self._minimap_low_streak += .5
        self._minimap_watch_only_streak += .5
        self.log_info(f"minimap landmark anchor method={method} "
                      f"pos=({x:.0f},{y:.0f}) score={score:.2f}")
        return True


    def _patrol_minimap_frame_hook(self, frame, estimate, *, cadence_seconds=0.35):
        """Continuous-steering localization: run the minimap locate at the
        ~0.35s special-icon capture cadence (piggybacking on the reused
        world-guard frame; no extra screenshots, no threads). Returns the
        possibly improved estimate position. Streak bookkeeping lives in
        _patrol_minimap_locate."""
        self._minimap_new_pose = False
        if self._patrol_strategy_cfg["strategy"] == CALIBRATION_STRATEGY_BIGMAP_ONLY:
            return estimate
        if getattr(self, '_patrol_wasd_b_selected', lambda: False)():
            return self._patrol_wasd_b_frame_hook(frame, estimate, cadence_seconds=cadence_seconds)
        now = time.perf_counter()
        # 箭头直读（2026-10-28，用户指出）：小地图箭头恒在圆心、北向固定，
        # 箭头指向 = 角色朝向，每帧都能读。飞行中角色朝向会跟随镜头
        # （按 W 时角色被修正为镜头朝向），所以 Δ箭头角 = 镜头转过的角度——
        # 这既是角色朝向的直接测量，也是 pixels_per_degree 的标定来源。
        # 独立 0.35s 节流，与下方定位节流互不影响。
        if (getattr(getattr(self, '_patrol_control_settings', None), 'get', dict().get)(
                'mode') == getattr(self, 'PATROL_CONTROL_CAMERA', None)
                and frame is not None):
            arrow_at = getattr(self, '_patrol_arrow_check_at', None)
            if arrow_at is None or now - arrow_at >= 0.35:
                stamp = getattr(self, '_patrol_last_world_stamp', None)
                if stamp is not None and 0 <= now - stamp <= .75:
                    arrow_at = now
                    self._patrol_arrow_check_at = arrow_at
                    try:
                        from src.image.minimap_locator import minimap_heading
                        h = minimap_heading(frame)
                    except Exception:
                        h = None
                    if h is not None:
                        self._patrol_arrow_heading = float(h) % 360.0
                        self._patrol_arrow_heading_stamp = stamp
        pose_stamp = getattr(self, '_minimap_pose_stamp', None)
        if pose_stamp is not None and not 0 <= now - pose_stamp <= .75:
            self._minimap_pose = None
            self._minimap_pose_stamp = None
        checked_at = getattr(self, '_minimap_last_check_at', None)
        if checked_at is not None and now - checked_at < cadence_seconds:
            return estimate  # Preserve a still-fresh tier; no new evidence or fusion.
        stamp = getattr(self, '_patrol_last_world_stamp', None)
        previous = getattr(self, '_minimap_last_attempt_stamp', None)
        if previous is not None and stamp is not None and stamp <= previous:
            return estimate  # The same frame cannot vote twice, including low streak.
        self._minimap_last_check_at = now
        if stamp is None or not 0 <= now - stamp <= .75:
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            return estimate
        self._minimap_last_attempt_stamp = stamp
        if self._minimap_prior is None:
            self._minimap_low_streak += 1
            self._minimap_watch_only_streak += 1
            return estimate
        # The continuous caller supplies prediction AT this capture timestamp.
        self._minimap_prediction = (estimate.x, estimate.y)
        if self._patrol_minimap_locate(frame) and self._minimap_pose is not None:
            if not 0 <= time.perf_counter() - stamp <= .75:
                self._minimap_pose = None
                self._minimap_pose_stamp = None
                return estimate
            self._minimap_pose_stamp = stamp
            self._minimap_new_pose = True
            if self._minimap_pose_tier() == 'trusted':
                return Point(*self._minimap_pose)
            # Watch/landmark coarse positions stay diagnostic, never a steering
            # jump or a renewal of the blind-motion budget.
        return estimate

    def _patrol_watch_lifecycle(self):
        # No capture/input dispatch here: release only, plus an inspectable snapshot
        # even when framework pause blocks the task thread before its finally block.
        while not self._patrol_watch_done.wait(.05):
            if (not self.enabled or self.executor.paused or self.executor.exit_event.is_set()):
                self._patrol_interrupted = True
                self._flight.release_all()
                self._perception_reset('paused_or_stopped')
                aa = getattr(self, '_aa_report_runner', None)
                if aa is not None:
                    # watcher 不读 daily store，不持报告锁等待；尾段由主线程收尾。
                    try:
                        aa.interrupt_reports(dict(status='paused/stopped', special_discoveries=[],
                            stage=self._first_report.get('stage'), at=time.perf_counter(),
                            last_pulse=asdict(self._flight.last_pulse) if self._flight.last_pulse is not None else None))
                    except Exception as exc:
                        aa.auto_report['aa_interruption_error'] = f'{type(exc).__name__}: {exc}'[:300]
                    return
                payload = {"status": "paused/stopped", "confirmed_progress": self._patrol_store.snapshot(self._patrol_map_id),
                           "special_discoveries": [], "stage": self._first_report.get("stage"),
                           "last_pulse": asdict(self._flight.last_pulse) if self._flight.last_pulse is not None else None}
                from src.map.patrol_report import write_interruption
                write_interruption(self._first_out, payload)
                return

    def next_frame(self):
        frame = super().next_frame()
        self._patrol_remember_failure_frame(frame, kind='latest_capture')
        if getattr(self, '_patrol_resolution_required', False):
            self._patrol_check_frame_resolution(frame)
        return frame

    def _patrol_remember_failure_frame(self, frame, *, kind, captured_at=None, frame_id=None, details=None):
        evidence = getattr(self, '_patrol_failure_evidence', None)
        if evidence is None:
            return
        try:
            metadata = self.metadata_for_frame(frame)
            if metadata is not None:
                captured_at, frame_id = metadata.timestamp, metadata.sequence
            evidence.remember(frame, captured_at=captured_at, frame_id=frame_id, kind=kind, details=details)
        except Exception as exc:
            self.log_info(f'失败截图缓存不可用（不改变巡航结果）: {exc}')

    def _patrol_remember_heading_failure(self, frame, *, captured_at, frame_id, details):
        self._patrol_remember_failure_frame(frame, kind='latest_heading_rejection',
            captured_at=captured_at, frame_id=frame_id, details=details)

    def _patrol_freeze_failure(self, status, *, cursor=None):
        evidence = getattr(self, '_patrol_failure_evidence', None)
        if evidence is None:
            return
        try:
            report = self._first_report
            if cursor is None and getattr(self, '_patrol_failure_following', False):
                cursor = report.get('route_cursor')
            evidence.freeze(status, context=dict(run=Path(self._first_out).name,
                route_id=getattr(self, '_patrol_active_route_id', None), map=report.get('map_id'),
                stage=report.get('stage'), cursor=cursor))
        except Exception as exc:
            self.log_info(f'失败截图冻结不可用（不改变巡航结果）: {exc}')

    def _patrol_write_failure(self):
        evidence = getattr(self, '_patrol_failure_evidence', None)
        if evidence is None:
            return
        try:
            if getattr(self._flight, '_held_keys', set()):
                self._first_report['failure_debug_error'] = '按键尚未释放，未写失败截图'
                return
            result = evidence.write(self._first_out)
            if result.get('failure') is None:
                return
            records = self._first_report.setdefault('failure_debug', [])
            if result not in records:
                records.append(result)
        except Exception as exc:
            self._first_report['failure_debug_error'] = f'{type(exc).__name__}: {exc}'[:300]
            self.log_info(f'失败截图写入失败（不改变巡航结果）: {exc}')

    def _patrol_save_stop_frame(self, status):
        from src.map.patrol_report import save_stop_frame
        save_stop_frame(getattr(self, "_first_out", None), status,
                        getattr(self, "_patrol_last_world_frame", None),
                        getattr(self, "_patrol_last_world_stamp", None), self._first_report, log=self.log_info)

    def _patrol_checkpoint(self, status, *, force=False):
        aa = getattr(self, '_aa_report_runner', None)
        if aa is not None:
            with aa.writer.gate:
                aa.assert_sync_reports()
                return SpecialKiboScanTask._patrol_checkpoint_sync(self, status, force=force)
        return SpecialKiboScanTask._patrol_checkpoint_sync(self, status, force=force)

    def _patrol_checkpoint_sync(self, status, *, force=False):
        held = getattr(self._flight, "_held_keys", set())
        moving = isinstance(held, (set, frozenset)) and bool(held)
        if moving and not force:
            return
        # 实时轨迹仍可单次尝试落盘；持键时不能为读者占用退避等待。
        self._first_report["status"] = status
        if 'calibration_strategy' in self._first_report:
            camera = self._first_report.get('camera_steering', {})
            stats = self._first_report['calibration_strategy']
            if camera.get('implementation') in ('camera-navigation-v3', 'camera-navigation-v4', 'camera-navigation-v5'):
                stats['minimap_localizations'] = stats.get('minimap_accepted', 0)
            else:
                stats['minimap_localizations'] = self._minimap_localizations
        self._first_report["elapsed_seconds"] = time.perf_counter()-self._patrol_started
        if hasattr(self, "_patrol_store"):
            try:
                self._first_report["daily_progress"] = self._patrol_store.snapshot(self._patrol_map_id)
            except Exception as exc:
                self._first_report["progress_error"] = str(exc)
        from src.map.patrol_report import write_summary
        started = time.perf_counter()
        saved = write_summary(self._first_out, self._first_report, log=self.log_info,
                              sleep=time.sleep, retry=not moving)
        elapsed = max(0., time.perf_counter()-started)
        timing = self._first_report.setdefault('checkpoint_io', {
            'attempts': 0, 'deferred': 0, 'max_seconds': 0.})
        timing.update(attempts=timing['attempts']+1, deferred=timing['deferred']+int(not saved),
                      last_seconds=elapsed, max_seconds=max(timing['max_seconds'], elapsed),
                      last_retry_enabled=not moving)
        return saved

    def _patrol_observe_with_retry(self, label, *, attempts=3, leave_map_open=False):
        """Stationary localization retry: a rejected single-frame acquisition is
        an intermittent detection/affine failure, not a movement fault. Each
        attempt reopens the map fresh (up to ``attempts``); the character never
        moves between attempts, so no evidence is fabricated."""
        last_error = None
        for attempt in range(attempts):
            try:
                return self._patrol_observe(f"{label}_{attempt}" if attempt else label,
                                            leave_map_open=leave_map_open)
            except NavigationError as exc:
                if '分辨率不符合要求' in str(exc):
                    raise
                last_error = exc
                self._first_report.setdefault("reacquisitions", []).append(
                    f"{label}[{attempt}]: {exc}")
                self.log_info(f"定位重试 {label} 第 {attempt+1} 次：{exc}")
                # 前台被别的窗口抢走，或过图刚切出世界时短暂假死/失焦导致按 M 被门控拦下
                # （“地图切换被中断”）：统一走焦点与幽灵窗口恢复守卫，避免 3 次重试在几十毫秒内瞬间打空。
                err_text = str(exc)
                if ("游戏失去前台" in err_text
                        or "焦点/输入门控拒绝" in err_text
                        or "地图切换被中断" in err_text):
                    if not self.enabled or self.executor.paused or self.executor.exit_event.is_set():
                        raise
                    if attempt + 1 < attempts:
                        self._first_check_input(f"定位重试 {label}")
                        if (getattr(self, "_flight", None) is not None
                                and getattr(self._flight, "_cancel", None) is not None
                                and self._flight._cancel.is_set()
                                and game_input_allowed(self)
                                and hasattr(self._flight, "reset_cancel")):
                            self._flight.reset_cancel()
                        self.sleep(1.0)
                # 方向模糊（箭头朝向与背景纹理并列）通常是这一帧的采样角度不好：
                # 关掉大地图重新打开，让箭头随视角微动后重新采样，比硬降阈值安全。
                # 实机 2026-10-26 23:48：dir_margin 0.0125 vs 历史成功 0.14~0.18。
                if "落地朝向无法确定" in str(exc):
                    try:
                        self._first_failure_close_map()
                        self.sleep(0.6)
                    except Exception:
                        pass
        raise last_error

    @_without_patrol_hud
    def _patrol_position_reanchor_pair(self, label, deadline, checkpoint):
        """停稳后一次开图，两次独立定位；共享绝对截止，不重试、不抢前台。"""
        checkpoint()
        self._patrol_budget()
        self._first_transition('bigmap', deadline_perf=deadline, checkpoint=checkpoint)
        checkpoint()
        first, error1 = self._patrol_position_reanchor_observe(label, deadline, checkpoint, park=True)
        # 获得两个源帧，而不是用同一帧再次识别。
        if time.perf_counter() + .25 >= deadline:
            checkpoint()
            raise NavigationError('停稳位置复核没有第二帧的剩余时间')
        self.sleep(.25)
        checkpoint()
        second, error2 = self._patrol_position_reanchor_observe(label+'_verify', deadline, checkpoint)
        checkpoint()
        self._first_transition('world', deadline_perf=deadline, checkpoint=checkpoint)
        checkpoint()
        self._first_world_ready_at = time.perf_counter()
        return first, error1, second, error2

    def _patrol_position_reanchor_observe(self, label, deadline, checkpoint, *, park=False):
        # 同一帧中配准+标记，与普通重锚使用相同判据；不读方向、不记录为发现坐标。
        def fresh_map_frame(previous=0.):
            checkpoint()
            remaining = deadline-time.perf_counter()
            if remaining <= 0:
                raise NavigationError('停稳位置复核等待新帧超时')
            frame, stamp = next(self._first_fresh_frames(time_out=min(1., remaining), previous=previous))
            checkpoint()
            if self._diagnostic_screen(frame, force=True) != 'bigmap' or not 0 <= time.perf_counter()-stamp <= .75:
                raise NavigationError('停稳位置复核没有新鲜的大地图画面')
            checkpoint()
            return frame, stamp

        frame, stamp = fresh_map_frame()
        if park:
            def input_guard():
                checkpoint()
                return True
            parked = self.executor.interaction.park_map_cursor(self.get_game_hwnd(), frame.shape, input_guard)
            if parked is None:
                raise NavigationError('停稳位置复核未确认大地图鼠标停放')
            # 不复用光标停放前的图像做取证。
            frame, stamp = fresh_map_frame(time.perf_counter())
        checkpoint()
        measurement, uncertainty = self._patrol_locate_bigmap_position(frame, stamp, checkpoint)
        checkpoint()
        self._first_report.setdefault('position_reanchor_observations', []).append(
            dict(label=label, measurement=asdict(measurement), uncertainty_world=uncertainty,
                 trajectory_eligible=False))
        return measurement, uncertainty

    def _patrol_locate_bigmap_position(self, frame, stamp, checkpoint=None):
        """两条重锚路径共用原有同帧配准、标记与精度计算。"""
        detector = BigMapMarkerDetector(diagnostic_only=False, locate_only=True,
                                       mask_path=self.storage_root / 'assets/map/bigmap_arrow_south_mask.png',
                                       min_spatial_margin=0.05,
                                       check_cancelled=checkpoint or self._patrol_recognition_budget())
        result = self._bigmap_registrar.locate_player(frame, detector)
        if checkpoint is not None:
            checkpoint()
        matrix = self._bigmap_registrar.last_M
        return self._patrol_measure_bigmap_position(result, matrix, stamp)

    def _patrol_measure_bigmap_position(self, result, matrix, stamp):
        if not result.verified or result.world is None or matrix is None or not np.isfinite(matrix).all():
            raise NavigationError('单帧角色标记或同帧仿射配准被拒绝')
        scale = float(np.linalg.norm(matrix[:, :2], ord=2)) * (16384 / 1920 / 2)
        uncertainty = result.marker.uncertainty_px*scale + self._bigmap_registrar.last_residual_world
        if not math.isfinite(uncertainty) or uncertainty < 0:
            raise NavigationError('大地图定位误差无效')
        return Measurement(Point(*map(float, result.world)), stamp, str(stamp),
                           self._wasd_context, verified=True), uncertainty

    @_without_patrol_hud
    def _patrol_observe(self, label, *, leave_map_open=False):
        # One stationary snapshot, one affine, one actual-marker acquisition.
        preflight = (label == 'ground_origin' or label.startswith('ground_origin_')
                     and label[len('ground_origin_'):].isdigit())
        self._position_verified = False
        self._patrol_budget()
        self._flight.release_all()
        self._special_motion = None
        observation_started = time.perf_counter()
        self._first_stage(f"position calibration {label}; all movement keys released")
        frame, _ = self._first_fresh_frame()
        if self._diagnostic_screen(frame) == "world":
            self._special_capture(frame, force=True)
        self._special_flush()  # world evidence must survive the map transition
        self._first_transition("bigmap")
        self._perception_reset('map_calibration')
        # _first_transition 已按完 M 后等过动画时长，这里取到的就是稳定画面。
        frame, stamp = self._first_fresh_frame()
        if self._diagnostic_screen(frame) != "bigmap":
            raise NavigationError("停放鼠标前需要先打开大地图")
        self._patrol_budget()
        parked = self.executor.interaction.park_map_cursor(
            self.get_game_hwnd(), frame.shape,
            lambda: game_input_allowed(self))
        if parked is None:
            raise NavigationError("大地图鼠标停放未确认")
        # 停光标后又可能触发一次重绘，同样等稳定再拍最终证据帧。
        self._patrol_budget()
        if self._diagnostic_screen(frame) != "bigmap" or not 0 <= time.perf_counter()-stamp <= .75:
            raise NavigationError("需要新鲜的大地图截图")
        frame = frame.copy()
        prefix = self._first_out / label
        if self._diagnostic_images_enabled():
            if not write_image(prefix.with_suffix('.png'), frame):
                raise OSError("巡航地图截图写入失败")
        detector = BigMapMarkerDetector(diagnostic_only=False, locate_only=True,
                                       mask_path=self.storage_root / 'assets/map/bigmap_arrow_south_mask.png',
                                       min_spatial_margin=0.05,
                                       check_cancelled=self._patrol_recognition_budget())
        result = self._bigmap_registrar.locate_player(frame, detector)
        self._patrol_budget()
        matrix = self._bigmap_registrar.last_M
        if getattr(self, '_camera_navigation_active', False) and result.verified:
            reader = getattr(self, '_camera_navigation_reader', None)
            if reader is not None:
                setter = getattr(reader, 'set_context', None)
                if callable(setter):
                    setter(frame_id=str(stamp) if stamp is not None else None, captured_at=stamp)
                character = reader.read(frame, source='bigmap_arrow', center=result.marker.pixel)
                self._camera_bigmap_heading = dict(captured_at=stamp, **character.to_dict())
        payload = {"capture_timestamp": stamp, "marker": asdict(result.marker),
            "world": result.world, "affine": matrix.tolist() if matrix is not None else None,
            "inliers": self._bigmap_registrar.last_inliers,
            "affine_residual_world": self._bigmap_registrar.last_residual_world,
            "snapshot_count": 1}
        if preflight:
            payload.update(stage='preflight', trajectory_eligible=False)
        if getattr(self, '_camera_navigation_active', False):
            payload['character_heading_evidence'] = getattr(self, '_camera_bigmap_heading', None)
        if label == "teleport_arrival" and result.verified:
            # 若上层已通过写死/小地图给出朝向，就不再让它被大地图覆盖。
            # （2026-10-27：写死/小地图路径下 _patrol_observe 仍会调用这里，
            #  结果把好朝向覆盖成 None，导致 json 里 heading_quality=None —— B 的根因）
            preselected = getattr(self, "_patrol_arrival_heading", None)
            if preselected is None:
                self._patrol_arrival_heading, self._patrol_heading_quality = arrival_heading(frame, result.marker.pixel)
                self._patrol_budget()
            else:
                self._patrol_heading_quality = {
                    "source": getattr(self, "_patrol_heading_source", "preselected"),
                    "accepted": True,
                    "detail": "朝向由写死值或小地图预先确定，未在本帧重新识别"}
            payload['heading_deg'] = self._patrol_arrival_heading
            payload['heading_quality'] = self._patrol_heading_quality
        prefix.with_suffix('.json').write_text(json.dumps(payload, ensure_ascii=False,
            indent=2, allow_nan=False), encoding="utf-8")
        # 方向识别失败必须抛在**这里**（写完证据之后、返回之前），
        # 让 _patrol_observe_with_retry 能重试。
        # 实机 2026-10-26 23:48：位置已完全验证成功（箭头找到、affine 解出、
        # inliers=305），只有朝向因方向裕度太低被判"Ambiguous arrow direction"
        # （dir_margin 0.0125，历史成功帧 0.14~0.18，差一个数量级）。
        # 原来在 _patrol_observe 返回之后才检查，重试链没有机会介入，
        # 整轮巡航就此中止。重开一次大地图通常能拿到更清晰的朝向。
        if (label == "teleport_arrival" and result.verified and self._patrol_arrival_heading is None
                and not getattr(self, '_patrol_timeline_tp', False)):
            raise NavigationError(
                "TP 落地朝向无法确定（箭头有歧义）；重试中")
        measurement, uncertainty = self._patrol_measure_bigmap_position(result, matrix, stamp)
        observation = {"label": label, "measurement": asdict(measurement),
                       "uncertainty_world": uncertainty, "snapshot_count": 1}
        if preflight:
            observation.update(stage='preflight', trajectory_eligible=False)
        self._first_report["observations"].append(observation)
        # 准备定位只供选TP和诊断，不能成为本航线已飞点；镜头锚点仍由适配器采纳。
        if not preflight and not getattr(self, '_camera_navigation_active', False):
            self._patrol_trace(measurement.position, uncertainty, "verified", label=label,
                               captured_at=measurement.captured_at)
        if not leave_map_open:
            self._first_transition("world")
            self._first_world_ready_at = time.perf_counter()
        self._position_verified = True
        self._special_pose = (measurement.position.x, measurement.position.y)
        self._special_pose_error = uncertainty
        self._special_pose_verified = True
        elapsed = time.perf_counter()-observation_started
        self._first_report.setdefault('calibration_timing', []).append(
            {'label': label, 'elapsed_seconds': elapsed, 'movement_released': True})
        self.log_info(f"position calibration {label} complete in {elapsed:.1f}s")
        return measurement, uncertainty

    def _diagnostic_images_enabled(self) -> bool:
        return bool(self.config.get("诊断模式", False) or self.config.get("超级诊断模式", False))

    def _super_diagnostic_enabled(self) -> bool:
        return bool(self.config.get("超级诊断模式", False))

    def _effective_scan_radius_m(self) -> float:
        """开启 v77 快速扫描刷新时使用 78m 宽走廊半宽，关闭时回退传统 45m。"""
        return 78.0 if bool(self.config.get("快速扫描刷新", False)) else float(SCAN_RADIUS_METERS)

    def _super_diag_capture(self, tag: str, **kwargs):
        """超级诊断模式开启时，在当前 run 目录下的 super_diag/ 留存桌面合成截图（含坐标浮窗）。"""
        if not self._super_diagnostic_enabled():
            return None
        out = getattr(self, "_first_out", None)
        if out is None:
            return None
        rec = getattr(self, "_super_diag_recorder", None)
        if rec is None or getattr(rec, "root", None) != Path(out) / "super_diag":
            from src.autopilot.super_diag import SuperDiagRecorder
            rec = SuperDiagRecorder(out)
            self._super_diag_recorder = rec
        return rec.capture(tag, task=self, **kwargs)

    def _cleanup_old_patrol_debug_files(self, current_out: Path, *, max_age_days: int = 14, max_runs: int = 30):
        """自动滚动清理旧巡航记录中的过程调试图（超过 max_age_days 天或 max_runs 趟），保留统计报告和发现证据图。"""
        import shutil as _shutil
        root = current_out.parent
        if not root.is_dir():
            return
        try:
            runs = [p for p in root.iterdir() if p.is_dir() and p != current_out]
            runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            cutoff = time.time() - max_age_days * 86400
            cleaned_files = 0
            for idx, run_dir in enumerate(runs):
                try:
                    mtime = run_dir.stat().st_mtime
                except OSError:
                    continue
                if idx < max_runs and mtime >= cutoff:
                    continue
                # 仅清理过程调试图与临时轨迹帧，保留 summary.json / eggs.json / egg_evidence / special_icons 发现证据
                for pattern in ("autopilot_anchor_*.png", "flight_*.png", "teleport_*.png",
                                "stop_last_world.png", "stability_timeout_*.png"):
                    for fp in run_dir.glob(pattern):
                        try:
                            fp.unlink()
                            cleaned_files += 1
                        except OSError:
                            pass
                for sub_dir in (run_dir / "autopilot", run_dir / "special_icons" / "candidates"):
                    if sub_dir.is_dir():
                        try:
                            _shutil.rmtree(sub_dir, ignore_errors=True)
                            cleaned_files += 1
                        except OSError:
                            pass
            if cleaned_files > 0:
                self.log_info(f"自动滚动清理完成：清理旧巡航过程调试文件/目录 {cleaned_files} 项（保留统计报告与发现证据）")
        except Exception as exc:
            self.log_info(f"自动滚动清理跳过：{exc}")

    def _patrol_flight_state(self, label):
        from src.image.flight_pixel_detector import (FLIGHT_CENTER_MAIN,
                                                     FLIGHT_CENTER_BUFF,
                                                     FLIGHT_RGB,
                                                     FLIGHT_TOLERANCE,
                                                     detect_flight_pixels)
        self._patrol_budget()
        frame, stamp = self._first_fresh_frame()
        result = detect_flight_pixels(frame)
        path = self._first_out / f"flight_{label}.png"
        saved_image = None
        if self._diagnostic_images_enabled():
            if not write_image(path, frame):
                raise OSError("飞行 HUD 截图写入失败")
            saved_image = path.name
        # 证据里的采样参数必须来自检测器本身，不能另写字面量（曾把容差
        # 写成 20 而检测器实际用 22，导致诊断报告与实施不一致）。
        evidence = {
            "label": label, "image": saved_image, "capture_timestamp": stamp,
            "centers": [list(FLIGHT_CENTER_MAIN), list(FLIGHT_CENTER_BUFF)],
            "rgb": FLIGHT_RGB, "tolerance_per_channel": FLIGHT_TOLERANCE,
            **asdict(result)}
        self._first_report.setdefault("flight_evidence", []).append(evidence)
        screen, age = None, None
        rejected = (frame.shape[:2] != (1080, 1920)
                    or (screen := self._diagnostic_screen(frame)) != "world"
                    or not 0 <= (age := time.perf_counter()-stamp) <= .75
                    or result.status == "unavailable")
        if label in ("before_takeoff", "after_takeoff"):
            # 只读本次检测使用的原帧身份；不补拍、不复判，也不把诊断当作准入条件。
            sequence = None
            try:
                metadata = self.metadata_for_frame(frame)
                if metadata is not None and metadata.timestamp == stamp:
                    sequence = metadata.sequence
            except Exception:
                pass
            evidence.update(frame_sequence=sequence, screen=screen, frame_age_seconds=age,
                            hud_gate_accepted=not rejected)
        if rejected:
            raise NavigationError("没有新鲜的 1920×1080 世界画面飞行 HUD")
        return result.status == "airborne"

    def _patrol_heading_reader(self):
        """TP 与镜头巡航共享每轮门面/日志器，不让多个实例写同一 JSONL。"""
        from src.image.heading_manager import CharacterHeadingFacade
        out = getattr(self, '_first_out', None)
        identity = str(out) if out is not None else None
        reader = getattr(self, '_patrol_shared_heading_reader', None)
        if reader is None or getattr(self, '_patrol_heading_run_identity', None) != identity:
            if reader is not None:
                self._patrol_flush_heading_reader(close=True)
            mode = self.config.get('小地图朝向算法', 'legacy')
            failure = ({'failure_capture': self._patrol_remember_heading_failure}
                       if getattr(self, '_patrol_failure_evidence', None) is not None else {})
            reader = CharacterHeadingFacade(self.storage_root, mode=mode,
                shadow_output=Path(out) / 'heading_shadow_compare.jsonl' if out is not None else None,
                rejection_output=Path(out) / 'heading_rejections' if out is not None else None, **failure)
            self._patrol_shared_heading_reader = reader
            self._patrol_heading_run_identity = identity
            setter = getattr(reader, 'set_context', None)
            if callable(setter):
                setter(run_id=Path(out).name if out is not None else None)
        return reader

    def _patrol_flush_heading_reader(self, *, close=False):
        reader = getattr(self, '_patrol_shared_heading_reader', None)
        if reader is None:
            return
        try:
            finish = getattr(reader, 'close' if close else 'flush', None)
            if callable(finish):
                completed = finish(timeout=.5)
                if completed is False:
                    self.log_info('朝向影子对照收尾达到 0.5 秒上限；不延迟巡航结束')
            diagnostics = getattr(reader, 'diagnostics', None)
            if isinstance(diagnostics, dict):
                self._first_report['heading_diagnostics'] = dict(diagnostics)
        except Exception as exc:
            self.log_info(f'朝向诊断收尾失败（不改变巡航结果）: {exc}')

    def _minimap_heading_from_frame(self, frame):
        """从大世界帧的小地图读玩家朝向；失败返回 None。

        小地图**北向固定**、人物恒在雷达圆心、箭头指示朝向，所以不需要
        位移反推，直接在圆心邻域找箭头主方向即可（``minimap_heading``）。
        海上纯蓝纹理时坐标配准会失败，但箭头是叠加在雷达上的 UI，
        与底图纹理无关，因此朝向仍可能读到——这正是它在 TP 落地时的价值。
        """
        if self._patrol_wasd_b_selected():
            stamp, frame_id = self._patrol_wasd_b_frame_identity(frame)
            if stamp is None or not 0 <= time.perf_counter() - stamp <= .75:
                return None
            heading = self._patrol_wasd_b_arrow(frame, stamp, frame_id, tp=True)
            self.log_info(f'TP 箭头来源 autopilot_arrow（基准导航），heading={heading} '
                          f'sigma={self._wasd_b_character["sigma_deg"]}')
            return heading
        settings = getattr(self, '_patrol_control_settings', None)
        if isinstance(settings, dict) and settings.get('mode') == PATROL_CONTROL_CAMERA:
            reader = self._patrol_heading_reader()
            setter = getattr(reader, 'set_context', None)
            if callable(setter):
                getter = getattr(self, 'timestamp_for_frame', None)
                stamp = getter(frame) if callable(getter) else None
                setter(route_id=getattr(self, '_patrol_active_route_id', None),
                       frame='tp_arrival', frame_id=str(stamp) if stamp is not None else None,
                       captured_at=stamp)
            evidence = reader.read(frame, source='minimap_arrow')
            self._first_report['tp_character_heading_evidence'] = evidence.to_dict()
            return evidence.heading  # TP 落地先验；不是飞行中静止角色角→镜头角。
        from src.image.minimap_locator import minimap_heading
        try:
            return minimap_heading(frame)
        except Exception as exc:
            self.log_info(f"minimap heading probe skipped: {type(exc).__name__}: {exc}")
            return None

    #: 连续飞切线时 TP 落地已处于空中会跳过原地起飞；为对齐按原地起飞设计的路线高度，开头补升 3.0m。
    AIRBORNE_TAKEOFF_COMPENSATION_M = 3.0

    @_without_patrol_hud
    def _patrol_takeoff(self, ascent=0., *, departure=False):
        """起飞进入悬停。爬升高度由航线起飞点的“升降(秒)”决定（各 TP 地形不同，203 先陆行），
        这里只在没有航线数据的旧版站点规划里传入固定爬升。"""
        self._flight.takeoff_mode = TAKEOFF_HOLD if self.config.get("起飞方式") in ("长按跳跃", "长按空格") else TAKEOFF_DOUBLE_PRESS
        report = self._first_report
        evidence_start = len(report.get('flight_evidence', ()))
        attempt = dict(route_id=getattr(self, '_patrol_active_route_id', None),
                       before_airborne=None, after_airborne=None, input_skipped=None,
                       input_receipt_index=None)
        report.setdefault('takeoff_attempts', []).append(attempt)
        stage = 'before_takeoff'
        try:
            before_airborne = self._patrol_flight_state("before_takeoff")
            attempt.update(before_airborne=before_airborne, input_skipped=before_airborne)
            eff_ascent = float(ascent or 0.0)
            if before_airborne and departure and self.AIRBORNE_TAKEOFF_COMPENSATION_M > 0:
                from src.autopilot.terrain_altitude import vertical_seconds_for_delta
                comp_s = round(max(0.0, vertical_seconds_for_delta(self.AIRBORNE_TAKEOFF_COMPENSATION_M, 'stop')), 2)
                if comp_s > 0:
                    eff_ascent += comp_s
                    attempt['airborne_compensation_m'] = self.AIRBORNE_TAKEOFF_COMPENSATION_M
                    attempt['airborne_compensation_seconds'] = comp_s
                    self.log_info(
                        f"连续飞行传送落地已处于空中，跳过起飞并补升 {self.AIRBORNE_TAKEOFF_COMPENSATION_M:g}m"
                        f"（{comp_s:.2f}s）对齐原地起飞高度"
                    )
            self._super_diag_capture("takeoff_start", cursor=0, extra={"before_airborne": before_airborne, "ascent": eff_ascent})
            if not before_airborne:
                stage = 'takeoff_input'
                accepted = self._flight.takeoff(screen_guard=self._patrol_world_guard)
                stage = 'takeoff_receipt'
                snapshot = getattr(self._flight, 'hold_snapshot', None)
                receipt = snapshot() if callable(snapshot) else None
                detail = dict(accepted=bool(accepted),
                    interruption_reason=getattr(self._flight, 'interruption_reason', None),
                    hold=asdict(receipt) if is_dataclass(receipt) else None,
                    guard=getattr(self, '_patrol_guard_failure', None))
                receipts = report.setdefault('takeoff_input', [])
                receipts.append(detail)
                attempt['input_receipt_index'] = len(receipts) - 1
                stage = 'takeoff_input'
                if not accepted:
                    reason = detail['interruption_reason'] or (detail['hold'] or {}).get('reason') or '未提供按键回执'
                    raise NavigationError(f"起飞被中断：{reason}")
            stage = 'ascent'
            if eff_ascent and not self._flight.ascend(eff_ascent, screen_guard=self._patrol_world_guard):
                raise NavigationError("爬升被中断")
            stage = 'after_takeoff'
            after_airborne = self._patrol_flight_state("after_takeoff")
            attempt['after_airborne'] = after_airborne
            self._super_diag_capture("takeoff_done", cursor=0, extra={"after_airborne": after_airborne, "ascent": eff_ascent})
            if not after_airborne:
                raise NavigationError("起飞/爬升后未检测到飞行标识；不开始巡航")
        except Exception as exc:
            # 不复制异常文本或做新的回执查询；按原调用链抛出。
            attempt.update(error_stage=stage, error_type=type(exc).__name__)
            raise
        finally:
            attempt['flight_evidence_indices'] = list(range(evidence_start, len(report.get('flight_evidence', ()))))
        # 注意：这里**不要**同步读面板速度。
        # 2026-10-27 实机：同步读取会先等 3 秒稳定、再最多 5 次重试（每次 0.5 秒），
        # 起飞后要干等 12 秒才开始移动；而且实机那轮**根本没读到**速度，纯属白等。
        # 速度改为在巡航主循环里按周期异步采样（见 _publish_hud），
        # 不阻塞起飞和首个脉冲。

    # ── 陆行段（ground_arrival）：主城联机区等禁飞区域地面行走 ──

    GROUND_WALK_WINDOW_SECONDS = 0.4
    GROUND_WALK_TICK_SECONDS = 0.055
    GROUND_WALK_CLOSE_TICK_SECONDS = 0.04
    GROUND_WALK_LEG_TIMEOUT_SECONDS = 240.0
    GROUND_WALK_STALE_SECONDS = 4.5
    GROUND_WALK_STUCK_SECONDS = 6.0
    GROUND_WALK_STALE_WINDOWS = 40
    GROUND_WALK_STUCK_FIXES = 15
    GROUND_WALK_STUCK_MIN_UNITS = 2.0
    GROUND_WALK_GATHER_REDUNDANCY_M = 18.0
    GROUND_WALK_GATHER_CLOSE_M = 10.0
    GROUND_WALK_GATHER_STEP_SECONDS = 0.22
    GROUND_WALK_GATHER_ARRIVAL_UNITS = 10.0
    GROUND_WALK_WAYPOINT_ARRIVAL_UNITS = 16.0
    GROUND_WALK_STOP_TURN_DEG = 55.0
    GROUND_WALK_MOVING_YAW_MAX_PX = 160
    GROUND_WALK_YAW_DEADBAND_DEG = 2.5
    GROUND_WALK_LOOKAHEAD_UNITS = 22.0

    @staticmethod
    def _patrol_walk_lookahead(route, cursor, estimate, *, lookahead_units=22.0):
        """纯追踪弯道前瞻（Pure Pursuit）：在连续非采集陆行折线上取前方约 6.7m 的前瞻目标点；
        遇到采集点（gather_seconds > 0）或非陆行点立即锁死在该点，绝不切角漏采。"""
        entry = route[cursor]
        target = Point(entry['x'], entry['y'])
        if float(entry.get('gather_seconds', 0.0) or 0.0) > 0 or float(entry.get('farm_seconds', 0.0) or 0.0) > 0:
            return target
        dist_cur = estimate.distance_to(target)
        if dist_cur >= lookahead_units:
            return target
        # 当前点已在前瞻半径内：沿下一段连续陆行折线投影前瞻点
        rem = lookahead_units - dist_cur
        prev_pt = target
        for nxt_idx in range(cursor + 1, len(route)):
            nxt = route[nxt_idx]
            if not nxt.get('ground_arrival'):
                return prev_pt
            nxt_pt = Point(nxt['x'], nxt['y'])
            seg_len = prev_pt.distance_to(nxt_pt)
            if seg_len <= 1e-6:
                continue
            if seg_len >= rem:
                ratio = rem / seg_len
                return Point(prev_pt.x + (nxt_pt.x - prev_pt.x) * ratio,
                             prev_pt.y + (nxt_pt.y - prev_pt.y) * ratio)
            if float(nxt.get('gather_seconds', 0.0) or 0.0) > 0 or float(nxt.get('farm_seconds', 0.0) or 0.0) > 0:
                return nxt_pt
            rem -= seg_len
            prev_pt = nxt_pt
        return prev_pt

    #: 按 T 退出飞行、等完航点“落地等待”后，再复查飞行 HUD 的次数与间隔。
    DISMOUNT_CHECKS = 6
    DISMOUNT_CHECK_INTERVAL_SECONDS = 0.5

    def _patrol_ensure_grounded(self, label, *, landing_seconds=0.):
        """飞行中 → 按一次 T 退出飞行骑乘，等 ``landing_seconds``（航点“落地等待”）落地，
        再确认飞行 HUD 消失；已在地面直接通过（地面绝不按 T：会召出坐骑）。

        飞行指示点（两颗绿点）只在飞行 HUD 出现时存在：联机禁飞区/地面
        状态返回 False 即“未在飞”。detect 的 'unavailable'（帧无效）仍按
        _patrol_flight_state 语义抛错，绝不把未知当落地。
        T 之后仍在飞（按键没生效等）才退回旧的有界下降。T 只按一次，避免在
        已经落地时第二次按 T 又骑上坐骑。
        """
        if not self._patrol_flight_state(f'{label}_before'):
            return
        self._flight.release_all()
        record = {'label': label, 'landing_seconds': float(landing_seconds), 'dismount_key': self._flight.dismount_key}
        self._first_report.setdefault('flight_exits', []).append(record)
        self.log_info(f"陆行前检测到飞行状态：按 {self._flight.dismount_key.upper()} 退出飞行，"
                      f"等待落地 {landing_seconds:g} 秒")
        if not self._flight.dismount(screen_guard=self._patrol_ground_guard):
            raise NavigationError("退出飞行（按 T）被中断")
        self.sleep(landing_seconds)
        for check in range(self.DISMOUNT_CHECKS):
            if not self._patrol_flight_state(f'{label}_dismount_{check}'):
                record['status'] = 'grounded'
                record['checks'] = check + 1
                return
            self.sleep(self.DISMOUNT_CHECK_INTERVAL_SECONDS)
        record['status'] = 'still_airborne_descending'
        self.log_info("按 T 后仍检测到飞行 HUD，改用下降键落地")
        for attempt in range(40):
            self._patrol_budget()
            if not self._flight.descend(.5, screen_guard=self._patrol_world_guard):
                raise NavigationError("地面航段前的下降被中断")
            if not self._patrol_flight_state(f'{label}_descend_{attempt}'):
                self._flight.release_all()
                return
        raise NavigationError("地面航段开始前未降落到地面")

    def _patrol_mount_prompt_state(self, frame=None) -> str | None:
        """读取右侧按键提示区（白底黑字不透明，1080p x=1650..1890, y=635..730）精准区分三态：
        - 'mounted_air'：同时见「退出骑乘」与「降低高度」（飞行坐骑）
        - 'mounted_ground'：见「退出骑乘」但无「降低高度」（陆行坐骑）
        - 'on_foot'：见「骑乘」或「开启骑乘轮盘」但无「退出骑乘」（步行）
        - None：OCR 不可用或未读出有效提示（回退像素检测）
        """
        engine = getattr(self, 'ocr_engine', None)
        if engine is None:
            return None
        if frame is None:
            frame = getattr(self, '_patrol_last_world_frame', None)
        if frame is None or getattr(frame, 'ndim', 0) != 3:
            return None
        h, w = frame.shape[:2]
        x0, y0 = int(round(w * 0.855)), int(round(h * 0.585))
        x1, y1 = min(w, int(round(w * 0.990))), min(h, int(round(h * 0.720)))
        if x1 <= x0 or y1 <= y0:
            return None
        try:
            boxes = engine.ocr(frame[y0:y1, x0:x1], box=None) or []
        except Exception:
            return None
        joined = ''.join(str(getattr(b, 'name', '') or '') for b in boxes if float(getattr(b, 'confidence', 0) or 0) >= 0.55)
        if not joined:
            return None
        if '退出骑乘' in joined:
            return 'mounted_air' if '降低高度' in joined else 'mounted_ground'
        if '骑乘' in joined or '星结奇波' in joined:
            return 'on_foot'
        return None

    def _patrol_dismount_action(self, label: str):
        """执行「退出骑乘」动作：先用右侧「退出骑乘」提示确认确实在骑乘（含陆行坐骑）才按 T，
        绝不在已步行时误按 T 又骑上坐骑；并在后续线路持续锁定下坐骑状态（直到骑乘指令或 TP）。
        """
        self._patrol_mount_policy = 'dismounted'
        self._flight.release_all()
        frame = self.next_frame() if callable(getattr(self, 'next_frame', None)) else None
        mstate = self._patrol_mount_prompt_state(frame)
        if mstate == 'on_foot':
            self.log_info(f"执行退出骑乘（{label}）：右侧提示已为步行状态，跳过按 T 并锁定下坐骑策略")
            return
        if mstate is None and not self._patrol_flight_state(f'{label}_before'):
            self.log_info(f"执行退出骑乘（{label}）：未检测到飞行/骑乘状态，锁定下坐骑策略")
            return
        self.log_info(f"执行退出骑乘（{label}，状态={mstate or 'airborne'}）：按 {self._flight.dismount_key.upper()} 下坐骑并持续锁定")
        if not self._flight.dismount(screen_guard=self._patrol_ground_guard):
            raise NavigationError("退出骑乘（按 T）被中断")
        self.sleep(0.35)
        for retry in range(2):
            f_chk = self.next_frame() if callable(getattr(self, 'next_frame', None)) else None
            ms = self._patrol_mount_prompt_state(f_chk)
            still_mounted = (ms in ('mounted_air', 'mounted_ground')) if ms is not None else self._patrol_flight_state(f'{label}_verify_{retry}')
            if not still_mounted:
                return
            self.log_info(f"退出骑乘后仍处于骑乘状态（{ms or 'airborne'}），补按 {self._flight.dismount_key.upper()} 解除")
            if not self._flight.dismount(screen_guard=self._patrol_ground_guard):
                raise NavigationError("退出骑乘复核（按 T）被中断")
            self.sleep(0.45)
        self._patrol_ensure_grounded(f'{label}_fallback')

    def _patrol_mount_action(self, label: str):
        """执行「骑乘」动作：确认当前未骑乘才按 T 上坐骑，并在后续线路持续锁定骑乘状态（直到退出骑乘或 TP）。"""
        self._patrol_mount_policy = 'mounted'
        self._flight.release_all()
        frame = self.next_frame() if callable(getattr(self, 'next_frame', None)) else None
        mstate = self._patrol_mount_prompt_state(frame)
        already = (mstate in ('mounted_air', 'mounted_ground')) if mstate is not None else self._patrol_flight_state(f'{label}_before')
        if already:
            self.log_info(f"执行骑乘（{label}）：当前已处于骑乘状态（{mstate or 'airborne'}），锁定骑乘策略")
            return
        self.log_info(f"执行骑乘（{label}）：按 {self._flight.dismount_key.upper()} 上坐骑并持续锁定骑乘状态")
        if not self._flight.dismount(screen_guard=self._patrol_ground_guard):
            raise NavigationError("骑乘（按 T）被中断")
        self.sleep(0.35)

    def _patrol_enforce_mount_policy(self, label: str, *, default_ground: bool = False):
        """按当前持续骑乘策略纠偏（优先飞行像素快检，必要时辅以右侧提示）：
        - dismounted（或陆行默认）：若检测到飞行 HUD，立即按 T 解除；
        - mounted：若未处于骑乘/飞行状态，补按 T 恢复骑乘。
        """
        policy = getattr(self, '_patrol_mount_policy', None)
        if policy is None and default_ground:
            policy = 'dismounted'
        if policy == 'dismounted':
            try:
                airborne = bool(self._patrol_flight_state(f'{label}_enforce_dismount'))
            except Exception:
                return
            if airborne:
                self._flight.release_all()
                self.log_info(f"持续下坐骑保护（{label}）：检测到飞行 HUD，按 {self._flight.dismount_key.upper()} 解除")
                self._flight.dismount(screen_guard=self._patrol_ground_guard)
                self.sleep(0.35)
        elif policy == 'mounted':
            try:
                airborne = bool(self._patrol_flight_state(f'{label}_enforce_mount'))
            except Exception:
                return
            if not airborne:
                ms = self._patrol_mount_prompt_state()
                if ms in ('mounted_air', 'mounted_ground'):
                    return
                self._flight.release_all()
                self.log_info(f"持续骑乘保护（{label}）：当前未骑乘，按 {self._flight.dismount_key.upper()} 补上坐骑")
                self._flight.dismount(screen_guard=self._patrol_ground_guard)
                self.sleep(0.35)
    @staticmethod
    def _patrol_landing_seconds(entry):
        """航点“落地等待(秒)”：退出飞行后的落地时间，默认 0（只等飞行 HUD 复查）。"""
        seconds = entry.get('landing_seconds', 0.)
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or not 0 <= seconds <= LANDING_SECONDS_MAX):
            raise NavigationError("航点落地等待无效")
        return float(seconds)

    def _patrol_release_ground_mount(self, label):
        """兜底（暂未接入，死代码）：误按 T 骑上了陆行坐骑时再按一次 T 解除。

        现在没有“陆行坐骑 / 飞行坐骑 / 步行”的识别：飞行 HUD 只能区分飞行与非飞行，
        在地面按 T 会在步行和骑乘之间切换，看不出当前是哪种就不能安全地按。
        等有骑乘状态识别后，在陆行前调用本方法。
        """
        raise NotImplementedError(f"{label}: 尚未实现陆行坐骑识别，不按 T")

    def _patrol_walk_check_redundancy_gather(self, frame, route, cursor, estimate):
        """在采集航点前后冗余区内实时 OCR 检测 F 交互提示；命中即停步按 F 采集。

        返回 ``(gathered_current, close_to_pending)``：
        - ``gathered_current`` 为 True 表示当前目标航点 ``cursor`` 已在冗余区内完成采集，可提前结束本段；
        - ``close_to_pending`` 为 True 表示距未采集点已进入近距区，缩短步长避免一步冲过交互范围。
        """
        if frame is None or not route:
            return False, False
        done = getattr(self, '_patrol_gather_done', None)
        if done is None:
            done = set()
            self._patrol_gather_done = done
        units = float(getattr(self, '_patrol_units', 3.2768) or 3.2768)
        redundancy_units = self.GROUND_WALK_GATHER_REDUNDANCY_M * units
        close_units = self.GROUND_WALK_GATHER_CLOSE_M * units
        nearby = []
        lo = max(0, cursor - 2)
        hi = min(len(route), cursor + 3)
        for idx in range(lo, hi):
            if idx in done:
                continue
            wp = route[idx]
            if float(wp.get('gather_seconds', 0.0) or 0.0) <= 0:
                continue
            dist = estimate.distance_to(Point(wp['x'], wp['y']))
            if dist <= redundancy_units:
                nearby.append((dist, idx, wp))
        if not nearby:
            return False, False
        nearby.sort(key=lambda row: row[0])
        close_to_pending = nearby[0][0] <= close_units
        try:
            from src.tasks.gathering import (
                GatherStore, extract_interact_option_text, interact_menu_matches, read_interact_menu,
            )
            cfg = GatherStore(self.storage_root).load_config()
            def _ocr(patch):
                return self.ocr(x=0.0, y=0.0, to_x=1.0, to_y=1.0, frame=patch) or []
            menu = read_interact_menu(frame, _ocr, cfg)
            if not menu.get('found'):
                return False, close_to_pending
            matched_text = extract_interact_option_text(menu)
            for _dist, wp_idx, wp_entry in nearby:
                expected = str(wp_entry.get('gather_item', '') or '').strip()
                if interact_menu_matches(menu, expected):
                    wp_name = str(wp_entry.get('name') or wp_entry.get('point_id') or f'w{wp_idx}')
                    self.log_info(
                        f"采集冗余区 OCR 命中（{wp_name}：{matched_text or expected or 'F'}），立即停步按 F 采集",
                        notify=True,
                    )
                    self._flight.release_all()
                    self._patrol_waypoint_gather(wp_entry, wp_idx)
                    if wp_idx == cursor:
                        return True, False
                    # 若顺路采了前/后相邻点，继续判断剩余未采集点是否仍在近距区
                    rem = [d for d, i, _ in nearby if i not in done]
                    return False, bool(rem and min(rem) <= close_units)
        except Exception as exc:
            self.log_info(f"采集冗余区 OCR 检测异常（已跳过）：{type(exc).__name__}: {exc}")
        return False, close_to_pending

    def _patrol_ground_hybrid_localizer(self):
        """懒加载与录制同源的陆行双层定位器（SIFT 绝对锚定 + 小窗口高频局部追踪）。"""
        map_name = str(self.config.get('地图') or '')
        units = float(getattr(self, '_patrol_units', 3.2768) or 3.2768)
        radius_m = float(getattr(self, '_patrol_minimap_radius_m', 0.0) or 0.0)
        cache_key = (map_name, round(units, 4), round(radius_m, 2))
        if getattr(self, '_ground_hybrid_cache_key', None) == cache_key:
            return getattr(self, '_ground_hybrid_localizer', None)
        self._ground_hybrid_cache_key = cache_key
        self._ground_hybrid_localizer = None
        try:
            registry = getattr(self, '_registry', None)
            world = registry.get(map_name) if registry is not None and map_name else None
            if world is None or not getattr(world, 'base_image_path', None):
                return None
            from src.autopilot.ground_localizer import GroundHybridLocalizer
            asset_dir = self.storage_root / 'assets/map'
            loc = GroundHybridLocalizer.from_world(
                world,
                units_per_meter=units,
                asset_dir=asset_dir if asset_dir.is_dir() else None,
                icon_mask_enabled=bool(getattr(self, '_patrol_mask_snapshot', True)),
            )
            self._ground_hybrid_localizer = loc
            self.log_info(f"陆行同源双层定位器已就绪（{map_name}：SIFT 锚定 + 高频小窗口追踪）")
            return loc
        except Exception as exc:
            self.log_info(f"陆行同源定位器初始化失败，回退常规小地图定位：{type(exc).__name__}: {exc}")
            return None

    def _patrol_walk_leg(self, controller, camera, route, cursor, measurement, error, *,
                         keep_moving_on_exit: bool = False):
        """连续按住 W 走完一个 ground_arrival 陆行航段（同源双层定位 + 边走边实时纠偏）。

        改造要点：
        1. 优先使用与录制同源的 GroundHybridLocalizer（SIFT 绝对锚定 + ±24px 高频模板追踪 +
           实时小地图箭头朝向），消除“录制用 SIFT、陆行用旧 NCC”的系统偏移；
        2. 巡航中持续按住 W（或 WASD 方向键）并以 ~12Hz 高频实时微调鼠标视角，不再每 0.4s
           松键停顿；连续陆行航点之间可保持按住 W 无缝衔接；
        3. 仅在大角度急转弯（>55°）、进入 18m 采集冗余区 OCR 命中停步按 F、或陆行结束时松键。
        """
        if (self._patrol_strategy_cfg["strategy"] == CALIBRATION_STRATEGY_BIGMAP_ONLY
                or self._minimap_matcher is None):
            raise NavigationError("陆行段需要含小地图的校准策略（大地图+小地图 或 仅小地图）")
        entry = route[cursor]
        target = Point(entry['x'], entry['y'])
        already_walking = bool(getattr(self._flight, 'direction_held', False))
        self._patrol_enforce_mount_policy(f'walk_start_{cursor}', default_ground=True)
        if not already_walking:
            self._patrol_ensure_grounded(f'ground_walk_{cursor}',
                                         landing_seconds=self._patrol_landing_seconds(entry))
        if getattr(self, '_wasd_b_perception', None) is not None:
            self._patrol_minimap_reset_localization_state(measurement, error)
        hybrid = self._patrol_ground_hybrid_localizer()
        if hybrid is not None and not already_walking:
            hybrid.reset()
        self._first_report['ground_walks'] = self._first_report.get('ground_walks', [])
        self._first_report['ground_walks'].append(
            {'waypoint_id': entry['point_id'], 'index': cursor, 'at': time.perf_counter(),
             'status': 'started', 'hybrid': hybrid is not None, 'continuous_w': True})
        started = time.perf_counter()
        estimate = measurement.position
        last_fix_at = started
        last_progress = estimate
        last_progress_at = started
        active_key = getattr(self._flight, '_direction', None) if already_walking else None
        prev_yaw_err = None
        yaw_auto_cal = bool(self.config.get('陆行镜头灵敏度自校准', False))
        pending_cal = None  # (dx, heading_before, dispatched_at)
        ticks = 0
        arrived_cleanly = False
        try:
            while True:
                self._patrol_budget()
                now = time.perf_counter()
                if now - started > self.GROUND_WALK_LEG_TIMEOUT_SECONDS:
                    raise NavigationError(
                        f"ground leg to {entry['point_id']} exceeded "
                        f"{self.GROUND_WALK_LEG_TIMEOUT_SECONDS:.0f}s; aborting before input")
                if not self._patrol_ground_guard():
                    raise NavigationError("地面步行丢失新鲜世界画面")
                frame = self._patrol_last_world_frame
                stamp = getattr(self, '_patrol_last_world_stamp', None) or time.perf_counter()
                tier = None
                got_fix = False
                if hybrid is not None:
                    gfix = hybrid.locate(
                        frame, stamp, (estimate.x, estimate.y),
                        force_sift=(ticks == 0 and not already_walking),
                        moving=(active_key is not None),
                        heading_hint=(camera.heading if camera is not None else None),
                    )
                    if gfix.heading is not None and camera is not None:
                        if yaw_auto_cal and pending_cal is not None:
                            cal_dx, cal_h0, cal_t = pending_cal
                            pending_cal = None
                            if 0.0 < (now - cal_t) <= 0.30 and abs(cal_dx) >= 25:
                                actual_deg = ((gfix.heading - cal_h0 + 180.0) % 360.0) - 180.0
                                if abs(actual_deg) >= 1.5:
                                    old_ppd = float(getattr(camera, 'pixels_per_degree', 15.0) or 15.0)
                                    meas_ppd = abs(float(cal_dx)) / abs(actual_deg)
                                    if 0.35 * old_ppd <= meas_ppd <= 2.8 * old_ppd:
                                        new_ppd = max(5.0, min(40.0, 0.90 * old_ppd + 0.10 * meas_ppd))
                                        camera.pixels_per_degree = new_ppd
                        camera.heading = gfix.heading
                        camera.heading_source = "minimap_arrow"
                        controller.heading = camera.heading
                    if gfix.accepted and gfix.position is not None:
                        estimate = Point(*gfix.position)
                        error = max(0., float(gfix.error_units or 0.))
                        tier = 'trusted'
                        got_fix = True
                else:
                    self._patrol_minimap_frame_hook(frame, estimate, cadence_seconds=0.12)
                    tier = self._minimap_pose_tier()
                    if self._minimap_new_pose and tier == 'trusted' and self._minimap_pose is not None:
                        estimate = Point(*self._minimap_pose)
                        error = max(0., float(self._minimap_pose_error or 0.))
                        got_fix = True
                if got_fix:
                    measurement = Measurement(
                        estimate, stamp, f"walk-{uuid4().hex}",
                        self._wasd_context, False, source='dead_reckoning')
                    self._special_pose = (estimate.x, estimate.y)
                    self._special_pose_error = error
                    self._special_pose_verified = False
                    last_fix_at = now
                    if estimate.distance_to(last_progress) >= self.GROUND_WALK_STUCK_MIN_UNITS:
                        last_progress = estimate
                        last_progress_at = now
                    elif active_key is not None and (now - last_progress_at) >= self.GROUND_WALK_STUCK_SECONDS:
                        raise NavigationError(
                            f"前往 {entry['point_id']} 的地面航段卡住："
                            f"连续 {self.GROUND_WALK_STUCK_SECONDS:.0f} 秒可信定位没有进展；前方有障碍")
                else:
                    if (now - last_fix_at) >= self.GROUND_WALK_STALE_SECONDS:
                        raise NavigationError(
                            f"前往 {entry['point_id']} 的地面步行：连续 {self.GROUND_WALK_STALE_SECONDS:.1f} 秒"
                            f"没有可信小地图定位；停止，不猜测位置")
                    # 短时未定位：若超 1.2 秒仍无新定位，先松键等待避免盲走
                    if active_key is not None and (now - last_fix_at) >= 1.2:
                        self._flight.release_all()
                        active_key = None
                    self.sleep(self.GROUND_WALK_TICK_SECONDS)
                    ticks += 1
                    continue
                self._patrol_trace(estimate, error, 'estimated', label=f'walk:{cursor}',
                                   captured_at=now)
                gathered_cur, close_gather = self._patrol_walk_check_redundancy_gather(
                    frame, route, cursor, estimate)
                if gathered_cur:
                    active_key = None
                    arrived_cleanly = True
                    break
                if not getattr(self._flight, 'direction_held', False):
                    active_key = None
                pending_gather = (
                    float(entry.get('gather_seconds', 0.0) or 0.0) > 0
                    and cursor not in getattr(self, '_patrol_gather_done', ())
                )
                dist_now = estimate.distance_to(target)
                if pending_gather:
                    if dist_now <= self.GROUND_WALK_GATHER_ARRIVAL_UNITS or (
                        (now - started) >= 5.0 and dist_now <= self._patrol_must_reach_radius()
                    ):
                        arrived_cleanly = True
                        break
                elif keep_moving_on_exit:
                    if dist_now <= self.GROUND_WALK_WAYPOINT_ARRIVAL_UNITS:
                        arrived_cleanly = True
                        break
                elif self._patrol_waypoint_reached(entry, estimate, verified=False, tier=tier,
                                                   cursor=cursor):
                    arrived_cleanly = True
                    break
                # 连续按住 W + 高频实时纠偏（纯追踪弯道前瞻 + 镜头 PD 微调 / WASD 无缝切轴）
                aim_target = self._patrol_walk_lookahead(
                    route, cursor, estimate, lookahead_units=self.GROUND_WALK_LOOKAHEAD_UNITS)
                # 本 55ms 步首已通过 _patrol_ground_guard() 校验新鲜世界帧；同一帧内的
                # refresh_direction / camera_yaw_moving 复用本次校验结果，避免单步重复跑 3 次画面分类拖慢闭环频率。
                _tick_guard = lambda _st=stamp: (
                    (time.perf_counter() - _st) <= 0.25
                    and self._patrol_last_world_frame is not None
                )
                if camera is None:
                    key, _bearing_error = controller.quantized_axis(estimate, aim_target)
                    if key is None:
                        key = 'W'
                    if active_key != key or not getattr(self._flight, 'direction_held', False):
                        if not self._flight.start_direction(key, screen_guard=self._patrol_ground_guard):
                            raise NavigationError("地面步行输入被中断")
                        active_key = key
                    elif not self._flight.refresh_direction(screen_guard=_tick_guard):
                        raise NavigationError("地面步行输入被中断")
                else:
                    decision = camera.plan_to(estimate, aim_target)
                    stop_turn_deg = 20.0 if (ticks == 0 and not already_walking) else self.GROUND_WALK_STOP_TURN_DEG
                    if not decision.aligned and abs(decision.error_deg) > stop_turn_deg:
                        if active_key is not None:
                            self._flight.release_all()
                            active_key = None
                        self._patrol_camera_yaw(camera, decision, guard=self._patrol_ground_guard)
                        ticks += 1
                        continue
                    if active_key != 'W' or not getattr(self._flight, 'direction_held', False):
                        if not self._flight.start_direction('W', screen_guard=self._patrol_ground_guard):
                            raise NavigationError("地面步行输入被中断")
                        active_key = 'W'
                    elif not self._flight.refresh_direction(screen_guard=_tick_guard):
                        raise NavigationError("地面步行输入被中断")
                    if not decision.aligned and decision.mouse_dx and abs(decision.error_deg) > self.GROUND_WALK_YAW_DEADBAND_DEG:
                        # 高频闭环阻尼比例控制（PD）：保留已标定符号，抑制 18Hz 频繁小幅过冲甩头
                        raw_dx = float(decision.mouse_dx)
                        err_deg = float(decision.error_deg)
                        scale_pd = 0.65
                        if prev_yaw_err is not None and abs(err_deg) > 1e-3:
                            d_err = err_deg - prev_yaw_err
                            # 误差正在快速收敛时适度减阻尼，避免摆头
                            scale_pd = max(0.35, min(0.85, 0.65 + 0.15 * (d_err / max(abs(err_deg), 4.0))))
                        dx = int(round(raw_dx * scale_pd))
                        if dx == 0:
                            dx = 1 if raw_dx > 0 else -1
                        dx = max(-self.GROUND_WALK_MOVING_YAW_MAX_PX,
                                 min(self.GROUND_WALK_MOVING_YAW_MAX_PX, dx))
                        h_before = camera.heading
                        if dx and self._flight.camera_yaw_moving(dx, screen_guard=_tick_guard):
                            camera.commit(dx)
                            controller.heading = camera.heading
                            if yaw_auto_cal and h_before is not None and abs(dx) >= 25:
                                pending_cal = (dx, float(h_before), now)
                        prev_yaw_err = err_deg
                    else:
                        prev_yaw_err = float(decision.error_deg) if decision is not None else None
                self.sleep(self.GROUND_WALK_CLOSE_TICK_SECONDS if close_gather else self.GROUND_WALK_TICK_SECONDS)
                ticks += 1
        finally:
            if not (arrived_cleanly and keep_moving_on_exit):
                self._flight.release_all()
                self._flight.drain_direction_motion()
                controller.last_key = None
                self._special_motion = None
        self._first_report['ground_walks'][-1].update(
            {'status': 'arrived', 'windows': ticks,
             'x': estimate.x, 'y': estimate.y,
             'elapsed_seconds': time.perf_counter() - started})
        self._special_flush()
        return measurement, error

    def _patrol_wait_tp_arrival(self, cached):
        """点传送后等落地世界画面。返回 ``(cache_ready, cached, stamp)``。

        加载画面不是大地图，界面判定会把它当成 world；必须再看主界面按钮（带分数门槛）。
        实机 2026-10-31：旧检查 threshold=0 任何画面都命中（加载画面分数 0.0），
        起飞键在加载画面按下，起飞后检测不到飞行标识，201 直接停止。
        """
        since = None
        cache_ready = False
        hud_required = True
        left_old_view = False   # 见过加载画面（世界判定但无主界面按钮）才算离开传送前的画面
        loading_visual_seen = False  # 独立切图/黑屏过渡帧证据（纯世界帧 HUD 漏读不计入）
        wait_started = time.perf_counter()
        for frame, stamp in self._first_fresh_frames(time_out=45):
            self._patrol_budget()
            screen = self._diagnostic_screen(frame)
            self._flight.release_all()
            ready = screen == "world"
            if ready and hud_required:
                score = self._world_hud_score(frame)
                if score is None:
                    self.log_info("TP arrival HUD check unavailable; using world screen only")
                    hud_required = False
                    cached = None   # 无法确认落地画面：缓存落点不可用，改走大地图实测
                else:
                    ready = score >= self.TP_ARRIVAL_HUD_MIN_SCORE
                    if not ready:
                        left_old_view = True
                        if (isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.size > 0
                                and (float(frame.mean()) <= 18.0 or float(frame.std()) <= 12.0)):
                            loading_visual_seen = True
            since = (stamp if since is None else since) if ready else None
            # 传送前的旧画面也有主界面按钮：没见到加载画面时多等几秒再认。
            settled = left_old_view or time.perf_counter()-wait_started >= self.TP_ARRIVAL_MIN_WAIT_SECONDS
            if since is not None and stamp-since >= 2 and settled:
                cache_ready = cached is not None
                break
            if hud_required and time.perf_counter()-wait_started >= 30:
                if cached is not None:
                    self.log_info("TP cached arrival HUD not confirmed; falling back to map observation")
                    break
                self.log_info("TP arrival HUD not confirmed in 30s; using world screen only")
                hud_required = False
                since = None
        else:
            raise NavigationError("TP 后等待世界画面/加载超时；原地停止")
        self._first_report['teleport']['arrival_wait'] = {
            'seconds': time.perf_counter()-wait_started, 'loading_seen': left_old_view,
            'loading_visual_seen': loading_visual_seen, 'hud_confirmed': hud_required}
        return cache_ready, cached, stamp

    def _patrol_tp_needs_city_select(self, tp):
        """该 TP 是否为弗利斯城·星脉节点（大地图选中后需补点选城市）。

        判定完全依据数据而非屏幕文字：map_id 为 felis 且 TP 世界坐标与
        :data:`FELIS_CITY_TP_WORLD_XY`（route 203 起点，即 felis.json 中
        (-1177.1, 694.5) 的"星脉节点"）距离 <= 2 世界单位。其余三条星脉
        航线（202/206/207 对应另三个坐标）不受影响。
        """
        if getattr(self, "_patrol_map_id", "") != "felis":
            return False
        try:
            return math.dist((float(tp["x"]), float(tp["y"])),
                             FELIS_CITY_TP_WORLD_XY) <= FELIS_CITY_TP_MATCH_UNITS
        except (KeyError, TypeError, ValueError):
            return False

    def _teleport_button_boxes(self, frame):
        """右下“传送”按钮的 OCR 命中（先严格匹配，再去空格模糊匹配）；没有返回空列表。

        实机教训（203 星脉节点）：PP-OCR 常把按钮读成“传 送”等带空格变体，锚定正则会漏。
        """
        buttons = self.ocr(x=.76, y=.87, to_x=.97, to_y=.98,
            match=self.lang.patrol.teleport_button, frame=frame)
        if buttons:
            return buttons
        matched = []
        for box in self.ocr(x=.74, y=.86, to_x=.98, to_y=.99, frame=frame) or []:
            text = str(getattr(box, "name", "") or getattr(box, "text", ""))
            compact = text.replace(" ", "").replace("\u3000", "").strip()
            if compact and re.search(r"传送|傳送|teleport", compact, re.IGNORECASE):
                matched.append(box)
        return matched

    @staticmethod
    def _score_tp_overlap_option(raw_text: str, tp_name: str) -> int:
        """通用重叠 TP 选项模糊打分（抗空格、抗单字 OCR 错字）：命中目标名或星脉/节点返回 >=50。"""
        compact = re.sub(r"[\s\u3000·・\-_.,，。:：()（）]+", "", str(raw_text or ""))
        if not compact:
            return 0
        tp_clean = re.sub(r"[\s\u3000·・\-_.,，。:：()（）]+", "", str(tp_name or ""))
        # 去掉“星脉节点/简易节点/传送点”后缀，提取核心地名（如“弗利斯城”“狼嚎平原”）
        prefix = re.sub(r"(?:星脉节点|简易节点|星脉|节点|传送点|锚点)$", "", tp_clean)
        score = 0
        if prefix and prefix in compact:
            score += 100
        elif prefix and len(prefix) >= 2:
            # 字符重叠兜底：如“弗利斯城”被 OCR 成“弗利斯成”或“弗 利 斯”，3~4 字命中 >=2 字即算命中
            overlap = sum(1 for ch in set(prefix) if ch in compact)
            need = 2 if len(set(prefix)) >= 3 else len(set(prefix))
            if overlap >= need:
                score += 55 + overlap * 10
        if re.search(r"星脉|节点|傳送|传送", compact):
            score += 30 if score > 0 else 50
        return score

    def _patrol_teleport_button(self):
        """点选 TP 图标后读右下传送按钮；若多个图标重叠弹出选项列表，自动通用 OCR + 滚轮 + 鼠标点击选中目标 TP。"""
        self._patrol_budget()
        frame, stamp = self._first_fresh_frame()
        if (frame.shape[:2] != (1080, 1920)
                or not 0 <= time.perf_counter()-stamp <= .75):
            return None
        if self._diagnostic_images_enabled():
            if not write_image(self._first_out / "teleport_selected_panel.png", frame):
                raise OSError("TP 选择截图写入失败")

        tp_name = str(getattr(self, "_first_report", {}).get("teleport", {}).get("target", {}).get("name", "") or "")
        known_overlap = bool(getattr(self, "_patrol_tp_city_select_pending", False))

        # 通用重叠 TP 选项识别（覆盖弗利斯城及未来任意图标重叠的 TP 点）：
        # 先看传送按钮是否已直接弹出；未弹出时扫描屏幕右侧通用选项列表区（1100..1520, 420..760），
        # 支持模糊去空格/容错字匹配，列表较长时滚轮下翻查找，找到后必须用鼠标点击选中。
        if not self._teleport_button_boxes(frame):
            option_selected = False
            panel_direct = False
            scroll_used = 0
            max_rounds = 6 if known_overlap else 4
            for rd in range(max_rounds):
                if rd > 0:
                    self.sleep(.28)
                    frame, stamp = self._first_fresh_frame()
                if self._teleport_button_boxes(frame):
                    panel_direct = True
                    break
                if bool(self.ocr(x=.72, y=.12, to_x=1.0, to_y=1.0,
                                 match=self.lang.patrol.custom_marker_panel, frame=frame)):
                    self.log_info("custom marker panel popped instead of TP options; dismiss and retry")
                    self._flight.hold("esc", .05)
                    self.sleep(.3)
                    return None
                raw_boxes = self.ocr(x=1100/1920.0, y=420/1080.0,
                                     to_x=1520/1920.0, to_y=760/1080.0,
                                     frame=frame) or []
                best_opt = None
                best_score = 0
                best_text = ""
                for opt in raw_boxes:
                    text = str(getattr(opt, "name", "") or getattr(opt, "text", ""))
                    sc = self._score_tp_overlap_option(text, tp_name)
                    if sc > best_score:
                        best_score, best_opt, best_text = sc, opt, text
                if best_opt is not None and best_score >= 50:
                    cx = min(1420, max(1180, round(best_opt.x + best_opt.width / 2)))
                    cy = min(740, max(440, round(best_opt.y + best_opt.height / 2)))
                    self._patrol_map_input(cx, cy, allow_panel=True)
                    self._first_report["teleport"]["city_select"] = {
                        "pixel": [cx, cy], "attempted": True, "ocr_verified": True,
                        "matched_text": best_text, "score": best_score, "scrolls": scroll_used,
                    }
                    self.log_info(
                        f"TP overlap option OCR matched {best_text!r} (score={best_score}, target={tp_name!r}) "
                        f"and clicked at ({cx}, {cy})"
                    )
                    self._patrol_tp_city_select_pending = False
                    option_selected = True
                    self.sleep(.4)
                    frame, stamp = self._first_fresh_frame()
                    break
                # 已知重叠列表（如弗利斯城）或画面中明确识别到 >=2 个相邻选项条目但目标尚未露出 -> 滚轮下翻
                has_list_items = len(raw_boxes) >= 2 or any(
                    re.search(r"对决|奇波|秘境|副本|挑战|商店", str(getattr(b, "name", "") or getattr(b, "text", "")))
                    for b in raw_boxes
                )
                if has_list_items and scroll_used < 4:
                    self._patrol_map_input(1285, 590, wheel=True, allow_panel=True)
                    scroll_used += 1
                    continue
                if not known_overlap and not has_list_items:
                    # 普通非重叠 TP 未出现选项列表，直接进入常规传送按钮等待
                    break

            if panel_direct:
                self._patrol_tp_city_select_pending = False
            elif known_overlap and not option_selected:
                self.log_info("Overlap TP options never appeared via OCR; aborting click to prevent marker")
                self._flight.hold("esc", .05)
                self.sleep(.3)
                return None
        # OCR on the actual selected panel, not a projected icon assertion.
        # 点选后面板有 300-500ms 弹出动画：空 OCR 是"还没弹出"（重试），
        # 自定义标记面板是"选错了"（立即拒绝），最多等 3 轮。
        # 实机教训（203 星脉节点）：PP-OCR 对右下"传送"按钮常返回"传 送"等
        # 带空格变体，锚定正则 `^传送$` 匹配空 → 被误判为"选错标签"而 Esc
        # 关掉真正打开的传送面板 → 外层重选 TP → 死循环。因此：
        #   1) 严格匹配失败后再做一次原始 OCR，按"空格剥离 + 模糊正则"兜底；
        #   2) 城市选项已 OCR 验证过时，直接以确定性坐标 (1660,1000) 兜底，
        #      绝不再 Esc 让面板白白关闭。
        buttons, rejected = [], False
        city_verified = bool(getattr(self, "_first_report", {}).get("teleport", {})
                             .get("city_select", {}).get("ocr_verified"))
        for _ in range(3):
            buttons = self._teleport_button_boxes(frame)
            rejected = not buttons and bool(self.ocr(x=.72, y=.12, to_x=1, to_y=1,
                match=self.lang.patrol.custom_marker_panel, frame=frame))
            if buttons or rejected:
                break
            self.sleep(.4)
            frame, stamp = self._first_fresh_frame()
        self._first_report["teleport"].update({"selection_method": "projected; icon not verified",
            "panel_capture_timestamp": stamp, "custom_marker_panel": bool(rejected),
            "button_text": [b.name for b in buttons]})
        self._patrol_budget()
        if rejected:
            # 确认弹的是自定义标记面板（点歪了）：Esc 清掉误弹面板,交外层重试。
            self.log_info("custom marker panel confirmed after TP click; Esc and retry "
                          "with corrected projection")
            self._flight.hold("esc", .05)
            self.sleep(.4)
            return None
        if not buttons and city_verified:
            # 城市选项已通过 OCR 验证，传送面板必已打开——按用户实测按钮中心
            # (1660,1000) 兜底点击，绝不 Esc 退回（否则重选 TP 死循环）。
            self.log_info("teleport button OCR missed but city select verified; "
                          "clicking verified button center (1660, 1000)")
            return 1660, 1000
        if not buttons:
            self.log_info("teleport panel not detected after TP click; retry selection")
            self._flight.hold("esc", .05)
            self.sleep(.4)
            return None
        button = buttons[0]
        x, y = round(button.x + button.width/2), round(button.y + button.height/2)
        if not (1460 <= x <= 1863 and 940 <= y <= 1058):
            if city_verified:
                self.log_info(f"teleport OCR button at ({x}, {y}) outside action region; "
                              f"city verified, clicking verified center (1660, 1000)")
                return 1660, 1000
            raise NavigationError("TP 按钮的 OCR 结果不在操作区域内")
        return x, y

    def _patrol_map_frame(self, *, allow_panel=False, what="输入"):
        """取 ≤0.75s 的 1080p 大地图帧；静止画面多等几帧，不因单帧偏旧中止。

        WGC 只在画面变化时出帧：缩放/拖动后地图静止，第一张可能 0.75~1.5s
        （_first_fresh_frame 允许 1.5s），实机 209/212 即因此在首次拖动前
        直接报错。这里最多 2s 轮询新帧；界面判定用 force，不吃 0.2s 缓存。
        """
        deadline = time.perf_counter() + 2.0
        detail = "没有画面"
        while True:
            frame, stamp = self._first_fresh_frame()
            age = time.perf_counter() - stamp
            screen = "panel" if allow_panel else self._diagnostic_screen(frame, force=True)
            if frame.shape[:2] == (1080, 1920) and 0 <= age <= .75 and screen in ("bigmap", "panel"):
                return frame, stamp
            detail = f"shape={frame.shape[:2]} age={age:.2f}s screen={screen}"
            if time.perf_counter() >= deadline:
                raise NavigationError(f"{what}需要新鲜的 1920×1080 大地图画面（{detail}）")
            self.sleep(.08)

    def _patrol_map_input(self, x, y, *, wheel=False, allow_panel=False):
        self._patrol_budget()
        # allow_panel：点击传送面板上的"传送"按钮时面板正开着，压暗地图使
        # bigmap 签名失配——这是预期状态而非异常（实机 8294b4fa：OCR 已读到
        # "传送"按钮，却在此被 clean-bigmap 门槛拦下，按钮永远点不出去）。
        # 仍保留 1080p 新鲜帧 + 前台校验，只放宽界面判定这一条。
        self._patrol_map_frame(allow_panel=allow_panel, what="输入")
        from src.interaction.input_regions import hud_path_blocked
        hwnd = self.get_game_hwnd()
        if hud_path_blocked(hwnd, (x, y)):
            raise NavigationError('大地图输入位置被巡航 HUD 覆盖；请关闭 HUD 后重试')
        if not game_input_allowed(self):
            raise NavigationError('大地图输入门控拒绝')
        background = getattr(self, '_background_interaction', None)
        if background is not None:
            queued = background.scroll(x, y, -120) if wheel else background.click(x, y, delay=.08)
            if not queued:
                raise NavigationError(f"后台大地图消息未提交：{background.status().get('last_error')}")
            return
        import win32api
        import win32con
        if wheel:
            win32api.SetCursorPos(win32gui.ClientToScreen(hwnd, (x, y)))
            if not game_input_allowed(self):
                raise NavigationError("滚轮缩放前大地图失去前台")
            win32api.mouse_event(win32con.MOUSEEVENTF_WHEEL, 0, 0, -120, 0)
        else:
            # 真实物理点击：移至目标 -> 悬停 40ms (触发 UI hover) -> 复查输入授权 -> 最终定位后按下前再复查 -> 保持 80ms -> 抬起
            screen_x, screen_y = win32gui.ClientToScreen(hwnd, (x, y))
            win32api.SetCursorPos((screen_x, screen_y))
            time.sleep(.04)
            if not game_input_allowed(self):
                raise NavigationError("点击前大地图失去前台")
            pressed = False
            try:
                pressed = bool(click_down(hwnd, x, y, before_down=lambda: game_input_allowed(self)))
                if not pressed:
                    raise NavigationError("按下前大地图失去前台")
                time.sleep(.08)
            finally:
                if pressed:
                    click_up(hwnd)

    def _patrol_map_drag(self, dx, dy, *, steps=8):
        """按住左键拖动大地图，把目标区域带入可点击视野。

        必须在新鲜 1920x1080 bigmap 且前台时调用；拖动全程保持前台校验，
        任何失焦立即中止并保持按键释放。大地图内容跟随光标移动。
        不可点击区域见模块级 MAP_UI_RECTS_1080P 与 _map_clickable。
        """
        import win32api
        import win32con
        hwnd = self.get_game_hwnd()
        self._patrol_budget()
        self._patrol_map_frame(what="拖动")
        if not game_input_allowed(self):
            raise NavigationError("拖动前大地图失去前台")
        # 拖动起点轮换：默认屏幕中心，但中心可能恰落在地图可点按钮上——
        # 按下被 UI 吞掉、拖动无效（实机重试多次）。起点判定比点击更严
        # （不得落在任何 UI rect 上，见 _map_drag_start_ok），不可用或上一轮
        # 已用过备用点时按序换下一个候选。
        # 拖动起点：按拖动方向优先选留出最大长滑行程的安全起点，并叠加轮换与小幅随机偏移（避开地图图标和所有 UI 屏蔽区），
        # 修复之前大位移触发回退循环时永远锁死在 (960, 540) 做同点位同长度滑动的问题。
        import random
        starts = getattr(self, "_patrol_drag_start_used", None) or 0
        self._patrol_drag_start_used = starts + 1
        # 根据滑动方向构造高行程候选并纳入轮换池（不再永远置顶在 0 号位导致重试反复命中同一图标）
        dir_x = 560 if dx > 120 else (1320 if dx < -120 else 960)
        dir_y = 320 if dy > 120 else (740 if dy < -120 else 540)
        pool = [(dir_x, dir_y), *MAP_DRAG_START_CANDIDATES_1080P]
        rot = starts % len(pool)
        rotated = pool[rot:] + pool[:rot]
        prev_start = getattr(self, "_patrol_last_drag_start", None) if starts > 0 else None

        def _jittered_safe(bx, by):
            rx, ry = (75, 60) if starts > 0 else (45, 35)
            for _ in range(8):
                jx = round(bx + random.randint(-rx, rx))
                jy = round(by + random.randint(-ry, ry))
                if not _map_drag_start_ok(jx, jy):
                    continue
                if prev_start is not None and math.hypot(jx - prev_start[0], jy - prev_start[1]) < 140:
                    continue
                return jx, jy
            if _map_drag_start_ok(bx, by) and (prev_start is None or math.hypot(bx - prev_start[0], by - prev_start[1]) >= 140):
                return (bx, by)
            return None

        sx = sy = None
        best_scale = 0.0
        for cand_x, cand_y in rotated:
            pt = _jittered_safe(cand_x, cand_y)
            if pt is None:
                continue
            cx, cy = pt
            for scale in (1.0, 0.92, 0.85, 0.78, 0.70, 0.60, 0.50, 0.40, 0.30):
                ex, ey = round(cx + dx * scale), round(cy + dy * scale)
                if _map_drag_start_ok(ex, ey):
                    if scale > best_scale:
                        sx, sy, best_scale = cx, cy, scale
                    break
            if best_scale >= 0.95:
                break
        if sx is None:
            sx, sy = 960, 540
            best_scale = 0.5
        self._patrol_last_drag_start = (sx, sy)
        dx, dy = dx * best_scale, dy * best_scale
        from src.interaction.input_regions import hud_path_blocked
        end = (round(sx+dx), round(sy+dy))
        if hud_path_blocked(hwnd, (sx, sy), end):
            raise NavigationError('大地图拖动路径经过巡航 HUD；请关闭 HUD 后重试')
        self._first_report["teleport"].update(drag_start_pixel=[sx, sy])
        self.log_info(f"bigmap drag start: ({sx}, {sy})")
        background = getattr(self, '_background_interaction', None)
        if background is not None:
            if not background.mouse_down(sx, sy):
                raise NavigationError('后台地图拖动按下未提交')
        else:
            if not click_down(hwnd, sx, sy, before_down=lambda: game_input_allowed(self)):
                raise NavigationError('拖动按下前大地图失去前台')
        nx, ny = sx, sy
        try:
            for i in range(1, steps+1):
                self._patrol_budget()
                if not game_input_allowed(self):
                    raise NavigationError('拖动中大地图输入门控拒绝')
                point = (round(sx+dx*i/steps), round(sy+dy*i/steps))
                if hud_path_blocked(hwnd, (nx, ny), point):
                    raise NavigationError('拖动中巡航 HUD 覆盖路径')
                nx, ny = point
                if background is not None:
                    if not background.mouse_move(nx, ny):
                        raise NavigationError('后台地图拖动消息未提交')
                else:
                    win32api.SetCursorPos(win32gui.ClientToScreen(hwnd, point))
                time.sleep(.03)
        finally:
            if background is not None:
                if not background.mouse_up(nx, ny):
                    raise NavigationError('后台地图拖动释放未确认')
            else:
                click_up(hwnd)
        self.sleep(.5)

    def _patrol_tp_registration_frame(self, *, after, reason):
        """切图/重采后的截图必须晚于交接点；此处不主动抢回前台。"""
        if not game_input_allowed(self):
            raise NavigationError('TP 配准重采时焦点/输入门控拒绝；不重试输入')
        self._patrol_budget()
        frame, stamp = next(self._first_fresh_frames(time_out=5, previous=after))
        state = self._classify_screen(frame, force=True)
        if not state.is_bigmap:
            raise NavigationError('TP 配准重采时已离开目标大地图；不继续选择 TP')
        identity = self._patrol_read_map_identity(frame, state)
        self._first_report['teleport'].setdefault('registration_frames', []).append({
            'reason': reason, 'captured_at': stamp, 'after': after,
            'map_id': self._patrol_map_id, 'identity': asdict(identity)})
        if identity.name != self._patrol_target_map_name():
            raise NavigationError('TP 配准重采时目标冒险地图身份未确认；不继续点击')
        return frame, stamp

    def _patrol_tp_affine(self, frame, stamp):
        """只对配准无解重采一次，不重跑选点/传送，不吞输入或程序异常。"""
        target_map = self._patrol_map_id
        attempts = self._first_report['teleport'].setdefault('registration_attempts', [])
        for retry in range(2):
            if not game_input_allowed(self):
                raise NavigationError('TP 配准时焦点/输入门控拒绝；不重试输入')
            self._patrol_budget()
            if self._patrol_map_id != target_map:
                raise NavigationError('TP 配准期间目标地图上下文已变更')
            matrix = self._bigmap_registrar.solve_affine(frame)
            attempts.append({'captured_at': stamp, 'retry': retry,
                'map_id': target_map, 'matched': matrix is not None,
                'inliers': int(getattr(self._bigmap_registrar, 'last_inliers', 0)),
                'residual_world': getattr(self._bigmap_registrar, 'last_residual_world', None)})
            if matrix is not None:
                if retry:
                    self.log_info('TP 实际视图配准重采成功（重试 1/1）')
                return matrix
            if retry:
                raise NavigationError('TP 实际视图的仿射配准不可用：新鲜帧配准 2 次失败（已重试 1/1，未点击 TP）')
            self.log_info('TP 实际视图配准暂不可用；等待新帧，正在重采重试 1/1')
            self.sleep(.4)
            frame, stamp = self._patrol_tp_registration_frame(
                after=max(stamp, time.perf_counter()), reason='affine_retry')

    @_without_patrol_hud
    def _patrol_teleport(self, tp, origin, origin_error):
        self._perception_reset('teleport')
        if getattr(self, '_wasd_b_perception', None) is not None:
            self._patrol_minimap_reset_localization_state()
        position = Point(float(tp["x"]), float(tp["y"]))
        # Even nearby origins must actually TP: only TP establishes the user's
        # camera-aligned-with-character mechanic. Position proximity cannot.
        self._patrol_arrival_heading = None
        self._patrol_heading_quality = {"accepted": False}
        self._first_report["teleport"] = {"target": tp, "status": "selecting"}
        settings = getattr(self, '_patrol_control_settings', None) or {}
        if settings.get('mode') == PATROL_CONTROL_CAMERA:
            reader = self._patrol_heading_reader()
            reset = getattr(reader, 'reset', None)
            if callable(reset):
                reset('teleport')
            setter = getattr(reader, 'set_context', None)
            if callable(setter):
                setter(route_id=getattr(self, '_patrol_active_route_id', None), frame='tp_selection')
        # 弗利斯城·星脉节点（按 map_id+世界坐标写死判定）：本轮选中后需先补点
        # 选"弗利斯城"再点传送（见 _patrol_teleport_button）；重开图/换点重试
        # 时重置，避免把补点动作带到其他 TP 上。
        self._patrol_tp_city_select_pending = self._patrol_tp_needs_city_select(tp)
        self._patrol_drag_start_used = 0  # 每个新 TP 目标从默认起点重新轮换
        panel_dismissals = 0  # 关了又弹视为签名误检或面板异常，快速停止
        tp_max_landing_m = 260.0 if tp.get('kind') == 'boss' else 150.0
        tp_max_landing_units = tp_max_landing_m * self._patrol_units
        tp_store, cached = None, None
        try:
            tp_store = TPObservationStore(self.storage_root / OUTPUT_DIR / 'tp_observations.json')
            if (getattr(self, '_patrol_recovery_launch', None) is None
                    and not getattr(self, '_patrol_smooth_recovery_strict_tp', False)):
                cached = tp_store.lookup(self._patrol_map_id, tp,
                    camera_id=self._wasd_context.camera_id,
                    max_landing_distance=tp_max_landing_units)
        except (OSError, ValueError, TypeError) as exc:
            self.log_info(f"TP landing cache unavailable; measuring arrival instead: {exc}")
        self._first_report['teleport']['arrival_cache_available'] = cached is not None
        self._patrol_mount_policy = None
        self._zoom_budget = 3  # 与用户"最多缩 3 次"限制共享
        # 地图身份在本 TP 会话内只需确认一次（用户 2026-10-27）：大地图打开
        # 且横幅确认是目标地图后，后续拖拽/重试轮次不再重复 OCR——拖拽只
        # 平移视口不换图，重复 OCR 反而会被 boss 横幅等视口内容干扰
        # （实机 "LV.72柯瑞夏" 误判进错地图）。
        map_identity_confirmed = False
        for attempt in range(15):
            self._patrol_budget()
            frame, stamp = self._first_fresh_frame()
            if self._diagnostic_screen(frame) != "bigmap":
                map_identity_confirmed = False
                # 若当前是按 Esc 弹出的大世界功能菜单（右上角 X），或重试轮有残余面板，才按一次 Esc 关闭；
                # 已经在大世界 (world) 时绝不盲按 Esc，直接开图。
                if self._is_esc_menu_open(frame) or (attempt > 0 and self._diagnostic_screen(frame) != "world"):
                    self._flight.hold("esc", .05)
                    self.sleep(.4)
                    frame, stamp = self._first_fresh_frame()
                if self._diagnostic_screen(frame) != "bigmap" and self._open_bigmap():
                    frame, stamp = self._first_fresh_frame()
                if self._diagnostic_screen(frame, force=True) != "bigmap":
                    # 仅在仍非大世界且非大地图（说明有残余弹窗/菜单挡住了 M）时补按一次 Esc 再开图。
                    if self._is_esc_menu_open(frame) or self._diagnostic_screen(frame, force=True) != "world":
                        self._flight.hold("esc", .05)
                        self.sleep(.4)
                    if self._open_bigmap():
                        frame, stamp = self._first_fresh_frame()
                if self._diagnostic_screen(frame, force=True) != "bigmap":
                    # 区分失焦/缺权限（未切到前台或按 M 被拦截）与真没开出图，便于直接排查。
                    if not game_input_allowed(self):
                        raise NavigationError("无法打开大地图：游戏未在前台或缺少管理员权限")
                    raise NavigationError("无法打开大地图：已按 M 但未检测到有效大地图")
            if not map_identity_confirmed:
                self._patrol_ensure_target_adventure_map(trust_current_view=False)
                # 内部可能刚从另一张地图切来，绝不能沿用确认之前的外层截图。
                frame, stamp = self._patrol_tp_registration_frame(
                    after=time.perf_counter(), reason='target_map_confirmed')
                map_identity_confirmed = True
            # 若右侧误残留了自定义标点面板（例如先前点击空白处误触发），先关掉它
            if bool(self.ocr(x=.72, y=.12, to_x=1.0, to_y=1.0,
                             match=self.lang.patrol.custom_marker_panel, frame=frame)):
                panel_dismissals += 1
                if panel_dismissals > 3:
                    raise NavigationError('标点面板签名关闭后仍然出现（疑似误检或面板异常）；'
                                          '已停止并保存现场，请反馈右侧区域截图')
                self.log_info("custom marker panel detected before TP click; dismissing with Esc")
                self._flight.hold("esc", .05)
                self.sleep(.3)
                frame, stamp = self._first_fresh_frame()
                if self._diagnostic_screen(frame) != "bigmap":
                    map_identity_confirmed = False
                    if not self._open_bigmap():
                        raise NavigationError('关闭标点面板后大地图不可用')
                    continue  # 重开后重新核实身份并获取新帧。
            matrix = self._patrol_tp_affine(frame, stamp)
            x, y = self._bigmap_registrar.world_to_px(position.x, position.y, matrix)
            # 用户框选的大地图 UI 区 + 屏幕四周 30px 属于不可点击区域；
            # 投影落在可点区才直接点击，否则拖图把目标带离 UI 区后再点。
            if _map_clickable(x, y):
                # 实机 2fed73c889b：投影可能落在区域标签（羽之星涌图标）而非
                # TP 本身——面板不弹。重试轮加小幅螺旋偏移（±14px 递增），
                # 后续点击落到真实图标中心；按钮为 None 时继续循环重试。
                offset = ((0, 0), (14, 0), (-14, 0), (0, 14), (0, -14),
                          (10, 10), (-10, 10), (10, -10), (-10, -10))[min(attempt, 8)]
                click_x, click_y = round(x + offset[0]), round(y + offset[1])
                self._patrol_map_input(click_x, click_y)
                self._first_report["teleport"]["selected_pixel"] = [x, y]
                self._first_report["teleport"]["click_pixel"] = [click_x, click_y]
                self.sleep(.3)
                button = self._patrol_teleport_button()
                if button is None:
                    # 补点未奏效（OCR 仍无按钮）已被 _patrol_teleport_button
                    # 按既有 Esc/None 路径处理；重选 TP 后仍需再补一次。
                    self._patrol_tp_city_select_pending = \
                        self._patrol_tp_needs_city_select(tp)
                    if attempt == 14:
                        raise NavigationError("TP 面板始终没有出现："
                                              "已尝试选择 15 次")
                    # _patrol_teleport_button 对"OCR 读不到按钮但面板可能还开着"
                    # 已发过 Esc；但若它因帧过期/尺寸不符提前 return None 就没发。
                    # 残开的传送面板会让下一轮二分屏判把大地图误报成非 bigmap
                    # （实机 70156f12：用户亲眼看到点中 TP 后报 bigmap lost）。
                    # 用 _open_bigmap 幂等收敛：面板已关则它按 M 正常开图，
                    # 开着则 Esc 关掉再开；已在大地图则瞬间返回。
                    if not self._open_bigmap():
                        raise NavigationError("选择 TP 时大地图丢失")
                    map_identity_confirmed = False
                    continue
                button_x, button_y = button
                launch = getattr(self, '_patrol_recovery_launch', None)
                if launch is not None:
                    self.validate_patrol_recovery(launch.candidate)
                    self._patrol_check_retry_input()
                self._special_pose = None  # previous absolute pose cannot survive teleport
                self._special_pose_verified = False
                self._patrol_segment_id = getattr(self, "_patrol_segment_id", 0) + 1
                self._patrol_map_input(button_x, button_y, allow_panel=True)
                break
            if attempt == 14:
                raise NavigationError("拖动 14 次后 TP 仍未进入可点击区域")
            # 用户决策：目标不在可点区 → 直接缩满 3 级（用尽限额）再拖动。
            # 已知当前位置后需求可算：缩 3 级视野覆盖 ×8，最坏 1-2 次拖动到位；
            # 若目标本就在可点区则上面已直接点击，不会走到这里。
            if self._zoom_budget > 0:
                while self._zoom_budget > 0:
                    self._patrol_map_input(960, 540, wheel=True)
                    self._zoom_budget -= 1
                    self.sleep(.4)
                self.log_info("TP target outside clickable area; zoomed out 3 levels; "
                              "dragging into view", notify=True)
                continue  # 重新解算 affine + 投影（缩放后坐标全变）
            # 按住拖动时地图内容跟随光标移动：要把目标从投影位置带回视口中
            # 心附近的可点区，拖动方向 = 中心 - 目标。投影在 UI 区/边缘外时
            # 0.8 系数会把目标拉向中心；单次限制幅度避免拖过头。
            if np.ndim(matrix) == 2:
                # 自适应有效比：拖动像素→视野像素比随缩放级别变化（实测
                # 0.38~0.6），用上一轮「实际位移/拖动量」在线更新，初值 0.45。
                prev = self._first_report["teleport"].get("drag_attempts") or []
                ratio = 0.49
                if len(prev) >= 1 and prev[-1]["drag"][1]:
                    cur = self._first_report["teleport"].get("last_target_y")
                    if cur is not None:
                        moved = abs(cur - y)
                        ratio = max(.15, min(.9, moved / abs(prev[-1]["drag"][1])))
                need_y = (540 - y) / max(ratio, .15)
                need_x = (960 - x) / max(ratio, .15)
                drag_x = max(-900, min(900, round(need_x)))
                drag_y = max(-900, min(900, round(need_y)))
                self._first_report["teleport"]["last_target_y"] = y
                if abs(drag_x) < 30 and abs(drag_y) < 30:
                    raise NavigationError("TP 被界面遮挡且太靠近中央无法拖开；请移动角色后再试")
                self._first_report["teleport"].setdefault("drag_attempts", []).append(
                    {"attempt": attempt, "target_pixel": [x, y], "drag": [round(drag_x), round(drag_y)]})
                self._patrol_map_drag(drag_x, drag_y)
            else:
                raise NavigationError("拖动所需的 TP 仿射配准不可用；无法拖入可点击区域")
        # Never Esc out of failed-click map and mistake that world screen for arrival.
        cache_ready, cached, stamp = self._patrol_wait_tp_arrival(cached)
        if cache_ready:
            current = self._patrol_cached_arrival(tp, cached, stamp)
            if current is not None:
                return current
            self._first_report['teleport'].setdefault('cache_fallback', 'fresh_minimap_unavailable')

        # 历史缓存未完成本次小地图接手；保留原大地图定位及朝向兜底。
        from src.map.arrival_heading_policy import (SOURCE_BIGMAP,
                                                    SOURCE_MINIMAP,
                                                    resolve_arrival_heading)
        pinned_table = self.config.get("TP落地朝向覆盖", {}) or {}
        # 大地图兜底定位的结果缓存：_probe_bigmap 已经完成一次完整定位
        # （开图+配准+算坐标+求朝向），外层必须复用它，不能再调一次。
        bigmap_result = {}

        def _probe_minimap():
            """落地瞬间在大世界画面，小地图可见；用同一帧求朝向。"""
            frame, _ = self._first_fresh_frame()
            if self._diagnostic_screen(frame) != "world":
                return None
            return self._minimap_heading_from_frame(frame)

        def _probe_bigmap():
            """大地图兜底：走既有 observe 链（会开图、定位、识别箭头）。

            注意：这次定位是**完整的一次**（开图 → 配准 → 算坐标 → 求朝向）。
            结果必须缓存下来给后续复用，否则外层再调一次就变成「开关两次地图」。
            （2026-10-27 实机：日志里 teleport_arrival 出现两次、13.6s + 7.6s，
              用户看到的就是地图被开关两遍。）
            """
            arrived_local, err_local = self._patrol_observe_with_retry(
                "teleport_arrival", attempts=3, leave_map_open=False)
            bigmap_result["arrived"] = arrived_local
            bigmap_result["error"] = err_local
            return self._patrol_arrival_heading

        resolution = resolve_arrival_heading(
            overrides=pinned_table, map_id=self._patrol_map_id,
            tp_xy=(float(tp['x']), float(tp['y'])),
            cached=None, minimap_probe=_probe_minimap, bigmap_probe=_probe_bigmap)
        self._first_report.setdefault("heading_resolution", []).append({
            "tp": [float(tp['x']), float(tp['y'])], "heading": resolution.heading,
            "source": resolution.source, "detail": resolution.detail})
        self.log_info(f"TP 落地朝向: {resolution.heading}（来源 {resolution.source}；"
                      f"{resolution.detail}）")

        # 写死或小地图已经给出朝向：仍需大地图确认落点坐标，但不必再求朝向。
        if resolution.resolved and resolution.source in ("pinned", "minimap"):
            # 先把朝向钉住，_patrol_observe 看到已有值就不会再覆盖（见 B 的修复）。
            self._patrol_arrival_heading = resolution.heading
            self._patrol_heading_source = resolution.source
            self._patrol_heading_quality = {
                "source": resolution.source, "accepted": True, "detail": resolution.detail}
            arrived, error = self._patrol_observe_with_retry("teleport_arrival",
                                                             attempts=3, leave_map_open=False)
            if arrived.position.distance_to(position)+error > tp_max_landing_units:
                dist_m = (arrived.position.distance_to(position) + error) / max(1e-6, self._patrol_units)
                raise NavigationError(f"TP 落地标记不在所选 TP 附近（偏离 {dist_m:.0f}m > 上限 {tp_max_landing_m:.0f}m）；原地停止")
            self._patrol_arrival_heading = resolution.heading
            self._patrol_heading_quality = {
                "source": resolution.source, "accepted": True,
                "detail": resolution.detail}
            self._first_report["teleport"].update(status="arrival marker verified",
                heading_deg=resolution.heading, heading_quality=self._patrol_heading_quality,
                landing_frame_id=arrived.frame_id, arrival_source=resolution.source, arrival_visual_verified=True,
                heading_source=resolution.source)
            self._remember_tp_landing(tp_store, tp, arrived, error)
            return arrived, error
        # TP 落地后开图定位。
        #
        # 若上面的 _probe_bigmap 已经跑过一次完整定位，这里必须复用它的结果
        # ——否则就会"开关两次地图"（实机 2026-10-27：13.6s + 7.6s 两次
        # teleport_arrival，用户看到地图被开关两遍，且第二次仍可能失败）。
        if bigmap_result.get("arrived") is not None:
            arrived = bigmap_result["arrived"]
            error = bigmap_result.get("error", 0.0)
        else:
            arrived, error = self._patrol_observe_with_retry("teleport_arrival",
                                                             attempts=3, leave_map_open=False)
        if arrived.position.distance_to(position)+error > tp_max_landing_units:
            dist_m = (arrived.position.distance_to(position) + error) / max(1e-6, self._patrol_units)
            raise NavigationError(f"TP 落地标记不在所选 TP 附近（偏离 {dist_m:.0f}m > 上限 {tp_max_landing_m:.0f}m）；原地停止")
        self._first_report["teleport"].update(status="arrival marker verified",
            heading_deg=self._patrol_arrival_heading, heading_quality=self._patrol_heading_quality,
            landing_frame_id=arrived.frame_id, arrival_source='bigmap_player_marker', arrival_visual_verified=True)
        self._remember_tp_landing(tp_store, tp, arrived, error)
        # 朝向缺失不再一律报废：**陆行起步的路线不需要朝向**（步行方向由
        # 小地图航点导航决定，与镜头/朝向无关）。实机 2026-10-27 203 航线：
        # TP 后传送加载期截图连续失败 15 秒，重试拿到坐标但没求到朝向，
        # 任务直接中止——而那条路线 w1 是 ground_arrival，根本用不上朝向。
        # 只有"接下来要起飞"的路线才真正需要朝向（起飞后首个移动方向）。
        if self._patrol_arrival_heading is None and not getattr(self, '_patrol_timeline_tp', False):
            next_after_tp = None
            if self._patrol_active_route_id:
                for planned in self._first_report.get("planned_routes") or []:
                    if planned.get("route_id") == self._patrol_active_route_id:
                        wps = planned.get("waypoints") or []
                        next_after_tp = wps[1] if len(wps) > 1 else None
                        break
            ground_start = bool(next_after_tp and next_after_tp.get("ground_arrival"))
            if ground_start:
                self.log_info("TP 落地朝向未识别，但下一段是陆行（ground_arrival）——"
                              "步行不需要朝向，跳过并继续", notify=True)
            else:
                raise NavigationError("多次重试后仍无法确定 TP 落地朝向；不起飞")
        return arrived, error

    def _patrol_cached_arrival(self, tp, cached, loaded_at):
        from src.autopilot.arrow import ArrowReader
        from src.autopilot.localizer import CorridorImage
        from src.image.flight_pixel_detector import detect_flight_pixels
        from src.map.recording_localizer import RecordingSiftLocalizer
        from src.map.tp_arrival import MinimapArrival
        world = self._registry.get(self.config.get('地图'))
        baseline = cached.get('baseline')
        if baseline is not None:
            import hashlib
            path = world.base_image_path
            if path is None or not path.is_file():
                return None
            with path.open('rb') as handle:
                content_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
            if content_hash != baseline.get('map_sha256'):
                self._first_report['teleport']['cache_fallback'] = 'map_content_changed'
                return None
        # 暂存匹配器只读，构造网格与录制／回放一致，不启键鼠采样。
        base = self._patrol_load_base_image(world)
        if base is None:
            return None
        from src.autopilot.geometry import minimap_px_per_unit
        scale = minimap_px_per_unit(self._patrol_units, self._patrol_minimap_radius_m)
        matcher = RecordingSiftLocalizer(CorridorImage.recording_grid(base, scale),
                                        icon_mask_enabled=self._patrol_mask_snapshot)
        reader = ArrowReader(asset_dir=self.storage_root / 'assets/map')
        read_arrow = getattr(reader, 'read_robust_frame', reader.read_frame)
        prior = tuple(cached['actual_player_xy'])
        deadline = time.perf_counter() + 1.8
        previous = loaded_at
        window = []
        last_world = None  # (stamp, phase, arrow_heading_or_none)
        while time.perf_counter() < deadline:
            self._patrol_budget()
            if not game_input_allowed(self):
                raise NavigationError('TP小地图接手时失焦或任务停止')
            try:
                frame, stamp = next(self._first_fresh_frames(time_out=max(.05, deadline-time.perf_counter()),
                                                             previous=previous))
            except StopIteration:
                break
            except NavigationError as exc:
                if str(exc).startswith('等待截图超时（'):
                    break
                raise
            if not previous < stamp <= time.perf_counter():
                window.clear()
                continue
            previous = stamp
            if stamp <= loaded_at or self._diagnostic_screen(frame) != 'world':
                window.clear()
                continue
            phase = detect_flight_pixels(frame).status
            arrow = read_arrow(frame)
            if phase in ('ground', 'airborne'):
                last_world = (stamp, phase, arrow.heading if arrow.accepted else None)
            fix = matcher.locate(frame, stamp, prior=prior, search_radius=180.)
            if (not fix.accepted or fix.position is None or fix.captured_at != stamp or not arrow.accepted
                    or phase not in ('ground', 'airborne') or time.perf_counter() - stamp > .8):
                window.clear()
                continue
            if (math.dist(fix.position, prior) > 20 * self._patrol_units
                    or abs((arrow.heading - cached['heading_deg'] + 180) % 360 - 180) > 20.):
                self._first_report['teleport']['cache_fallback'] = 'current_minimap_conflicts'
                return None
            if window and (phase != window[-1][3]
                    or math.dist(fix.position, window[-1][0].position) > 3 * self._patrol_units
                    or abs((arrow.heading - window[-1][1].heading + 180) % 360 - 180) > 10.):
                window.clear()
            window.append((fix, arrow, stamp, phase))
            if len(window) >= 3 and stamp - window[0][2] >= .08:
                point = Point(*fix.position)
                error = float(fix.sigma)
                if error > 6 * self._patrol_units:
                    break
                frame_id = f'tp-minimap-{uuid4().hex}'
                arrived = Measurement(point, stamp, frame_id, self._wasd_context, False,
                                      source='minimap_tp_arrival')
                registration = MinimapArrival(self._patrol_map_id, (float(tp['x']), float(tp['y'])),
                    frame_id, stamp, stamp, arrow.heading,
                    'air' if phase == 'airborne' else 'ground', cached['timestamp'])
                self._patrol_arrival_heading = arrow.heading
                self._patrol_heading_quality = dict(source='minimap_tp_arrival', accepted=True,
                                                    captured_at=stamp, frame_id=frame_id)
                self._first_report['teleport'].update(status='fresh minimap arrival',
                    arrival_source='minimap_tp_arrival', arrival_visual_verified=False,
                    landing_frame_id=frame_id, heading_deg=arrow.heading,
                    heading_source='minimap', heading_quality=self._patrol_heading_quality,
                    cache_recorded_at=cached['timestamp'], minimap_registration=registration.to_dict())
                self._first_world_ready_at = stamp
                self._special_pose, self._special_pose_error = point.as_tuple(), error
                self._special_pose_verified = False
                return arrived, error
            self.sleep(.04)
        # 低纹理草地/岸边 TP 点小地图特征不足时，只要已确认回到大世界画面且有历史缓存坐标，直接复用缓存落点跳过开大地图。
        if last_world is not None and cached.get('heading_deg') is not None:
            stamp, phase, live_heading = last_world
            used_heading = float(live_heading if live_heading is not None else cached['heading_deg'])
            point = Point(float(prior[0]), float(prior[1]))
            error = float((cached.get('context') or {}).get('uncertainty_world') or 3.0 * self._patrol_units)
            frame_id = f'tp-cache-{uuid4().hex}'
            arrived = Measurement(point, stamp, frame_id, self._wasd_context, False,
                                  source='minimap_tp_arrival')
            registration = MinimapArrival(self._patrol_map_id, (float(tp['x']), float(tp['y'])),
                frame_id, stamp, stamp, used_heading,
                'air' if phase == 'airborne' else 'ground', cached['timestamp'])
            self._patrol_arrival_heading = used_heading
            self._patrol_heading_quality = dict(source='cached_tp_arrival', accepted=True,
                                                captured_at=stamp, frame_id=frame_id)
            self._first_report['teleport'].update(status='cached tp arrival',
                arrival_source='cached_tp_arrival', arrival_visual_verified=False,
                landing_frame_id=frame_id, heading_deg=used_heading,
                heading_source='minimap' if live_heading is not None else 'cached',
                heading_quality=self._patrol_heading_quality,
                cache_recorded_at=cached['timestamp'], minimap_registration=registration.to_dict())
            self._first_world_ready_at = stamp
            self._special_pose, self._special_pose_error = point.as_tuple(), error
            self._special_pose_verified = False
            return arrived, error
        return None

    def _remember_tp_landing(self, tp_store, tp, arrived, error):
        """把本次落点与朝向写入持久缓存，下次直接复用。"""
        if tp_store is None or self._patrol_arrival_heading is None:
            return
        try:
            tp_store.record(self._patrol_map_id, tp,
                session_id=self._wasd_session, timestamp=time.time(),
                actual_player_xy=(arrived.position.x, arrived.position.y),
                heading_deg=self._patrol_arrival_heading,
                heading_quality=self._patrol_heading_quality,
                context={**asdict(self._wasd_context), 'uncertainty_world': error,
                         'capture_timestamp': arrived.captured_at, 'actual_teleport': True,
                         'route_id': getattr(self, "_patrol_active_route_id", "")})
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            self.log_info(f"TP landing cache write skipped; current arrival remains measured: {exc}")

    def _verify_tp_cache_with_trusted_fix(self, estimate, stamp):
        """TP 落点缓存交叉验证：**起飞前静止状态**核对缓存点。

        2026-10-27 实机 206：低辨识度地图配准偏移写进缓存（声称 6.9m），
        此后每次 TP 复用坏坐标，轨迹起点偏 1040m。规则：缓存复用后的
        首批静止窗口里，小地图定位与缓存点相差过大（>120u ≈ 37m）才判失效。

        2026-10-27 22:07 事故修正：原实现阈值 30u（9m）且在**飞行中**持续
        比较——角色正常飞离 TP 点 73~82u 就被判"缓存失效"，触发不必要的
        大地图重测，整轮报废。现在：
        1. 只在尚未移动时（held 位移极小）才比较；
        2. 阈值放大到 120u，远超正常飞行起步与定位摆动；
        3. 校验成功后立即锁定，不再重复比较。
        """
        state = getattr(self, "_tp_cache_verify", None)
        if state is None or self._tp_cache_validated:
            return
        if state.get("moved"):
            # 已经开始移动：位置自然离 TP 越来越远，不再作为缓存证据。
            self._tp_cache_validated = True
            return
        cached = state["cached_xy"]
        distance = estimate.distance_to(Point(*cached))
        if distance <= 120.0:
            self._tp_cache_validated = True
            self.log_info(f"TP 落点缓存与定位一致（距 {distance:.0f}u），缓存继续有效")
            return
        state["mismatches"] += 1
        self.log_info(f"TP 落点缓存可疑: 定位 ({estimate.x:.0f},{estimate.y:.0f}) "
                      f"距缓存 ({cached[0]:.0f},{cached[1]:.0f}) {distance:.0f}u "
                      f"(可疑 #{state['mismatches']})")
        if state["mismatches"] < 2:
            return
        # 连续 2 次冲突：作废缓存，现场重测。
        self._tp_cache_validated = True   # 只作废一次，避免循环重测
        self.log_info("TP 落点缓存判定失效（连续 2 次与定位大幅冲突）；"
                      "开大地图现场重测落点", notify=True)
        try:
            store = state.get("tp_store")
            if store is not None:
                store.invalidate(state["map_id"], tuple(state["tp_xy"]))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            self.log_info(f"TP 缓存作废写盘跳过: {exc}")
        # 现场重测：走既有大地图观察链（会开图、配准、识别箭头）。
        self._patrol_observe_with_retry("teleport_arrival",
                                        attempts=3, leave_map_open=False)

    def _patrol_trace(self, position, error, kind, *, label=None, captured_at=None, checkpoint=True, input_frame=None):
        if isinstance(label, str) and (label == 'ground_origin' or label.startswith('ground_origin_')
                and label[len('ground_origin_'):].isdigit()):
            return  # 准备阶段定位已留在 observations/原帧，不发布实际轨迹和覆盖。
        from skibo.live_trajectory import trace_metadata
        trajectory = self._first_report.setdefault("trajectory", [])
        trajectory.append({
            "kind": kind, "x": position.x, "y": position.y,
            "timestamp": time.time(), "capture_timestamp": captured_at,
            "uncertainty_world": error, "segment_id": getattr(self, "_patrol_segment_id", 0),
            "label": label, "seq": len(trajectory) + 1,
            **trace_metadata(self, kind, captured_at, label, input_frame)})
        if not checkpoint:
            return  # 原始时间线的完整报告在松键后的任务检查点写出，不在持键时复制大轨。
        # 实时轨迹按0.75秒节流；持键期间只做单次replace，文件被读者占用
        # 就保留内存并在下次尝试，不在主控制线程等待退避。
        try:
            now = time.monotonic()
        except AttributeError:
            return
        if now - getattr(self, "_patrol_trace_flushed_at", 0.0) >= .75:
            self._patrol_trace_flushed_at = now
            try:
                self._patrol_checkpoint(f"patrol running: {label or kind}", force=True)
            except (OSError, ValueError, TypeError) as exc:
                self.log_info(f"trace checkpoint skipped: {exc}")

    def _patrol_record(self, measurement, error, label):
        aa = getattr(self, '_aa_report_runner', None)
        if aa is not None:
            with aa.writer.gate:
                aa.assert_sync_reports()
                return SpecialKiboScanTask._patrol_record_sync(self, measurement, error, label)
        return SpecialKiboScanTask._patrol_record_sync(self, measurement, error, label)

    def _patrol_record_sync(self, measurement, error, label):
        if not measurement.verified:
            self._patrol_trace(measurement.position, error, 'estimated', label=label,
                               captured_at=measurement.captured_at)
            return
        try:
            ids = self._patrol_store.record_verified_position(self._patrol_map_id,
                self._patrol_catalog.points, (measurement.position.x, measurement.position.y),
                verified=measurement.verified, evidence_id=label+":"+measurement.frame_id,
                uncertainty_units=error)
        except (OSError, ValueError, TypeError) as exc:
            # 覆盖记录写失败（文件被网页轮询锁住等）不掀翻飞行：本次确认丢失，
            # 下一条实测锚点会重新确认（实机 0245cc02 的教训推广到全部写路径）。
            self.log_info(f"daily coverage record skipped for {label}: {exc}")
            self._patrol_trace(measurement.position, error, 'verified', label=label,
                               captured_at=measurement.captured_at)
            return
        self._first_report["confirmed_visits"] = sorted(set(self._first_report.get("confirmed_visits", [])) | set(ids))
        self._patrol_checkpoint(label)

    def _record_segment_visits(self, batch, start, end, *, speed_model):
        """把本批位移作为连续段证据实时写入"今日已访问"。

        2026-10-27 用户定案：**已访问 = 实际航线走廊扫过**。相邻轨迹点
        连线即实际路径，误差只影响走廊宽度（圈半径-误差，地板 0），
        不决定写不写——速度上限保证玩家不可能瞬移，走廊内的刷新点
        必然被扫描。``_record`` 内部不再因误差超半径整段拒绝。

        调用约定：
        * verified 锚点（大地图校准）：start == end == 校准位置；
        * 批段（无论 watch/trusted 起点）：起点=批首、终点=批尾估计，
          走廊覆盖中途扫过的全部刷新点。
        """
        if start is None or end is None or start.distance_to(end) < 1e-6:
            return
        held = getattr(self, "_patrol_batch_held_seconds", 0.0) or 0.0
        drift = float(speed_model) * max(0.0, held) * 0.35  # 与 pose 误差模型一致
        uncertainty = (getattr(self, "_special_pose_error", 0.0) or 0.0) + drift
        try:
            ids = self._patrol_store.record_inferred_segment(
                self._patrol_map_id, self._patrol_catalog.points,
                start.as_tuple(), end.as_tuple(),
                uncertainty_units=uncertainty, continuous=True,
                evidence_id=f"{self._wasd_session}:seg{batch}")
        except (OSError, ValueError, TypeError) as exc:
            self.log_info(f"segment visit record skipped (batch {batch}): {exc}")
            return
        if ids:
            self._first_report["confirmed_visits"] = sorted(
                set(self._first_report.get("confirmed_visits", [])) | set(ids))
            self.log_info(f"batch {batch} visited {len(ids)} spawn(s) en route")

    def _record_path_visits(self, path, uncertainty, label):
        """镜头巡航的连续轨迹折线写入“今日已访问”（与固定镜头批段同语义：走廊扫过即访问）。"""
        store = getattr(self, "_patrol_store", None)
        if store is None or len(path) < 2:
            return []
        try:
            ids = store.record_inferred_path(self._patrol_map_id, self._patrol_catalog.points,
                [p.as_tuple() for p in path], uncertainty_units=uncertainty,
                evidence_id=f"{self._wasd_session}:{label}")
        except (OSError, ValueError, TypeError) as exc:
            self.log_info(f"camera path visit record skipped ({label}): {exc}")
            return []
        if ids:
            self._first_report["confirmed_visits"] = sorted(
                set(self._first_report.get("confirmed_visits", [])) | set(ids))
        return ids

    SPEED_REFERENCE_SCHEMA_VERSION = 2
    SPEED_REFERENCE_MAX_AGE_DAYS = 7

    def _note_measured_speed(
        self,
        measured,
        *,
        report=None,
        captured_at=None,
        frame_id=None,
        airborne=True,
        steady_cruise=None,
        satiety_level=None,
    ):
        """记录本轮 HUD 速度观测，并在满足独立稳态平飞门禁（≥3 个不同原生帧、排除暴跌/尖峰）时原子落盘缓存。"""
        if report is None:
            report = self._first_report
        if (type(measured) not in (int, float) or not 0 < measured <= 9999
                or not math.isfinite(measured)):
            return
        samples = report.setdefault("measured_speed_samples", [])
        samples.append(measured)

        # 按当前 report 实例维护帧去重与合格稳态池（避免把 set 写入 JSON 报告）
        rep_key = id(report)
        if getattr(self, "_hud_speed_rep_key", None) != rep_key:
            self._hud_speed_rep_key = rep_key
            self._hud_seen_frame_keys = set()
            self._hud_eligible_samples = []
            self._hud_speed_confirmed = None

        diag = report.setdefault("hud_speed_diagnostics", [])

        def _log_diag(accepted: bool, reason: str = ""):
            diag.append({
                "raw": measured,
                "accepted": accepted,
                "rejected_reason": reason,
                "effective": self._hud_speed_confirmed,
            })
            if len(diag) > 40:
                del diag[:-40]

        val = int(round(measured))
        if airborne is False:
            _log_diag(False, "not_airborne")
        elif steady_cruise is False:
            _log_diag(False, "not_steady_cruise")
        elif satiety_level is not None and satiety_level != "green":
            _log_diag(False, f"satiety_{satiety_level}")
        elif not 300 <= val <= 2500:
            _log_diag(False, "out_of_range")
        else:
            dedup_key = None
            if frame_id is not None:
                dedup_key = ("fid", frame_id)
            elif captured_at is not None:
                dedup_key = ("ts", round(float(captured_at), 6))
            if dedup_key is not None and dedup_key in self._hud_seen_frame_keys:
                _log_diag(False, "duplicate_frame")
            else:
                if dedup_key is not None:
                    self._hud_seen_frame_keys.add(dedup_key)
                anchor = self._hud_speed_confirmed
                if anchor is None and self._hud_eligible_samples:
                    anchor = self._hud_eligible_samples[0]
                if anchor is not None and val < anchor * 0.55:
                    _log_diag(False, "suspect_low")
                elif anchor is not None and val > anchor * 1.20:
                    _log_diag(False, "suspect_high")
                else:
                    self._hud_eligible_samples.append(val)
                    window = self._hud_eligible_samples[-5:]
                    confirmed_val = None
                    confirmed_spread = None
                    if len(window) >= 3:
                        sw = sorted(window)
                        for i in range(len(sw) - 2):
                            tri = sw[i:i + 3]
                            mid = tri[1]
                            tol = max(20, int(round(mid * 0.04)))
                            if tri[2] - tri[0] <= tol:
                                confirmed_val = mid
                                confirmed_spread = tri[2] - tri[0]
                    if confirmed_val is not None:
                        self._hud_speed_confirmed = confirmed_val
                        _log_diag(True, "confirmed")
                        if (getattr(self, "_hud_speed_saved", None) != confirmed_val
                                and not getattr(self, "_readonly", False)):
                            try:
                                import json as _json
                                from datetime import datetime as _dt, timezone as _tz
                                path = self._speed_reference_path()
                                path.parent.mkdir(parents=True, exist_ok=True)
                                payload = _json.dumps({
                                    "schema_version": self.SPEED_REFERENCE_SCHEMA_VERSION,
                                    "observed_cruise": confirmed_val,
                                    "samples": len(self._hud_eligible_samples),
                                    "spread": confirmed_spread,
                                    "confirmed_at": _dt.now(_tz.utc).isoformat(),
                                    "policy": "hud-ocr-first-v3",
                                }, ensure_ascii=False)
                                tmp = path.with_suffix(".json.tmp")
                                tmp.write_text(payload, encoding="utf-8")
                                tmp.replace(path)
                                self._hud_speed_saved = confirmed_val
                            except OSError:
                                pass
                    else:
                        _log_diag(True, "pending_confirmation")

        configured = float(self.config.get("飞行速度(单位)", 900) or 900)
        if len(samples) < 3 or configured <= 0 or getattr(self, "_speed_mismatch_warned", False):
            return
        eligible = self._hud_eligible_samples
        if not eligible:
            return
        ref_val = self._hud_speed_confirmed or sorted(eligible)[len(eligible) // 2]
        ratio = ref_val / configured
        if not math.isfinite(ratio) or 0.85 <= ratio <= 1.15:
            return
        self._speed_mismatch_warned = True
        report["speed_mismatch"] = {"configured": configured,
                                    "measured_cruise": ref_val,
                                    "ratio": round(ratio, 4)}
        self.log_info(
            f"飞行 HUD 实测稳态面板速度 {ref_val} 与设置兜底 {configured:g} 偏离 {ratio:.0%}；"
            "已确认稳态值将优先用于后续路线先验（设置中的手动兜底不会被覆盖）", notify=True)

    #: 结构化 HUD 面板速度缓存（schema v2，仅记录已确认稳态值，不采用历史峰值）
    SPEED_REFERENCE_FILE = "flight_speed_reference.json"

    def _speed_reference_path(self):
        return self.storage_root / self.SPEED_REFERENCE_FILE

    def _patrol_reference_speed(self):
        """优先读取已核验的 schema v2 稳态面板速度缓存（7 天内有效）；旧版/损坏/过期文件不采纳并回退配置兜底。"""
        import json
        from datetime import datetime as _dt, timezone as _tz
        path = self._speed_reference_path()
        status = {'status': 'not_found', 'adopted': False, 'policy': 'hud-ocr-first-v3'}
        adopted_value = None
        try:
            if path.is_file():
                if path.stat().st_size > 8192:
                    raise ValueError('参考文件过大')
                data = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(data, dict):
                    raise ValueError('参考文件不是对象')
                if data.get('schema_version') != self.SPEED_REFERENCE_SCHEMA_VERSION:
                    status.update(status='ignored_legacy', reason='历史旧版速度缓存未含稳态核验元数据；暂用设置兜底待本轮重新确认')
                else:
                    value = data.get('observed_cruise')
                    if type(value) is not int or not 300 <= value <= 2500:
                        raise ValueError('参考值无效')
                    confirmed_raw = data.get('confirmed_at')
                    if not isinstance(confirmed_raw, str) or not confirmed_raw:
                        raise ValueError('缺少确认时间')
                    confirmed_dt = _dt.fromisoformat(confirmed_raw.replace('Z', '+00:00'))
                    if confirmed_dt.tzinfo is None:
                        confirmed_dt = confirmed_dt.replace(tzinfo=_tz.utc)
                    age_days = (_dt.now(_tz.utc) - confirmed_dt).total_seconds() / 86400.0
                    if age_days < -0.1 or age_days > self.SPEED_REFERENCE_MAX_AGE_DAYS:
                        status.update(status='ignored_stale', reason='速度缓存已过期；回退配置默认速度')
                    else:
                        adopted_value = float(value)
                        status.update(status='adopted', adopted=True, observed_cruise=value,
                                      confirmed_at=confirmed_raw, reason='优先采用已核验的稳态HUD面板速度')
        except (OSError, UnicodeError, ValueError, RecursionError):
            status.update(status='ignored_invalid', reason='历史HUD参考文件不可用；回退配置默认速度')
        report = getattr(self, '_first_report', None)
        if isinstance(report, dict):
            report['speed_reference'] = status
        return adopted_value

    def _patrol_start_speed(self, report):
        """优先采用实测 HUD 面板速度；读不到或尚无实测记录时才回退默认配置速度（如 907）。"""
        hud_value = self._patrol_reference_speed()
        fallback = self.config.get('飞行速度(单位)', 900)
        if type(fallback) not in (int, float) or not 1 <= fallback <= 9999 or not math.isfinite(fallback):
            raise NavigationError('飞行速度(单位)必须为1～9999之间的有限数值')
        fallback = float(fallback)
        if hud_value is not None:
            report['speed_source'] = {'source': 'hud_ocr', 'value': hud_value, 'fallback': fallback,
                                      'policy': 'hud-ocr-first-v2'}
            self.info_set('速度来源', f'HUD面板 {hud_value:g}（默认兜底 {fallback:g}）')
            self.log_info(f'启动速度采用 HUD 实测面板速度 {hud_value:g}（仅无实测记录时回退默认 {fallback:g}）')
            return hud_value
        report['speed_source'] = {'source': 'config_fallback', 'value': fallback, 'policy': 'hud-ocr-first-v2'}
        self.info_set('速度来源', f'默认兜底 {fallback:g} · 待HUD实测自动更新')
        self.log_info(f'尚无 HUD 实测面板速度，暂用默认兜底 {fallback:g}（飞起来后会自动记录实测面板速度）')
        return fallback


    #: 镜头 W 直航速度 = 面板值 × 该系数（m/s）。
    #: 2026-11-28 实测（面板 HUD 851，387 段稳态 SIFT 直航中位数 9.683 m/s / 31.73 u/s）：
    #: 9.683 / 851 = 0.01138（面板速度 ÷ 87.9），修正旧版 ÷ 100 偏慢约 13.8% 的误差。
    CAMERA_SPEED_MPS_PER_PANEL = 0.01138

    def _camera_speed_prior(self, panel):
        """镜头巡航的世界速度先验（u/s）；只供 CameraPatrolRunner，不改固定镜头控制器。"""
        return float(panel) * self.CAMERA_SPEED_MPS_PER_PANEL * float(self._patrol_units)

    def _speed_gain(self, report):
        """实测速度增益基线：非有限数报错，范围外钳制 [0.5, 2.0] 并记录调整。"""
        key = "_速度增益(实测)"
        raw = float(self.config.get(key, 1.00))
        if not math.isfinite(raw):
            raise NavigationError(f"{key} 必须是有限数值")
        gain = min(2.0, max(0.5, raw))
        if gain != raw:
            report.setdefault('config_adjustments', []).append({
                'key': key, 'configured': raw, 'used': gain,
                'reason': 'clamped to [0.5, 2.0]'})
            self.log_info(f"{key}={raw} 超出 [0.5, 2.0]，本次钳制为 {gain}", notify=True)
        return gain

    def _patrol_selected_routes(self, world_map):
        """全地图巡航 route selection: stored routes ordered by route ID ascending,
        or the 巡航航线 checkbox subset validated against stored IDs (unknown = error)."""
        from src.map.patrol_routes import list_routes, validate_route
        listing = list_routes(world_map, self.storage_root / OUTPUT_DIR / "patrol_routes.json")
        routes = sorted((validate_route(entry, world_map) for entry in listing['routes']),
                        key=lambda route: route.route_id)
        selected = self.config.get("巡航航线", self.config.get("_巡航航线选择", [])) or []
        if not isinstance(selected, list) or any(not isinstance(v, str) for v in selected):
            raise NavigationError("巡航航线 selection must be a list of route IDs")
        if not selected:
            return routes
        by_id = {r.route_id: r for r in routes}
        unknown = [rid for rid in selected if rid not in by_id]
        if unknown:
            raise NavigationError(f"unknown route ID(s) in 巡航航线: {unknown}; stored={sorted(by_id)}")
        return [by_id[rid] for rid in sorted(set(selected))]

    def validate_patrol_recovery(self, candidate, config=None):
        from src.map.patrol_routes import list_routes, validate_route
        cfg = self.config if config is None else config
        if (cfg.get('运行模式') != '全地图巡航' or '奇波' in str(cfg.get('扫描方式', ''))
                or cfg.get(BACKGROUND_CONFIG_KEY, False) is not False
                or cfg.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) != SCHEME_AA):
            raise NavigationError('失败后继续仅支持推荐导航的前台航线巡航')
        world = self._registry.get(cfg.get('地图'))
        path = self.storage_root / OUTPUT_DIR / 'patrol_routes.json'
        row = next((r for r in list_routes(world, path)['routes'] if r['id'] == candidate.route_id), None)
        route = validate_route(row, world) if row is not None else None
        if getattr(route, 'input_track', None) is not None:
            raise NavigationError('输入轨不支持失败后继续；不会重发起飞、升降或移动')
        return candidate.validate(world, cfg.get('米↔单位换算', 3.2768), route)

    def _patrol_recovery_handoff(self, launch, report):
        from src.interaction.foreground import activate_recovery_window, RecoveryFocusUnavailable

        def checkpoint():
            guard = getattr(self, '_patrol_recovery_guard', None)
            if (guard is None or not guard() or not self.enabled or self.executor.paused
                    or self.executor.exit_event.is_set() or self._patrol_interrupted):
                raise NavigationError('恢复已取消或暂停；不切换窗口')
            if self._flight.interruption_reason or self._flight.release_all() is not True:
                raise NavigationError('恢复前输入中断或松键未确认；不切换窗口')
            if policy_for(self.config) != launch.policy:
                raise NavigationError('失败处理策略已变化，不能恢复')

        self._first_stage('失败后继续：3 秒后自动切回游戏，可在倒计时内停止')
        self.sleep(3.)
        checkpoint()
        self.validate_patrol_recovery(launch.candidate)
        try:
            hwnd, _pid = activate_recovery_window(checkpoint, sleep=self.sleep)
            if self.get_game_hwnd() != hwnd:
                raise RecoveryFocusUnavailable('任务绑定与已激活的游戏窗口不同，未传送')
        except RecoveryFocusUnavailable as exc:
            report['handoff'] = 'focus_unavailable'
            raise NavigationError(str(exc)) from exc
        self._patrol_check_retry_input()
        report['handoff'] = 'foreground_confirmed'

    def _patrol_check_retry_input(self):
        guard = getattr(self, '_patrol_recovery_guard', None)
        if ((guard is not None and not guard()) or not game_input_allowed(self)
                or getattr(self, '_patrol_interrupted', False) or self._flight.interruption_reason
                or self._flight.release_all() is not True):
            raise NavigationError('任务、前台或松键证据不满足；不再传送或执行下一条航线')

    def _patrol_follow_route(self, controller, learning, route, origin, error, *, start_counter):
        """Continuous patrol with fixed-camera axes or opt-in stopped yaw plus W.

        Camera epochs snapshot axes; experimental yaw never reinterprets history.
        Same-axis windows never release or restart acceleration. Shared keys
        survive axis changes; all processing time and the final key-up tail are
        consumed once. Trusted minimap positions re-anchor at capture time, not
        processing completion; watch candidates do not move the steering pose.
        The 8m corridor, 12m arrival and explicit altitude actions are unchanged.
        Minimap modes stop blind prediction at 8 wall seconds or 60m, whichever
        comes first; bigmap-only retains its configured 25s anchor strategy.
        """
        # 每条航线的升降完成记录；两种控制方式都会读，必须在分派前重置（镜头模式曾因此 AttributeError）。
        self._patrol_altitude_done = set(getattr(self, '_patrol_retry_suppress', ()))
        self._patrol_gather_done = set()
        self._patrol_farm_done = set()
        self._patrol_action_done = set()
        self._patrol_action_unknown = set()
        control = getattr(self, '_patrol_control_settings', None) or self._patrol_control_config()
        if control['mode'] == PATROL_CONTROL_CAMERA:
            # 镜头模式的开头陆行段复用 _patrol_walk_leg 等方法：不在这里读策略，会沿用
            # 构造期的“仅大地图”默认值而误报“陆行段需要含小地图”。
            self._patrol_strategy_cfg = self._patrol_strategy_config()
            from src.autopilot import SCHEME_LEGACY, SCHEME_AA, SCHEME_CONFIG_KEY as _scheme_key
            if (getattr(self, 'config', None) or {}).get(_scheme_key, SCHEME_DEFAULT) == SCHEME_AA:
                from src.autopilot.aa_runner import follow_aa_route
                return follow_aa_route(self, controller, learning, route, origin, error,
                                       start_counter=start_counter)
            if (getattr(self, 'config', None) or {}).get(_scheme_key, SCHEME_DEFAULT) != SCHEME_LEGACY:
                from src.autopilot.runner import follow_autopilot_route
                return follow_autopilot_route(self, controller, learning, route, origin, error,
                                              start_counter=start_counter)
            from src.map.camera_patrol import follow_camera_route
            return follow_camera_route(self, controller, learning, route, origin, error,
                                       start_counter=start_counter)
        report = self._first_report
        # 120-pulse single-route mode (录制模式) keeps its hard per-route cap;
        # 全地图巡航 raises it to the configured per-route allowance.
        route_cap = min(int(self._patrol_route_pulse_cap), int(self._patrol_run_pulse_cap))
        route_start_counter = start_counter
        self._patrol_strategy_cfg = self._patrol_strategy_config()
        strategy = self._patrol_strategy_cfg["strategy"]
        minimap_used = self._minimap_matcher is not None
        if strategy == CALIBRATION_STRATEGY_MINIMAP_ONLY and self._minimap_matcher is None:
            raise NavigationError("minimap localization unavailable; 仅小地图 mode cannot start")
        control_settings = getattr(self, '_patrol_control_settings', None) or self._patrol_control_config()
        camera = None
        if control_settings['mode'] == PATROL_CONTROL_CAMERA:
            if not minimap_used or strategy == CALIBRATION_STRATEGY_BIGMAP_ONLY:
                raise NavigationError('镜头转向需要可信的小地图反馈')
            camera = CameraSteeringController(controller.heading, units_per_meter=self._patrol_units,
                **{k: v for k, v in control_settings.items() if k != 'mode'})
        report['control_mode'] = control_settings['mode']
        report['control_settings'] = dict(control_settings)
        if camera is not None:
            camera_report = {'route_id': getattr(self, '_patrol_active_route_id', ''),
                'initial_heading': controller.heading,
                'heading_source': getattr(self, '_patrol_heading_quality', {}),
                'sensitivity_calibrated': False, 'events': [],
                'policy': 'continuous-W with bounded moving yaw on fresh trusted fixes; '
                          'stopped yaw as fallback; trusted displacement feedback, not sprite heading'}
            report.setdefault('camera_steering_routes', []).append(camera_report)
            report['camera_steering'] = camera_report
        if strategy == CALIBRATION_STRATEGY_BIGMAP_ONLY or not minimap_used:
            fix_interval = float(self.config.get('_特殊巡航校准间隔秒', 25))
            if not math.isfinite(fix_interval):
                raise NavigationError("巡航校正间隔必须是有限数值")
            fix_interval = min(30., max(20., fix_interval))
        else:
            # Minimap-participating strategies do not force the 25s big-map stop;
            # the hybrid periodic anchor interval (default 60s) applies instead.
            fix_interval = self._patrol_strategy_cfg["fix_interval"]
        periodic_interval = self._patrol_strategy_cfg["fix_interval"]
        measurement, cursor = origin, 0
        passed = []
        self._patrol_departure = origin.position
        self._patrol_departure_is_tp = False
        self._patrol_pending_altitude = None
        self._patrol_approach = None
        report["run_passed"] = passed
        report['waypoint_arrival_radius_m'] = WAYPOINT_ARRIVAL_RADIUS_M
        report['route_cross_track_tolerance_m'] = 8.
        report.setdefault('altitude_actions', [])
        cursor = consume_departure(self, route, origin, error, passed.append) if route else 0
        self._patrol_departure_cursor = cursor
        self._patrol_departure_is_tp = cursor > 0
        # 起飞后先把镜头**一次转到位**再开始巡航（用户 2026-10-27 明确要求）。
        # 实机 207：TP 缓存朝向 110°、航线首段方位 217.9°、差 107.9°；旧流程
        # 要飞到批内才逐步转，表现为"起飞后小转几下 → 中途开大地图 → 再转"。
        # 这里在首个批次前用静止转（每步最多 max_pixels）连续转到对齐，
        # 最多 12 步；转不到位也继续（批内还有边飞边转兜底）。
        if camera is not None and cursor < len(route) and cursor > 0:
            try:
                first_target = Point(route[cursor]['x'], route[cursor]['y'])
                if first_target is not None and origin.position.distance_to(first_target) > 1.:
                    self._first_stage("post-takeoff heading alignment")
                    decision = None
                    align_step = 0
                    for align_step in range(12):
                        self._patrol_budget()
                        decision = camera.plan_to(origin.position, first_target)
                        if decision.aligned or not decision.mouse_dx:
                            break
                        if not self._patrol_camera_yaw(camera, decision):
                            # 派发未确认：下一轮重试（对齐循环有 12 步上限兜底）。
                            pass
                        controller.heading = camera.heading
                        self.log_info(f"post-takeoff yaw {align_step + 1}: "
                                      f"err={decision.error_deg:+.1f}° "
                                      f"-> heading {camera.heading:.1f}°")
                    if decision is not None:
                        report['camera_steering']['post_takeoff_alignment'] = {
                            'steps': align_step + 1, 'final_heading': camera.heading,
                            'final_error_deg': decision.error_deg}
                        self.log_info(f"post-takeoff heading aligned to {camera.heading:.1f}° "
                                      f"(residual {decision.error_deg:+.1f}°)", notify=True)
            except NavigationError as exc:
                # 对不准不是致命错误：批内边飞边转会继续修正。
                self.log_info(f"post-takeoff heading alignment skipped: {exc}")
        report["calibration_strategy"] = {
            "strategy": strategy, "minimap_matcher": minimap_used,
            "perception_scheme": 'A' if getattr(self, '_wasd_b_perception', None) is not None else 'C',
            "perception_scheme_raw": SCHEME_DEFAULT if getattr(self, '_wasd_b_perception', None) is not None else SCHEME_LEGACY,
            "scheme_id": scheme_id(SCHEME_DEFAULT if getattr(self, '_wasd_b_perception', None) is not None else SCHEME_LEGACY),
            "label_version": SCHEME_LABEL_VERSION,
            "native_source": 'minimap_sift' if getattr(self, '_wasd_b_perception', None) is not None else 'minimap_terrain',
            "trusted_score": self._patrol_strategy_cfg["trusted"],
            "watch_score": self._patrol_strategy_cfg["watch"],
            "low_streak_limit": self._patrol_strategy_cfg["streak_limit"],
            "periodic_bigmap_interval_seconds": periodic_interval,
            "steering": "active-segment lookahead; "
                        f"{WAYPOINT_ARRIVAL_RADIUS_M:g}m waypoint arrival with approach budget",
            "minimap_localizations": 0, "bigmap_midroute_fixes": 0}
        # 恢复动作独立计数：不占航线脉冲预算语义的进度（协调者确认）。
        self._patrol_recovery_moves = 0
        self._patrol_recoveries = 0
        self._patrol_last_fix = (origin, error)
        self._patrol_reanchor = None
        last_axis = None
        camera_unverified_held = 0.
        last_trusted_at = origin.captured_at
        stopped_anchor_pending = bool(origin.verified)
        blind_distance = 0.
        self._patrol_post_anchor_grace = True
        # Capture/WGC stamps use perf_counter; input ownership uses monotonic.
        motion_clock_offset = time.monotonic()-time.perf_counter()
        report['continuous_motion'] = {'heartbeat_seconds': FlightController.HEARTBEAT_SECONDS,
            'blind_wall_seconds': 8., 'blind_distance_m': 60.,
            'same_axis_no_release': True, 'axis_hysteresis_degrees': 5.,
            'wasd_smooth_altitude': True}
        wasd_smooth_alt = None

        def _wasd_can_smooth_alt(entry, idx):
            if camera is not None or entry.get('_actions_version') == 1:
                return False
            secs = entry.get('altitude_seconds', 0.)
            if (isinstance(secs, bool) or not isinstance(secs, (int, float))
                    or not math.isfinite(secs) or not 0 < abs(secs) <= 15):
                return False
            if idx in self._patrol_altitude_done:
                return False
            if effective_altitude_mode(secs, entry.get('altitude_mode')) == 'stop':
                return False
            return idx + 1 < len(route) and not route[idx + 1].get('ground_arrival')

        def _wasd_release_smooth_alt(*, complete=False):
            nonlocal wasd_smooth_alt
            if wasd_smooth_alt is None:
                return
            st_alt = wasd_smooth_alt
            if st_alt['down_at'] is not None:
                now_m = time.monotonic()
                st_alt['held'] += max(0.0, now_m - st_alt['down_at'])
                st_alt['down_at'] = None
                try:
                    self.executor.interaction.send_key_up(st_alt['key'])
                except Exception:
                    pass
            if complete or st_alt['held'] >= st_alt['requested'] - 0.03:
                st_alt['record'].update(
                    status='completed', actual_mode='smooth_wasd',
                    actual_hold_seconds=round(st_alt['held'], 2), release_confirmed=True)
                self._patrol_altitude_done.add(st_alt['index'])
                self.log_info(
                    f"固定镜头 WASD 航点 {st_alt['index']}: 边前进边{'抬升' if st_alt['seconds'] > 0 else '下降'} "
                    f"完成 ({st_alt['held']:.2f}s/{st_alt['requested']:g}s)")
                wasd_smooth_alt = None

        def _wasd_queue_smooth_alt(entry, idx, pos):
            nonlocal wasd_smooth_alt
            if wasd_smooth_alt is not None:
                _wasd_release_smooth_alt(complete=True)
            secs = float(entry.get('altitude_seconds', 0.) or 0.)
            vkey = self._flight.ascend_key if secs > 0 else self._flight.descend_key
            rec = {
                'route_id': self._patrol_active_route_id, 'waypoint_id': entry['point_id'],
                'waypoint_index': idx, 'altitude_seconds': secs,
                'requested_mode': effective_altitude_mode(secs, entry.get('altitude_mode')),
                'mode': 'smooth_wasd', 'actual_mode': 'smooth_wasd',
                'x': pos.x, 'y': pos.y, 'timestamp': time.time(), 'status': 'started',
            }
            self._first_report.setdefault('altitude_actions', []).append(rec)
            wasd_smooth_alt = {
                'index': idx, 'entry': entry, 'key': vkey, 'seconds': secs,
                'requested': abs(secs), 'held': 0.0, 'down_at': None, 'record': rec,
            }
            self.log_info(
                f"固定镜头 WASD 航点 {idx}: 开始边前进边{'抬升' if secs > 0 else '下降'} {abs(secs):g}s",
                notify=True)

        def _wasd_tick_smooth_alt(moving):
            if wasd_smooth_alt is None:
                return
            st_alt = wasd_smooth_alt
            now_m = time.monotonic()
            if st_alt['down_at'] is not None:
                st_alt['held'] += max(0.0, now_m - st_alt['down_at'])
                st_alt['down_at'] = now_m
            if st_alt['held'] >= st_alt['requested'] - 0.03:
                _wasd_release_smooth_alt(complete=True)
                return
            if moving and st_alt['down_at'] is None:
                try:
                    if self.executor.interaction.send_key_down(st_alt['key'], activate=False) is not False:
                        st_alt['down_at'] = time.monotonic()
                except Exception:
                    pass
            elif not moving and st_alt['down_at'] is not None:
                _wasd_release_smooth_alt(complete=False)

        for batch in range(60):
            self._patrol_budget()
            while cursor < len(route):
                entry = route[cursor]
                # Absolute affine residual is not an independent relative
                # distance error. Spawn entries keep the uncertainty term;
                # waypoint centers do not add it (route ordering only, the
                # separate 45m daily-visit confirmation is untouched).
                arrival_error = 0 if entry.get('kind') == 'waypoint' else error
                # 到点判定统一走 _patrol_waypoint_reached：普通航点不要求大地图
                # 实测（批间位置本就是航位推算，旧 verified 门让航点永远"差一点"
                # 到不了，升降动作被卡死——实机 201 反复微调不复位的根因）。
                if self._patrol_waypoint_reached(entry, measurement.position,
                        verified=measurement.verified, tier=self._minimap_pose_tier(),
                        cursor=cursor, extra_error=arrival_error):
                    if _wasd_can_smooth_alt(entry, cursor):
                        _wasd_queue_smooth_alt(entry, cursor, measurement.position)
                    else:
                        self._patrol_waypoint_altitude(entry, cursor, measurement.position)
                    passed.append({'point_id': entry['point_id'],
                                   'kind': 'verified' if measurement.verified else 'estimated'})
                    self._patrol_approach = None
                    cursor += 1
                    continue
                break
            report.update(route_cursor=cursor, current_target=route[cursor] if cursor < len(route) else None)
            if cursor >= len(route):
                self._patrol_wasd_brake('route_complete_arrival')
                return {'status': 'complete', 'pulses': start_counter, 'passed': passed,
                        'waypoints': len(route)}
            if self._patrol_run_pulses >= self._patrol_run_pulse_cap or start_counter-route_start_counter >= route_cap:
                return {'status': ('bounded 120 pulse budget reached' if route_cap >= 120
                                   else 'bounded per-route pulse budget reached'),
                        'pulses': start_counter,
                        'passed': passed, 'waypoints': len(route)}
            # 陆行段（ground_arrival）：不起飞，地面步行到该航点；走完视下一段
            # 是否为飞行段决定原地起飞。此分支绝不进入飞行批处理机。
            if route[cursor].get('ground_arrival'):
                walked_entry = route[cursor]
                self._first_stage(f"ground leg {cursor}/{len(route)}: walking to "
                                  f"{walked_entry['point_id']}")
                keep_moving = (
                    cursor + 1 < len(route)
                    and bool(route[cursor + 1].get('ground_arrival'))
                    and float(walked_entry.get('gather_seconds', 0.0) or 0.0) <= 0
                    and float(walked_entry.get('farm_seconds', 0.0) or 0.0) <= 0
                )
                if not getattr(self._flight, 'direction_held', False):
                    self._flight.release_all()
                measurement, error = self._patrol_walk_leg(
                    controller, camera, route, cursor, measurement, error,
                    keep_moving_on_exit=keep_moving)
                self._patrol_last_fix = (measurement, error)
                passed.append({'point_id': walked_entry['point_id'], 'kind': 'ground_walk'})
                self._patrol_waypoint_gather(walked_entry, cursor)
                self._patrol_waypoint_farm(walked_entry, cursor)
                self._patrol_approach = None
                cursor += 1
                report.update(route_cursor=cursor,
                              current_target=route[cursor] if cursor < len(route) else None)
                if cursor < len(route) and not route[cursor].get('ground_arrival'):
                    self._flight.release_all()
                    self._first_stage('ground leg complete; takeoff, then this waypoint altitude')
                    self._patrol_takeoff()
                    self._patrol_record(measurement, error, 'ground_walk_takeoff')
                    if float(walked_entry.get('altitude_seconds', 0.) or 0.):
                        self._patrol_waypoint_altitude(walked_entry, cursor-1, measurement.position, brake=False)
                continue
            target_entry = route[cursor]
            target = Point(target_entry['x'], target_entry['y'])
            progress_target = target
            batch_cursor = cursor
            self._first_stage(f"patrol route {cursor}/{len(route)}; target {target_entry['point_id']}; "
                              f"{measurement.position.distance_to(target)/self._patrol_units:.1f}m; batch {batch}/60")
            before = measurement
            estimate = measurement.position
            segment_start_estimate = estimate  # 本批起点：批尾连续段证据的起点
            batch_held = 0.0
            start_error = error
            pulse = None
            if controller.heading is None:
                raise NavigationError("镜头 W 航向不可用；不移动")
            learning.reset()
            if not self._patrol_flight_state(f"batch_{batch}"):
                raise NavigationError("未检测到飞行标识；不开始巡航")
            self._special_pose_error = error
            self._special_pose = (estimate.x, estimate.y)
            stuck_positions = []
            off_route_streak = 0
            must_reach_retry_done = False
            heartbeat_recoveries = 0
            blind_exhausted = False
            latest_trusted_position = None
            latest_trusted_stamp = None
            stopped_at = None
            motion_history = []
            provider = getattr(self, '_wasd_b_perception', None)
            if provider is not None:
                # 本批只保留本批运动历史，前一批的迟到结果无法完整补算位移。
                provider.reset()
                self._minimap_pose = self._minimap_pose_stamp = self._minimap_pose_quality = None
                self._minimap_pose_frame = None
                self._minimap_new_pose = False
                self._minimap_last_check_at = None
            segment = 0
            if camera is not None:
                camera.reset_motion_observations()
            camera_attempts = 0
            camera_moving_yaws = 0
            camera_turn_since = None
            camera_pause_since = None
            camera_pose_stamp = None
            camera_motion_owner = None

            def motion_after(stamp):
                """Already consumed displacement strictly after a capture time."""
                dx = dy = held = 0.
                if stamp is None:
                    return Point(0., 0.), 0.
                input_stamp = stamp+motion_clock_offset
                for sample, axis, speed, transition in motion_history:
                    lower = max(sample.elapsed_before, input_stamp-sample.pressed_at)
                    if lower >= sample.elapsed_after:
                        continue
                    seconds = (MotionLearning.effective_seconds(sample.elapsed_after, transition)
                               - MotionLearning.effective_seconds(max(0., lower), transition))
                    dx += axis.x*speed*seconds
                    dy += axis.y*speed*seconds
                    held += sample.elapsed_after-max(0., lower)
                return Point(dx, dy), held

            def consume_motion():
                nonlocal estimate, batch_held, blind_distance, last_axis, camera_unverified_held
                for sample in self._flight.drain_direction_motion():
                    transition = controller.continuous_transition_seconds(
                        sample.key, previous_key=sample.previous_key)
                    axis = controller.movement_axes[sample.key]
                    speed = learning.speed*learning.gain
                    delta = learning.continuous(sample.key, axis,
                        sample.elapsed_before, sample.elapsed_after, transition)
                    estimate = Point(estimate.x+delta.x, estimate.y+delta.y)
                    # 地图箭头显示的是"实际移动方向"，不是固定镜头方向。
                    # WASD 固定镜头下 controller.heading 是镜头基准（恒定），
                    # 转向全靠按不同键（A/D/S…）；axis 才是真实朝向。
                    # 2026-10-27 用户实测：地图上箭头固定不动，原因即此。
                    if (axis.x or axis.y) and sample.held_seconds > 0.05:
                        self._patrol_motion_heading = (
                            math.degrees(math.atan2(axis.y, axis.x)) % 360.0)
                    batch_held += sample.held_seconds
                    if camera is not None:
                        camera_unverified_held += sample.held_seconds
                    blind_distance += max(controller.speed, learning.speed)*sample.held_seconds
                    if blind_distance >= self.LOC_STABILITY_BLIND_DISTANCE_METERS * self._patrol_units:
                        self._patrol_post_anchor_grace = False
                    self._special_pose_error += controller.speed*sample.held_seconds*.35
                    self._minimap_search_radius = min(60*self._patrol_units,
                        self._minimap_search_radius + controller.speed*sample.held_seconds*.5)
                    motion_history.append((sample, axis, speed, transition))
                    report['pulses'].append({**asdict(sample), 'continuous': True,
                        'axis_world': [axis.x, axis.y], 'camera_heading_deg': controller.heading,
                        'event_type': 'direction_end' if sample.ended_at is not None else 'hold_window',
                        'batch': batch, 'window': segment, 'probe': False,
                        'route_cursor': cursor,
                        'target_id': route[cursor]['point_id'] if cursor < len(route) else None,
                        'segment_id': self._patrol_segment_id,
                        'speed_prior_verified': False,
                        'route_id': getattr(self, '_patrol_active_route_id', '')})
                    last_axis = sample.key
                # Retain enough history to align any still-fresh captured frame.
                cutoff = time.monotonic()-2.
                motion_history[:] = [item for item in motion_history if item[0].sampled_at >= cutoff]
                self._special_pose = (estimate.x, estimate.y)
                self._special_pose_verified = False

            def blind_limit():
                blind_seconds, blind_distance_cap = self._patrol_blind_budget_now()
                return (strategy != CALIBRATION_STRATEGY_BIGMAP_ONLY and minimap_used
                    and not stopped_anchor_pending
                    and (time.perf_counter()-last_trusted_at >= blind_seconds
                         or blind_distance >= blind_distance_cap))

            def ensure_guard():
                nonlocal heartbeat_recoveries, last_axis, camera_motion_owner
                if self._flight.refresh_direction(screen_guard=self._patrol_cruise_guard):
                    return True
                consume_motion()
                if self._patrol_recover_direction_heartbeat(heartbeat_recoveries):
                    heartbeat_recoveries += 1
                    last_axis = controller.last_key = None
                    if camera is not None:
                        camera.reset_motion_observations()
                        camera_motion_owner = None
                    # A stopped new owner may open the required map anchor,
                    # but must not send more directions beyond the blind bound.
                    return not blind_limit()
                reason = self._flight.interruption_reason or 'unknown'
                self.log_warning(f"continuous patrol input interrupted: {reason}")
                raise NavigationError(f'连续巡航输入被中断（{reason}）；不做不安全重试')

            try:
                # 先定位选轴再发键，不在处理时间或侧向校正间夹入无计划的 W。
                for segment in range(1, route_cap + 1):
                    consume_motion()  # Include the previous window's processing tail.
                    self._patrol_budget()
                    if self._patrol_run_pulses >= self._patrol_run_pulse_cap or start_counter-route_start_counter >= route_cap:
                        break
                    # 小地图低分连击达到上限：混合模式提前结束本批去开大地图
                    # （批尾 hybrid 分支处理）；仅小地图模式批尾直接停机。
                    if (strategy != CALIBRATION_STRATEGY_BIGMAP_ONLY and minimap_used
                            and self._minimap_low_streak >= self._patrol_strategy_cfg["streak_limit"]):
                        self.log_info(f"minimap low-score streak {self._minimap_low_streak:g} "
                                      f">= {self._patrol_strategy_cfg['streak_limit']}; "
                                      f"ending batch early for big-map anchor")
                        break
                    # 周期间隔按定位稳定性自适应：低分但空间稳定的区域拉长到
                    # 最长 180s（见 _patrol_periodic_interval_now），减少湖区
                    # 大地图占空比。
                    effective_interval = self._patrol_periodic_interval_now(fix_interval)
                    if batch_held >= effective_interval - 1e-6:
                        break
                    correction_seconds = min(0.35, effective_interval - batch_held)
                    if correction_seconds < .05:
                        break
                    if blind_limit():
                        blind_exhausted = True
                        break
                    if not ensure_guard():
                        blind_exhausted = True
                        break
                    consume_motion()
                    guard_frame = getattr(self, '_patrol_last_world_frame', None)
                    guard_stamp = getattr(self, '_patrol_last_world_stamp', None)
                    # 抓帧失败/时间戳过期时 _patrol_last_world_stamp 为 None
                    # （2026-10-28 实机 TypeError 定案）：批内多处
                    # `time.perf_counter() - guard_stamp`、`guard_stamp - pose_stamp`
                    # 会以 float - None 崩溃（01:17 batch 2 实证）。
                    # 正确语义：没有新鲜帧 = 本窗口没有任何测量证据，W 继续按
                    # （盲推），等下一帧帧到手再决策——绝不能崩。
                    if guard_stamp is None or guard_frame is None:
                        if not ensure_guard():
                            blind_exhausted = True
                            break
                        time.sleep(.05)
                        continue
                    tail, _ = motion_after(guard_stamp)
                    capture_prediction = Point(estimate.x-tail.x, estimate.y-tail.y)
                    self._minimap_new_pose = False
                    if strategy != CALIBRATION_STRATEGY_BIGMAP_ONLY:
                        self._patrol_minimap_frame_hook(guard_frame, capture_prediction)
                    consume_motion()  # Localization may run while keys remain down.
                    fused_tier = self._minimap_pose_tier()
                    # 时间戳匹配放宽到 0.75 秒（2026-10-27 实机）：原要求
                    # `_minimap_pose_stamp == guard_stamp` 完全相等，但小地图
                    # 每 0.35~1 秒才跑一次、guard_stamp 每个循环都变，两者
                    # 极少相同 → new_trusted 几乎永远 False → frame_pose 永远
                    # None → observe_motion 一次都不调用 → 35 秒后
                    # "camera W feedback budget exhausted" 停机。
                    # _minimap_pose_tier() 内部已校验 ≤0.75s 新鲜度，这里
                    # 只需确认这一帧的定位是"新的"（不是复用的旧帧）。
                    pose_stamp = getattr(self, '_minimap_pose_stamp', None)
                    new_trusted = (fused_tier == 'trusted'
                        and getattr(self, '_minimap_new_pose', False)
                        and pose_stamp is not None
                        and 0 <= guard_stamp - pose_stamp <= .75)
                    frame_pose = None
                    # 关键（2026-10-27 实机定位）：frame_pose 不能要求"本轮必然
                    # 产生新定位"。小地图 hook 有 0.35 秒节流，而批内循环每轮都
                    # 调用它——绝大多数轮次在节流处直接 return，
                    # `_minimap_new_pose` 恒为 False，于是：
                    #   new_trusted 恒 False → watch 分支也进不去 →
                    #   frame_pose 恒 None → observe_motion 一次不调用 →
                    #   35 秒后 "camera W feedback budget exhausted"。
                    # 正确语义：只要**最近一次定位仍然新鲜**（0.75s 内），
                    # 就用它作为实测样本来源。observe_motion 内部会按
                    # held_seconds / 位移一致性自行判断样本是否可用。
                    if new_trusted:
                        frame_pose = self._minimap_pose
                        trusted_stamp = (self._minimap_pose_stamp
                            if self._minimap_pose_quality.source == 'minimap_sift' else guard_stamp)
                        latest_trusted_position = Point(*frame_pose)
                        latest_trusted_stamp = trusted_stamp
                        tail, tail_held = motion_after(trusted_stamp)
                        estimate = Point(frame_pose[0]+tail.x, frame_pose[1]+tail.y)
                        self._special_pose_error = (self._minimap_pose_quality.uncertainty_units
                                                   + controller.speed*tail_held*.35)
                        # Renew NAVIGATION feedback only, not absolute evidence.
                        last_trusted_at = trusted_stamp
                        blind_distance = max(controller.speed, learning.speed)*tail_held
                        self._verify_tp_cache_with_trusted_fix(estimate, trusted_stamp)
                    elif (fused_tier == 'watch'
                          and self._minimap_pose is not None
                          and self._minimap_pose_stamp is not None
                          and 0 <= guard_stamp - self._minimap_pose_stamp <= 2.5
                          and self._patrol_localization_stable()):
                        # watch 档弱融合：定位只占可配置权重（默认 0.3），
                        # 剩余信盲推。2026-10-27 用户实测：watch 假峰跳变时
                        # 0.7 权重会把估计猛拽回去（"往回飞"）。调低本权重
                        # = 更信盲推；调高 = 更信小地图。
                        # 空间一致性 gate 仍在：假峰切换会清空稳定窗，本分支
                        # 不再进入，估计自然回到纯盲推。
                        watch_pose = self._minimap_pose
                        tail, tail_held = motion_after(guard_stamp)
                        measured_est = Point(watch_pose[0]+tail.x, watch_pose[1]+tail.y)
                        # watch 档也必须提供 frame_pose，否则 observe_motion
                        # 永远拿不到实测位置（2026-10-27 实机：整轮
                        # motion_feedback = 0 次，角色朝向全程靠预测，
                        # 35 秒后触发 "camera W feedback budget exhausted"）。
                        frame_pose = watch_pose
                        # watch 定位**折半续期**盲推计时（用户 2026-10-27 定案）：
                        # 原设计只有 trusted 才续期，弱纹理地图全程只有 watch，
                        # 15 秒预算必然耗尽 →"飞一会就开大地图校准"。
                        # 折中：watch 是真实观测、能纠漂，但精度只有 45m，
                        # 所以只把计时器**往回拨一半**已飞时间——既不频繁开图，
                        # 也不让它像 trusted 那样无条件续满。
                        # 绝对坐标锚定门槛不变：仍只认 trusted / 大地图。
                        blind_age = guard_stamp - last_trusted_at
                        if blind_age == blind_age and blind_age != float("inf") and blind_age > 0:
                            last_trusted_at = guard_stamp - blind_age * 0.5
                        blind_distance = max(0., blind_distance * 0.5)
                        w = self._patrol_watch_blend_weight()
                        estimate = Point(estimate.x*(1-w) + measured_est.x*w,
                                         estimate.y*(1-w) + measured_est.y*w)
                        self._special_pose_error = max(self._special_pose_error,
                            self._minimap_pose_quality.uncertainty_units + controller.speed*tail_held*.35)
                    # 兜底（2026-10-27 实机定位）：即使没进上面的融合分支，
                    # 只要最近一次定位仍然新鲜，就把它作为**实测样本来源**。
                    # 小地图 hook 有 0.35s 节流，而批内循环每轮都调它——多数
                    # 轮次 `_minimap_new_pose` 是 False，若不兜底则
                    # observe_motion 永远拿不到位置，35 秒后必然停机。
                    # 注意：这里只提供"采样点"，不改变融合估计与导航续期
                    # （导航续期仍按 trusted / watch 分支各自规则）。
                    if (frame_pose is None and self._minimap_pose is not None
                            and self._minimap_pose_stamp is not None
                            and 0 <= guard_stamp - self._minimap_pose_stamp <= 2.5):
                        frame_pose = self._minimap_pose
                    self._special_pose = estimate.as_tuple()
                    self._special_pose_verified = False  # Fused/predicted pose is not an absolute anchor.
                    units = getattr(self, "_patrol_units", 3.2768) or 3.2768
                    cur_speed = getattr(self, "_patrol_current_speed", None) or getattr(controller, "speed", 12.96 * units)
                    self.info_set("当前坐标", f"{estimate.x:.1f}, {estimate.y:.1f}")
                    # 优先显示"实际移动方向"（最近按键的世界方位角）；
                    # 没有移动样本时退回镜头基准方向。
                    shown_heading = getattr(self, "_patrol_motion_heading", None)
                    if shown_heading is None and controller.heading is not None:
                        shown_heading = controller.heading
                    if shown_heading is not None:
                        self.info_set("当前朝向", f"{shown_heading:.1f}°")
                    self.info_set("扫描进度", f"{min(cursor + 1, len(route))}/{len(route)}")
                    self.info_set("当前航点", f"{min(cursor + 1, len(route)):02d}/{len(route):02d}")
                    self.info_set("配准状态", "可信" if new_trusted else ("观测" if fused_tier == 'watch' else "推算"))
                    # 速度/饱食度监测是附加信息，不得因缺失而影响定位主链。
                    if callable(getattr(self, "_publish_hud", None)):
                        try:
                            self._publish_hud(guard_frame)
                        except Exception as _hud_exc:
                            # 监测是纯附加信息：任何异常都不许中断巡航。
                            self.log_info(f"flight HUD monitor error (ignored): "
                                          f"{type(_hud_exc).__name__}: {_hud_exc}")
                    frame_verified = (new_trusted
                        and self._minimap_coordinate_anchor_eligible(guard_stamp))
                    capture_frame, capture_stamp = guard_frame, guard_stamp
                    if getattr(self, '_wasd_b_perception', None) is not None:
                        if new_trusted:
                            capture_frame = self._minimap_pose_frame
                            capture_stamp = self._minimap_pose_stamp
                        else:
                            frame_pose = None  # 当前帧仅接收当前推算位姿，不能贴上旧帧实测。
                    self._special_capture(capture_frame, pose=frame_pose,
                        pose_error=(self._minimap_pose_quality.uncertainty_units
                                    if new_trusted else self._special_pose_error),
                        pose_verified=frame_verified, frame_stamp=capture_stamp)
                    consume_motion()  # Recognition/notifications are physical travel too.
                    if blind_limit():
                        blind_exhausted = True
                        self.log_info('blind motion budget exhausted; stopping for a big-map anchor')
                        break
                    if not ensure_guard():
                        blind_exhausted = True
                        break
                    consume_motion()
                    fused_tier = self._minimap_pose_tier()
                    new_trusted = (new_trusted and fused_tier == 'trusted'
                                   and guard_stamp is not None
                                   and 0 <= time.perf_counter()-guard_stamp <= .75)
                    if camera is not None:
                        # 无反馈持键预算保持 35 秒。曾试过 120 秒（以为放宽
                        # 就能跑通），结果反而放大了"原地转圈"——预算够大时
                        # 程序会在无反馈状态下无限转向而不前进（实机 23:19）。
                        # 真正要修的是"为什么拿不到反馈"，不是把闸门开大。
                        if camera_unverified_held >= 35.:
                            # 同上（2026-10-28）：预算耗尽交给批尾判定，
                            # 不在循环中间直接停机。
                            self.log_info("camera heading lacks timely trusted W "
                                          "feedback; ending batch for anchor")
                            batch_held += camera_unverified_held
                            camera_unverified_held = 0.
                            break
                        owner = self._flight.motion_epoch
                        direction = self._flight.direction_held
                        if camera_motion_owner != owner or direction != 'W':
                            camera.reset_motion_observations()
                            camera_motion_owner = owner
                        # 箭头直读优先（2026-10-28，用户指出的机制）：小地图
                        # 箭头指向 = 角色朝向，每帧可读；飞行中角色朝向跟随
                        # 镜头，所以 Δ箭头角 = 镜头转角 → 直接标定 ppd，且
                        # 朝向测量不再依赖"飞出位移"。箭头比位移更可信：
                        # 位移方向有定位噪声（±25°），箭头是主方向检测。
                        _arrow = getattr(self, '_patrol_arrow_heading', None)
                        _arrow_stamp = getattr(self, '_patrol_arrow_heading_stamp', None)
                        if (_arrow is not None and _arrow_stamp is not None
                                and 0 <= guard_stamp - _arrow_stamp <= .75):
                            camera.observe_arrow_heading(_arrow, _arrow_stamp)
                            # 箭头是直接测量，直接作为镜头/角色朝向。
                            #（纠偏在下方位移反馈里做；这里只同步真值。）
                            camera.heading = _arrow
                            camera.heading_source = "minimap_arrow"
                            controller.heading = _arrow
                        # 角色朝向只认**实测位移**（observe_motion 的 bearing），
                        # 不再采纳"预测的镜头角"：鼠标转镜头并不转角色，预测每错
                        # 一次角色就朝错方向飞一次，误差累积成回飞/卡死
                        # （实机 2026-10-27 20:39：预测三连转 72°，实际航向
                        # 196° vs 期望 216°，两次校准位移 0u）。
                        # trusted 与 watch 两档都采信实测；watch 档在
                        # observe_motion 内部按更严的一致性门槛处理。
                        # 采样用**定位自身的采集时间戳**，不是每帧都变的
                        # guard_stamp（2026-10-27 实机）：小地图每 1~2 秒才出
                        # 一次结果，若用 guard_stamp 传给 observe_motion，
                        # 同一份定位会被反复当作"新样本"，且 _last_capture
                        # 单调递增要求会把它全部判成 stale_capture，
                        # 于是整批 0 次 feedback。
                        pose_stamp_for_obs = getattr(self, '_minimap_pose_stamp', None) or guard_stamp
                        if (direction == 'W' and frame_pose is not None
                                and pose_stamp_for_obs != getattr(self, '_patrol_last_feedback_stamp', None)):
                            self._patrol_last_feedback_stamp = pose_stamp_for_obs
                            with self._flight._lock:
                                pressed_at = self._flight._pressed_at.get(self._flight.forward_key)
                            held_at_capture = (guard_stamp+motion_clock_offset-pressed_at
                                               if pressed_at is not None else 0.)
                            feedback = camera.observe_motion(Point(*frame_pose), pose_stamp_for_obs,
                                trusted=bool(new_trusted), source='minimap', key='W',
                                held_seconds=max(0., held_at_capture), turn_epoch=camera.turn_epoch,
                                speed=controller.speed, clearance=controller.clearance(Point(*frame_pose)))
                            # Freeze old-axis travel before the model heading can change.
                            consume_motion()
                            # 只有**确认过**的实测方向才能改朝向。
                            # awaiting_consistency 只是"收到第一个位移样本、
                            # 还在等第二个来确认方向"，那个 bearing 不可信；
                            # 实机 2026-10-27 21:20：正是它把 218° 覆盖成
                            # 227.29°，此后每次转向都基于错基准，误差一路涨到 177°。
                            if feedback.status in ('measured_watch', 'corrected') \
                                    and feedback.measured_heading is not None:
                                controller.heading = feedback.measured_heading
                                camera.heading = feedback.measured_heading
                            else:
                                controller.heading = camera.heading
                            if feedback.measured_heading is not None or feedback.fault:
                                report['camera_steering']['events'].append(
                                    {'event': 'motion_feedback', 'capture_timestamp': guard_stamp,
                                     **asdict(feedback)})
                            if feedback.fault:
                                # 故障不再直接抛错（2026-10-27 离线诊断）：
                                # 实测 84 个样本里仍有 2 次 heading_fault，
                                # 一次就足以让整轮任务中止。改为记日志并继续——
                                # 下一次拟合会重新收敛，`_reset_motion_observations`
                                # 已由 observe_motion 内部完成。
                                self.log_info(f"camera heading fault: measured="
                                              f"{feedback.measured_heading} model="
                                              f"{camera.heading:.1f}; re-acquiring")
                            if feedback.measured_heading is not None and feedback.status in (
                                    'corrected', 'awaiting_consistency', 'measured_watch'):
                                camera_unverified_held = 0.
                    # 卡住样本只采自可信定位（外部证据说没动=真没动）；
                    # 航位推算"没动"只是模型输出小,不构成卡住证据。
                    if fused_tier != 'trusted' and self._minimap_low_streak > 0:
                        stuck_positions = []
                    # Must-reach uses the SAME continuous axes, but never the
                    # relaxed arrival radius. Fresh frame position alone can
                    # establish crossing of its tight radius (prediction cannot).
                    if self._patrol_entry_must_reach(route, cursor):
                        entry = route[cursor]
                        captured_position = Point(*frame_pose) if new_trusted else estimate
                        reached = self._patrol_waypoint_reached(entry, captured_position,
                            verified=False, tier='trusted' if new_trusted else None,
                            cursor=cursor, extra_error=0.)
                        if reached:
                            if _wasd_can_smooth_alt(entry, cursor):
                                _wasd_queue_smooth_alt(entry, cursor, estimate)
                            else:
                                _wasd_release_smooth_alt(complete=False)
                                self._flight.release_all()
                                consume_motion()
                                self._patrol_waypoint_altitude(entry, cursor, estimate)
                                last_axis = controller.last_key = None
                            passed.append({'point_id': entry['point_id'], 'kind': 'minimap_trusted'})
                            cursor += 1
                            report.update(route_cursor=cursor,
                                current_target=route[cursor] if cursor < len(route) else None)
                            self._patrol_approach = None
                            if camera is not None:
                                camera_unverified_held = 0.
                            if cursor >= len(route):
                                break
                            if camera is not None:
                                continue
                        elif (estimate.distance_to(Point(entry['x'], entry['y']))
                                <= self._patrol_must_reach_radius()*MUST_REACH_ENGAGE_SCALE
                                and self._patrol_approach_exceeded(cursor)):
                            point_id = entry['point_id']
                            attempts = getattr(self, '_must_reach_rounds', {})
                            attempts[point_id] = attempts.get(point_id, 0)+1
                            self._must_reach_rounds = attempts
                            if attempts[point_id] >= 2 or strategy == CALIBRATION_STRATEGY_MINIMAP_ONLY:
                                return {'status': f'must-reach waypoint unreachable: {point_id}',
                                    'pulses': start_counter, 'passed': passed, 'waypoints': len(route)}
                            self._patrol_approach = None
                            must_reach_retry_done = True
                            break  # One stopped measured anchor, never pulse fallback.
                    # 45m 只用于扫描覆盖；航点按紧半径顺序经过，不切角。
                    old_cursor = cursor
                    cursor = self._patrol_advance_scanned_cursor(estimate, cursor, route, passed, report)
                    if cursor != old_cursor or self._patrol_pending_altitude is not None:
                        pending_altitude = self._patrol_pending_altitude
                        self._patrol_pending_altitude = None
                        if pending_altitude is not None:
                            entry_index, entry = pending_altitude
                            if _wasd_can_smooth_alt(entry, entry_index):
                                _wasd_queue_smooth_alt(entry, entry_index, estimate)
                            else:
                                _wasd_release_smooth_alt(complete=False)
                                self._flight.release_all()
                                consume_motion()
                                last_axis = controller.last_key = None
                                self._patrol_waypoint_altitude(entry, entry_index, estimate)
                            passed.append({'point_id': entry['point_id'], 'kind': 'estimated'})
                            cursor = entry_index + 1
                            report.update(route_cursor=cursor,
                                          current_target=route[cursor] if cursor < len(route) else None)
                            if camera is not None:
                                camera_unverified_held = 0.
                        stuck_positions = []
                        off_route_streak = 0
                        if camera is not None and pending_altitude is not None:
                            if cursor >= len(route):
                                break
                            continue
                    if cursor >= len(route):
                        break
                    target_entry = route[cursor]
                    target = Point(target_entry['x'], target_entry['y'])
                    # 边界/不确定性门控（紧安全余量，避免湖泊/海岸线航段误判撞界）。
                    pose_error = self._special_pose_error
                    clearance_threshold = min(pose_error, 10. * self._patrol_units) + max(controller.speed, learning.speed) * 1.0 + 2 * self._patrol_units
                    if not math.isfinite(pose_error) or pose_error < 0 or controller.clearance(estimate) <= clearance_threshold:
                        if (strategy == CALIBRATION_STRATEGY_HYBRID and minimap_used
                                and (fused_tier == 'trusted' or (fused_tier == 'watch' and self._patrol_localization_stable()))):
                            if controller.clearance(estimate) > max(controller.speed, learning.speed) * 0.5 + 2 * self._patrol_units:
                                pass
                            else:
                                self.log_info(f"boundary clearance {controller.clearance(estimate)/self._patrol_units:.1f}m low; ending batch for big-map anchor")
                                break
                        else:
                            self.log_info(f"boundary clearance {controller.clearance(estimate)/self._patrol_units:.1f}m low; ending batch for big-map anchor")
                            break  # Pose uncertainty or boundary clearance requires an early fix.
                    if not controller.safe_leg(estimate, target):
                        raise NavigationError("航段不安全；不跳过航点抄近路")
                    target, route_distance = self._patrol_active_leg_target(estimate, route, cursor)
                    if not controller.safe_leg(estimate, target):
                        raise NavigationError("当前航段校正不安全；停止且不抄近路")
                    if route_distance > 8*self._patrol_units:
                        off_route_streak += 1
                        if off_route_streak == 1 or off_route_streak % 15 == 0:
                            self.log_info(f"active-segment correction: route {cursor-1}->{cursor}, "
                                          f"cross-track={route_distance/self._patrol_units:.1f}m")
                    else:
                        off_route_streak = 0
                    decision = None
                    if camera is None:
                        key, bearing_error = controller.quantized_axis(estimate, target)
                        if key is None:
                            key, bearing_error = 'W', 0.
                        if last_axis in controller.movement_axes:
                            axis = controller.movement_axes[last_axis]
                            wanted = math.degrees(math.atan2(target.y-estimate.y, target.x-estimate.x))
                            previous_error = abs((math.degrees(math.atan2(axis.y, axis.x))-wanted+180)%360-180)
                            if previous_error <= bearing_error + 5.:
                                key, bearing_error = last_axis, previous_error
                    else:
                        # 摇摆制动（仍是镜头模式）：校准点卡死徘徊区内时，
                        # 不切 WASD——收紧镜头参数继续用镜头转：步幅减半
                        # （brake→max_pixels/2）+ 更小步进逐次逼近，避免
                        # 大步幅转过头再回转的死循环。脱离徘徊区自动恢复。
                        # 2026-10-27 实机：转向预测漂移导致两点间 74m 往返。
                        brake = getattr(self, "_patrol_camera_brake_until", None)
                        camera_braking = (brake is not None
                                          and estimate.distance_to(Point(*brake)) < 45*self._patrol_units)
                        new_trusted = (new_trusted and self._minimap_pose_tier() == 'trusted'
                                       and 0 <= time.perf_counter()-guard_stamp <= .75)
                        decision = camera.plan_to(estimate, target)
                        if camera_braking and not decision.aligned and decision.mouse_dx:
                            # 细步微调：把本次像素钳到 |dx|/3（最少 6px），
                            # 转向次数上限同步放宽，靠多次小步收敛。
                            fine = max(6, min(abs(decision.mouse_dx) // 3, 10))
                            sign = 1 if decision.mouse_dx > 0 else -1
                            decision = type(decision)(decision.desired_heading,
                                                      decision.error_deg,
                                                      sign * fine,
                                                      camera._predict(sign * fine),
                                                      False)
                        if not decision.aligned:
                            # 连续 W 转向：W 仍持键且定位证据新鲜时，边飞边小步
                            # 修正航向，不再"停车→转向→起步"（用户反馈起步太慢）。
                            # 单次 ±90px、每批 40 次上限；证据不新鲜或派发未确认
                            # 一律回退既有 stopped-yaw 路径。
                            # 2026-10-27 实机：弱纹理地图全程 watch 档，new_trusted
                            # 永远 False，这条"移动转向"路径不可用 → 落到下面的
                            # 停车转向分支 → 那里又要求"证据新鲜"才继续 → 死循环，
                            # W 一次都没按下，角色只转镜头。watch 档 + 空间稳定
                            # 时同样允许移动转向。
                            moving_ok = new_trusted or (fused_tier == 'watch'
                                                       and self._patrol_localization_stable())
                            # 大角度转弯先停下转到位（用户 2026-10-27 实测：
                            # "转的速度跟不上 W 前进的速度"）。镜头转向要几帧才
                            # 体现在角色朝向上，边飞边转在大转弯时必然冲过头。
                            # 误差 > 40° 时改为停车转向；小角度仍边飞边微调。
                            big_turn = abs(decision.error_deg) > 40.
                            if (self._flight.direction_held == 'W' and moving_ok
                                    and not big_turn
                                    and camera_moving_yaws < 40
                                    and self._patrol_camera_yaw_moving(camera, decision)):
                                camera_moving_yaws += 1
                                camera_attempts = 0
                                camera_turn_since = None
                                camera_pause_since = None
                                controller.heading = camera.heading
                                stuck_positions = []
                                continue  # W keeps running; re-localize next window.
                            self._flight.release_all()
                            consume_motion()
                            camera.reset_motion_observations()
                            camera_motion_owner = None
                            last_axis = controller.last_key = None
                            now = time.perf_counter()
                            if camera_turn_since is None:
                                camera_turn_since = now
                            if camera_pause_since is None:
                                camera_pause_since = now
                            if now-camera_turn_since > 20. or camera_attempts >= (40 if camera_braking else 30):
                                raise NavigationError('镜头转向 20 秒/30 次校正内未收敛；请检查像素灵敏度')
                            if (not new_trusted or (camera_pose_stamp is not None
                                                    and guard_stamp <= camera_pose_stamp)):
                                # 证据不新鲜时**不能只转镜头**——不按 W 角色不会动，
                                # 转再多也只是原地打转（实机 20:49：W 一次没按，
                                # 每批 held motion 0.0s）。没有可信定位就**按 W 盲推**
                                # 前进，让位移积累起来，下一窗口才有实测方向可用。
                                # 兜底：稳定窗不足也照样盲推（观察档+空间稳定是
                                # 弱纹理地图的常态），但记日志便于诊断。
                                if (fused_tier == 'watch' and self._patrol_localization_stable()):
                                    key, bearing_error = 'W', abs(decision.error_deg)
                                    camera_attempts = 0
                                    camera_turn_since = camera_pause_since = None
                                elif fused_tier == 'watch':
                                    if not getattr(self, "_patrol_watch_blind_logged", False):
                                        self._patrol_watch_blind_logged = True
                                        self.log_info("watch tier without a stable window; "
                                                      "pushing W blind to keep moving")
                                    key, bearing_error = 'W', abs(decision.error_deg)
                                    camera_attempts = 0
                                    camera_turn_since = camera_pause_since = None
                                elif fused_tier is None and not blind_exhausted:
                                    # 定位缺失（小地图还没出下一帧）：照样按 W
                                    # 前进。角色不动就没有新定位，死等只会无限空转。
                                    if not getattr(self, "_patrol_noloc_blind_logged", False):
                                        self._patrol_noloc_blind_logged = True
                                        self.log_info("no fresh localization; "
                                                      "pushing W blind to keep moving")
                                    key, bearing_error = 'W', abs(decision.error_deg)
                                    camera_attempts = 0
                                    camera_turn_since = camera_pause_since = None
                                else:
                                    if now-camera_pause_since > 2.:
                                        blind_exhausted = True
                                        break
                                    time.sleep(.02)
                                    continue
                            else:
                                # 只有新定位证据才进入停车转向；上面的盲推分支
                                # 必须直接落到 W 持键，不能再派发转向或读取已清空的计时器。
                                decision = camera.plan_to(estimate, target)
                                if decision.aligned:
                                    continue
                                if not self._patrol_camera_yaw(camera, decision):
                                    # 派发未确认：release 已由 camera_yaw 处理，
                                    # 下一窗口重试（不再停机）。
                                    camera_attempts += 1
                                    camera_pose_stamp = time.perf_counter()
                                    now = time.perf_counter()
                                    if now-camera_pause_since > 2.:
                                        blind_exhausted = True
                                        break
                                    time.sleep(.05)
                                    continue
                                camera_attempts += 1
                                camera_pose_stamp = time.perf_counter()
                                controller.heading = camera.heading
                                stuck_positions = []
                                continue  # Re-localize after the stopped turn, before W.
                        if (self._flight.direction_held != 'W'
                                and (not new_trusted or (camera_pose_stamp is not None
                                                        and guard_stamp <= camera_pose_stamp))):
                            self._flight.release_all()
                            consume_motion()
                            now = time.perf_counter()
                            if camera_pause_since is None:
                                camera_pause_since = now
                            # 关键：**任何情况下都必须先把 W 按下去**。
                            # 2026-10-27 实机 21:31：每一批都是 held motion 0.0s，
                            # 小地图位置三次完全相同（-569,1985），W 一次没按，
                            # 于是位移永远 0 → 触发大地图校准 → 又 0 → 无限
                            # 开关大地图。根因是本分支只在 fused_tier=='watch'
                            # 时才按 W，而 fused_tier 要求定位在 0.75s 内新鲜，
                            # 小地图 0.35~1s 才出一次，多数迭代里是 None
                            # （不是 watch 也不是 trusted）→ 落到 else 空转。
                            # 角色不移动，任何定位都无法产生新信息；所以
                            # **没有定位也按 W 盲推**，靠速度模型前进，等下一帧
                            # 定位回来再修正。这是唯一能打破死锁的路径。
                            if fused_tier == 'watch':
                                if not getattr(self, "_patrol_watch_blind_logged", False):
                                    self._patrol_watch_blind_logged = True
                                    self.log_info("watch tier without trusted evidence; "
                                                  "pushing W blind to keep moving")
                                key, bearing_error = 'W', abs(decision.error_deg)
                                camera_attempts = 0
                                camera_turn_since = camera_pause_since = None
                            elif fused_tier is None and blind_exhausted is False:
                                # 定位暂时缺失（小地图还没出下一帧）：照样按住 W
                                # 前进，靠既有盲推预算兜底（blind_limit 会拦住
                                # 超预算的情况）。
                                if not getattr(self, "_patrol_noloc_blind_logged", False):
                                    self._patrol_noloc_blind_logged = True
                                    self.log_info("no fresh localization this window; "
                                                  "pushing W blind to keep moving")
                                key, bearing_error = 'W', abs(decision.error_deg)
                                camera_attempts = 0
                                camera_turn_since = camera_pause_since = None
                            else:
                                if now-camera_pause_since > 2.:
                                    blind_exhausted = True
                                    break
                                time.sleep(.02)
                                continue
                        camera_attempts = 0
                        camera_turn_since = camera_pause_since = None
                        key, bearing_error = 'W', abs(decision.error_deg)
                    distance_to_waypoint = estimate.distance_to(Point(target_entry['x'], target_entry['y']))
                    correction_seconds = min(correction_seconds,
                        max(.08, distance_to_waypoint/max(controller.speed, 1.)*.4))
                    # 转弯中降速（用户 2026-10-27 实测反馈："转的速度跟不上 W
                    # 前进的速度"）。但降太狠会让 10 秒里实际前进只有几秒，
                    # 盲推位移明显少于真实距离、轨迹越来越偏（实机 22:00：
                    # held 10.3s 只飞了 90m，实际该 130m）。现在只在大角度
                    # (>30°) 轻微降速（最多 30%），小角度不降，靠转向本身
                    # 加快（TURN_STEPS / 死区）解决跟不上问题。
                    if camera is not None and key == 'W' and decision is not None:
                        heading_err = abs(decision.error_deg)
                        if heading_err > 30.:
                            slow = 1.0 - min(0.3, (heading_err - 30.) / 60. * 0.3)
                            correction_seconds = max(.08, correction_seconds * slow)
                    # 卡住必须同时有独立定位、持续输入和地形未动证据；低纹理海面算未知。
                    stationary = False
                    pose_stamp = getattr(self, '_minimap_pose_stamp', None)
                    if new_trusted and pose_stamp is not None:
                        sample = minimap_motion_sample(capture_frame)
                        observation = (pose_stamp, frame_pose, batch_held, sample)
                        if sample is None:
                            stuck_positions = []
                        elif (not stuck_positions
                              or pose_stamp - stuck_positions[-1][0] > 1.0):
                            stuck_positions = [observation]
                        elif pose_stamp > stuck_positions[-1][0]:
                            baseline = stuck_positions[0]
                            still = minimap_terrain_unchanged(baseline[3], sample)
                            if (still is not True
                                    or math.dist(baseline[1], observation[1]) > 2*self._patrol_units):
                                stuck_positions = [observation]
                            else:
                                stuck_positions.append(observation)
                                stationary = (len(stuck_positions) >= 6
                                              and pose_stamp - baseline[0] >= 5.0
                                              and batch_held - baseline[2] >= 3.0)
                    if stationary:
                        self._flight.release_all()
                        consume_motion()
                        outcome = self._patrol_stuck_recovery(controller, route, estimate)
                        if outcome == 'complete_near_goal':
                            return {'status': 'complete', 'pulses': start_counter,
                                    'passed': passed, 'waypoints': len(route)}
                        if outcome == 'stuck_final':
                            return {'status': f'stuck; escaped {self._patrol_recoveries} times',
                                    'pulses': start_counter, 'passed': passed,
                                    'waypoints': len(route)}
                        reanchor = getattr(self, '_patrol_reanchor', None)
                        self._patrol_reanchor = None
                        if outcome != 'reanchored' or reanchor is None:
                            raise NavigationError(f"卡住恢复没有得到定位锚点：{outcome}")
                        anchored, anchor_error = reanchor
                        measurement = before = anchored
                        estimate = anchored.position
                        error = start_error = anchor_error
                        batch_held = 0.0
                        batch_cursor = cursor
                        progress_target = Point(route[cursor]['x'], route[cursor]['y'])
                        learning.reset()
                        last_axis = controller.last_key = None
                        self._patrol_minimap_reset_localization_state(anchored, anchor_error)
                        self._patrol_last_fix = (anchored, anchor_error)
                        self._special_pose = (estimate.x, estimate.y)
                        self._special_pose_error = anchor_error
                        self._special_pose_verified = True
                        self._special_motion = None
                        stuck_positions = []
                        off_route_streak = 0
                        must_reach_retry_done = False
                        self._patrol_approach = None  # 重锚=新证据窗口，逼近预算重新起算
                        last_trusted_at = anchored.captured_at
                        stopped_anchor_pending = bool(anchored.verified)
                        blind_distance = 0.
                        motion_history.clear()
                        continue
                    # Every axis owns a continuous hold. No W-only branch,
                    # fake release or fallback pulse can restart its ramp.
                    if blind_limit():
                        blind_exhausted = True
                        break
                    if stopped_anchor_pending:
                        # One fresh verified fix was obtained with horizontal
                        # keys released. Stationary map/ascent IO is not blind travel.
                        last_trusted_at = time.perf_counter()
                        blind_distance = 0.
                        stopped_anchor_pending = False
                    if strategy != CALIBRATION_STRATEGY_BIGMAP_ONLY and minimap_used:
                        blind_s, blind_d = self._patrol_blind_budget_now()
                        allowance = min(blind_s - (time.perf_counter() - last_trusted_at),
                            (blind_d - blind_distance) / max(controller.speed, learning.speed))
                        correction_seconds = min(correction_seconds, max(0., allowance-.1))
                        if correction_seconds < .05:
                            blind_exhausted = True
                            break
                    if camera is not None:
                        consume_motion()
                        # 无反馈持键预算回到 12 秒（2026-10-27 实测撤回 120s）。
                        # 把它放大到 120s 是个错误决定：它并不能"解决"拿不到
                        # 反馈的问题，只是允许程序在无反馈状态下一直转下去——
                        # 实机结果就是 62 次 yaw / 25 次 yaw_moving 原地打转、
                        # 校准点围着同一片区域兜圈（-950,1800 附近），
                        # 完全不前进。宁可像原来一样在 12 秒时停下并触发
                        # 大地图锚定，也不要"看起来在跑但其实在转圈"。
                        remaining_feedback = 12.-camera_unverified_held
                        if remaining_feedback <= .05:
                            # 预算耗尽 → break 去批尾（2026-10-28 状态机梳理）：
                            # 原来直接 raise 停机，但"无反馈"只说明测量链路
                            # 一时跟不上，不是致命错误。按架构原则交给批尾
                            # 判定：该盲飞就盲飞，该开图才开图。
                            self.log_info("camera W feedback budget exhausted "
                                          "in-window; ending batch for anchor")
                            batch_held += remaining_feedback
                            break
                    if not self._flight.start_direction(key, screen_guard=self._patrol_cruise_guard):
                        _wasd_tick_smooth_alt(moving=False)
                        consume_motion()
                        if not ensure_guard():
                            blind_exhausted = True
                            break
                        continue  # Re-evaluate pose/axis before a new owner sends input.
                    _wasd_tick_smooth_alt(moving=True)
                    start_counter += 1
                    self._patrol_run_pulses += 1
                    self._patrol_recovery_moves += 1
                    # 一旦发出移动键，TP 缓存交叉验证即失去意义（位置会自然
                    # 远离 TP 点），标记 moved 让验证逻辑停止比较。
                    tp_verify = getattr(self, "_tp_cache_verify", None)
                    if isinstance(tp_verify, dict):
                        tp_verify["moved"] = True
                    # 安全直飞段可冲刺一次（转折/近点/must_reach/盲飞时自动跳过）。
                    # 冲刺额外位移不进 learning 证据，见 _patrol_try_sprint。
                    if key == 'W' and camera is None:
                        try:
                            self._patrol_try_sprint(
                                target=route[cursor] if cursor < len(route) else target_entry,
                                estimate=estimate, controller=controller,
                                held_seconds=batch_held + correction_seconds,
                                must_reach=bool(route[cursor].get('must_reach'))
                                    if cursor < len(route) else False,
                                trusted=new_trusted, turning=last_axis not in (None, 'W'))
                        except Exception as _sprint_exc:
                            # 冲刺是可选的加速项，任何异常都不许中断巡航。
                            self.log_info(f"sprint skipped: "
                                          f"{type(_sprint_exc).__name__}: {_sprint_exc}")
                    completed = self._patrol_direction_hold_segment(key, correction_seconds)
                    consume_motion()
                    controller.last_key = last_axis = key
                    self._special_motion = None
                    self._patrol_trace(estimate, self._special_pose_error, 'estimated',
                        label=f'{batch}:{segment}', captured_at=time.perf_counter())
                    report.update(route_cursor=cursor, current_target=route[cursor],
                                  pulse_count=self._patrol_run_pulses)
                    if not completed:
                        if not ensure_guard():
                            blind_exhausted = True
                            break
                        continue
                if cursor >= len(route):
                    self._patrol_wasd_brake('batch_complete_arrival')
                    return {'status': 'complete', 'pulses': start_counter, 'passed': passed,
                            'waypoints': len(route)}
            finally:
                _wasd_release_smooth_alt(complete=False)
                self._flight.release_all()
                consume_motion()  # Account for every return/break/exception key-up tail.
                stopped_at = time.perf_counter()
                last_axis = controller.last_key = None
                self._special_motion = None
                self._special_flush()
                with self._flight._lock:
                    release_confirmed = not self._flight._held_keys
                if release_confirmed:
                    try:
                        self._patrol_store.record_estimated_position(self._patrol_map_id,
                            estimate.as_tuple(), evidence_id=f'{self._wasd_session}:{batch}:stopped')
                    except (OSError, ValueError, TypeError) as exc:
                        self.log_info(f'estimated position record skipped: {exc}')
                    # 本批实际位移作为连续段证据实时写入"今日已访问"：
                    # 每批都写（不再要求 verified 起点）——误差只影响走廊
                    # 宽度，不决定确认与否（2026-10-27 用户定案语义）。
                    self._patrol_batch_held_seconds = batch_held
                    self._record_segment_visits(batch, segment_start_estimate, estimate,
                                                speed_model=getattr(self, "_patrol_current_speed", 0.0))
                self._patrol_checkpoint('continuous batch stopped' if release_confirmed else 'release unconfirmed')
            if strategy == CALIBRATION_STRATEGY_MINIMAP_ONLY:
                if blind_exhausted:
                    raise NavigationError('8s/60m blind-motion budget exhausted; no big-map fallback in 仅小地图 mode')
                # 纯小地图：中途绝不开大地图。定位长期低分 → 停机；定位可用 →
                # 直接用当前估计继续下一批，绝不静默回退大地图。
                if self._minimap_low_streak >= self._patrol_strategy_cfg["streak_limit"]:
                    raise NavigationError(
                        "minimap localization unreliable; no big-map fallback in 仅小地图 mode")
                if not minimap_used:
                    raise NavigationError(
                        "minimap localization unavailable; no big-map fallback in 仅小地图 mode")
                if (latest_trusted_position is None or latest_trusted_stamp is None
                        or not 0 <= stopped_at-latest_trusted_stamp <= .75):
                    raise NavigationError('批次停键时没有新鲜可信的小地图进展')
                displacement = latest_trusted_position.distance_to(before.position)
                progress = before.position.distance_to(progress_target)-latest_trusted_position.distance_to(progress_target)
                if displacement < self._patrol_units or (cursor == batch_cursor and progress < self._patrol_units):
                    raise NavigationError("没有实测航线进展；停止且不重试附近目标")
                self._patrol_record_minimap_estimate(before, estimate)
                measurement = Measurement(estimate, time.perf_counter(), f"predicted-{uuid4().hex}",
                    self._wasd_context, False, source='dead_reckoning')
                error = self._special_pose_error
                continue
            if strategy == CALIBRATION_STRATEGY_HYBRID and minimap_used:
                effective_interval = self._patrol_periodic_interval_now(periodic_interval)
                if self._minimap_low_streak >= self._patrol_strategy_cfg["streak_limit"]:
                    self.log_info(f"minimap low-score streak {self._minimap_low_streak:g} >= "
                                  f"{self._patrol_strategy_cfg['streak_limit']}; opening big map")
                elif (not blind_exhausted and not must_reach_retry_done
                        and latest_trusted_position is not None and latest_trusted_stamp is not None
                        and 0 <= stopped_at-latest_trusted_stamp <= .75
                        and batch_held < effective_interval - 1e-6):
                    # 小地图持续可用且未到周期锚点（间隔按定位稳定性自适应）：
                    # 不开大地图，直接继续下一批。
                    displacement = latest_trusted_position.distance_to(before.position)
                    progress = before.position.distance_to(progress_target)-latest_trusted_position.distance_to(progress_target)
                    # 盲推位移（estimate 含速度模型外推）：trusted 位置只在
                    # 0.75s 新鲜窗内更新，而盲推一直在推进 estimate——本批
                    # "确实飞过"的证据是盲推位移，不是 trusted 位移。
                    # （2026-10-28 状态机梳理：实机 2.8s held 后 trusted 位置
                    # 过期，位移算出 0 → 被误判"没动"→ 开图。盲推位移 36m。）
                    blind_displacement = estimate.distance_to(before.position)
                    if blind_displacement < self._patrol_units:
                        # 盲推也位移不足：本批真的没动（卡住/未起步）。
                        if batch_held < 0.6:
                            # 批次过短（微步或提前收束），位移不足 1 米属正常现象，沿用推算继续
                            self.log_info(f"short batch held {batch_held:.2f}s with small displacement; continuing on dead reckoning")
                            self._patrol_record_minimap_estimate(before, estimate)
                            measurement = Measurement(estimate, time.perf_counter(), f"predicted-{uuid4().hex}",
                                self._wasd_context, False, source='dead_reckoning')
                            error = self._special_pose_error
                            continue
                        else:
                            # 水面/弱纹理区域小地图 NCC 容易锁定在同一像素（位移测算为 0）：
                            # 在混合模式下绝不直接崩溃停机，降级回退大地图绝对校准！
                            self.log_info(f"blind displacement {blind_displacement/self._patrol_units:.1f}m < 1m after {batch_held:.1f}s held motion "
                                          f"(possible water surface or obstacle); falling back to big map anchor")
                            # 不执行 continue，自然落入下方 else 分支打开大地图校准
                            pass
                    else:
                        self._patrol_record_minimap_estimate(before, estimate)
                        measurement = Measurement(estimate, time.perf_counter(), f"predicted-{uuid4().hex}",
                            self._wasd_context, False, source='dead_reckoning')
                        error = self._special_pose_error
                        continue
                elif (not blind_exhausted and not must_reach_retry_done
                        and self._patrol_localization_stable()
                        and batch_held >= 0.5):
                    # Retain navigation continuity while its existing blind
                    # budget remains. Stability supplies no absolute evidence
                    # and cannot renew the feedback clock/distance or anchor grace.
                    self.log_info(f"stable-track batch end without fresh trusted frame "
                                  f"(held {batch_held:.1f}s, base interval {periodic_interval:.0f}s); "
                                  f"continuing on dead reckoning instead of big-map anchor")
                    self._patrol_record_minimap_estimate(before, estimate)
                    measurement = Measurement(estimate, time.perf_counter(), f"predicted-{uuid4().hex}",
                        self._wasd_context, False, source='dead_reckoning')
                    error = max(self._special_pose_error, 4. * self._patrol_units)
                    continue  # Watch-only continuity does not reset blind-motion state.
                else:
                    # 批次一次都没飞（batch_held == 0）时**不开大地图**
                    # （2026-10-28 实机）：定位新鲜度只有 0.75s，而批次开头
                    # W 还没按、第一帧定位已过新鲜期 → 落到这里 → "0.0s held
                    # motion" 开大地图 → 校准 5~8 秒 → 又是新批次 → 又开图。
                    # 用户实测：开头就在开关地图，W 根本没按，箭头不动。
                    # 正确行为：没飞过就说明循环没跑到按键那一步，直接继续
                    # 下一批（下一轮会按 W 盲推），把大地图留给真正的周期锚定。
                    if batch_held <= 0.:
                        self.log_info("batch made no movement attempts; "
                                      "continuing instead of opening big map")
                        measurement = Measurement(estimate, time.perf_counter(),
                            f"predicted-{uuid4().hex}", self._wasd_context, False,
                            source='dead_reckoning')
                        error = self._special_pose_error
                        continue
                    self.log_info(f"periodic big-map anchor after {batch_held:.1f}s held motion "
                                  f"(interval {effective_interval:.0f}s, base {periodic_interval:.0f}s, "
                                  f"stable={self._patrol_localization_stable()})")
            if not self._flight.verify():
                if not self._patrol_recover_direction_heartbeat(heartbeat_recoveries):
                    raise NavigationError('停键开图定位时输入不可用；不做不安全重试')
                heartbeat_recoveries += 1
            measurement, error = self._patrol_observe_with_retry(f"midroute_{batch}")
            if strategy == CALIBRATION_STRATEGY_HYBRID:
                report["calibration_strategy"]["bigmap_midroute_fixes"] += 1
            # must-reach 逼近（锚点重试轮）允许把下一航点推得更近：不是朝假
            # 方向的不可达位移，跳过「锚点不可达」硬停，由紧半径门控裁决。
            # 微步脉冲不计入 batch_held（逼近段独立于主转向间隔），其位移按
            # 实际微步持键时间补进可达上限，否则 0 持键批被误判「不可达」。
            ceiling_scale = 3.0 if self._patrol_entry_must_reach(route, cursor) else 1.5
            micro_held = sum(float(p.get('held_seconds', 0.)) for p in report["pulses"]
                             if p.get('must_reach') and p.get('batch') == batch) \
                if self._patrol_entry_must_reach(route, cursor) else 0.
            invalid_segment = (not controller.safe_leg(before.position, measurement.position) or
                before.position.distance_to(measurement.position) > max(controller.speed, learning.speed)*(batch_held + micro_held)*ceiling_scale + 2*self._patrol_units + error)
            # 估计-实测偏差门控：实测锚点必须落在本批估计可达范围内。
            # 锚点与估计差 600m（缩放级配准错峰/boss 卡位）时采纳它会让
            # 下一批朝假方向反复修正——视觉"乱飞"。异常锚点不采纳、不确认，
            # 连续两次异常停机。must-reach 微步不计入 batch_held（见上），
            # 其位移按微步持键时间并入锚点可达上限，避免紧半径收敛期的
            # 微小位移被误判为异常锚点（逼近轮之间估计被微步推进，而锚点
            # 停在主转向估计处，差值全部来自微步）。
            micro_reach = max(controller.speed, learning.speed)*micro_held*1.25 \
                if self._patrol_entry_must_reach(route, cursor) else 0.
            est_vs_measured = estimate.distance_to(measurement.position)
            est_ceiling = max(controller.speed, learning.speed)*(batch_held + micro_held)*1.25 + self._special_pose_error + 2*self._patrol_units + micro_reach
            anchor_anomaly = est_vs_measured > est_ceiling
            # 低分稳定区的锚点抖动门：定位窗口空间稳定（连续 ≥12 帧速度一致）时，
            # 小地图轨迹本身就是可靠证据。若锚点与"窗口首帧"的偏差明显大于窗口
            # 内部的飞行位移，说明是大地图配准抖动（用户 202 实测每次校准残差
            # 23-40 单位且方向各异）——拒绝拽动估计，保持小地图连续性。锚点拒绝
            # 连续 2 次则视为真漂移，恢复采纳并重置稳定窗。
            stable = self._patrol_localization_stable()
            anchor_jitter_rejected = False
            if stable and not anchor_anomaly:
                samples = self._patrol_loc_stability_samples
                window_span = math.hypot(samples[-1][0]-samples[0][0], samples[-1][1]-samples[0][1])
                anchor_from_window_start = math.hypot(
                    measurement.position.x-samples[0][0], measurement.position.y-samples[0][1])
                if anchor_from_window_start > window_span + self._special_pose_error + 6*self._patrol_units:
                    anchor_jitter_rejected = True
                    self._anchor_jitter_rejections = getattr(self, '_anchor_jitter_rejections', 0) + 1
                    self.log_info(f"stable-track anchor jitter: measured {measurement.position} is "
                                  f"{anchor_from_window_start/self._patrol_units:.0f}u from window start "
                                  f"(window span {window_span/self._patrol_units:.0f}u); "
                                  f"rejection #{self._anchor_jitter_rejections} — keeping minimap track")
                    if self._anchor_jitter_rejections >= 2:
                        self.log_info("two consecutive anchor jitter rejections; "
                                      "treating as real drift and adopting anchors again", notify=True)
                        self._anchor_jitter_rejections = 0
                        self._patrol_loc_stability_samples = []
                        anchor_jitter_rejected = False
            telemetry = learning.observe(before, measurement, estimate,
                heading_known=controller.heading is not None,
                    interrupted=self._patrol_interrupted or invalid_segment or camera is not None,
                    uncertainty=start_error+error)
            if camera is not None:
                telemetry['speed_learning_disabled'] = 'experimental changing camera heading'
            report['estimation_errors'].append(telemetry)
            learning.save(self._first_out / 'motion_learning.json')
            controller.speed = learning.speed * learning.gain
            self._patrol_current_speed = controller.speed
            units = getattr(self, "_patrol_units", 3.2768) or 3.2768
            self.log_info(f"Patrol estimate_error={telemetry['distance_error']:.2f} world; "
                          f"residual={telemetry['residual_xy']}; gain={learning.gain:.3f}")
            if not controller.safe_leg(before.position, measurement.position):
                raise NavigationError("航段后角色标记路径穿过受限障碍/空洞；不确认到访")
            if invalid_segment and not (anchor_anomaly or anchor_jitter_rejected):
                raise NavigationError("航段后角色标记位移不可达；不确认到访")
            if anchor_anomaly or anchor_jitter_rejected:
                self._anchor_anomalies = 0 if anchor_jitter_rejected else getattr(self, '_anchor_anomalies', 0) + 1
                if anchor_anomaly:
                    self.log_info(f"midroute anchor anomaly: measured {measurement.position} deviates "
                                  f"{est_vs_measured/self._patrol_units:.0f} units from held-motion estimate "
                                  f"(ceiling {est_ceiling/self._patrol_units:.0f}); "
                                  f"anomaly #{self._anchor_anomalies} — anchor NOT adopted", notify=True)
                if self._anchor_anomalies >= 2:
                    raise NavigationError("途中连续两次定位锚点异常；"
                                          "需要人工检查地图（可能是配准比例错误或路径受阻）")
                # 不采纳锚点：保留 before 作为测量基准，游标不动，下一批
                # 以原估计继续（相当于跳过本次校准）。稳定窗保留（抖动拒绝
                # 不推翻小地图连续性；真漂移由连续 2 次拒绝后的重置兜底）。
                measurement, error = before, start_error
                # 即使锚点被拒绝，本次大地图校准期间玩家处于静止停顿状态：
                # 必须刷新盲推时钟并清零盲推距离，绝不能让开图耗时吃光盲推预算导致后续 0s 连续开图！
                last_trusted_at = time.perf_counter()
                stopped_anchor_pending = True
                blind_distance = 0.
                self._patrol_post_anchor_grace = True
            else:
                self._anchor_anomalies = 0
                self._anchor_jitter_rejections = 0
                self._patrol_minimap_reset_localization_state(measurement, error)
                last_trusted_at = measurement.captured_at
                stopped_anchor_pending = bool(measurement.verified)
                blind_distance = 0.
                self._patrol_post_anchor_grace = True
            self._patrol_record(measurement, error, f"midroute_{batch}")
            # 大地图校准点（verified 锚）是写"今日已访问"的可靠时机：
            # uncertainty 就是本次定位误差，_record 内部按发现圈把关。
            # 巡航中每 ~60s 校准一次，绿点随每次校准批量增长。
            if measurement.verified:
                self._record_segment_visits(batch, measurement.position, measurement.position,
                                            speed_model=0.0)
            # ── 摇摆制动（2026-10-27 转镜头实机）：连续 2 次校准卡在同一
            # 位置（<10u）= 转向死循环，下一步放弃镜头微调，用八轴量化
            # 硬对准目标（WASD 行为），先脱离徘徊区再恢复镜头模式。
            if measurement.verified and camera is not None:
                prev = getattr(self, "_patrol_last_anchor_xy", None)
                stuck = prev is not None and measurement.position.distance_to(Point(*prev)) < 10.0
                self._patrol_last_anchor_xy = (measurement.position.x, measurement.position.y)
                count = getattr(self, "_patrol_stuck_anchor_count", 0)
                self._patrol_stuck_anchor_count = count + 1 if stuck else (1 if stuck else 0)
                if self._patrol_stuck_anchor_count >= 2:
                    self._patrol_camera_brake_until = (measurement.position.x,
                                                       measurement.position.y)
                    self._patrol_stuck_anchor_count = 0
                    self.log_info("连续 2 次校准卡在同一位置（转向死循环）；"
                                  "下一段改用八轴硬对准脱离徘徊区", notify=True)
            # 首批（batch 0）从未发送过移动键：起飞/校准占掉整个批间隔是正常
            # 流程，不是"无路线推进"。进度门只约束真实飞行过的批次。
            first_batch_idle = (batch == 0 and self._patrol_run_pulses == 0)
            # 校准大幅修正了估计（锚点采纳且与小地图飞行估计差 > 2 个容差单位）：
            # progress 以"批起飞前的估计"为基准，而该基准本身被校准判定为错位
            # （2026-10-05 run cb188f44：TP 缓存落点估计偏 93 单位，校准拉回后
            # progress 变负被误杀）。位置修正不是飞行停滞——放行本轮，下一批以
            # 校准后的真值评估推进。
            calibration_shifted = est_vs_measured > 2 * self._patrol_units and not anchor_anomaly
            displacement = before.position.distance_to(measurement.position)
            progress = before.position.distance_to(progress_target)-measurement.position.distance_to(progress_target)
            if self._patrol_entry_must_reach(route, cursor):
                continue
            if (not first_batch_idle and not calibration_shifted
                    and (displacement < self._patrol_units or (cursor == batch_cursor and progress < self._patrol_units))):
                # 位移不足不立即终止：watch 档小地图噪声会让真实位置几乎不动
                # （实机 2026-10-27 20:39：两批位移都是 0u），但角色可能只是
                # 短暂卡住或被地形挡住。给 2 批重试机会，连续都不动才停。
                idle = getattr(self, "_patrol_idle_batches", 0) + 1
                self._patrol_idle_batches = idle
                if idle < 3:
                    self.log_info(f"batch {batch} made no measured progress "
                                  f"(displacement {displacement/self._patrol_units:.1f}m); "
                                  f"retrying ({idle}/3)")
                    continue
                raise NavigationError("没有实测航线进展；停止且不重试附近目标")
            self._patrol_idle_batches = 0
        return {'status': 'bounded batch budget reached', 'pulses': start_counter,
                'passed': passed, 'waypoints': len(route)}

    @staticmethod
    def _patrol_entry_must_reach(route, cursor):
        """Route-entry must-reach flag; legacy entries without it stay normal."""
        if cursor >= len(route):
            return False
        value = route[cursor].get('must_reach', False)
        return value is True

    def _patrol_must_reach_radius(self):
        """Hidden must-reach radius in map units (default 26 ≈ 8m, clamp [8, 60])."""
        raw = self.config.get('_必达航点半径(单位)', MUST_REACH_RADIUS_UNITS_DEFAULT)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = MUST_REACH_RADIUS_UNITS_DEFAULT
        if not math.isfinite(value):
            value = MUST_REACH_RADIUS_UNITS_DEFAULT
        return self._clamp_float(value, 8., 60.)

    def _minimap_pose_tier(self):
        """Only a fresh captured pose may retain a trusted/watch tier."""
        stamp = getattr(self, '_minimap_pose_stamp', None)
        if (self._minimap_pose is None or stamp is None
                or not 0 <= time.perf_counter()-stamp <= .75):
            return None
        quality = getattr(self, '_minimap_pose_quality', None)
        if quality is None or quality.captured_at != stamp:
            return None
        return quality.navigation_tier if quality.navigation_tier in ('trusted', 'watch') else None

    def _minimap_coordinate_anchor_eligible(self, frame_stamp):
        """Fresh navigation feedback alone cannot verify an absolute icon anchor."""
        quality = getattr(self, '_minimap_pose_quality', None)
        return bool(self._minimap_pose_tier() is not None and quality is not None
            and quality.coordinate_anchor_eligible(frame_stamp=frame_stamp,
                now=time.perf_counter(), units_per_meter=self._patrol_units))

    def _patrol_advance_scanned_cursor(self, estimate, cursor, route, passed, report):
        """航点到达和 45m 扫描覆盖独立；按顺序经过拐点，升降点先执行动作。"""
        tier = self._minimap_pose_tier()
        while cursor < len(route):
            entry = route[cursor]
            if self._patrol_entry_must_reach(route, cursor):
                break
            if not self._patrol_waypoint_reached(entry, estimate,
                    verified=False, tier=tier, cursor=cursor, extra_error=0.):
                break
            if float(entry.get('altitude_seconds', 0.) or 0) and cursor not in self._patrol_altitude_done:
                self._patrol_pending_altitude = (cursor, entry)
                break
            passed.append({'point_id': entry['point_id'], 'kind': 'estimated'})
            self._patrol_approach = None
            cursor += 1
            report.update(route_cursor=cursor,
                          current_target=route[cursor] if cursor < len(route) else None)
        return cursor

    def _patrol_waypoint_radius(self, entry):
        if entry.get('must_reach'):
            return self._patrol_must_reach_radius()
        return (WAYPOINT_ARRIVAL_RADIUS_M if entry.get('kind', 'waypoint') == 'waypoint'
                else SCAN_RADIUS_METERS)*self._patrol_units

    def _patrol_approach_exceeded(self, cursor):
        """同一航点的逼近预算：超时或超段数后允许按宽限半径收点。

        用户实测（201）：8m 半径远小于小地图融合定位的实际抖动，角色在点位
        两侧来回微调很久也无法"到点"。预算给转向一个有界收敛窗口，窗口一过
        按宽限半径接受，绝不在一个航点上无限纠缠。
        """
        state = getattr(self, '_patrol_approach', None)
        if state is None or state.get('cursor') != cursor:
            self._patrol_approach = {'cursor': cursor, 'since': time.perf_counter(),
                                     'pulses': getattr(self, '_patrol_run_pulses', 0)}
            return False
        if (time.perf_counter()-state['since'] >= WAYPOINT_APPROACH_SECONDS
                or getattr(self, '_patrol_run_pulses', 0)-state['pulses'] >= WAYPOINT_APPROACH_SEGMENTS):
            return True
        return False

    def _patrol_waypoint_reached(self, entry, position, *, verified, tier, cursor, extra_error=0.):
        """到点判定（批量头与段中共用）。

        * must_reach：只认大地图实测进紧半径（绕行顶点不许切角，语义不变）。
        * 普通航点：主半径（15m）内且位置"新鲜"（大地图实测或可信小地图定位）
          即到点；逼近预算（20s / 30 段）耗尽后放宽到 2× 半径，任何定位层级
          都可收点——定位精度撑不起无限精确，来回横跳比提前 30m 转弯更有害。
        """
        dist = position.distance_to(Point(entry['x'], entry['y'])) + max(0., extra_error)
        if entry.get('must_reach'):
            # 比普通航点更严（半径更小），但"实测或可信小地图"任一即可：
            # 只认实测会在定位抖动下原地打转（实机 201 用户实测）。
            # 小地图反复算不准时由接敌段的大地图锚点重试兜底。
            return (verified or tier == 'trusted') and dist <= self._patrol_must_reach_radius()
        radius = self._patrol_waypoint_radius(entry)
        fresh = verified or tier == 'trusted'
        if dist <= radius and fresh:
            return True
        if (dist <= radius*WAYPOINT_RELAXED_SCALE
                and self._patrol_approach_exceeded(cursor)):
            return True
        return False

    def _patrol_waypoint_altitude(self, entry, index, position, *, brake=True):
        if entry.get('_actions_version') == 1:
            from src.tasks.route_action_execution import execute
            return execute(self, entry, index, position, brake=brake)
        seconds = entry.get('altitude_seconds', 0.)
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or abs(seconds) > 15):
            raise NavigationError("航点升降动作无效")
        if not seconds or index in self._patrol_altitude_done:
            return
        started = time.monotonic()
        requested = effective_altitude_mode(seconds, entry.get('altitude_mode'))
        action = {'route_id': self._patrol_active_route_id, 'waypoint_id': entry['point_id'],
                  'waypoint_index': index, 'altitude_seconds': float(seconds), 'requested_mode': requested,
                  'mode': 'stopped', 'actual_mode': None,
                  'mode_reason': ('航点指定停车升降' if requested == 'stop' else
                                  '起飞或陆行交接点须停车升降' if not brake else '当前导航无法在此前进段同持升降'),
                  'x': position.x, 'y': position.y, 'timestamp': time.time(), 'status': 'started',
                  'timing_clock': 'monotonic', 'timing': {}}
        self._first_report.setdefault('altitude_actions', []).append(action)
        hold_started = None
        try:
            self._patrol_budget()
            self._flight.release_all()
            self._special_motion = None
            if not self._patrol_flight_state(f"altitude_{index}_before"):
                raise NavigationError("航点升降动作需要处于飞行状态")
            action['timing']['before_check_seconds'] = time.monotonic()-started
            self._special_pose = position.as_tuple()
            self._special_pose_verified = False
            key = self._flight.ascend_key if seconds > 0 else self._flight.descend_key
            brake_started = time.monotonic()
            if brake:
                brake_key = self._flight.descend_key if seconds > 0 else self._flight.ascend_key
                if not self._flight.hold(brake_key, .08, screen_guard=self._patrol_world_guard):
                    raise NavigationError('升降前惯性制动输入被中断')
                self._flight.release_all()
            action['timing']['brake_seconds'] = time.monotonic()-brake_started
            self.log_info(f"waypoint {index}: {'ascend' if seconds > 0 else 'descend'} "
                          f"in place for {abs(seconds):g}s before next leg", notify=True)
            hold_started = time.monotonic()
            if not self._flight.hold(key, abs(seconds), screen_guard=self._patrol_world_guard):
                resolution_failure = getattr(self, '_patrol_resolution_failure', None)
                if resolution_failure:
                    raise NavigationError(resolution_failure)
                reason = getattr(self._flight, 'interruption_reason', None) or '持键未完成且未提供中断原因'
                action['interruption_reason'] = reason
                action['world_guard_failure'] = getattr(self, '_patrol_guard_failure', None)
                raise NavigationError(f"航点升降输入被中断：{reason}")
            action['timing']['hold_call_seconds'] = time.monotonic()-hold_started
            after_started = time.monotonic()
            if not self._patrol_flight_state(f"altitude_{index}_after"):
                raise NavigationError("航点升降后飞行状态未确认；请调整升降动作后再继续")
            action['timing']['after_check_seconds'] = time.monotonic()-after_started
            action.update(status='completed', actual_mode='stopped')
            self._patrol_altitude_done.add(index)
        except Exception as exc:
            action['status'] = 'interrupted'
            action.setdefault('interruption_reason', str(exc))
            raise
        finally:
            self._flight.release_all()
            if hold_started is not None:
                from src.interaction.flight import HoldReceipt
                getter = getattr(self._flight, 'hold_snapshot', None)
                receipt = getter() if callable(getter) else None
                if isinstance(receipt, HoldReceipt):
                    action['hold_receipt'] = asdict(receipt)
                    if receipt.pressed_at is not None:
                        action['actual_mode'] = 'stopped'
                    action['actual_hold_seconds'] = receipt.held_seconds
                    action['release_confirmed'] = receipt.release_confirmed
            action['timing']['total_seconds'] = time.monotonic()-started
        self._special_flush()
        self._patrol_last_world_frame = None
        self._patrol_last_world_stamp = None
        self._minimap_pose = None
        self._minimap_pose_stamp = None
        self._minimap_last_check_at = None
        provider = getattr(self, '_wasd_b_perception', None)
        if provider is not None:
            provider.reset()
            self._minimap_pose_quality = self._minimap_pose_frame = None
            self._minimap_new_pose = False

    def _patrol_waypoint_gather(self, entry, index):
        """到达带 gather_seconds > 0 的采集航点后执行采集；若无物品仅记录不暂停。"""
        seconds = float(entry.get('gather_seconds', 0.0) or 0.0)
        if seconds <= 0:
            return
        done = getattr(self, '_patrol_gather_done', None)
        if done is None:
            done = set()
            self._patrol_gather_done = done
        if index in done:
            return
        done.add(index)
        gather_item = str(entry.get('gather_item', '') or '').strip()
        wp_name = str(entry.get('name') or entry.get('point_id') or f'w{index}')
        route_id = str(getattr(self, '_patrol_active_route_id', '') or '')
        route_name = str(getattr(self, '_patrol_active_route_name', '') or route_id)
        map_id = str(getattr(self, '_patrol_map_id', '') or '')
        self._flight.release_all()
        self._first_stage(f"waypoint {index}: gathering {gather_item or wp_name}")
        try:
            from src.tasks.gathering import (
                GatherStore, execute_gather_action, interact_menu_matches, read_interact_menu,
            )
            store = GatherStore(self.storage_root)
            cfg = store.load_config()
            def _capture():
                self._patrol_ground_guard()
                return self._patrol_last_world_frame
            def _ocr(patch):
                return self.ocr(x=0.0, y=0.0, to_x=1.0, to_y=1.0, frame=patch) or []
            def _hold(key, dur):
                self._flight.hold(key, dur, screen_guard=self._patrol_ground_guard)
            # 到点后若未立刻看到 F 提示，在 1~2 米极小范围内做 4 向微挪搜索兜底，命中即停步按 F
            init_frame = _capture()
            init_menu = read_interact_menu(init_frame, _ocr, cfg)
            if not interact_menu_matches(init_menu, gather_item):
                for nudge_key, nudge_sec in (('W', 0.16), ('A', 0.16), ('S', 0.18), ('D', 0.22)):
                    self._patrol_budget()
                    if not self._flight.start_direction(nudge_key, screen_guard=self._patrol_ground_guard):
                        break
                    try:
                        self.sleep(nudge_sec)
                    finally:
                        self._flight.release_all()
                    self.sleep(0.08)
                    nudge_frame = _capture()
                    nudge_menu = read_interact_menu(nudge_frame, _ocr, cfg)
                    if interact_menu_matches(nudge_menu, gather_item):
                        self.log_info(f"采集点 {wp_name} 微挪搜寻命中（{nudge_key}），立即按 F 采集")
                        break
            res = execute_gather_action(
                gather_seconds=seconds,
                gather_item=gather_item,
                capture_fn=_capture,
                ocr_fn=_ocr,
                hold_key_fn=_hold,
                sleep_fn=self.sleep,
                store=store,
                map_id=map_id,
                route_id=route_id,
                route_name=route_name,
                waypoint_name=wp_name,
                max_repeats=3,
            )
            record = {
                'waypoint_index': index,
                'waypoint_id': entry.get('point_id'),
                'waypoint_name': wp_name,
                'expected_item': gather_item,
                'prompt_found': bool(res.prompt_found),
                'items': list(res.items),
                'gather_seconds': float(res.gather_seconds),
                'timestamp': time.time(),
            }
            self._first_report.setdefault('gather_actions', []).append(record)
            if not res.prompt_found:
                self._first_report.setdefault('gather_missing', []).append(record)
                self.log_info(
                    f"采集点 {wp_name} 未检测到可采集物品（{gather_item or '采集物'}），已记录并继续下一采集点",
                    notify=True,
                )
            else:
                desc = '、'.join(f"{it['item']}×{it['count']}" for it in res.items) or (gather_item or '采集物')
                self.log_info(f"采集点 {wp_name} 完成采集：{desc}", notify=True)
        except Exception as exc:
            miss = {
                'waypoint_index': index,
                'waypoint_id': entry.get('point_id'),
                'waypoint_name': wp_name,
                'expected_item': gather_item,
                'prompt_found': False,
                'items': [],
                'error': f'{type(exc).__name__}: {exc}',
                'timestamp': time.time(),
            }
            self._first_report.setdefault('gather_missing', []).append(miss)
            self.log_info(
                f"采集点 {wp_name} 采集未命中/跳过（{type(exc).__name__}: {exc}），已记录并继续下一采集点",
                notify=True,
            )
        finally:
            self._flight.release_all()

    def _patrol_waypoint_farm(self, entry, index):
        """到达带 farm_seconds > 0 的刷怪航点后执行自选循环战斗动作（支持聚集区转圈与定点刷怪）。"""
        seconds = float(entry.get('farm_seconds', 0.0) or 0.0)
        if seconds <= 0:
            return
        done = getattr(self, '_patrol_farm_done', None)
        if done is None:
            done = set()
            self._patrol_farm_done = done
        blocked = getattr(self, '_patrol_farm_blocked', None)
        if blocked is None:
            blocked = set()
            self._patrol_farm_blocked = blocked
        if index in done or index in blocked:
            return
        farm_mode = str(entry.get('farm_mode', 'orbit') or 'orbit').strip().lower()
        farm_target = str(entry.get('farm_target', '') or '').strip()
        farm_actions = entry.get('farm_actions')
        wp_name = str(entry.get('name') or entry.get('point_id') or f'w{index}')
        route_id = str(getattr(self, '_patrol_active_route_id', '') or '')
        route_name = str(getattr(self, '_patrol_active_route_name', '') or route_id)
        map_id = str(getattr(self, '_patrol_map_id', '') or '')
        mode_cn = '转圈刷怪' if farm_mode == 'orbit' else '定点刷怪'
        self._flight.release_all()
        self._patrol_enforce_mount_policy(f'farm_{index}', default_ground=True)
        self._first_stage(f"waypoint {index}: {mode_cn} {farm_target or wp_name} ({seconds:g}s)")
        self.log_info(f"刷怪点 {wp_name} 开始{mode_cn}（目标：{farm_target or '当前聚集区'}，时长 {seconds:g}s）", notify=True)
        try:
            from src.tasks.combat_farm import FarmStore, execute_farm_action
            store = FarmStore(self.storage_root)
            cfg = store.load_config()
            res = execute_farm_action(
                self,
                seconds=seconds,
                mode=farm_mode,
                actions=farm_actions,
                target=farm_target or wp_name,
                config=cfg,
                screen_guard=self._patrol_ground_guard,
            )
            record = {
                'waypoint_index': index,
                'waypoint_id': entry.get('point_id'),
                'waypoint_name': wp_name,
                'route_id': route_id,
                'route_name': route_name,
                'map_id': map_id,
                'ok': bool(res.ok),
                'reason': res.reason,
                'mode': res.mode,
                'target': res.target,
                'requested_seconds': res.requested_seconds,
                'elapsed_seconds': res.elapsed_seconds,
                'cycles': res.cycles,
                'actions_executed': res.actions_executed,
                'action_sequence': res.action_sequence,
                'timestamp': time.time(),
            }
            self._first_report.setdefault('farm_actions', []).append(record)
            store.record_run(record)
            if not res.ok:
                # 若已有部分派发或结果不明，禁止通用重试重复刷怪；绝不写入 done 或虚报完成。
                if res.actions_executed > 0 or res.reason != 'screen_guard_rejected':
                    blocked.add(index)
                self.log_info(
                    f"刷怪点 {wp_name} 未完成{mode_cn}（{res.reason or 'unknown'}）："
                    f"已执行 {res.cycles} 轮 / {res.actions_executed} 次动作（{res.elapsed_seconds}s）",
                    notify=True,
                )
                raise NavigationError(f"刷怪点 {wp_name} 中止：{res.reason or 'unknown'}")
            done.add(index)
            self.log_info(
                f"刷怪点 {wp_name} 完成{mode_cn}：共 {res.cycles} 轮 / {res.actions_executed} 次动作（{res.elapsed_seconds}s）",
                notify=True,
            )
        finally:
            self._flight.release_all()

    def _patrol_active_leg_target(self, position, route, cursor):
        """Pursue only the active ordered leg; never reacquire a different nearby leg."""
        end = Point(route[cursor]['x'], route[cursor]['y'])
        start = self._patrol_departure if cursor == 0 or (
            cursor == getattr(self, '_patrol_departure_cursor', 1) and self._patrol_departure_is_tp) else Point(
                route[cursor-1]['x'], route[cursor-1]['y'])
        dx, dy = end.x-start.x, end.y-start.y
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            return end, position.distance_to(end)
        along = max(0., min(length, ((position.x-start.x)*dx+(position.y-start.y)*dy)/length))
        projection = Point(start.x+dx*along/length, start.y+dy*along/length)
        cross_track = position.distance_to(projection)
        # Smoothly tighten 12m -> 3m up to the unchanged 8m corridor boundary.
        ratio = min(1., max(0., cross_track / (8*self._patrol_units)))
        blend = ratio*ratio*(3.-2.*ratio)
        lookahead = (12. - 9.*blend)*self._patrol_units
        aim = min(length, along+lookahead)
        return Point(start.x+dx*aim/length, start.y+dy*aim/length), cross_track



    def _patrol_camera_yaw(self, camera, decision, *, guard=None):
        """Stopped, bounded experimental turn; successful dispatch is still only a heading prior.

        派发未确认不再抛错（2026-10-28 状态机梳理）：dispatch 失败通常只是
        输入门瞬时拒绝（前台切换/保护性暂停），直接停机过狠。改为返回
        False，由调用方释放按键后下一轮重试；连续多次失败由
        camera_attempts 上限兜底。
        """
        self._patrol_budget()
        if (getattr(self, '_patrol_control_settings', {}).get('mode') != PATROL_CONTROL_CAMERA
                or decision.aligned or not decision.mouse_dx):
            raise NavigationError('镜头转向需要明确选择实验巡航模式')
        event = {'event': 'yaw', 'at': time.perf_counter(),
                 'route_id': getattr(self, '_patrol_active_route_id', ''),
                 'heading_before': camera.heading, 'status': 'dispatching', **asdict(decision)}
        self._first_report['camera_steering']['events'].append(event)
        if not self._flight.camera_yaw(decision.mouse_dx, screen_guard=guard or self._patrol_cruise_guard):
            event['status'] = 'unconfirmed'
            self.log_info("camera yaw dispatch unconfirmed; releasing keys "
                          "and retrying next window")
            return False
        camera.commit(decision.mouse_dx)
        event.update(status='dispatched', heading_after=camera.heading,
                     heading_measured=False, turn_epoch=camera.turn_epoch)
        self._special_motion = None
        self._special_pose_verified = False
        self._minimap_pose = self._minimap_pose_stamp = None
        self._minimap_last_check_at = None
        # 转向后只需极短缓冲让镜头位移进入下一帧，不再等 0.12s。
        # 用户 2026-10-27 实测："转镜头的速度也很慢，一顿一顿的"——
        # 每次转向后固定 sleep 0.12 秒 + 每次只发 1 步，连续转向时每步
        # 都要等 120ms，肉眼就是一顿一顿地挪。改成 0.05s。
        for _ in self.loop(time_out=.05, yield_frame=False, raise_if_time_out=False):
            self._patrol_budget()
            if not self._flight.verify():
                raise NavigationError('镜头停稳等待时输入门控拒绝')
            time.sleep(.01)
        # 返回值仅确认本次派发完成，不把模型预测升级为真实航向。
        return True

    def _patrol_camera_yaw_moving(self, camera, decision):
        """Bounded yaw WHILE W is held: camera-mode continuous-W steering.

        单次钳制 ±360（= 24° @15px/度）。用户 2026-10-27 实测反馈：鼠标位移
        1200px 相当于屏宽 62%，光标会被推出窗口边界、转不到位且画面剧震；
        360px 是既有安全上限（flight.camera_yaw 的原始校验值），单次 24°
        配合"多次连续小转"既能转够角度，又不会失控。
        """
        self._patrol_budget()
        dx = max(-360, min(360, int(decision.mouse_dx)))
        if not dx:
            return True
        event = {'event': 'yaw_moving', 'at': time.perf_counter(),
                 'route_id': getattr(self, '_patrol_active_route_id', ''),
                 'heading_before': camera.heading, 'status': 'dispatching',
                 'mouse_dx': dx, 'requested_dx': decision.mouse_dx,
                 'error_deg': decision.error_deg}
        self._first_report['camera_steering']['events'].append(event)
        if not self._flight.camera_yaw_moving(dx, screen_guard=self._patrol_cruise_guard):
            event['status'] = 'unconfirmed'
            return False
        camera.commit(dx)
        event.update(status='dispatched', heading_after=camera.heading,
                     turn_epoch=camera.turn_epoch)
        self._special_motion = None
        self._special_pose_verified = False
        # 注意：**不要**在这里清空小地图定位（_minimap_pose / _minimap_pose_stamp）。
        # 2026-10-27 实机：清空后每次边飞边转都丢掉位置反馈，转向误差只剩"预测"
        # 一条来源，实测 |err| 14°→166° 一路递增，镜头完全转不过来；而且清空
        # 后下一帧也拿不到 trusted 档，"边飞边转"路径自锁，只能退回停车转向，
        # 表现为一顿一顿地缓慢转向。位置反馈是转向的唯一真实来源，必须保留。
        # 只标记"这一帧的定位已过时"，让下一窗口重新定位即可。
        self._minimap_last_check_at = None
        # 短暂缓冲让镜头转动落到画面；W 保持按住，不等待完全稳定。
        time.sleep(.05)
        return True

    def _patrol_try_sprint(self, *, target, estimate, controller, held_seconds,
                           must_reach, trusted, turning=False):
        """在安全直飞段尝试一次 Shift 冲刺；返回是否真的冲了。

        冲刺会带来额外位移，``MotionLearning`` 若把它当成"速度变快"会把
        ``gain`` 学歪，污染后续所有盲飞推算。所以这里只做两件事：

        1. 严格限定时机（直飞 / 非转折 / 非 must_reach / 离航点有余量 /
           定位可信 / CD 已过），见 ``src.map.patrol_sprint``；
        2. 冲刺后把本段位移标记为不可作学习证据——复用既有 ``_patrol_interrupted``
           之外的 ``unverified`` 语义：``learning.observe`` 只接受两批都
           verified 的端到端证据，冲刺段本身不产生 observe 调用，因此
           天然不会进入证据集。这里额外记录到报告，便于事后核对。

        冲刺失败（CD 未到、输入被拒）一律静默返回 False，不影响巡航。
        """
        from src.map.patrol_sprint import (DEFAULT_SPRINT_COOLDOWN,
                                           MAX_SPRINT_SECONDS, should_sprint)
        if not self.config.get("冲刺加速", False):
            return False
        if self._patrol_wasd_b_selected():
            if not self._first_report.get('wasd_b_sprint_deferred'):
                self._first_report['wasd_b_sprint_deferred'] = {
                    'reason': 'speed_envelope_unvalidated', 'configured_enabled': True,
                    'note': 'WASD+A暂不叠加冲刺，避免未建模加速使位置预测窗口失配'}
                self.log_info('固定镜头基准导航 本轮暂停冲刺：加速运动包络尚未验证，保留用户开关设置')
            return False
        with self._flight._lock:
            started = getattr(self._flight, '_direction_started', None)
            actual_held = (max(0., time.monotonic() - started)
                           if getattr(self._flight, '_direction', None) == 'W'
                           and isinstance(started, (int, float)) and not isinstance(started, bool) else 0.)
        # 整批累计时间和计划的下一窗口不能替代当前 W 所有者已实际持键的时长。
        held_seconds = actual_held
        cooldown = float(self.config.get("冲刺冷却(秒)", DEFAULT_SPRINT_COOLDOWN) or
                         DEFAULT_SPRINT_COOLDOWN)
        duration = float(self.config.get("冲刺时长(秒)", 1.0) or 1.0)
        duration = min(MAX_SPRINT_SECONDS, max(0.05, duration))
        try:
            remaining = estimate.distance_to(Point(target['x'], target['y']))
        except Exception:
            return False
        decision = should_sprint(
            enabled=True,
            now=time.monotonic(),
            last_sprint_at=getattr(self._flight, "_sprint_last_at", float("-inf")),
            cooldown=cooldown,
            direction_held=getattr(self._flight, "direction_held", None),
            remaining_meters=remaining / (self._patrol_units or 3.2768),
            must_reach=bool(must_reach),
            held_seconds=held_seconds,
            trusted=bool(trusted),
            turning=bool(turning))
        if not decision.allowed:
            return False
        if not self._flight.sprint(duration, cooldown=cooldown, screen_guard=self._patrol_cruise_guard):
            return False
        # 冲刺额外位移不计入学习证据（observe 只认两端 verified 的端到端段）。
        self._first_report.setdefault("sprints", []).append({
            "at": time.strftime("%H:%M:%S"), "seconds": duration,
            "remaining_m": round(remaining / (self._patrol_units or 3.2768), 1),
            "note": "extra displacement excluded from speed gain learning"})
        self.log_info(f"直飞冲刺 {duration:.1f}s（距航点 "
                      f"{remaining / (self._patrol_units or 3.2768):.0f}m）")
        return True

    def _patrol_wasd_brake(self, reason='route_complete'):
        """WASD 模式航线结束或停键时点按 S 刹车，消除惯性滑行。"""
        if not self.config.get('停键点按S刹车', self.config.get('停键点S刹车', True)):
            return
        brake_sec = float(self.config.get('刹车点按时长(秒)', 0.12))
        try:
            self._flight.release_all()
            self._flight.cardinal_pulse('S', brake_sec, max_wall_seconds=0.5,
                                        screen_guard=self._patrol_cruise_guard)
            self.log_info(f"WASD 模式刹车点按 S ({brake_sec:.2f}s, 原因: {reason})")
        except Exception as exc:
            self.log_info(f"WASD 刹车点按 S 跳过: {exc}")

    def _patrol_direction_hold_segment(self, key, seconds, *, guard=None):
        """A bounded safety window, NOT a pulse or a key-release measurement.

        DirectionMotion is drained by the caller after processing and finally.
        Only fresh lightweight world/airborne checks renew the heartbeat here;
        localization and recognition must stay on the main steering loop.
        陆行传 ground guard：地面行走没有飞行 HUD，不能复用 airborne 门。
        """
        guard = guard or self._patrol_cruise_guard
        if not math.isfinite(seconds) or not 0 < seconds <= 2:
            raise ValueError("方向持键窗口无效")
        started = time.monotonic()
        last_guard = started
        for _ in self.loop(time_out=seconds, yield_frame=False, raise_if_time_out=False):
            if not self._flight.verify() or self._flight.direction_held != key:
                return False
            now = time.monotonic()
            if now-last_guard >= .2:
                if not self._flight.refresh_direction(screen_guard=guard):
                    return False
                last_guard = time.monotonic()
            remaining = seconds - (time.monotonic()-started)
            if remaining <= 0:
                break
            time.sleep(min(.02, remaining))
        return self._flight.verify() and self._flight.direction_held == key

    def _patrol_recover_direction_heartbeat(self, recoveries):
        """Only heartbeat expiry or transient guard jitter permits a bounded, explicitly re-guarded owner."""
        old = self._flight
        recoverable_reasons = (
            '看门狗心跳超时',
            '屏幕门控拒绝（画面未知/加载中/探测过旧）'
        )
        if (old.interruption_reason not in recoverable_reasons or recoveries >= 3
                or getattr(self, '_patrol_interrupted', False) or not game_input_allowed(self)):
            return False
        old.close()
        with old._lock:
            if old._held_keys:
                return False  # Unconfirmed release must never create another owner.
        if not self._patrol_cruise_guard() or not game_input_allowed(self):
            return False
        self._flight = FlightController(self, forward_key=old.forward_key,
            ascend_key=old.ascend_key, descend_key=old.descend_key,
            takeoff_key=old.takeoff_key, takeoff_mode=old.takeoff_mode,
            takeoff_hold_seconds=old.takeoff_hold_seconds,
            sprint_key=old.sprint_key, sprint_cooldown=old.sprint_cooldown,
            dismount_key=old.dismount_key)
        self._flight._sprint_last_at = old._sprint_last_at
        self._first_report.setdefault('heartbeat_recoveries', []).append({
            'at': time.perf_counter(), 'batch_attempt': recoveries+1,
            'reason': old.interruption_reason, 'fresh_airborne_guard': True})
        return True

    def _patrol_stuck_recovery(self, controller, route, estimate):
        """保留本地退让和一次取证重锚；卡住不能隐式触发返航重飞。"""
        if self._patrol_recoveries >= 1:
            self.log_info('stuck again after re-anchor; stopping without automatic teleport', notify=True)
            return 'stuck_final'
        self._patrol_recoveries += 1
        if not hasattr(self, '_patrol_recovery_moves'):
            self._patrol_recovery_moves = 0  # 独立调用（离线单测）未走主循环初始化
        final = Point(route[-1]['x'], route[-1]['y'])
        if (estimate.distance_to(final) <= self._patrol_waypoint_radius(route[-1])
                and not any(float(e.get('altitude_seconds', 0.)) and i not in self._patrol_altitude_done
                            for i, e in enumerate(route))):
            self.log_info(f"stuck within final waypoint arrival radius; counting route complete "
                          f"(recovery event #{self._patrol_recoveries})")
            self._patrol_recoveries = 0
            return 'complete_near_goal'
        self.log_info(f"stuck confirmed: fresh poses and minimap terrain stable for >=5s "
                      f"with >=3s horizontal input; recovery ladder #{self._patrol_recoveries}",
                      notify=True)
        self._flight.release_all()
        # 梯级 1：S 后退（owned pulse，方向键全部已释放）。
        self._patrol_budget()
        pulse = self._flight.cardinal_pulse('S', 0.6, max_wall_seconds=2, cruise_test=True,
            screen_guard=self._patrol_world_guard)
        self._patrol_recovery_moves += 1
        self.log_info(f"stuck recovery 1/3: S back-off 0.6s ({'ok' if pulse else 'rejected'})")
        # 梯级 2：空格爬升短按（hold，非跳跃——飞行高度脱困）。
        self._patrol_budget()
        climbed = self._patrol_recovery_climb(0.5)
        self._patrol_recovery_moves += 1
        self.log_info(f"stuck recovery 2/3: altitude nudge 0.5s ({'ok' if climbed else 'rejected'})")
        if not self._patrol_recovery_guard_probe():
            raise NavigationError("卡住恢复期间巡航移动被中断；不重试")
        self._patrol_budget()
        try:
            anchored, anchor_error = self._patrol_observe("stuck_reanchor")
        except (NavigationError, OSError) as exc:
            self.log_info(f"stuck re-anchor failed ({exc}); stopping without automatic teleport", notify=True)
            return 'stuck_final'
        self._patrol_reanchor = (anchored, anchor_error)
        self._patrol_recovery_moves += 1
        try:
            self._patrol_record(anchored, anchor_error, "stuck_reanchor")
        except Exception as exc:
            self.log_info(f"stuck re-anchor daily-confirm skipped: {exc}")
        self.log_info(f"stuck recovery: re-anchored at ({anchored.position.x:.0f}, {anchored.position.y:.0f}); "
                      "resuming current waypoint", notify=True)
        return 'reanchored'

    def _patrol_recovery_climb(self, seconds):
        """Space climb for recovery; None-hold (offline stub) counts as skipped."""
        hold = getattr(self._flight, 'hold', None)
        if not callable(hold):
            return True  # offline stub without hold: treat as skipped, not failed
        return bool(hold('space', seconds, screen_guard=self._patrol_world_guard))

    def _patrol_recovery_guard_probe(self):
        """Post-recovery world probe; offline tasks without next_frame skip."""
        if not callable(getattr(self, 'next_frame', None)) or self.executor is None \
                or not callable(getattr(self.executor, 'next_frame', None)):
            return True
        return bool(self._patrol_world_guard())

    def _patrol_minimap_reset_localization_state(self, measurement=None, error=0.):
        """Discard pre-anchor frames; map/UI/ascent time grants no XY travel allowance."""
        # 低分稳定区自适应状态（见 _patrol_track_localization_stability）：
        # 大地图锚定是绝对位置证据，重置窗口从锚点重新累计。
        #
        # 2026-10-27 实机修正：这里清空稳定窗导致**镜头模式死循环**——大地图
        # 校准后 stable 立刻变 False，而"允许盲推/允许边飞边转"都以 stable 为
        # 前提，于是每批都卡在"等一个不会来的 trusted 定位"：W 一次没按，
        # 角色只在原地转镜头，反复开关大地图。校准本身是强证据（误差 3.6m），
        # 说明定位是准的，所以**保留稳定窗**，只重置小地图的瞬时状态。
        self._perception_reset('localization_reset')
        provider = getattr(self, '_wasd_b_perception', None)
        if provider is not None:
            provider.reset()
        self._minimap_pose_frame = None
        if measurement is None:
            self._patrol_loc_stability_samples = []
        self._minimap_new_pose = False
        self._minimap_low_streak = 0
        self._minimap_watch_only_streak = 0
        self._minimap_pose = None
        self._minimap_pose_quality = None
        self._minimap_pose_error = 45. * getattr(self, '_patrol_units', 3.2768)
        self._minimap_pose_stamp = None
        self._minimap_last_attempt_stamp = None
        self._minimap_last_check_at = None
        self._minimap_prior = None
        self._minimap_prediction = None
        self._minimap_search_radius = 12. * getattr(self, '_patrol_units', 3.2768)
        self._minimap_next_pulse_check = 0
        self._patrol_last_world_frame = None
        self._patrol_last_world_stamp = None
        if measurement is not None:
            position = (measurement.position.x, measurement.position.y)
            self._minimap_prior = (position, (measurement.captured_at if provider is not None
                                              else time.perf_counter()))
            self._minimap_prediction = position
            self._minimap_search_radius += max(0., float(error))

    def _patrol_record_minimap_estimate(self, before, estimate):
        """Record minimap-strategy progress telemetry without daily confirmation.

        仅小地图模式不写每日已确认记录（45 米确认必须实测大地图位置）；混合
        模式在本批无大地图锚点时同样只记估计轨迹。每条航线只提示一次。
        """
        self._first_report["calibration_strategy"]["minimap_localizations"] = \
            self._minimap_localizations
        if self._patrol_strategy_cfg["strategy"] == CALIBRATION_STRATEGY_MINIMAP_ONLY \
                and not self._minimap_no_confirm_logged:
            self._minimap_no_confirm_logged = True
            self.log_info(self.tr("仅小地图模式不写入每日已确认记录"), notify=True)
        self._patrol_trace(estimate, self._special_pose_error, 'estimated',
                           label=f'minimap:{self._minimap_localizations}',
                           captured_at=time.perf_counter())
        quality = getattr(self, '_minimap_pose_quality', None)
        if quality is not None:
            # Original matcher source/method/score/stamp remain diagnostic;
            # attaching metadata to a predicted trace never verifies that trace.
            self._first_report['trajectory'][-1]['localization_quality'] = quality.to_dict()
        try:
            self._patrol_store.record_estimated_position(self._patrol_map_id,
                (estimate.x, estimate.y), evidence_id=f"{self._wasd_session}:minimap:{self._minimap_localizations}")
        except (OSError, ValueError, TypeError) as exc:
            self.log_info(f"minimap position record deferred: {exc}")

    def _prepare_experiment_resources(self):
        """AA显式开启的本地资源在模型预热、截图和输入之前完整校验。"""
        if self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) != SCHEME_AA:
            return
        try:
            selected = experiment_registry.selection(self.config)
            if selected != getattr(self, '_patrol_experiment_selection', selected):
                raise ValueError('推荐导航模块选项已变更；请停止后重新开始')
            if selected['shell_shadow'] == 'off':
                return
            manifest = self.storage_root / experiment_registry.SHELL_TEMPLATE_RELATIVE
            if not manifest.is_file():
                raise ValueError('缺少本地蛋白壳模板 manifest.json；请先安装已审核资源')
            if not 0 < manifest.stat().st_size <= experiment_registry.SHELL_MANIFEST_MAX_BYTES:
                raise ValueError('蛋白壳模板清单超过预算或为空')
            data = json.loads(manifest.read_text(encoding='utf-8'))
            assets = data.get('assets')
            if not isinstance(assets, dict) or len(assets) > experiment_registry.SHELL_MAX_ASSETS:
                raise ValueError('蛋白壳模板素材清单无效')
            total = 0
            paths = [manifest]
            for record in assets.values():
                name = record.get('path') if isinstance(record, dict) else None
                if (type(name) is not str or not name or ':' in name or '\\' in name
                        or Path(name).is_absolute() or '..' in Path(name).parts):
                    raise ValueError('蛋白壳模板素材路径无效')
                path = manifest.parent / name
                size = path.stat().st_size
                total += size
                if (not path.is_file() or not 0 < size <= experiment_registry.SHELL_MAX_ASSET_BYTES
                        or total > experiment_registry.SHELL_MAX_TOTAL_BYTES):
                    raise ValueError('蛋白壳模板素材超过预算或为空')
                paths.append(path)
            for path in paths:
                current = self.storage_root
                for part in path.relative_to(self.storage_root).parts:
                    current /= part
                    if current.is_symlink() or getattr(current.stat(), 'st_file_attributes', 0) & 0x400:
                        raise ValueError('蛋白壳模板不支持链接或重解析文件')
            from src.perception.icons.baseline import load_template
            template = load_template(manifest)
            if max(template.mask.shape) > 64:
                raise ValueError('蛋白壳模板尺寸超过64px预算')
        except (OSError, KeyError, TypeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else '本地资源缺失或不可读'
            raise NavigationError(f'推荐导航蛋白壳影子启动校验失败：{reason}') from exc

    def _recorded_follow_source(self, follow_request):
        from src.map.input_timeline import ReplayDenied
        try:
            return self._validated_recorded_follow_source(follow_request)
        except ReplayDenied as exc:
            raise NavigationError(str(exc)) from exc

    def _validated_recorded_follow_source(self, follow_request):
        from src.map.patrol_routes import list_routes, validate_route
        from src.tasks.recorded_follow import follow_config_digest, prepare_route, route_digest
        effective = dict(getattr(self, 'default_config', {}) or {})
        effective.update(self.config)
        world = self._registry.get(effective.get('地图'))
        if (world is None or map_identity(world) != follow_request['map_id']
                or follow_config_digest(effective) != follow_request.get('config_fingerprint')
                or getattr(self, '_patrol_recovery_launch', None) is not None
                or '奇波' in str(self.config.get('扫描方式', '航点位巡航'))):
            raise NavigationError('本次跟飞地图或运行条件已变化，请重新检查')
        listing = list_routes(world, self.storage_root / OUTPUT_DIR / 'patrol_routes.json')
        raw = next((r for r in listing['routes'] if r['id'] == follow_request['route_id']), None)
        if raw is None:
            raise NavigationError('本次跟飞路线已删除，请重新选择')
        route = validate_route(raw, world)
        if route_digest(route) != follow_request['route_fingerprint']:
            raise NavigationError('本次跟飞路线已修改，请重新检查')
        return route, prepare_route(route, world, effective)

    def _recorded_follow_handoff(self, follow_request):
        from skibo.gates import game_gate
        from src.interaction.foreground import force_foreground
        from src.map.input_timeline import ReplayDenied
        from src.tasks.recorded_follow import identify_game_window, wait_for_foreground

        self._patrol_no_refocus = True
        guard = getattr(self, '_patrol_recovery_guard', None)
        executor = getattr(self, 'executor', None)
        pause_generation = getattr(self, '_paused_total', None)
        input_channel = getattr(self, '_interaction', None)

        def active():
            return (executor is not None and self.enabled and not self.paused and not executor.paused
                    and not executor.exit_event.is_set() and self.executor is executor
                    and getattr(self, '_interaction', None) is input_channel
                    and getattr(self, '_paused_total', None) == pause_generation
                    and (guard is None or guard()))

        def publish(message):
            self.info_set('跟飞前台交接', message)

        try:
            self._recorded_follow_source(follow_request)
            if not active():
                raise NavigationError('跟飞前台交接已取消或暂停。')
            hwnd = self.validate_patrol_resolution()['hwnd']
            checked = None

            def revalidate():
                nonlocal checked
                checked = self._recorded_follow_source(follow_request)

            pin = wait_for_foreground(hwnd=hwnd, identify=identify_game_window,
                foreground=win32gui.GetForegroundWindow, active=active, publish=publish,
                activate=lambda target: force_foreground(target, single_attempt=True),
                revalidate=revalidate, wait=executor.exit_event.wait)
            self._recorded_follow_window = pin
            route, plan = checked
            if (not active() or not game_gate(hwnd).get('resolution_ok') or not game_input_allowed(self)
                    or (input_channel is not None and getattr(input_channel, 'hwnd', None) != hwnd)
                    or self._capture is not None):
                raise NavigationError('跟飞交接后前台、设备绑定或运行条件已变化；不会抢回焦点。')
        except NavigationError as exc:
            publish(str(exc))
            raise
        except ReplayDenied as exc:
            publish(str(exc))
            raise NavigationError(str(exc)) from exc
        publish('已确认游戏在前台，正在准备跟飞。')
        return route, plan

    def _run_short_patrol(self, full_map=False):
        follow_request = getattr(self, '_recorded_follow_once', None)
        self._recorded_follow_once = None
        follow_route = follow_plan = None
        if follow_request is not None:
            follow_route, follow_plan = self._recorded_follow_handoff(follow_request)
            full_map = True
        shadow = getattr(self, '_aa_shadow_runner', None)
        if shadow is not None and not shadow.finish_shadow():
            raise NavigationError('上一轮 推荐导航影子线程关闭未确认；禁止开始下一轮')
        residue = getattr(self, '_aa_report_runner', None)
        if residue is not None and not residue.finish_reports():
            raise NavigationError('上一轮 推荐导航报告写入/线程关闭未确认；禁止开始下一轮')
        launch = getattr(self, '_patrol_recovery_launch', None)
        retry_route = self.validate_patrol_recovery(launch.candidate) if launch is not None else None
        deferred = list(launch.remaining) if launch is not None else []
        local_failures = []
        policy = launch.policy if launch is not None else policy_for(self.config)
        recovery_safe = False
        if launch is not None:
            self._patrol_no_refocus = True
        timeline_focus_restore = None
        self._patrol_failure_evidence = None
        self._patrol_failure_following = False
        self._patrol_active_route_id = None
        self._patrol_resolution_required = True
        self._patrol_resolution_checked = False
        self._patrol_resolution_failure = None
        self._patrol_control_settings = self._patrol_control_config()
        self._patrol_validate_scheme()
        self._prepare_experiment_resources()
        mask = self.config.get(MINIMAP_MASK_CONFIG_KEY, False)
        if type(mask) is not bool:
            raise NavigationError('小地图图标遮挡掩膜必须是布尔值')
        self._patrol_mask_snapshot = mask
        if (self._patrol_control_settings['mode'] == PATROL_CONTROL_CAMERA
                and self._patrol_strategy_config()['strategy'] == CALIBRATION_STRATEGY_BIGMAP_ONLY):
            raise NavigationError('镜头转向需要小地图反馈；请选择混合或小地图校准')
        self._discoveries = None
        self._special_motion = None
        if hasattr(self, "_patrol_store"):
            del self._patrol_store
        self._patrol_interrupted = False
        self._patrol_segment_id = 0
        self._patrol_run_pulses = 0
        # 段=0.35s 校正步，预算按步数×步长覆盖 wall deadline（3600s 兜底）。
        # 段=0.35s 校正步（连续循环），短程也按步数给足：1200 段×0.35s=420s。
        self._patrol_run_pulse_cap = 24000 if full_map else 1200
        self._patrol_route_pulse_cap = 4000 if full_map else 1200
        self._patrol_watch_done = threading.Event()
        watcher = None
        self._first_out = self.storage_root / "checkpoints" / "short_full_patrol" / uuid4().hex
        self._first_out.mkdir(parents=True, exist_ok=False)
        self._cleanup_old_patrol_debug_files(self._first_out)
        selected_route_cfgs = list(self.config.get("巡航航线", self.config.get("_巡航航线选择", [])) or [])
        self._first_report = report = {"status": "setup", "finalized": False, "finished_at": None,
            "map_id": str(self.config.get('地图') or ''), "observations": [], "pulses": [],
            'navigation_scheme': self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT),
            'scheme_id': scheme_id(self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)),
            'scheme_label': scheme_label(self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)),
            'label_version': SCHEME_LABEL_VERSION,
            'experiments': experiment_registry.snapshot(self.config,
                scheme_id=scheme_id(self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)),
                perception_mode=self.config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING)),
            'minimap_icon_mask': self._patrol_mask_snapshot,
            "special_icon_detection": "DISABLED", "special_discoveries": [], "skipped": [],
            "task_config": {
                "mode": str(self.config.get("运行模式", "全地图巡航")),
                "scan_method": str(self.config.get("扫描方式", "航点位巡航")),
                "selected_routes": selected_route_cfgs,
                'background_requested': self.config.get(BACKGROUND_CONFIG_KEY, False) is True,
                'hud_requested': self.config.get(HUD_CONFIG_KEY, False) is True,
                'control_mode': self._patrol_control_settings['mode'],
            },
            "planned_route": [], "planned_routes": [], "trajectory": [], "route_cursor": 0, "current_target": None,
            "motion_model": "unit-vector cardinal/diagonal, speed prior unverified; not learned from transients",
            "limits": {"points": 5, "seconds": 600, "pulses": self._patrol_run_pulse_cap,
                       "steering_window_seconds": .35, "input_heartbeat_seconds": FlightController.HEARTBEAT_SECONDS,
                       "discovery_radius_m": SCAN_RADIUS_METERS,
                       "waypoint_tolerance_m": WAYPOINT_ARRIVAL_RADIUS_M},
            "note": "Verified endpoint coverage only; estimates never confirm visits. Continuous-control changes are not live-certified."}
        self._patrol_started = time.perf_counter()
        status = "stopped"
        try:
            if self.config.get('失败截图调试', False) is True:
                from src.map.patrol_failure_evidence import PatrolFailureEvidence
                self._patrol_failure_evidence = PatrolFailureEvidence()
            if full_map:
                seconds = float(self.config.get("_全图巡航时长上限(秒)", 3600))
                if not math.isfinite(seconds) or seconds <= 0:
                    raise NavigationError("全图巡航时长上限 must be a positive finite number")
                seconds = min(7200., seconds)
                self._patrol_deadline = self._patrol_started + seconds
                report["limits"] = {"mode": "全地图巡航", "seconds": seconds,
                                    "pulses_per_route": self._patrol_route_pulse_cap,
                                    "pulses_total": self._patrol_run_pulse_cap,
                                    "steering_window_seconds": .35, "input_heartbeat_seconds": FlightController.HEARTBEAT_SECONDS,
                                    "discovery_radius_m": SCAN_RADIUS_METERS,
                                    "waypoint_tolerance_m": WAYPOINT_ARRIVAL_RADIUS_M}
            else:
                self._patrol_deadline = self._patrol_started + 600
            self._patrol_full_map_fallback = False
            self._wasd_session = uuid4().hex
            self._wasd_context = self._wasd_context_now()
            self._cruise_deadline = None
            # 所有窗口聚焦、截图和按键之前先检查私有目录素材，缺失时不切走用户界面。
            # 界面演示（MockRuntime.simulate=True）不触碰游戏，也不要求这些素材。
            if getattr(getattr(self, 'executor', None), 'simulate', False) is not True:
                self.validate_detection_assets()
            self._prepare_perception_trial()
            from src.interaction.background_runtime import install_background
            install_background(self)
            if follow_plan is not None:
                self._first_check_input('跟飞准备')
            if launch is not None:
                report['recovery'] = dict(batch_id=launch.candidate.batch_id, attempt_id=launch.candidate.attempt_id,
                    route_id=launch.candidate.route_id, failed_cursor=launch.candidate.cursor,
                    policy=policy.value, execution='teleport',
                    fallback='near_field_not_verified' if policy == Policy.REJOIN else None,
                    suppressed_altitude_indices=sorted(launch.candidate.suppress_altitude))
                self._patrol_recovery_handoff(launch, report['recovery'])
            self._patrol_preflight_resolution()
            # 开局界面确认（BGI 惯例）：用户可能停在背包/菜单/对话浮层。
            # 非 world 屏先 Esc 清浮层（最多 3 次），再验证稳定 world 才继续。
            # 离线桩任务缺少框架计时属性：这里是尽力而为的便利门禁，
            # 失败不阻断（后续阶段各自的屏幕门禁会兜底）。
            try:
                if follow_plan is None:
                    self._patrol_ensure_world_screen()
                else:
                    self._first_check_input('录制跟飞准备')
            except Exception as exc:
                if follow_plan is not None:
                    raise
                if getattr(self, '_patrol_resolution_failure', None):
                    raise NavigationError(self._patrol_resolution_failure) from exc
                self.log_info(f"start screen confirm skipped: {type(exc).__name__}: {exc}")
            if not full_map:
                for remaining in range(2, 0, -1):
                    self.info_set("WASD", self.tr("录制模式：地面准备、固定镜头并聚焦游戏；倒计时 {秒} 秒").format(秒=remaining))
                    self.sleep(1)
            else:
                self.sleep(0.1)
            self._patrol_budget()
            self._patrol_units = float(self.config.get("米↔单位换算", 3.2768))
            world_map = self._registry.get(self.config.get("地图"))
            if world_map is None:
                raise NavigationError("地图不可用")
            self._patrol_catalog = load_patrol_points(world_map)
            self._patrol_map_id = map_identity(world_map)
            self._patrol_landmark_names = None
            self._patrol_minimap_radius_m = world_map.minimap.radius_m
            from src.image.actual_special_kibo import ActualSpecialKiboDetector
            from src.map.discovery_journal import DiscoveryJournal
            from src.map.special_kibo_sightings import SpecialKiboSightings
            from src.map.boss_sites import boss_sites
            from src.map.daily_patrol import PatrolCatalog, PatrolPoint
            from src.map.fixed_sites import load_fixed_sites, merge_boss_sites
            fixed_catalog = load_fixed_sites(self.storage_root, self._patrol_map_id)
            report['fixed_site_catalog'] = {key: fixed_catalog.get(key)
                for key in ('status', 'reason', 'fingerprint', 'coverage')}
            # Boss 本身也是奇波，有概率刷成特殊奇波：保留全部刷新点，并将大/小 Boss 纳入后台检测与覆盖列表
            # （前端地图仍只显示大 Boss 图标，不额外叠加小蓝点）。
            bosses = merge_boss_sites(boss_sites(self._patrol_map_id, world_map), fixed_catalog)
            boss_patrol_pts = []
            existing_ids = {p.point_id for p in self._patrol_catalog.points}
            for b in bosses:
                bkind = str(b.get('kind') or '')
                if bkind not in ('teleport', 'minor'):
                    continue
                bx, by = b.get('x'), b.get('y')
                if bx is None or by is None:
                    continue
                bname = str(b.get('name') or 'boss')
                pid = f"boss:{bkind}:{bname}:{round(float(bx), 1)}_{round(float(by), 1)}"
                if pid in existing_ids:
                    continue
                existing_ids.add(pid)
                boss_patrol_pts.append(PatrolPoint(
                    pid, (float(bx), float(by)), source_id=bname, category="boss_kibo", z=b.get('z')
                ))
            if boss_patrol_pts:
                self._patrol_catalog = PatrolCatalog(
                    self._patrol_catalog.points + tuple(boss_patrol_pts),
                    self._patrol_catalog.excluded,
                )
            sightings = SpecialKiboSightings(self._first_out / "special_icons",
                map_id=self._patrol_map_id, units_per_meter=self._patrol_units,
                radius_m=self._patrol_minimap_radius_m,
                candidates=list(self._patrol_catalog.points))
            self._discoveries = DiscoveryJournal(
                detector=ActualSpecialKiboDetector(self.storage_root / 'assets/map/special_kibo_core8_source.png'),
                sightings=sightings, egg_path=self._first_out / "eggs.json", boss_sites=bosses,
                fixed_catalog=fixed_catalog,
                map_id=self._patrol_map_id, units_per_meter=self._patrol_units,
                radius_m=self._patrol_minimap_radius_m, report=report, log=self.log_info, ocr=self.ocr,
                discover_m=world_map.minimap.discover_m, max_range_m=world_map.minimap.forget_m,
                show_count=lambda count, path: self.info_set(self.tr("Special icon sightings"), f"{count} | {path}"))
            if not self._diagnostic_images_enabled() and getattr(self._discoveries, "snapshots", None) is not None:
                self._discoveries.snapshots.directory = None
            self._shared_icon_source_context = None
            selected = getattr(self, '_patrol_experiment_selection', None) or {}
            aa = scheme_id(self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)) == 'autopilot_aa'
            icon_variant = selected.get('icon_tracking', 'legacy')
            self._discoveries.configure_shared_icon_tracking(aa and icon_variant != 'legacy', variant=icon_variant)
            binding_variant = selected.get('site_binding', 'legacy')
            self._discoveries.configure_site_binding(aa and binding_variant != 'legacy', variant=binding_variant)
            report['discovery_runtime'] = dict(scheme_id=scheme_id(self.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)),
                icon_tracking=icon_variant if self._discoveries.shared_icon_tracking_enabled else 'legacy',
                site_binding=binding_variant if self._discoveries.site_binding_enabled else 'legacy')
            self._special_pose = None
            self._special_pose_error = 45. * self._patrol_units
            self._special_pose_verified = False
            self._minimap_pose_quality = None
            self._special_motion = None
            report["special_icon_detection"] = "authorized 8x8 BGR layout; bounded yellow occlusion; world minimap only"
            report["special_sightings_file"] = str(sightings.path)
            # 覆盖半径版本隔离：标准 45m 与快扫 78m 独立版本键，避免切换快扫时触发“扫描半径已变更”。
            _eff_scan_r_m = self._effective_scan_radius_m()
            _scan_r_tag = int(round(_eff_scan_r_m))
            self._patrol_store = DailyPatrolStore(self.storage_root / OUTPUT_DIR / "daily_patrol.json",
                radius_units=_eff_scan_r_m * self._patrol_units,
                route_config_version=f"daily-scan{_scan_r_tag}-v3-units-{self._patrol_units:g}")
            watcher = threading.Thread(target=self._patrol_watch_lifecycle, daemon=True)
            watcher.start()
            # Build the ordered work list BEFORE any fallback logic. A non-empty
            # selection means full-map mode even when the store read fails? No:
            # both failures are hard stops; the fallback below only handles an
            # empty store or single-route mode without an edited route.
            multi_routes = []
            edited_route = None
            station_mode = "奇波" in str(self.config.get("扫描方式", "航点位巡航"))
            if retry_route is not None:
                multi_routes = [retry_route]
                report['route_source'] = {'kind': 'recovery', 'route_ids': [retry_route.route_id]}
                report['planned_routes'] = [retry_route.to_dict()]
            elif follow_route is not None:
                multi_routes = [follow_route]
                report['planned_routes'] = [follow_route.to_dict()]
            elif station_mode:
                # 奇波点位巡航（遗留能力对接）：忽略航线库，按地图 JSON 的
                # 奇波停靠站整体规划（plan_cruise：最近邻+2-opt+顺路 TP）。
                pass
            elif full_map:
                multi_routes = self._patrol_selected_routes(world_map)
                report["route_source"] = {"kind": "full_map", "route_ids": [r.route_id for r in multi_routes]}
                report['planned_routes'] = [dict(r.to_dict(), route_id=r.route_id,
                    **({'follow_mode': 'recorded_path'} if r.recorded_path else {}),
                    waypoints=[dict(wp, waypoint_id=wp['id']) for wp in r.to_dict()['waypoints']])
                    for r in multi_routes]
            else:
                from src.map.patrol_routes import load_active_route
                edited_route = load_active_route(world_map, self.storage_root / OUTPUT_DIR / "patrol_routes.json")
            report.update(map_id=self._patrol_map_id, units_per_meter=self._patrol_units,
                          routes_completed=[], skipped_routes=[])
            # 立刻落一份空报告：地图工作台按地图挑“最新记录”，新运行没有 summary.json 前
            # 会一直显示上一轮（如 212）的轨迹、覆盖和大地图绿点（实机 2026-10-30 208 开头）。
            self._patrol_checkpoint("setup")
            pending = self._patrol_store.pending(self._patrol_map_id, self._patrol_catalog.points)
            if station_mode:
                if not ((world_map.scan_grid or {}).get("cruise_stations")):
                    raise NavigationError("奇波点位巡航：地图定义缺少 cruise_stations")
            elif not pending and edited_route is None and not multi_routes:
                status = "today's spawn sites already visited"
                return
            base = self._patrol_load_base_image(world_map)
            if base is None:
                raise NavigationError("地图底图不可用")
            self._bigmap_registrar = BigMapRegistrar(base)
            # 开局自愈：如果当前在地图界面（可能用户先前拖动/滑动过视口），
            # 先按 Esc 退出大地图，确保后续按 M 打开时视角默认居中在角色小箭头。
            self._patrol_ensure_clean_start()
            # 航线模式的起点由 TP 决定，开局定位只是参考；只有自动规划/奇波点位要用它排序。
            origin_required = station_mode or (edited_route is None and not multi_routes)
            origin, error = self._patrol_start_origin(required=origin_required)
            if station_mode:
                stations = [(float(x), float(y))
                            for x, y in (world_map.scan_grid or {}).get("cruise_stations") or []]
                from src.map.planner import plan_cruise
                plan = plan_cruise(
                    stations,
                    teleports=[(tp["x"], tp["y"]) for tp in world_map.teleports],
                    start=(origin.position.x, origin.position.y))
                route = [{"point_id": f"station-{i}", "x": x, "y": y, "name": "",
                          "kind": "waypoint", "must_reach": False, "altitude_seconds": 0}
                         for i, (x, y) in enumerate(plan.waypoints[1:])]
                first = plan.waypoints[1] if len(plan.waypoints) > 1 else None
                teleport = None
                if first is not None:
                    tps = [tp for tp in [*world_map.teleports, *world_map.bosses]
                           if math.dist((tp['x'], tp['y']), first) <= 500*self._patrol_units
                           and segment_allowed((tp['x'], tp['y']), first, world_map)]
                    teleport = min(tps, key=lambda tp: math.dist((tp['x'], tp['y']), first)) if tps else None
                report["route_source"] = {"kind": "kibo_stations", "stations": len(stations)}
                report["planned_route"] = route
                report["current_target"] = route[0] if route else None
                self._patrol_checkpoint("route planned")
                if teleport is None or not route:
                    status = "no safe station TP neighborhood"
                    return
                multi_routes = [{"route_id": "kibo-stations", "name": "奇波点位巡航",
                                 "route": route, "teleport": teleport}]
                self._patrol_full_map_fallback = True
            elif multi_routes:
                if launch is None:
                    report['route_source'] = dict(kind='recorded_follow' if follow_route is not None else 'full_map',
                                                 route_ids=[r.route_id for r in multi_routes])
                report["planned_route"] = [{"route_id": r.route_id, "name": r.name,
                                            "waypoints": len(r.waypoints)} for r in multi_routes]
                self._patrol_checkpoint("routes planned")
            else:
                if edited_route is not None:
                    route, teleport = plan_authored_departure(edited_route, world_map, self._patrol_units)
                    report['planned_routes'] = [dict(edited_route.to_dict(), route_id=edited_route.route_id,
                        **({'follow_mode': 'recorded_path'} if edited_route.recorded_path else {}))]
                    report["route_source"] = {"kind": "edited", "route_id": edited_route.route_id,
                                              "name": edited_route.name}
                else:
                    plan = plan_short_patrol(world_map, pending, max_points=5,
                        max_leg_units=500*self._patrol_units,
                        current_position=(origin.position.x, origin.position.y))
                    teleport = plan.teleport
                    route = [{"point_id": next(p.point_id for p in plan.selected_points if p.position == xy),
                              "x": xy[0], "y": xy[1], "name": "", "kind": "spawn"}
                             for xy in plan.waypoints[1:]]
                    report["route_source"] = {"kind": "bounded_daily", "deferred_ids": list(plan.deferred_ids)}
                report["planned_route"] = route
                report["current_target"] = route[0] if route else None
                self._patrol_checkpoint("route planned")
                if teleport is None or not route:
                    status = "no safe pending TP neighborhood"
                    return
                multi_routes = [{"route_id": report["route_source"].get("route_id", ""), "name": "",
                                 "route": route, "teleport": teleport}]
                if full_map:
                    # Empty stored route set in full-map mode: the fallback runs
                    # once through the same per-route execution path.
                    self._patrol_full_map_fallback = True
            self._patrol_route_total = len(multi_routes)
            last_fix = (origin, error)
            route_index = 0
            route_retries = {}
            smooth_recovery_require_verified_tp = False
            while route_index < len(multi_routes):
                self._clear_patrol_live_plan()
                report['current_target'] = None
                if launch is not None or deferred:
                    self._patrol_no_refocus = True
                    self._patrol_check_retry_input()
                self._patrol_budget()
                planned = multi_routes[route_index]
                self._patrol_retry_suppress = (launch.candidate.suppress_altitude if launch is not None else frozenset())
                self._patrol_retry_action_suppress = (launch.candidate.suppress_actions if launch is not None else frozenset())
                altitude_offset = len(report.get('altitude_actions', ()))
                independent_offset = len(report.get('route_actions', ()))
                use_route_objects = not isinstance(planned, dict)
                authored_route = planned if use_route_objects else edited_route
                self._patrol_recorded_path = bool(authored_route and authored_route.recorded_path)
                track = getattr(authored_route, 'input_track', None)
                macro_track = getattr(authored_route, 'macro_track', None)
                derived_route = (authored_route if follow_plan is None
                                 and getattr(authored_route, 'recorded_edit', None) is not None else None)
                if track is None or derived_route is not None:
                    self._input_track_display = None  # 派生路线由反馈执行器发布当前位置。
                self._patrol_active_route_id = (planned.route_id if use_route_objects
                                                else planned.get("route_id", ""))
                if self._discoveries.shared_icon_tracking_enabled or self._discoveries.site_binding_enabled:
                    self._perception_reset('route_changed')
                    self._shared_icon_source_context = None
                self._patrol_failure_following = False
                if self._patrol_failure_evidence is not None:
                    self._patrol_failure_evidence.reset()
                self.info_set("当前航线", str(self._patrol_active_route_id))
                # 多路线总进度：第 x/共 n 条。前端据此显示"剩余航线 + 预计剩余时间"。
                self.info_set("航线进度", f"{route_index + 1}/{len(multi_routes)}")
                if use_route_objects:
                    patrol_route = planned
                    route, teleport = plan_authored_departure(patrol_route, world_map, self._patrol_units)
                    if teleport is None or not route:
                        raise NavigationError(
                            f"航线 {patrol_route.route_id}：首个航点 500 单位内没有安全 TP；停止")
                    report["current_route"] = {"index": route_index, "route_id": patrol_route.route_id,
                                               "name": patrol_route.name}
                else:
                    route = planned["route"]
                    teleport = planned["teleport"]
                    report["current_route"] = {"index": route_index, "route_id": planned["route_id"],
                                               "name": planned["name"]}
                timeline = None
                if derived_route is not None:
                    from src.map.recorded_route_edit import check_departure_geometry
                    try:
                        geometry = check_departure_geometry(derived_route.to_dict(), units=self._patrol_units)
                    except ValueError as exc:
                        raise NavigationError(str(exc)) from exc
                    report['derived_departure'] = geometry
                    if geometry and geometry['blocked']:
                        raise NavigationError(geometry['reason'])
                if track is not None and derived_route is None:
                    from src.tasks import input_track_replay
                    replay_report = {}
                    report.setdefault('input_track_runs', []).append(replay_report)
                    if follow_plan is None:
                        timeline = input_track_replay.prepare(self, track, route, world_map, replay_report,
                            departure_input=authored_route.departure_input, departure_input_digest=authored_route.departure_input_digest)
                    else:
                        from src.tasks.input_track_display import InputTrackDisplay
                        replay_report.update(mode='recorded_follow', status='preflight', route_id=self._patrol_active_route_id)
                        timeline = follow_plan.timeline
                        self._input_track_display = InputTrackDisplay(self, replay_report)
                        self._input_track_room = (replay_report, follow_plan.room)
                    timeline_focus_restore = getattr(self, '_patrol_no_refocus', False)
                    self._patrol_no_refocus = True
                if follow_plan is not None:
                    # 走廊与 matcher 不需要落点；避免耗时的本机准备吃掉落点证据有效期。
                    self._patrol_ensure_route_corridor(world_map, route)
                    self._patrol_build_minimap_matcher(world_map, timeline.samples, timeline_only=True)
                    self._first_check_input('跟飞传送前')
                if follow_plan is not None:
                    live_points = tuple(dict(x=x, y=y) for x,y in follow_plan.geometry)
                elif derived_route is not None:
                    from src.map.recorded_route_edit import project
                    legs = project(derived_route.to_dict())
                    live_points = ((dict(x=legs[0].start[0], y=legs[0].start[1]),) + tuple(
                        dict(x=leg.end[0], y=leg.end[1], ground_arrival=leg.phase=='ground',
                             recording_gap_before=leg.gap) for leg in legs))
                elif timeline is not None:
                    live_points = tuple(dict(x=p['x'], y=p['y'], ground_arrival=p['phase']=='ground')
                                        for p in timeline.samples)
                else:
                    live_points = tuple({key:p[key] for key in ('x','y','ground_arrival','recording_gap_before') if key in p}
                                        for p in route if not p.get('departure_ref'))
                self._patrol_live_plan = dict(run_id=self._first_out.name, map_id=self._patrol_map_id,
                    route_id=str(self._patrol_active_route_id), name=report['current_route']['name'],
                    waypoints=live_points, coverage_radius_units=self._effective_scan_radius_m()*self._patrol_units)
                self._first_stage(f"TP selection: {teleport.get('name', '')}")
                if launch is not None:
                    self.validate_patrol_recovery(launch.candidate)
                self._patrol_timeline_tp = timeline is not None
                self._patrol_smooth_recovery_strict_tp = bool(smooth_recovery_require_verified_tp)
                prev_origin_before_tp = last_fix[0]
                prev_error_before_tp = last_fix[1]
                tp_started_at = time.perf_counter()
                report.pop('teleport', None)
                try:
                    origin, error = self._patrol_teleport(teleport, last_fix[0], last_fix[1])
                finally:
                    self._patrol_timeline_tp = False
                    self._patrol_smooth_recovery_strict_tp = False
                last_fix = (origin, error)
                self._patrol_last_fix = last_fix
                self._super_diag_capture(
                    "tp_done",
                    cursor=0,
                    pos=origin.position.as_tuple() if hasattr(origin, "position") else None,
                    heading=getattr(self, "_patrol_arrival_heading", None),
                    extra={"tp_name": teleport.get("name", ""), "source": getattr(origin, "source", None)},
                )
                if launch is not None:
                    self.validate_patrol_recovery(launch.candidate)
                    self._patrol_check_retry_input()
                    if not origin.verified and origin.source != 'minimap_tp_arrival':
                        raise NavigationError('恢复传送后未取得实测落点；不开始飞行')
                self._verify_tp_visual_after_smooth_recovery(
                    origin, report, smooth_recovery_require_verified_tp,
                    teleport=teleport, prev_origin=prev_origin_before_tp, units=self._patrol_units,
                    tp_started_at=tp_started_at, prev_error=prev_error_before_tp, cur_error=error)
                smooth_recovery_require_verified_tp = False
                if timeline is not None:
                    self._first_stage('输入轨接手起飞和爬升；不运行航点动作')
                    report['motion_model'] = ('recorded_follow: saved geometry and measured minimap fixes'
                                              if follow_plan is not None else
                                              'input_track_v1: raw intervals and measured minimap fixes')
                else:
                    # 旧执行器沿用原配置上限、起飞和陆行政策。
                    pulse_cfg = float(self.config.get("巡航测试按键时长(秒)", 1.5))
                    pulse_used = min(2.0, max(.05, pulse_cfg))
                    if pulse_used != pulse_cfg:
                        report.setdefault('config_adjustments', []).append({
                            'key': '巡航测试按键时长(秒)', 'configured': pulse_cfg, 'used': pulse_used,
                            'reason': 'controller hard cap is 2s; clamped for full-map patrol'})
                        self.log_info(f"巡航测试按键时长(秒)={pulse_cfg} 超过 2 秒硬上限，"
                                      f"本次钳制为 {pulse_used}", notify=True)
                    used_speed = self._patrol_start_speed(report)
                    controller = CruiseTestController(units=self._patrol_units,
                        speed_input=used_speed, pulse_seconds=pulse_used, speed_gain=self._speed_gain(report),
                        boundary=world_map.boundary, holes=world_map.holes)
                    controller.heading = self._patrol_arrival_heading
                    self._patrol_controller = controller
                    self._patrol_current_speed = controller.speed
                    if controller.heading is None:
                        raise NavigationError("需要实测或缓存的 TP 落地朝向；已禁用移动探测")
                    learning = MotionLearning(speed=controller.speed, context=self._wasd_context,
                                              session_id=self._wasd_session)
                    report['estimation_errors'] = []
                    report['motion_model'] = 'TP-aligned arrow W; normalized axes; measured speed gain prior; provisional startup ramp; run-local bounded gain on top'
                    report['camera_W_heading_deg'] = controller.heading
                    arrival_kind = "verified" if origin.verified else "cached"
                    ground_start = len(route) > 1 and bool(route[1].get('ground_arrival'))
                    if macro_track is not None:
                        self._first_stage('按键宏路线接手全部按键与鼠标操作；不自动起飞')
                    elif derived_route is not None:
                        self._first_stage('派生录制由反馈执行器接手起飞和升降')
                    elif route[0].get('_actions_version') == 1:
                        self._first_stage('本路线由独立动作负责起飞和落地')
                    elif ground_start:
                        self._first_stage(f'{arrival_kind} TP arrival; ground leg first, takeoff deferred')
                        self.log_info('route starts with a ground leg (陆行); takeoff deferred '
                                      'until the walk completes', notify=True)
                    else:
                        self._first_stage(f"{arrival_kind} TP arrival; takeoff, then route departure altitude")
                        self._patrol_takeoff(STATION_PLAN_ASCENT_SECONDS if station_mode else 0., departure=True)
                        self._patrol_record(origin, error, f"{arrival_kind}_preascent_origin")
                # 校准策略：每条航线按本航线航点重建小地图匹配器并重置连击状态。
                self._patrol_minimap_reset()
                self._patrol_minimap_reset_localization_state(origin, error)
                # 飞前兜底：走廊图缺失/底图更新/航线改动时现场重裁（只落盘，
                # 不改 matcher 输入——见 _patrol_ensure_route_corridor）。
                if follow_plan is None:
                    self._patrol_ensure_route_corridor(world_map, route)
                    if timeline is None:
                        self._patrol_build_minimap_matcher(world_map, route)
                    else:
                        self._patrol_build_minimap_matcher(world_map, timeline.samples, timeline_only=True)
                self._patrol_failure_following = True
                failure = None
                try:
                    if self._patrol_active_route_id and not getattr(self, '_ui_readonly', False):
                        from skibo.ui_preferences import PreferencesError, mark_route_started
                        try:
                            mark_route_started(self.storage_root, self._patrol_map_id,
                                               str(self._patrol_active_route_id), self._first_out.name)
                        except (OSError, PreferencesError) as exc:
                            self.log_info(f'最近执行线路偏好未保存：{exc}')
                    if macro_track is not None:
                        from src.autopilot.macro_runner import run_macro_route
                        self._patrol_gather_done = set()
                        self._patrol_farm_done = set()
                        result = run_macro_route(self, route, macro_track, report)
                    elif derived_route is not None:
                        from src.autopilot.recorded_feedback_runner import follow_recorded_feedback
                        report['motion_model'] = 'recorded_feedback_v1: ordered geometry and air input seconds'
                        self._patrol_altitude_done = set()
                        self._patrol_action_done, self._patrol_action_unknown = set(), set()
                        self._patrol_strategy_cfg = self._patrol_strategy_config()
                        result = follow_recorded_feedback(self, controller, learning, derived_route,
                            origin, error, start_counter=self._patrol_run_pulses)
                    elif timeline is not None:
                        if follow_plan is None:
                            result = input_track_replay.run(self, timeline, origin, error, base, replay_report)
                        else:
                            from functools import partial
                            from src.tasks.recorded_follow import follow
                            report['motion_model'] = 'recorded_follow: ordered measured progress; no raw mouse'
                            result = input_track_replay.run(self, timeline, origin, error, base, replay_report,
                                follower=partial(follow, follow_plan))
                        report['run_passed'] = result['passed']
                    else:
                        route_err = None
                        smooth_exc = None
                        try:
                            result = self._patrol_follow_route(controller, learning, route, origin, error,
                                                               start_counter=self._patrol_run_pulses)
                            if result.get('status') != 'complete':
                                route_err = str(result.get('status') or '未完成')
                        except SmoothAltitudeInterrupted as sm_exc:
                            smooth_exc = sm_exc
                            route_err = str(sm_exc)
                            result = None
                        except RouteExecutionFailure:
                            raise
                        except NavigationError as nav_exc:
                            route_err = str(nav_exc)
                            result = None
                        if smooth_exc is not None:
                            action = self._classify_smooth_altitude_batch_action(
                                smooth_exc, launch=launch, retries_used=route_retries.get(route_index, 0))
                            if action == 'pause':
                                raise smooth_exc
                            sm_reason = getattr(smooth_exc, 'reason', None) or ''
                            sm_dispatched = bool(getattr(smooth_exc, 'dispatched', True))
                            rid = str(self._patrol_active_route_id or route_index)
                            route_name = (planned.name if use_route_objects else planned.get('name', ''))
                            if action == 'retry':
                                route_retries[route_index] = route_retries.get(route_index, 0) + 1
                                smooth_recovery_require_verified_tp = True
                                self.log_info(
                                    f'航线 {rid} 移动升降未派发且遇瞬时失读（{sm_reason}），已确认全松键，重新传送并核验落地后重试（1/1）',
                                    notify=True,
                                )
                                self._patrol_checkpoint(f'route {route_index} smooth retry 1: {route_err}')
                                continue
                            failed_row = {
                                'route_id': rid, 'name': route_name,
                                'status': route_err, 'reason': sm_reason,
                                'dispatched': sm_dispatched, 'release_confirmed': True,
                                'pulses': self._patrol_run_pulses,
                                'waypoints': len(route), 'passed': list(report.get('run_passed') or []),
                            }
                            report.setdefault('routes_failed', []).append(failed_row)
                            report.setdefault('skipped_routes', []).append(
                                {'route_id': rid, 'name': route_name, 'reason': route_err})
                            if route_index + 1 < len(multi_routes):
                                smooth_recovery_require_verified_tp = True
                                self.log_info(
                                    f'航线 {rid} 平滑升降安全中止（{sm_reason or route_err}），已确认全松键，跳过本条继续下一条航线',
                                    notify=True,
                                )
                                self._patrol_checkpoint(f'route {route_index} smooth skipped: {route_err}')
                                route_index += 1
                                continue
                            self.log_info(
                                f'末条航线 {rid} 平滑升降安全中止（{sm_reason or route_err}），已确认全松键并记录未完成',
                                notify=True,
                            )
                            self._patrol_checkpoint(f'route {route_index} final smooth skipped: {route_err}')
                            route_index += 1
                            continue
                        if route_err is not None:
                            auto_rep = report.get('autopilot') if isinstance(report.get('autopilot'), dict) else {}
                            runner_dirty = (
                                auto_rep.get('pipeline_stopped') is False
                                or auto_rep.get('world_range_stopped') is False
                                or bool(auto_rep.get('exit_release_error'))
                                or getattr(self, '_aa_shadow_runner', None) is not None
                                or getattr(self, '_aa_report_runner', None) is not None
                                or getattr(self, '_camera_navigation_active', False)
                            )
                            fatal = (launch is not None
                                     or runner_dirty
                                     or getattr(self, '_patrol_interrupted', False)
                                     or bool(self._flight.interruption_reason)
                                     or not game_input_allowed(self)
                                     or any(k in route_err for k in ('焦点/输入门控拒绝', '预算用尽', '任务已停止', '分辨率', '首点没有入段', '航线为空', '缺少本航线的小地图走廊')))
                            if not fatal:
                                self._flight.release_all()
                                self._special_motion = None
                                self._special_flush()
                                try:
                                    self._first_failure_close_map()
                                    self._patrol_ensure_world_screen()
                                except Exception:
                                    pass
                                rid = str(self._patrol_active_route_id or route_index)
                                action_ambiguous = self._route_attempt_has_dispatched_or_unknown_actions(
                                    report, altitude_offset, independent_offset)
                                if not action_ambiguous and route_retries.get(route_index, 0) < 1:
                                    route_retries[route_index] = route_retries.get(route_index, 0) + 1
                                    self.log_info(f"航线 {rid} 飞行异常（{route_err}），自动重新传送起点重试（1/1）", notify=True)
                                    self._patrol_checkpoint(f"route {route_index} retry 1: {route_err}")
                                    continue
                                if action_ambiguous:
                                    raise NavigationError(f"航线 {rid} 存在已派发或结果不明的动作，禁止自动重传：{route_err}")
                                if route_index + 1 < len(multi_routes):
                                    route_name = (planned.name if use_route_objects else planned.get("name", ""))
                                    failed_row = {"route_id": rid, "name": route_name,
                                                  "status": route_err, "pulses": self._patrol_run_pulses,
                                                  "waypoints": len(route), "passed": list(report.get('run_passed') or [])}
                                    report.setdefault('routes_failed', []).append(failed_row)
                                    report.setdefault('skipped_routes', []).append(
                                        {"route_id": rid, "name": route_name, "reason": route_err})
                                    self.log_info(f"航线 {rid} 重试仍未完成（{route_err}），已跳过并继续下一条航线", notify=True)
                                    self._patrol_checkpoint(f"route {route_index} skipped after retry: {route_err}")
                                    route_index += 1
                                    continue
                            if result is None:
                                raise NavigationError(route_err)
                except RouteExecutionFailure as exc:
                    if (not use_route_objects or not exc.cleanup_confirmed()
                            or getattr(self, '_aa_shadow_runner', None) is not None
                            or getattr(self, '_aa_report_runner', None) is not None):
                        raise
                    self._patrol_check_retry_input()
                    failure = exc
                    # 只归档本次执行器关停后已公开的逐点记录。恢复白名单不是历史清单。
                    published = report.get('run_passed') if report.get('autopilot') is exc.report else None
                    result = dict(status=str(exc), pulses=exc.pulses, waypoints=len(route),
                                  passed=[dict(row) for row in published if isinstance(row, dict)]
                                  if isinstance(published, list) else [])
                if result['status'] != 'complete':
                    self._patrol_freeze_failure(result['status'])
                control = getattr(self, '_patrol_control_settings', None) or self._patrol_control_config()
                if timeline is None and control.get('mode') != PATROL_CONTROL_CAMERA:
                    self._patrol_wasd_brake('route_exit')
                self._flight.release_all()
                self._patrol_write_failure()
                self._special_motion = None
                self._special_flush()
                last_fix = getattr(self, '_patrol_last_fix', last_fix)
                completed = {"route_id": self._patrol_active_route_id,
                             "name": (planned.name if use_route_objects else planned.get("name", "")),
                             "status": result['status'], "pulses": result['pulses'],
                             "waypoints": result['waypoints'],
                             "passed": result['passed']}
                if result['status'] == 'complete':
                    report['routes_completed'].append(completed)
                else:
                    report.setdefault('routes_failed', []).append(completed)
                self._patrol_checkpoint(f"route {route_index} done: {result['status']}")
                if result['status'] != 'complete':
                    status = result['status']
                    if failure is None:
                        return  # Unknown errors, budgets and input faults never dispatch another route.
                    if launch is not None:
                        report['recovery']['outcome'] = 'attempt_exhausted'
                        recovery_safe = True  # Preserve other deferred items, never requeue this attempt.
                        return
                    candidate = Candidate.create(batch_id=self._first_out.name, attempt_id=uuid4().hex,
                        world=world_map, units=self._patrol_units, route=planned, failure=failure,
                        records=[*report.get('altitude_actions', ())[altitude_offset:],
                                 *report.get('route_actions', ())[independent_offset:]])
                    local_failures.append(candidate)
                    deferred.append(candidate)
                    if policy != Policy.DEFER:
                        recovery_safe = True
                        return
                    self._patrol_no_refocus = True
                    self.log_info(f'航线 {candidate.route_id} 未完成；延后到本批任务之后处理', notify=True)
                if route_index + 1 < len(multi_routes):
                    self._first_stage('本航线已结束；松键后准备下一条')
                if timeline_focus_restore is not None:
                    self._patrol_no_refocus = timeline_focus_restore
                    timeline_focus_restore = None
                route_index += 1
            recovery_safe = True
            if local_failures:
                status = 'configured route batch finished with deferred failures'
            elif report.get('routes_failed') or report.get('skipped_routes'):
                status = 'configured route batch finished with skipped routes'
            elif launch is not None:
                report['recovery']['outcome'] = 'complete'
                status = 'recovered route complete'
            else:
                status = ('full map configured routes complete' if full_map and not self._patrol_full_map_fallback
                          else 'bounded ordered route complete')
        except Exception as exc:
            status = f"{type(exc).__name__}: {exc}"
            self._patrol_freeze_failure(status)
            raise
        finally:
            if (not status.endswith('complete') and status not in (
                    "today's spawn sites already visited", 'configured route batch finished with deferred failures')
                    and not (report.get('routes_failed') and report['routes_failed'][-1]['status'] == status)):
                self._patrol_freeze_failure(status)
            try:
                self._position_verified = False
                self._flight.release_all()
                self._patrol_write_failure()
                self._patrol_watch_done.set()
                if watcher is not None:
                    watcher.join(timeout=.5)
                self._patrol_deadline = None
                self._special_motion = None
                self._special_flush()
                self._patrol_save_stop_frame(status)
                if self._patrol_resolution_checked and not self._patrol_resolution_failure:
                    self._first_failure_close_map()
                    # 收尾界面确认失败不能阻止结束标记落盘。
                    try:
                        self._patrol_ensure_world_screen()
                    except Exception as exc:
                        self.log_info(f"end-of-run screen confirm skipped: {exc}")
            except Exception as exc:
                report['cleanup_error'] = f'{type(exc).__name__}: {exc}'
                if status.endswith('complete') or status == "today's spawn sites already visited":
                    status = f'{type(exc).__name__}: {exc}'
                self._patrol_freeze_failure(status)
                self._patrol_write_failure()
                raise
            finally:
                trial_snapshot = getattr(self, '_perception_run_snapshot', None)
                trial_cleanup = ((isinstance(trial_snapshot, dict)
                                  and trial_snapshot.get('mode') != PERCEPTION_EXISTING)
                                 or getattr(self, '_perception_trial', None) is not None
                                 or getattr(self, '_perception_initialization_residue', None) is not None)
                if trial_cleanup:
                    failure = self._finish_perception_trial_resources()
                    if failure is not None and (status.endswith('complete')
                            or status == "today's spawn sites already visited"):
                        status = f'{type(failure).__name__}: {failure}'
                else:
                    self._patrol_close_wasd_b()
                    if not self._close_perception_trial():
                        report['perception_cleanup_error'] = '发现识别工作器尚未退出'
                        if status.endswith('complete'):
                            status = 'NavigationError: 发现识别工作器关闭未确认'
                    self._patrol_flush_heading_reader(close=True)
                    from src.interaction.background_runtime import close_background
                    background = getattr(self, '_background_interaction', None)
                    flight_released = background is None or self._flight.close() is not False
                    if not flight_released or not close_background(self):
                        report['cleanup_error'] = '后台输入或截图释放未确认'
                        status = 'NavigationError: 后台输入或截图释放未确认'
                aa = getattr(self, '_aa_report_runner', None)
                aa_ready = True
                if aa is not None:
                    try:
                        aa_ready = aa.finish_reports()
                    except Exception as exc:
                        aa_ready = False
                        report['aa_report_cleanup_error'] = f'{type(exc).__name__}: {exc}'[:300]
                if aa_ready:
                    report.update(finalized=True, finished_at=datetime.now(timezone.utc).isoformat())
                    try:
                        self._patrol_checkpoint(status, force=True)
                    finally:
                        self._patrol_failure_evidence = None
                    try:
                        from src.map.egg_vanish import evaluate_patrol_egg_vanish
                        from viewer.data import ViewerData
                        verified_pts = []
                        for item in report.get('trajectory') or ():
                            if isinstance(item, dict):
                                src_kind = str(item.get('source') or item.get('kind') or '')
                                if 'blind' in src_kind or 'estimated' in src_kind:
                                    continue
                                px, py = item.get('x'), item.get('y')
                                if isinstance(px, (int, float)) and isinstance(py, (int, float)):
                                    verified_pts.append((float(px), float(py)))
                        for obs in report.get('observations') or ():
                            if isinstance(obs, dict) and obs.get('verified', True):
                                pos = obs.get('position') or (obs.get('x'), obs.get('y'))
                                if isinstance(pos, (list, tuple)) and len(pos) == 2 and all(isinstance(v, (int, float)) for v in pos):
                                    verified_pts.append((float(pos[0]), float(pos[1])))
                        if len(verified_pts) >= 3 and getattr(self, '_patrol_map_id', None):
                            det_eggs = []
                            current_run_id = str(report.get('run_id') or '')
                            run_started = report.get('started_at')
                            for rec in getattr(getattr(self, '_discoveries', None), 'eggs', ()) or ():
                                if isinstance(rec, dict):
                                    for est in (
                                        rec.get('world_estimate'),
                                        rec.get('position'),
                                        (rec.get('fixed_site_binding') or {}).get('position'),
                                        (rec.get('fixed_site_association') or {}).get('position'),
                                    ):
                                        if isinstance(est, (list, tuple)) and len(est) == 2 and all(isinstance(v, (int, float)) for v in est):
                                            det_eggs.append((float(est[0]), float(est[1])))
                            raw_known = ViewerData(self.storage_root).all_eggs(self._patrol_map_id).get('groups') or []
                            # 本趟巡航刚刚观测到的蛋绝不能被同一趟结算误标为“已消失”
                            known = []
                            for g in raw_known:
                                if current_run_id and (
                                    str(g.get('run_id') or '') == current_run_id
                                    or any(str(m.get('run_id') or '') == current_run_id for m in (g.get('members') or ()))
                                ):
                                    continue
                                if isinstance(run_started, (int, float)) and isinstance(g.get('last_seen'), (int, float)):
                                    if float(g['last_seen']) >= float(run_started):
                                        continue
                                known.append(g)
                            vanished_n = evaluate_patrol_egg_vanish(
                                self.storage_root, self._patrol_map_id,
                                float(getattr(self, '_patrol_units', 3.2768) or 3.2768),
                                verified_pts, det_eggs, known,
                            )
                            if vanished_n:
                                self.log_info(f"Marked {vanished_n} egg(s) as vanished (absent within 40m)")
                    except Exception as exc:
                        self.log_info(f"egg vanish settlement skipped: {exc}")
                else:
                    # 原导航异常优先；writer 保句柄与失败批次，禁止最终 summary 抢写。
                    report.update(finalized=False, status=status,
                        aa_report_cleanup_error='推荐导航尾段或写入屏障未确认，最终报告暂未写盘')
                    self._patrol_failure_evidence = None
                # 仅在首次游戏操作之前的窗口交接失败保留候选，并换新令牌，旧 HTTP 请求不能重放。
                handoff_only = launch is not None and report.get('recovery', {}).get('handoff') == 'focus_unavailable'
                if handoff_only:
                    from dataclasses import replace
                    deferred.insert(0, replace(launch.candidate, token=uuid4().hex))
                if ((recovery_safe or handoff_only) and deferred and aa_ready and not any(report.get(key) for key in (
                        'cleanup_error', 'perception_cleanup_error', 'aa_report_cleanup_error'))
                        and (watcher is None or not watcher.is_alive())
                        and not getattr(self, '_patrol_interrupted', False)
                        and (handoff_only or game_input_allowed(self))
                        and not self._flight.interruption_reason):
                    self._patrol_recovery_candidates = tuple(deferred)
                if timeline_focus_restore is not None:
                    self._patrol_no_refocus = timeline_focus_restore
                self.log_info(f"Short full patrol STOP: {status}; {self._first_out}", notify=True)

    def _wasd_context_now(self):
        return Context(str(self.config.get("地图")),
                       str(self.config.get("固定镜头标识", "manual-fixed-camera")),
                       f"{self.config.get('坐骑与移动状态', 'manual-flight-no-sprint')}:{self.config.get('飞行速度(单位)', 894)}:{self.config.get('米↔单位换算', 3.2768)}",
                       self._wasd_session)

    def _classify_screen(self, frame, *, force=False):
        """完整界面判定（左上角 OCR 权威 + 像素快速路径 + 双层缓存）。

        OCR 调用是 22ms 级的，逐帧循环与输入 guard 承受不起，所以默认走
        0.2s 时窗缓存；只有"必须此刻确认"的决策点（开图确认、传送前、
        起飞前）才传 ``force=True``。
        """
        counter = getattr(self, "_screen", None)
        if counter is None:
            counter = self._screen = ScreenClassifier()
        return counter.classify(frame, self._ocr_boxes, force=force)

    def _ocr_boxes(self, image):
        """把 OCR 引擎包装成 ``f(image) -> [Box]``；无引擎时返回空。"""
        engine = getattr(self, "ocr_engine", None)
        if engine is None:
            return []
        try:
            return engine.ocr(image, box=None)
        except Exception:
            return []

    def _diagnostic_screen(self, frame, *, force=False):
        """界面判定：bigmap / world / unknown。

        2026-10 重构：权威判据从"右侧栏三点取色"改为**左上角 OCR**。

        旧实现只看 ``fast_bigmap`` 的三个固定单像素；游戏 UI 改版后侧栏出现
        一个 65x70 金色高亮图标正好压住第三个采样点，命中率从 100% 跌到
        1.75%（实机连续 400 帧实测），201 航线开局定位 8.9s 即整段中止。

        现在：
        * 左上角读到 ``冒险地图`` / ``世界地图`` -> bigmap（并带出地图层级与地名）
        * 都没有                                  -> world
        * ``fast_bigmap`` 仍然保留，作为**正向快速路径**：命中即确认大图，
          省掉 22ms OCR。它只用于确认，永不用于否定——这是本次事故的教训。

        实测回归：83 个历史帧 82 正确，唯一失败是纯黑过渡帧（均值 1.4/255）。
        读作 ``冒险地图`` 的置信度恒为 0.999~1.0；世界帧左上角只有 ``Esc``。
        """
        if (frame is None or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3):
            return "unknown"
        return "bigmap" if self._classify_screen(frame, force=force).is_bigmap else "world"

    def _screen_map_level(self, frame, *, force=False):
        """返回 ``adventure_map`` / ``world_map`` / ``None``（含像素快速路径兜底）。

        像素签名只说明"在大地图"，说不出是哪一层；这种情况下返回 None，
        由调用方再做一次 ``force=True`` 的 OCR 确认。
        """
        state = self._classify_screen(frame, force=force)
        if state.map_level:
            return state.map_level
        if state.source == "pixel" and force:
            return None
        return None


    # ── 准备 ──────────────────────────────────────────────────

    # ── 状态机 ────────────────────────────────────────────────

    # ── 大地图定位与传送 ──────────────────────────────────────

    def _screen_from_frame(self, frame):
        # 界面判定（2026-10 重构）：bigmap 用可靠的三色/采样签名；非大地图
        # 一律按 world。旧世界单点探针依赖左上角任务追踪 UI 恒白，游戏刚
        # 启动/无任务追踪即全瞎（实机 d617f2b6、c0e62e48 两轮开局报废）。
        # 误判 world 的操作由下游强验证兜底：开图看 bigmap 签名、传送面板
        # 走 OCR 验证、小地图匹配看分数——错误的 world 假设不会执行危险动作。
        return self._diagnostic_screen(frame)

    def _transition_map(self, target, source, key, timeout):
        """开/关大地图：按键后在目标屏**连续稳定 3 帧**即确认（替代旧固定
        2 秒钟表等待）。开图动画约 0.3-0.5s，连续 3 帧（next_frame 逐帧抓取，
        每帧都是新画面）已足够过滤动画中间帧与探针抖动；此前无条件等满
        2.0s 是开图耗时十几秒的主要构成之一。耗时写入日志便于核对。"""
        self._perception_reset('map_transition')
        self._invalidate_motion()
        started = time.perf_counter()
        stable, previous, sent = 0, None, False
        for frame in self.loop(time_out=timeout, raise_if_time_out=False):
            if not game_input_allowed(self):
                return False
            screen = self._screen_from_frame(frame)
            stable = stable + 1 if screen == previous else 1
            previous = screen
            if screen == target and stable >= 3:
                self.log_info(f"map transition to {target} confirmed in "
                              f"{time.perf_counter()-started:.2f}s")
                return True
            if screen == source and stable >= 2 and not sent:
                if not self._flight.hold(key, 0.05):
                    return False
                sent = True
                stable, previous = 0, None  # 按键后动画开始，重新计稳定帧
        return False

    def _is_esc_menu_open(self, frame) -> bool:
        """通过右上角关闭按钮 X 模板检测是否误开了大世界 Esc 功能菜单。"""
        if frame is None or getattr(frame, 'ndim', 0) != 3:
            return False
        tmpl = getattr(self, '_esc_menu_x_tmpl', None)
        if tmpl is None:
            p = Path(__file__).resolve().parents[3] / 'assets' / 'images' / 'esc_menu_close_x.png'
            if p.is_file():
                tmpl = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            self._esc_menu_x_tmpl = tmpl if tmpl is not None else False
        if tmpl is False or tmpl is None:
            return False
        h, w = frame.shape[:2]
        if h < 160 or w < 300:
            return False
        sx, sy = w / 1920.0, h / 1080.0
        x0, y0 = int(round(1740 * sx)), 0
        x1, y1 = w, int(round(150 * sy))
        roi = frame[y0:y1, x0:x1]
        t_img = tmpl
        if abs(sx - 1.0) > 0.02 or abs(sy - 1.0) > 0.02:
            tw = max(8, int(round(tmpl.shape[1] * sx)))
            th = max(8, int(round(tmpl.shape[0] * sy)))
            t_img = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
        if roi.shape[0] < t_img.shape[0] or roi.shape[1] < t_img.shape[1]:
            return False
        res = cv2.matchTemplate(roi, t_img, cv2.TM_CCOEFF_NORMED)
        return float(res.max()) >= 0.78

    def _open_bigmap(self):
        return self._transition_map("bigmap", "world", "m", 15.0)


    def _publish_hud(self, frame, *, airborne=True, captured_at=None, frame_id=None, steady_cruise=None):
        """把速度/饱食度发布到 UI 与报告。

        两者采样周期不同：饱食度纯像素（0.07ms）按 0.5s，速度 OCR（19~34ms）
        按 10s。任何异常都只记录，绝不影响巡航主链。
        """
        from src.image.flight_hud import FlightHudMonitor, satiety_hint
        monitor = getattr(self, "_hud_monitor", None)
        if monitor is None:
            monitor = self._hud_monitor = FlightHudMonitor(
                self._ocr_boxes,
                satiety_interval=float(self.config.get("饱食度采样间隔(秒)", 0.5) or 0.5),
                speed_interval=float(self.config.get("速度采样间隔(秒)", 10) or 10))
        sample = monitor.poll(frame, airborne=airborne, captured_at=captured_at)
        if sample is None:
            return None
        for err in sample.errors:
            self.log_info(f"flight HUD monitor skipped: {err}")

        state = monitor.satiety
        self.info_set("饱食度", satiety_hint(state))
        if state is not None:
            self.info_set("饱食度档位", state.level)
            if state.speed_ratio is not None:
                self.info_set("饱食度速度倍率", f"{state.speed_ratio:.0%}")
                self._patrol_satiety_speed_ratio = max(0.5, min(1.0, float(state.speed_ratio)))
                for _r_attr in ('_aa_report_runner', '_patrol_active_runner'):
                    _runner = getattr(self, _r_attr, None)
                    if _runner is not None and hasattr(_runner, 'apply_satiety_speed_ratio'):
                        _runner.apply_satiety_speed_ratio(self._patrol_satiety_speed_ratio)
            if state.level in ("yellow", "red"):
                if getattr(self, "_satiety_last_warned", None) != state.level:
                    self._satiety_last_warned = state.level
                    self.log_info(f"{satiety_hint(state)}；实际飞行速度会下降，"
                                  "里程推算偏差随之增大", notify=True)
            elif state.level == "green":
                self._satiety_last_warned = None

        if sample.speed is not None:
            self.info_set("面板速度", f"{sample.speed}（面板值）")
            # 面板是标称值，不是地图u/s，不能除以地图单位系数冒充m/s。
            # 仅镜头适配器利用本次基线比例；WASD里程模型仍走原学习路径。
            self._first_report.setdefault("hud_samples", []).append(
                {"speed": sample.speed, "raw": sample.speed_raw,
                 "satiety": state.level if state else None,
                 "captured_at": sample.speed_captured_at,
                 "sampled_at_monotonic": sample.speed_stamp})
            # 面板速度变化（换坐骑 / 饱食度掉档降速）→ 只记录与核对，
            # WASD里程模型仍由 learning.speed * learning.gain 决定；
            # 镜头模式在独立适配器消费本次新鲜比例，不在这里改控制器。
            self._note_measured_speed(
                sample.speed,
                captured_at=sample.speed_captured_at if sample.speed_captured_at is not None else captured_at,
                frame_id=frame_id,
                airborne=airborne,
                steady_cruise=steady_cruise,
                satiety_level=(state.level if state is not None else None),
            )
        return sample

    def _patrol_detect_map_screen(self, frame):
        """检测当前大地图层级：'adventure_map' / 'world_map' / None（不在大地图）。

        权威判据是左上角 OCR。右下角"世界地图"按钮只作为**冒险地图的佐证**，
        且仅在左上角没有结论时才用——原来把它当无条件兜底，会在世界画面上
        把右下角聊天/任务文本里偶然出现的"世界"误判成"身在大地图"。
        """
        if frame is None or frame.shape[:2] != (1080, 1920):
            return None
        level = self._screen_map_level(frame, force=True)
        if level:
            return level
        # 左上角没结论：只有右下角明确出现"世界地图"（整词）才认作冒险地图。
        for text, _conf in read_texts(self._ocr_boxes, frame, BOTTOM_RIGHT):
            if "世界地图" in text:
                return ADVENTURE_MAP
        return None

    def _patrol_target_map_name(self):
        """当前航线需要的大地图-冒险地图名称（如"弗利斯城邦"）。"""
        key = getattr(self, "_patrol_map_id", "") or self.config.get("地图")
        if key not in MAP_NAME_TO_ADVENTURE_MAP:
            raise NavigationError(f'未知目标冒险地图：{key}；不切图')
        return MAP_NAME_TO_ADVENTURE_MAP[key]

    def _patrol_load_adventure_landmarks(self):
        """仅在标题未读时读取两图的现有点位目录，每轮巡航最多一次。"""
        names = getattr(self, '_patrol_landmark_names', None)
        if names is None:
            try:
                rows = {name: load_patrol_point_asset(self._registry.get(name)).get('excluded', ())
                        for name in ADVENTURE_TITLES}
                names = unique_ground_landmarks(rows)
            except (MapDataError, PatrolError):
                names = {}
            self._patrol_landmark_names = names
        return names

    def _patrol_read_map_identity(self, frame, state):
        return read_adventure_identity(self._ocr_boxes, frame, state, self._patrol_load_adventure_landmarks)

    def _patrol_press_esc(self, why):
        """按 Esc 退回大世界；失败不抛错（与原版行为一致）。

        原版这里直接 `self._flight.hold("esc", 0.05)` 且不检查返回值——
        开局自愈是尽力而为，按不动也不该让整轮任务报废。保持同样语义。
        """
        self.log_info(f"{why}; sending Esc")
        self._flight.hold("esc", 0.05)
        self.sleep(0.8)

    def _patrol_click_world_map_button(self):
        """在冒险地图界面点右下角"世界地图"，切到大世界地图层。"""
        self._perception_reset('map_switch')
        frame, _ = self._first_fresh_frame()
        target = None
        for text, _conf in read_texts(self._ocr_boxes, frame, BOTTOM_RIGHT):
            if "世界地图" in text:
                target = text
                break
        # 文本有命中但拿不到精确框时，退回实测坐标（1080p 右下角按钮中心）。
        click_x, click_y = 1805, 950
        boxes = self.ocr(x=BOTTOM_RIGHT[0], y=BOTTOM_RIGHT[1],
                         to_x=BOTTOM_RIGHT[2], to_y=BOTTOM_RIGHT[3],
                         match=r"世界地图", frame=frame)
        if boxes:
            b = boxes[0]
            click_x = round(b.x + b.width / 2)
            click_y = round(b.y + b.height / 2)
        self.log_info(f"clicking world-map button at ({click_x}, {click_y})")
        self._patrol_map_input(click_x, click_y, allow_panel=True)
        self.sleep(1.0)

    #: 世界地图界面各冒险地图入口实测归一化坐标（1080p 基准：新芽山谷 (906, 508)，弗利斯城邦 (1119, 725)）。
    WORLD_MAP_REGION_FALLBACK = {
        "新芽山谷": (0.4716, 0.4699),
        "弗利斯城邦": (0.5826, 0.6713),
    }

    def _patrol_open_target_adventure_map(self, *, allow_fallback=False):
        """从大世界地图层进入目标冒险地图：中部 OCR 地名 -> 点击；确认在世界地图但 OCR 漏读时回退实测坐标。

        返回值三态：True=已点击区域；False=世界地图正常但区域没找到；
        ``None=中部 OCR 整体读空``（世界地图可能还没渲染完）——调用方应
        等待重试而不是当"找不到"处理。
        """
        self._perception_reset('map_switch')
        target_name = self._patrol_target_map_name()
        frame, _ = self._first_fresh_frame()
        boxes = self.ocr(x=MIDDLE[0], y=MIDDLE[1], to_x=MIDDLE[2], to_y=MIDDLE[3],
                         match=target_name[:2], frame=frame)
        for box in boxes:
            if not name_matches(box.name, target_name):
                continue
            cx, cy = round(box.x + box.width / 2), round(box.y + box.height / 2)
            self.log_info(f"clicking world-map region '{box.name}' at ({cx}, {cy}) "
                          f"for target '{target_name}'")
            self._patrol_map_input(cx, cy, allow_panel=True)
            self.sleep(1.2)
            return True
        if allow_fallback and target_name in self.WORLD_MAP_REGION_FALLBACK and frame is not None:
            fh, fw = frame.shape[:2]
            nx, ny = self.WORLD_MAP_REGION_FALLBACK[target_name]
            cx, cy = round(fw * nx), round(fh * ny)
            self.log_info(f"world-map OCR missed '{target_name}'; clicking calibrated fallback ({cx}, {cy})")
            self._patrol_map_input(cx, cy, allow_panel=True)
            self.sleep(1.2)
            return True
        if not boxes:
            # 中部区域一个 box 都没有：多半是世界地图画面还没渲染完
            # （2026-10-27 实机 204：紧接着开图动画就读，全空）。与"读到了
            # 但名字不匹配"不同，这是采样时机问题，应当等待重试。
            self.log_info(f"world map center OCR returned nothing; "
                          f"map may still be rendering (target '{target_name}')")
            return None
        self.log_info(f"region entry '{target_name}' not found on the world map")
        return False

    def _patrol_ensure_target_adventure_map(self, max_attempts=3, *, trust_current_view=False):
        """把大地图切换到航线所需的那张冒险地图（任何入口状态都能收敛）。

        状态机（对应实机常见入口）：

            不在大地图（大世界角色界面 / 浮层）
                -> 按 M 打开大地图
            大地图-冒险地图-目标地图
                -> 完成
            大地图-冒险地图-其他地图
                -> 点右下角"世界地图" -> 大地图-世界地图
            大地图-世界地图
                -> 中部 OCR 目标地名并点击 -> 回到冒险地图，再复核

        多次失败直接报错，不静默继续（进错地图会拿错底图做配准，
        后续定位全错，比直接停更危险）。

        ``trust_current_view=True``（TP 拖拽循环内调用）：进循环前已确认
        过地图身份，横幅读出非目标名**不换地图**——拖拽只平移视口，
        boss 横幅（实机 2026-10-27 "LV.72柯瑞夏"）会遮住地图名，但地图
        本身没换。此时重读等待即可，走"切世界地图"恢复反而把好事搞砸。
        """
        target_name = self._patrol_target_map_name()
        # 跨图要连走“世界地图按钮 → 点区域 → 复核”几步：正常导航点击不计失败，
        # 只有按 M、等横幅、找不到区域这类异常才计入 max_attempts；总步数另设上限防死循环。
        failures = steps = 0
        navigated_at = None

        def settling():
            # 刚点过世界地图按钮/区域：切图缩放动画期间左上角暂时读不出层级。
            # 实机 2026-10-30 弗利斯→新芽山谷：此刻判成“不在大地图”按了 M，把刚进的图关掉。
            return (navigated_at is not None
                    and time.perf_counter() - navigated_at < MAP_SWITCH_SETTLE_SECONDS)

        while failures < max_attempts and steps < max_attempts * 4:
            steps += 1
            self._patrol_budget()
            frame, _ = self._first_fresh_frame()
            self._screen.clear()          # 必须看当前实时界面
            state = self._classify_screen(frame, force=True)

            if not state.is_bigmap or state.map_level is None:
                if settling():
                    self.log_info("map switch animation in progress; level not readable yet, waiting")
                    self.sleep(0.5)
                    continue
                navigated_at = None

            if not state.is_bigmap:
                failures += 1
                self.log_info(f"not on the big map (attempt {failures}/"
                              f"{max_attempts}); pressing M to open it")
                if self._open_bigmap():
                    continue
                self.sleep(0.4)
                continue

            level = state.map_level
            if level == ADVENTURE_MAP:
                identity = self._patrol_read_map_identity(frame, state)
                current = identity.name
                if current == target_name:
                    self.log_info(f"adventure map '{current}' confirmed ({identity.source}"
                                  f"{': ' + '、'.join(identity.landmarks) if identity.landmarks else ''})")
                    return True
                if not current:
                    # 冒险地图已打开但顶部标题与当前视口均无地名：随机拖动最多 3 次再重新 OCR。
                    drag_fn = getattr(self, '_patrol_map_drag', None)
                    if identity.source == 'unreadable' and callable(drag_fn):
                        import random
                        drag_vectors = [
                            (random.choice((-260, 260)), random.choice((-180, 180))),
                            (random.choice((-300, 300)), random.choice((-220, 220))),
                            (random.choice((-220, 220)), random.choice((-260, 260))),
                        ]
                        resolved_after_drag = None
                        for drag_idx, (dx, dy) in enumerate(drag_vectors, 1):
                            self.log_info(f"adventure map identity unresolved ({identity.source}); "
                                          f"random drag {drag_idx}/3 ({dx},{dy}) and re-OCR")
                            try:
                                drag_fn(dx, dy, steps=6)
                            except Exception:
                                pass
                            self.sleep(0.5)
                            frame_d, _ = self._first_fresh_frame()
                            self._screen.clear()
                            state_d = self._classify_screen(frame_d, force=True)
                            if state_d.is_bigmap and state_d.map_level == ADVENTURE_MAP:
                                id_d = self._patrol_read_map_identity(frame_d, state_d)
                                if id_d.name:
                                    resolved_after_drag = id_d
                                    break
                        if resolved_after_drag is not None:
                            if resolved_after_drag.name == target_name:
                                self.log_info(f"adventure map '{resolved_after_drag.name}' confirmed after drag "
                                              f"({resolved_after_drag.source}"
                                              f"{': ' + '、'.join(resolved_after_drag.landmarks) if resolved_after_drag.landmarks else ''})")
                                return True
                            current = resolved_after_drag.name
                        else:
                            failures += 1
                            self.log_info(f"adventure map identity still unresolved after 3 drags "
                                          f"(attempt {failures}/{max_attempts})")
                            self.sleep(0.6)
                            continue
                    else:
                        failures += 1
                        self.log_info(f"adventure map identity unresolved ({identity.source}; "
                                      f"attempt {failures}/{max_attempts}); waiting for redraw")
                        self.sleep(1.0)
                        continue
                if trust_current_view:
                    # TP 拖拽循环内：进循环前已确认过目标地图。横幅读出的
                    # 非目标名是**视口内容**（boss 横幅"LV.72柯瑞夏"等），
                    # 不是地图身份——拖拽不换图。重读等待，绝不切世界地图
                    # （实机 2026-10-27：误切后 3 次全空，TP 直接报废）。
                    failures += 1
                    self.log_info(f"banner shows '{current}' (viewport overlay, not map "
                                  f"identity); re-reading (attempt {failures}/{max_attempts})")
                    self.sleep(0.8)
                    continue
                if settling():
                    # 刚点进区域，横幅还停在旧图名：等动画结束再判，不要又点回世界地图。
                    self.log_info(f"banner still shows '{current}' during map switch; waiting")
                    self.sleep(0.5)
                    continue
                self.log_info(f"adventure map '{current}' is not target "
                              f"'{target_name}'; switching to the world map")
                self._patrol_click_world_map_button()
                navigated_at = time.perf_counter()
                continue

            if level == WORLD_MAP:
                opened = self._patrol_open_target_adventure_map(allow_fallback=True)
                if opened:
                    navigated_at = time.perf_counter()
                elif opened is None:
                    # 世界地图还没渲染完：等待后重试，不计作失败。
                    self.sleep(1.0)
                else:
                    failures += 1
                continue

            # 在大地图但读不出层级（OCR 没命中标题）：先当世界地图试选区域。
            failures += 1
            self.log_info("big map opened but its level is unreadable; "
                          "trying the world-map region list")
            opened = self._patrol_open_target_adventure_map()
            if opened is None:
                self.sleep(1.0)   # 世界地图未渲染完，等待重试
                continue
            if opened:
                navigated_at = time.perf_counter()
                continue
            self.sleep(0.4)

        raise NavigationError(
            f"无法进入冒险地图“{target_name}”："
            f"已尝试 {max_attempts} 次")

    #: 航线模式开局定位可以跳过的识别失败（不含暂停、预算、失焦）。
    START_ORIGIN_SKIPPABLE = ("配准被拒绝", "定位误差无效")

    def _patrol_start_origin(self, *, required):
        """开局定位。角色在别的冒险地图时不拿目标底图硬配准（必然被拒），直接交给 TP 跨图。

        实机 2026-10-31：角色在新芽山谷跑弗利斯 201，开局定位用弗利斯底图配准
        3 次全被拒，任务在切图之前就停了。``required=False``（航线模式，起点由 TP 定）
        时定位失败也只记日志继续；自动规划/奇波点位要按当前位置排序，仍然必须成功。
        返回 ``(None, None)`` 表示没有开局定位。
        """
        if not required:
            self._patrol_budget()
            self._first_report['start_origin'] = {'skipped': 'authored_route_uses_tp_origin'}
            return None, None
        self._first_transition("bigmap")
        target = self._patrol_target_map_name()
        for attempt in range(3):
            frame, _ = self._first_fresh_frame()
            state = self._classify_screen(frame, force=True)
            if state.is_bigmap and state.map_level == ADVENTURE_MAP and state.map_name == target:
                break
            if state.map_level == WORLD_MAP or (state.map_level == ADVENTURE_MAP and state.map_name):
                current = state.map_name or '世界地图'
                if required:
                    raise NavigationError(f'角色在“{current}”，本模式要按当前位置规划“{target}”；请先进入该地图')
                self._first_report['start_origin'] = {'skipped': 'other_map', 'current_map': current}
                self.log_info(f"当前地图为“{current}”；跳过起点定位，在选择 TP 时确认“{target}”")
                return None, None
            if attempt < 2:
                self.sleep(.4)
        else:
            if required:
                raise NavigationError(f'未确认顶部冒险地图标题“{target}”；不使用该图定位')
            self._first_report['start_origin'] = {'skipped': 'unconfirmed_map_title'}
            return None, None
        try:
            return self._patrol_observe_with_retry("ground_origin", leave_map_open=True)
        except NavigationError as exc:
            # 只放过“识别没认出来”；暂停/停止、预算、失焦等照常停止。
            if required or not any(text in str(exc) for text in self.START_ORIGIN_SKIPPABLE):
                raise
            self._first_report["start_origin"] = {"skipped": "localization_failed", "error": str(exc)}
            self.log_info(f"start localization failed ({exc}); route starts from its TP anyway")
            return None, None

    def _patrol_ensure_clean_start(self):
        """开局界面自愈：如果已经在大地图里，先 Esc 退回大世界。

        保证后续按 M 打开时视角默认居中在角色小箭头，不受用户先前拖动的影响。
        判据用左上角 OCR；读不出层级时不下结论（避免在世界画面误发 Esc
        打开游戏菜单）。
        """
        self._patrol_budget()
        frame, _ = self._first_fresh_frame()
        state = self._classify_screen(frame, force=True)
        if state.is_bigmap:
            self._patrol_press_esc(
                f"start screen is {state.map_level or 'a big map'}")

    def _patrol_ensure_world_screen(self, *, attempts=3):
        """开局界面确认：大地图残留先 Esc 关掉，直到稳定 world。

        探针帧只能区分 world/bigmap/unknown——unknown 既可能是浮层菜单，
        也可能是世界画面的探针误报（实机 d617f2b6 一轮即世界界面被误报
        unknown 15 秒）。所以 Esc 只对**确定的大地图**发：对 unknown 发 Esc
        会在世界界面误开游戏菜单，帮倒忙。unknown 放行——后续
        ``_first_transition('world', fatal=False)`` 与大地图定位链兜底，
        并在 run 目录留 stability_timeout_*.png 诊断帧。
        """
        for attempt in range(attempts):
            frames_stable = 0
            screen = "unknown"
            frame = None
            for frame in self.loop(time_out=3.0, raise_if_time_out=False):
                if not game_input_allowed(self):
                    return False
                screen = self._screen_from_frame(frame)
                frames_stable = frames_stable + 1 if screen == "world" else 0
                if frames_stable >= 3:
                    if attempt:
                        self.log_info(f"world screen confirmed after {attempt} Esc(s)")
                    return True
            is_map = (frame is not None and (screen == "bigmap" or self._patrol_detect_map_screen(frame) is not None))
            if not is_map:
                return False
            self.log_info(f"start screen is bigmap; sending Esc to close it "
                          f"(attempt {attempt + 1}/{attempts})")
            if not self._flight.hold("esc", 0.05):
                return False
            self.sleep(.5)  # 浮层关闭动画
        self.log_info("world screen not confirmed after Esc ladder; continuing "
                      "(later stage gates will stop if an overlay remains)", notify=True)
        return False

    def _invalidate_motion(self):
        flight = getattr(self, "_flight", None)
        if flight is not None:
            flight.release_all()

    # ── 配准 ──────────────────────────────────────────────────

    # ── 检测 + 记录 ───────────────────────────────────────────

    # ── 导航 ──────────────────────────────────────────────────

    # ── 收尾 ──────────────────────────────────────────────────

    def _cleanup(self):
        """所有资源都尝试清理；首个异常保留，输入未释放时不切换后台通道。"""
        failure = None
        released = True
        try:
            if getattr(self, '_flight', None) is not None:
                released = self._flight.close() is not False
                if not released:
                    failure = NavigationError('输入或截图资源释放未确认；禁止重新启动')
        except Exception as exc:
            failure = exc
        try:
            if self._patrol_close_wasd_b() is False:
                failure = failure or NavigationError('WASD 方案 A 上次定位线程尚未退出；不能开始新运行')
        except Exception as exc:
            failure = failure or exc
        if (getattr(self, '_perception_trial', None) is not None
                or getattr(self, '_perception_initialization_residue', None) is not None):
            try:
                if not self._close_perception_trial():
                    failure = failure or NavigationError('发现识别工作器关闭未确认；请等待后再开始')
            except Exception as exc:
                failure = failure or exc
        try:
            from src.interaction.background_runtime import close_background
            if not released or not close_background(self):
                failure = failure or NavigationError('输入或截图资源释放未确认；禁止重新启动')
        except Exception as exc:
            failure = failure or exc
        if failure is not None:
            raise failure

    @staticmethod
    def _verify_tp_visual_after_smooth_recovery(origin, report, require_verified, *,
                                                teleport=None, prev_origin=None, units=3.2768,
                                                tp_started_at=None, prev_error=0.0, cur_error=0.0):
        if not require_verified:
            return
        tp_meta = report.get('teleport') if isinstance(report.get('teleport'), dict) else {}
        arrival_wait = tp_meta.get('arrival_wait') if isinstance(tp_meta.get('arrival_wait'), dict) else {}
        target_ok = True
        if isinstance(teleport, dict) and isinstance(tp_meta.get('target'), dict):
            want_name = teleport.get('name')
            got_name = tp_meta['target'].get('name')
            if want_name and got_name and want_name != got_name:
                target_ok = False
        # 1) 优先看独立转场加载视觉（loading_visual_seen / loading_seen）；若 WGC 切图期间返回空帧或插画加载屏
        #    未触发纯黑帧阈值，但下方 tp_landing_ok 已独立完成非缓存实测落点核验，同样视为传送生效。
        tp_occurred = (
            arrival_wait.get('loading_visual_seen') is True
            or arrival_wait.get('loading_seen') is True
        )
        # 2) 必须独立证实传送后的视觉落点已核验且非缓存降级
        tp_landing_ok = (
            bool(tp_meta)
            and bool(getattr(origin, 'verified', False))
            and getattr(origin, 'source', None) != 'cached_tp_arrival'
            and tp_meta.get('arrival_visual_verified') is True
            and tp_meta.get('arrival_source') not in (None, '', 'cached_tp_arrival')
            and tp_meta.get('status') == 'arrival marker verified'
            and bool(tp_meta.get('landing_frame_id'))
            and target_ok
        )
        if not tp_landing_ok:
            raise SmoothAltitudeInterrupted(
                '恢复传送失败：未获视觉落点确认',
                reason='tp_unverified_after_smooth_interrupt',
                dispatched=False,
                release_confirmed=True,
            )
        if not tp_occurred:
            self.log_info('平滑升降中断后的恢复传送未抓到纯黑加载帧，但实测视觉落点已核验，继续执行下一条航线')

    def _route_attempt_has_dispatched_or_unknown_actions(self, report, altitude_offset, independent_offset):
        if getattr(self, '_patrol_action_unknown', None):
            return True
        for key, offset in (('altitude_actions', altitude_offset), ('route_actions', independent_offset)):
            rows = report.get(key) if isinstance(report, dict) else None
            if not isinstance(rows, list):
                continue
            for row in rows[offset:]:
                if not isinstance(row, dict):
                    continue
                status = row.get('status')
                if status in ('completed', 'skipped'):
                    continue
                receipt = row.get('hold_receipt') if isinstance(row.get('hold_receipt'), dict) else {}
                dispatched = (
                    status not in ('not_dispatched', None, '')
                    or receipt.get('pressed_at') is not None
                    or (row.get('actual_hold_seconds') or 0) > 0
                )
                if dispatched:
                    return True
        return False

    def _has_positive_world_evidence(self, frame):
        if frame is None or getattr(frame, 'ndim', 0) != 3 or frame.shape[2] != 3:
            return False
        if self._screen_from_frame(frame) != 'world' or self._is_esc_menu_open(frame):
            return False
        from src.image.flight_pixel_detector import detect_flight_pixels
        if detect_flight_pixels(frame).status == 'airborne':
            return True
        try:
            reader = self._patrol_heading_reader()
            reading = reader.read(frame) if reader is not None and callable(getattr(reader, 'read', None)) else None
            if reading is not None and bool(getattr(reading, 'accepted', False)):
                return True
        except Exception:
            pass
        return False

    def _confirm_positive_world_screen(self, *, attempts=3):
        for attempt in range(attempts):
            frames_stable = 0
            screen = 'unknown'
            frame = None
            for frame in self.loop(time_out=3.0, raise_if_time_out=False):
                if not game_input_allowed(self):
                    return False
                screen = self._screen_from_frame(frame)
                if self._has_positive_world_evidence(frame):
                    frames_stable += 1
                    if frames_stable >= 3:
                        return True
                else:
                    frames_stable = 0
            is_map = (frame is not None and (screen == 'bigmap' or self._patrol_detect_map_screen(frame) is not None))
            if not is_map:
                return False
            if not self._flight.hold('esc', 0.05):
                return False
            self.sleep(.5)
        return False

    def _classify_smooth_altitude_batch_action(self, smooth_exc, *, launch=None, retries_used=0):
        released_ret = self._flight.release_all()
        self._special_motion = None
        self._special_flush()
        keys_clear = not getattr(self._flight, '_held_keys', None)
        release_ok = bool(released_ret is not False
                          and getattr(smooth_exc, 'release_confirmed', False)
                          and keys_clear
                          and not self._flight.interruption_reason)
        wasd_closed = True
        close_wasd = getattr(self, '_patrol_close_wasd_b', None)
        if callable(close_wasd):
            try:
                wasd_closed = close_wasd() is not False
            except Exception:
                wasd_closed = False
        auto_rep = (getattr(self, '_first_report', None) or {}).get('autopilot')
        receipt_clean = True
        if isinstance(auto_rep, dict):
            started_workers = auto_rep.get('started_workers')
            if isinstance(started_workers, (list, tuple, set)):
                if 'pipeline' in started_workers and auto_rep.get('pipeline_stopped') is not True:
                    receipt_clean = False
                if 'world_range' in started_workers and auto_rep.get('world_range_stopped') is not True:
                    receipt_clean = False
            if (auto_rep.get('pipeline_stopped') is False
                    or auto_rep.get('world_range_stopped') is False
                    or bool(auto_rep.get('exit_release_error'))
                    or bool(auto_rep.get('aa_cleanup_error'))):
                receipt_clean = False
        runners_clean = bool(
            wasd_closed
            and receipt_clean
            and not getattr(self, '_camera_navigation_active', False)
            and getattr(self, '_wasd_b_perception', None) is None
            and getattr(self, '_aa_shadow_runner', None) is None
            and getattr(self, '_aa_report_runner', None) is None
            and getattr(self, '_perception_trial', None) is None
        )
        input_ok = (launch is None
                    and not getattr(self, '_patrol_interrupted', False)
                    and game_input_allowed(self))
        world_ok = False
        if release_ok and runners_clean and input_ok:
            try:
                self._first_failure_close_map()
                world_ok = bool(self._confirm_positive_world_screen())
            except Exception:
                world_ok = False
        sm_reason = getattr(smooth_exc, 'reason', None) or ''
        sm_dispatched = bool(getattr(smooth_exc, 'dispatched', True))
        if not (release_ok and runners_clean and input_ok and world_ok) or sm_reason in (
            'flight_guard', 'hold_not_owned', 'release_or_duration_not_confirmed',
            'release_late', 'no_post_release_frame',
        ):
            return 'pause'
        transient_not_dispatched = (
            not sm_dispatched
            and sm_reason in ('frame_stale', 'evidence_deadline',
                              'current_arrow_missing', 'native_fix_missing')
        )
        if transient_not_dispatched and retries_used < 1:
            return 'retry'
        return 'skip'


__all__ = [
    "OUTPUT_DIR",
    "SpecialKiboScanTask",
]
