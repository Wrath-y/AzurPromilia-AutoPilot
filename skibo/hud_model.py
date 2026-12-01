"""巡航 HUD 的纯状态与物理像素几何投影；不加载窗口、截图或输入模块。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import time

CONFIG_KEY = '游戏内巡航HUD'
HUD_WIDTH, HUD_HEIGHT, HUD_MARGIN = 280, 140, 12
MINIMAP_RECT = (8, 32, 164, 100)
GUIDED_MINIMAP_RECT = (8, 32, 164, 72)
BUTTON_RECT = (228, 8, 44, 20)
MISSING = '—'
ESTIMATING = '估算中'
Point = tuple[float, float]
Rect = tuple[int, int, int, int]


def hud_enabled(config) -> bool:
    """缺少旧配置字段时沿用默认开启；显式关闭与异常值保持关闭。"""
    return isinstance(config, Mapping) and config.get(CONFIG_KEY, True) is True


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _count(value) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number >= 0 and number.is_integer() else None


def _point(value) -> Point | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    x, y = (_number(item) for item in value)
    # 与路线编辑器的世界坐标范围一致；同时避免极端数值破坏投影。
    if x is None or y is None or abs(x) > 1e12 or abs(y) > 1e12:
        return None
    return x, y


def _text(value) -> str:
    if isinstance(value, str):
        return ' '.join(value.split())[:160] or MISSING
    if _number(value) is not None:
        return str(value)
    return MISSING


def duration_text(value, *, remaining=False) -> str:
    """仅格式化提供的秒数；剩余时间向上取整，绝不从路线或 elapsed 推算。"""
    number = _number(value)
    if number is None or number < 0:
        return MISSING
    seconds = math.ceil(number) if remaining else math.floor(number)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'


def task_eta_text(value) -> str:
    """仅把任务级粗估转成整数分钟；未知不降级为本线 ETA 或 elapsed 外推。"""
    seconds = _number(value)
    if seconds is None or seconds < 0:
        return ESTIMATING
    return '不足 1 分' if seconds < 60 else f'约 {math.ceil(seconds / 60)} 分'


def _notice(info) -> str:
    """只留操作/读取错误；逐帧遥测留在主窗口，不挤占游戏 HUD。"""
    if isinstance(info, Mapping):
        for key in ('操作提示', 'HUD'):
            value = _text(info.get(key))
            if value != MISSING:
                return value
    return ''


@dataclass(frozen=True)
class HudState:
    theme: str = 'dark'
    palette: str = 'sprout'
    status: str = MISSING
    running: bool = False
    paused: bool = False
    enabled: bool = False
    stop_only: bool = False
    info: str = ''
    # 兼容旧消费者，但不显示/不因这些隐藏值触发原生重绘。
    elapsed: str = field(default=MISSING, compare=False)
    route_id: str = MISSING
    route_name: str = MISSING
    eta: str = field(default=MISSING, compare=False)
    task_eta: str = ESTIMATING
    remaining_routes: str = MISSING
    total_routes: str = MISSING
    passed_waypoints: str = MISSING
    total_waypoints: str = MISSING
    points: tuple[Point | None, ...] = ()
    position: Point | None = None
    cursor: int | None = None
    recording_id: str = ''
    heading: float | None = None
    coordinates_only: bool = False
    guide: str = ''
    guide_phase: str = ''
    guide_substep: str = ''

    @property
    def action(self) -> str:
        if self.coordinates_only:
            return 'close-hud'
        if self.recording_id:
            return '' if self.guide_phase == 'finishing' else 'record-stop:' + self.recording_id
        # 已启用、暂停或状态不可读时仍可急停，不伪造 running。
        return 'stop' if self.running or self.paused or self.enabled or self.stop_only else 'start'

    @property
    def button_text(self) -> str:
        if self.coordinates_only:
            return '关闭'
        if self.recording_id:
            return '停录'
        return '结束' if self.action == 'stop' else '开始'

    @property
    def route_title(self) -> str:
        if self.route_id == MISSING:
            return '等待航线' if self.route_name == MISSING else self.route_name
        if self.route_name == MISSING:
            return f'航线 {self.route_id}'
        name = self.route_name
        if name == self.route_id or name.startswith((self.route_id + ' ', self.route_id + '·')):
            return name
        return f'{self.route_id} · {name}'

    @property
    def point_metric(self):
        return f'{self.passed_waypoints} 点' if self.recording_id else f'{self.passed_waypoints}/{self.total_waypoints}'

    @property
    def route_metric(self):
        return f'{self.remaining_routes} 动作' if self.recording_id else f'{self.remaining_routes}/{self.total_routes}'

    @property
    def height(self) -> int:
        return HUD_HEIGHT

    @property
    def coordinate_text(self):
        return f'{self.position[0]:.1f}, {self.position[1]:.1f}' if self.position is not None else '等待定位'

    @property
    def minimap_rect(self):
        return GUIDED_MINIMAP_RECT if self.recording_id or self.coordinates_only else MINIMAP_RECT


def _current_pose(value):
    if not isinstance(value, Mapping):
        return None, None
    stamp, expires = _number(value.get('captured_at')), _number(value.get('expires'))
    deadline = _number(value.get('expires_at_ms'))
    now = time.perf_counter()
    if (stamp is None or expires is None or not stamp <= now < expires
            or deadline is None or time.time() * 1000 >= deadline):
        return None, None
    return _point((value.get('x'), value.get('y'))), _number(value.get('heading'))


def project_snapshot(snapshot) -> HudState:
    """消费独立只读快照，不补造坐标、剩余路线数或 ETA。cursor 为零基航点索引。"""
    data = snapshot if isinstance(snapshot, Mapping) else {}
    patrol = data.get('patrol')
    patrol = patrol if isinstance(patrol, Mapping) else {}
    running, paused = data.get('running') is True, data.get('paused') is True
    enabled, stop_only = data.get('enabled') is True, data.get('stop_only') is True
    status = '已暂停' if paused else '运行中' if running else '已启用' if enabled else (
        '状态未知' if stop_only else '待机' if data.get('running') is False else MISSING)
    info = _notice(data.get('info'))
    raw_points = patrol.get('points')
    points = tuple(_point(point) for point in raw_points) if isinstance(raw_points, (list, tuple)) else ()
    cursor = _count(patrol.get('cursor'))
    if cursor is not None and (cursor >= len(points) or points[cursor] is None):
        cursor = None
    remaining = _count(patrol.get('remaining_routes'))
    total = _count(patrol.get('total_routes'))
    if total == 0:
        total = None
    if total is not None and remaining is not None and remaining > total:
        remaining = None
    passed_waypoints = _count(patrol.get('passed_waypoints'))
    total_waypoints = _count(patrol.get('total_waypoints'))
    if total_waypoints == 0:
        total_waypoints = None
    if total_waypoints is not None and passed_waypoints is not None and passed_waypoints > total_waypoints:
        passed_waypoints = None
    appearance = data.get('appearance')
    appearance = appearance if isinstance(appearance, Mapping) else {}
    manual = data.get('manual_observation')
    if isinstance(manual, Mapping) and manual.get('status') == 'observing':
        position, heading = _current_pose(manual.get('current'))
        return HudState(theme='light' if appearance.get('theme') == 'light' else 'dark',
                        palette='neutral' if appearance.get('palette') == 'neutral' else 'sprout',
                        coordinates_only=True, route_name='常驻HUD', position=position, heading=heading,
                        status='只读观察', guide=_text(manual.get('stage')))
    recording = data.get('recording')
    if (isinstance(recording, Mapping) and recording.get('status') == 'recording'
            and isinstance(recording.get('session_id'), str) and recording['session_id']):
        samples = recording.get('points') or []
        trace, previous_segment = [], None
        for sample in samples[-240:]:  # HUD 只绘最近一段窗口；完整轨迹留在工作台。
            segment = sample.get('segment')
            if previous_segment is not None and segment != previous_segment:
                trace.append(None)
            trace.append(_point((sample.get('x'), sample.get('y'))))
            previous_segment = segment
        position, heading = _current_pose(recording.get('current'))
        guide = recording.get('guide')
        guide = guide if isinstance(guide, Mapping) else {}
        return HudState(theme='light' if appearance.get('theme') == 'light' else 'dark',
                        palette='neutral' if appearance.get('palette') == 'neutral' else 'sprout',
                        recording_id=recording['session_id'], route_name='手飞录制',
                        status='停录收尾' if guide.get('phase') == 'finishing' else _text(recording.get('stage')), running=True,
                        passed_waypoints=str(len(samples)), remaining_routes=str(len(recording.get('actions') or [])),
                        task_eta=duration_text(recording.get('elapsed')), points=tuple(trace),
                        position=position, heading=heading, guide=_text(guide.get('text')) if guide else '',
                        guide_phase=str(guide.get('phase') or ''), guide_substep=str(guide.get('substep') or ''))
    return HudState(
        theme='light' if appearance.get('theme') == 'light' else 'dark',
        palette='neutral' if appearance.get('palette') == 'neutral' else 'sprout',
        status=status, running=running, paused=paused, enabled=enabled, stop_only=stop_only, info=info,
        elapsed=duration_text(data.get('elapsed')), route_id=_text(patrol.get('route_id')),
        route_name=_text(patrol.get('route_name')) if isinstance(patrol.get('route_name'), str) else MISSING,
        eta=('约 ' + eta) if (eta := duration_text(patrol.get('eta_seconds'), remaining=True)) != MISSING else MISSING,
        task_eta=task_eta_text(patrol.get('task_eta_seconds')) if running and not paused else ESTIMATING,
        remaining_routes=str(remaining) if remaining is not None else MISSING,
        total_routes=str(total) if total is not None else MISSING,
        passed_waypoints=str(passed_waypoints) if passed_waypoints is not None else MISSING,
        total_waypoints=str(total_waypoints) if total_waypoints is not None else MISSING,
        points=points, position=_point(patrol.get('position')), cursor=cursor, heading=_number(patrol.get('heading')),
    )


@dataclass(frozen=True)
class HudGeometry:
    """与 client_geometry 的对应字段一致；screen_left/top 是客户区屏幕原点。"""
    hwnd: int
    process_id: int
    width: int
    height: int
    screen_left: int = 0
    screen_top: int = 0

    @classmethod
    def from_client(cls, value) -> HudGeometry | None:
        if value is None:
            return None
        fields = ('hwnd', 'process_id', 'width', 'height', 'screen_left', 'screen_top')
        values = [value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)
                  for key in fields]
        if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
            return None
        result = cls(*values)
        return result if min(result.hwnd, result.process_id, result.width, result.height) > 0 else None

    def client_rect(self, hud_height: int = HUD_HEIGHT) -> Rect | None:
        # 显示区域须完全处于绑定客户区内；错误复用状态区，不额外扩窗。
        if self.width < HUD_WIDTH + 2 * HUD_MARGIN or self.height < hud_height + 2 * HUD_MARGIN:
            return None
        return HUD_MARGIN, self.height - hud_height - HUD_MARGIN, HUD_WIDTH, hud_height

    def screen_rect(self, hud_height: int = HUD_HEIGHT) -> Rect | None:
        rect = self.client_rect(hud_height)
        if rect is None:
            return None
        x, y, width, height = rect
        return self.screen_left + x, self.screen_top + y, width, height


def contains(rect: Rect, x: float, y: float) -> bool:
    left, top, width, height = rect
    return left <= x < left + width and top <= y < top + height


def union_rect(first: Rect, second: Rect) -> Rect:
    left, top = min(first[0], second[0]), min(first[1], second[1])
    right = max(first[0] + first[2], second[0] + second[2])
    bottom = max(first[1] + first[3], second[1] + second[3])
    return left, top, right - left, bottom - top


@dataclass(frozen=True)
class Minimap:
    paths: tuple[tuple[tuple[int, int], ...], ...] = ()
    position: tuple[int, int] | None = None
    target: tuple[int, int] | None = None


def heading_chevron(position, heading):
    if position is None or heading is None:
        return ()
    x, y = position
    angle = math.radians(heading)
    dx, dy = math.cos(angle), -math.sin(angle)
    return tuple((round(x + a*dx - b*dy), round(y + a*dy + b*dx))
                 for a, b in ((-3, -3), (6, 0), (-3, 3)))


def project_minimap(state: HudState, rect: Rect = MINIMAP_RECT) -> Minimap:
    """等比适应路线和真实位置，世界 Y 向上；缺失点断线，避免编造连接。"""
    points = [point for point in state.points if point is not None]
    if state.position is not None:
        points.append(state.position)
    if not points:
        return Minimap()
    left, top, width, height = rect
    padding = 7
    min_x, max_x = min(p[0] for p in points), max(p[0] for p in points)
    min_y, max_y = min(p[1] for p in points), max(p[1] for p in points)
    dx, dy = max_x - min_x, max_y - min_y
    # 先按最大跨度归一化，极小但有限的坐标也不会让缩放倍率溢出。
    span = max(dx, dy) or 1.0
    scales = [size / extent for size, extent in ((width - 2 * padding, dx / span),
                                               (height - 2 * padding, dy / span)) if extent > 0]
    scale = min(scales) if scales else 1.0
    cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2

    def project(point):
        return (round(left + width / 2 + ((point[0] - cx) / span) * scale),
                round(top + height / 2 - ((point[1] - cy) / span) * scale))

    paths, current = [], []
    for point in state.points:
        if point is None:
            if current:
                paths.append(tuple(current))
                current = []
        else:
            current.append(project(point))
    if current:
        paths.append(tuple(current))
    target = project(state.points[state.cursor]) if state.cursor is not None else None
    return Minimap(tuple(paths), project(state.position) if state.position is not None else None, target)
