"""界面状态判定：左上角 OCR 为唯一权威，像素签名为快速路径。

2026-10 重构（实机 201 航线巡航 8.9s 即中止）：

旧实现 ``_diagnostic_screen`` 全靠 ``fast_bigmap`` —— 三个固定单像素颜色
（右侧栏羊皮纸）。游戏 UI 一次改版（侧栏加了个 65x70 的金色高亮图标正好压住
第三个点）就让命中率从 100% 掉到 1.75%，巡航在开局定位阶段整段报废。

本模块把"是不是大地图"的权威从取色改为 **左上角 OCR 文本**：

    冒险地图  -> bigmap/adventure_map  （大地图-冒险地图，可定位可传送）
    世界地图  -> bigmap/world_map      （大地图-世界地图，选区域用）
    都没有    -> not_bigmap            （大世界角色操作界面或浮层）

依据：实机 83 帧回归（25 ground_origin + 3 teleport_arrival + 23 传送面板 +
16+14+2 世界帧）左上角判定 82/83 正确，唯一失败帧是纯黑过渡帧（均值 1.4/255）。
OCR 读作 ``冒险地图`` 的置信度恒为 0.999~1.0，世界帧左上角只有 ``Esc``。

性能：单区域 OCR 中位 22ms。逐帧循环（``loop``/``_first_fresh_frames``）
与输入 guard 无法承受每帧一次，故本模块提供两级缓存：

* 按帧对象身份缓存 —— 同一帧反复判定只算一次。
* ``ttl`` 时窗缓存（默认 0.2s）—— 地图层级切换要 0.3~0.5s 动画，
  短窗口内复用上一结论是安全的。需要精确确认的决策点传 ``force=True``。

``fast_bigmap`` 仅在没有 OCR 可用（离线单测等）时作为降级判据；它只回答
"是否在大地图"，说不出地图层级。绝不再让它主导判定——这正是事故教训。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace

import numpy as np


#: 左上角：地图层级标题（"冒险地图" / "世界地图"）。
TOPLEFT = (0.01, 0.01, 0.25, 0.15)
#: 顶部横幅：当前冒险地图名（"弗利斯城邦" / "新芽山谷"）。
TOP_BANNER = (0.35, 0.01, 0.65, 0.12)
#: 右下角：世界地图按钮（仅在冒险地图层级出现）。
BOTTOM_RIGHT = (0.82, 0.80, 1.00, 1.00)
#: 中部：世界地图界面的区域入口按钮（公测世界地图区域分布更宽，需覆盖左上侧弗利斯城邦等）。
MIDDLE = (0.12, 0.18, 0.88, 0.90)
#: 冒险地图内容区，避开标题、底部控件与屏幕右侧按钮。
ADVENTURE_GROUND = (0.10, 0.19, 0.82, 0.88)

#: 低于此置信度的 OCR 结果一律丢弃（世界帧会读出 "7"/"E"/"①" 等噪声）。
MIN_CONFIDENCE = 0.55

ADVENTURE_MAP = "adventure_map"
WORLD_MAP = "world_map"
NOT_BIGMAP = "not_bigmap"

#: 冒险地图名的通用字。OCR 只读出这些字时不足以确认是哪张地图。
#: 例：``弗利斯城邦`` 与 ``新芽山谷`` 是同级的两个冒险地图，只命中
#: ``城/邦`` 或 ``山/谷`` 无法区分二者，必须排除后才计分。
GENERIC_MAP_CHARS = frozenset("城邦山谷森林地原迹庄村落湖海荒雪洞")


@dataclass(frozen=True)
class ScreenState:
    """一帧的界面判定结果。"""

    kind: str                   # bigmap / world / unknown
    map_level: str | None       # adventure_map / world_map / None
    map_name: str               # 顶部横幅地名（可能为空）
    texts: tuple[str, ...]      # 左上角原始 OCR 文本
    source: str                 # ocr / pixel / cache / invalid
    title_conflict: bool = False

    @property
    def is_bigmap(self) -> bool:
        return self.kind == "bigmap"


def _crop(frame, region):
    h, w = frame.shape[:2]
    x, y, tx, ty = region
    x0, y0 = int(w * x), int(h * y)
    x1, y1 = int(w * tx), int(h * ty)
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1]


def read_texts(ocr, frame, region, *, min_confidence: float = MIN_CONFIDENCE):
    """对某区域做 OCR，返回 (文本, 置信度) 列表；任何异常都退化为空。"""
    if frame is None or ocr is None:
        return []
    crop = _crop(frame, region)
    if crop is None or crop.size == 0:
        return []
    try:
        boxes = ocr(crop)
    except Exception:
        return []
    return _ocr_texts(boxes, min_confidence)


def _ocr_texts(boxes, min_confidence):
    out = []
    for box in boxes or ():
        name = str(getattr(box, "name", "") or "").strip()
        try:
            conf = float(getattr(box, "confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        if name and conf >= min_confidence:
            out.append((name, conf))
    return out


ADVENTURE_TITLES = ('弗利斯城邦', '新芽山谷')
EXTRA_ADVENTURE_TITLES = ('夏露露村', '家园')
ALL_ADVENTURE_TITLES = ADVENTURE_TITLES + EXTRA_ADVENTURE_TITLES
_NON_LANDMARK_NAMES = frozenset((*ALL_ADVENTURE_TITLES, '冒险地图', '世界地图', '简易星脉', '星脉节点'))


def read_adventure_title(ocr, frame) -> str:
    """读取顶部标题；没有唯一结论时返回空。"""
    return _adventure_title(ocr, frame)[0]


def _adventure_title(ocr, frame) -> tuple[str, bool]:
    """双图冲突与普通未读分开；不根据预选目标挑 OCR 框。"""
    crop = _crop(frame, TOP_BANNER)
    if crop is None or not crop.size:
        return '', False
    h, w = frame.shape[:2]
    left, top = int(w * TOP_BANNER[0]), int(h * TOP_BANNER[1])
    pieces = []
    try:
        for b in ocr(crop) or ():
            text = ''.join(str(b.name or '').split())
            if not text or not MIN_CONFIDENCE <= float(b.confidence) <= 1.:
                continue
            x, y = (left + b.x + b.width / 2) / w, (top + b.y + b.height / 2) / h
            if (.44 <= x <= .56 and .018 <= y <= .077 and 0 < b.width <= w * .14
                    and 0 < b.height <= h * .065):
                pieces.append((left + b.x, left + b.x + b.width, y, text))
    except (TypeError, ValueError, AttributeError, ArithmeticError):
        return '', False
    # 相邻拆字可拼接；侧边地名、另一行和间隔很大的字符不能拼成标题。
    groups = []
    for x0, x1, cy, text in sorted(pieces):
        if (groups and abs(cy - groups[-1][2]) <= .009
                and -.006 * w <= x0 - groups[-1][1] <= .012 * w):
            groups[-1][1] = x1
            groups[-1][3] += text
        else:
            groups.append([x0, x1, cy, text])
    centered = [text for x0, x1, _, text in groups if abs((x0 + x1) / (2 * w) - .5) <= .024]
    named = [name for name in ALL_ADVENTURE_TITLES if any(name in text for text in centered)]
    if len(named) > 1:
        return '', True
    if named and named[0] in centered:
        return named[0], False
    if len(centered) != 1:
        return '', False
    matches = [name for name in ALL_ADVENTURE_TITLES if name_matches(centered[0], name)]
    return (matches[0], False) if len(matches) == 1 else ('', len(matches) > 1)


#: 无传送点但会直接印在大地图地面的区域与子区域地名补充表（来源：素素地图 places，仍受跨图唯一性去重约束）。
_EXTRA_GROUND_LANDMARKS: dict[str, frozenset[str]] = {
    '新芽山谷': frozenset({
        # 5 大主要区域
        '倚风林地', '雾叶密林', '缘岩山地', '狼嚎平原', '迹影崖谷',
        # 28 个子区域地名
        '狼行野径', '残迹深涧', '猎影丘陵', '灰石遗迹', '卡拉玛娜之畔',
        '沐风小径', '风林遗迹', '鸣风森林', '木扎卡台地', '水瀑林壑',
        '常青之庭', '河间廊桥', '雾梦幽境', '屹湖湾地', '飞翼高台',
        '泪焰山麓', '日渡塔遗迹', '坚岩隧洞', '风障山坞', '岩崖云峰',
        '断风磐外崖', '源流之地', '帝那图姆', '幽湾白陵', '唤雷遗迹',
        '隐翳废墟', '群鹰险崖', '羽落峡坪',
    }),
    '弗利斯城邦': frozenset({
        # 4 大主要区域
        '丰饶谷地', '融冬湖', '迷迹森林', '终战之痕',
        # 14 个子区域地名
        '缤纷巡游团', '奥察杜庄园', '伊欧力克大风车', '护林员之家', '繁卉之冠',
        '执言者祭坛', '灯炭镇', '贡多洛镇', '乡思泽', '壬阳关',
        '试炼之石', '花林幽境', '追忆原野', '先行者哨站',
    }),
}


def unique_ground_landmarks(rows_by_map: dict) -> dict[str, frozenset[str]]:
    """网站点位目录的地面地标；两张图都必须有数据，重名不能证实地图。"""
    seen, eligible = {}, {}
    for name in ADVENTURE_TITLES:
        labels, ground = set(), set()
        for row in rows_by_map.get(name, ()):
            if not isinstance(row, dict) or row.get('category') != '地标':
                continue
            source = row.get('source')
            if not isinstance(source, dict) or source.get('layer') != 'G':
                continue
            label = source.get('title')
            if not isinstance(label, str) or not re.fullmatch(r'[\u3400-\u9fff·]{3,16}', label):
                continue
            candidates = [label]
            if '·' in label:
                head = label.split('·', 1)[0]
                if len(head) >= 3:
                    candidates.append(head)
            for cand in candidates:
                labels.add(cand)
                if source.get('markType') in (1, 13) and cand not in _NON_LANDMARK_NAMES:
                    ground.add(cand)
        if not ground:
            return {}
        for extra in _EXTRA_GROUND_LANDMARKS.get(name, ()):
            if extra not in _NON_LANDMARK_NAMES:
                labels.add(extra)
                ground.add(extra)
        seen[name], eligible[name] = labels, ground
    return {name: frozenset(words.difference(*(v for k, v in seen.items() if k != name)))
            for name, words in eligible.items()}


@dataclass(frozen=True)
class AdventureMapIdentity:
    name: str = ''
    source: str = 'unreadable'
    landmarks: tuple[str, ...] = ()


def read_adventure_identity(ocr, frame, state, load_landmarks) -> AdventureMapIdentity:
    """只在当前帧已确认的冒险地图中，用完整地面地名补标题失读。"""
    if not state.is_bigmap or state.map_level != ADVENTURE_MAP:
        return AdventureMapIdentity(source='wrong_level')
    if state.title_conflict:
        return AdventureMapIdentity(source='title_conflict')
    if state.map_name:
        return AdventureMapIdentity(state.map_name, 'title')
    if frame is None or not (names := load_landmarks()):
        return AdventureMapIdentity(source='no_landmark_catalog')
    texts = {''.join(text.split()) for text, conf in
             read_texts(ocr, frame, ADVENTURE_GROUND, min_confidence=.95) if conf <= 1.}
    matches = [(name, texts & labels) for name, labels in names.items() if texts & labels]
    if len(matches) == 1:
        name, labels = matches[0]
        return AdventureMapIdentity(name, 'ground_landmark', tuple(sorted(labels)))
    if matches:
        conflicting = {label for _, labels in matches for label in labels}
        return AdventureMapIdentity(source='landmark_conflict', landmarks=tuple(sorted(conflicting)))
    return AdventureMapIdentity()


def map_level_from_texts(texts) -> str | None:
    """左上角文本 -> 地图层级。全部转成字符串后做子串匹配。

    用子串而非全等：OCR 会把标题和旁边的等级/昵称连成一条
    （实测 ``LV.68监羽西格尼`` 与 ``冒险地图`` 分成两个 box，但也可能合并）。
    """
    joined = "".join(t for t, _ in texts)
    if "世界地图" in joined:
        return WORLD_MAP
    if "冒险地图" in joined:
        return ADVENTURE_MAP
    return None


@dataclass(frozen=True)
class WorldScreenSource:
    stamp: float
    seq: int
    frame_id: int | None
    token: tuple | None


@dataclass(frozen=True)
class WorldScreenReading:
    source: WorldScreenSource
    kind: str
    status: str
    completed_at: float
    elapsed_ms: float


class FollowWorldProbe:
    """跟飞期只补做左上角 OCR。控制线程单生产、单消费；只有一个在途裁区。"""

    def __init__(self, ocr, *, clock, interval, max_age):
        from src.autopilot.pipeline import LatestWorker
        self._worker = LatestWorker('follow-world-ocr')
        self._ocr, self._clock = ocr, clock
        self._interval, self._max_age = interval, max_age
        self._pending = None
        self._last_submit = self._last_source = -float('inf')
        self.closed = False
        self.stats = dict(mode='background', submitted=0, busy=0, accepted=0, dropped=0)

    def submit(self, frame, source):
        now = self._clock()
        # 限制 OCR 的实际调用频率；截图间隔短不代表工人没等够。证据年龄仍按原图。
        if self.closed or source.stamp <= self._last_source or now-self._last_submit < self._interval:
            return False
        if self._pending is not None or not self._worker.idle:
            self.stats['busy'] += 1
            return False
        if not 0. <= now-source.stamp < self._max_age:
            return False
        crop = _crop(frame, BOTTOM_RIGHT)
        if crop is None or not crop.size or not self._worker.submit(self._read, crop.copy(), source):
            return False
        self._pending = source
        self._last_source, self._last_submit = source.stamp, now
        self.stats['submitted'] += 1
        return True

    def _read(self, crop, source):
        started = self._clock()
        kind, status = 'unknown', 'stale_input'
        if 0. <= started-source.stamp < self._max_age:
            try:
                boxes, status = self._ocr(crop)
                if status in ('ok', 'empty'):
                    joined = ''.join(t for t, _ in _ocr_texts(boxes, 0.75))
                    kind = 'bigmap' if ('世界地图' in joined or '创建并追踪' in joined) else 'world'
            except Exception as exc:
                kind, status = 'unknown', 'ocr_error:'+type(exc).__name__
        completed = self._clock()
        return WorldScreenReading(source, kind, status, completed, round(1000*(completed-started), 2))

    def take(self):
        if self.closed:
            return None
        result = self._worker.take()
        if result is not None:
            matched = result.source is self._pending
            self._pending = None
            if matched:
                return result
            self.stats['dropped'] += 1
        return None

    def take_before(self, seq):
        # 位姿完成时再查一遍上一张的任务，不消费本帧刚发出的裁区。
        if self._pending is not None and self._pending.seq < seq:
            return self.take()

    def close(self):
        self.closed = True
        self._pending = None
        self.stats['closed'] = True
        self.stats['thread_exited_immediately'] = self._worker.stop(timeout=0.)


class ScreenClassifier:
    """界面判定器；优先像素快速路径，OCR 结果按帧身份 + 短时窗双层缓存。

    为什么要两层缓存：

    * ``_first_fresh_frames`` / ``_transition_map`` 每帧都是新 ndarray，
      帧身份缓存只能省掉同一帧的重复判定。
    * 飞行输入 guard 有 80ms 周期预算，逐帧 22ms 的 OCR 会把它顶穿。
      界面层级（world / 冒险地图 / 世界地图）切换要 0.3~0.5s 动画，
      因此在 ``ttl`` 内复用上一帧结论是安全的；需要精确确认的决策点
      （开图确认、传送前）用 ``force=True`` 绕过时窗缓存。
    """

    def __init__(self, *, cache_size: int = 8, ttl: float = 0.40):
        self._cache: dict[int, tuple[ScreenState, object]] = {}
        self._order: list[int] = []
        self._cache_size = max(1, int(cache_size))
        self._ttl = max(0.0, float(ttl))
        self._last: tuple[float, ScreenState] | None = None
        self.ocr_calls = 0

    # ── 缓存 ────────────────────────────────────────────────
    def _get(self, frame):
        key = id(frame)
        entry = self._cache.get(key)
        if entry is None:
            return None
        state, ref = entry
        # 弱引用还活着且正是这一帧，才算命中（防 id 复用）。
        if ref() is not frame:
            self._cache.pop(key, None)
            return None
        return state

    def _put(self, frame, state):
        import weakref
        key = id(frame)
        if key in self._cache:
            # 已在表里：只更新条目，不再重复入队（否则 LRU 顺序会失真）。
            self._cache[key] = (state, weakref.ref(frame))
            return
        self._cache[key] = (state, weakref.ref(frame))
        self._order.append(key)
        while len(self._order) > self._cache_size:
            self._cache.pop(self._order.pop(0), None)

    def clear(self):
        self._cache.clear()
        self._order.clear()
        self._last = None

    # ── 判定 ────────────────────────────────────────────────
    def classify(self, frame, ocr=None, *, allow_ocr: bool = True,
                 force: bool = False) -> ScreenState:
        """判定单帧界面状态。

        Args:
            frame: BGR 1080p 帧。
            ocr: ``ocr(frame_or_crop) -> [Box]`` 的可调用对象。
            allow_ocr: False 时只用像素签名（极度高频路径可关掉 OCR）。
            force: True 时跳过 ``ttl`` 时窗缓存，必须重新判定。
        """
        if frame is None or not isinstance(frame, np.ndarray):
            return ScreenState("unknown", None, "", (), "invalid")
        if (frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3):
            return ScreenState("unknown", None, "", (), "invalid")

        cached = self._get(frame)
        if cached is not None and not (force and allow_ocr and ocr is not None and cached.source != 'ocr'):
            return replace(cached, source='cache')

        # 时窗命中不是本帧证据；不能写进按帧缓存，让 force 下次误用。
        if not force and self._last is not None and self._ttl > 0:
            stamp, prev = self._last
            if time.monotonic() - stamp <= self._ttl:
                return replace(prev, source='cache')

        if not allow_ocr or ocr is None:
            state = ScreenState("unknown", None, "", (), "no_ocr")
            self._remember(frame, state)
            return state

        # 1) 冒险地图主判据：右下角深色底板“世界地图”按钮（或标点面板“创建并追踪”），
        #    完全替代透明背景易受底图文字重叠干扰的左上角“冒险地图”与三点取色。
        br_texts = read_texts(ocr, frame, BOTTOM_RIGHT, min_confidence=0.75)
        self.ocr_calls += 1
        br_joined = "".join(t for t, _ in br_texts)
        if "世界地图" in br_joined or "创建并追踪" in br_joined:
            name, conflict = _adventure_title(ocr, frame)
            state = ScreenState("bigmap", ADVENTURE_MAP, name,
                                tuple(t for t, _ in br_texts), "ocr", title_conflict=conflict)
            self._remember(frame, state)
            return state

        # 1b) 大世界快速短路：右下角出现飞行键（Space/Shift）或地面战斗键（Q/E/R），直接确认大世界，跳过中部与顶部横幅 OCR
        if ('Space' in br_joined or 'Shift' in br_joined or ('Q' in br_joined and 'E' in br_joined and 'R' in br_joined)):
            state = ScreenState("world", None, "", tuple(t for t, _ in br_texts), "ocr")
            self._remember(frame, state)
            return state

        # 2) 世界地图主判据：不可拖动的白底黑字中部区域入口（同时出现“新芽山谷”与“弗利斯城邦”，
        #    或中部命中至少一张区域名且左上角读到“世界地图”）。
        if "Space" not in br_joined and "Shift" not in br_joined:
            mid_texts = read_texts(ocr, frame, MIDDLE, min_confidence=0.75)
            mid_joined = "".join(t for t, _ in mid_texts)
            mid_hits = [title for title in ADVENTURE_TITLES if title in mid_joined or any(name_matches(t, title) for t, _ in mid_texts)]
            if len(mid_hits) >= 2:
                state = ScreenState("bigmap", WORLD_MAP, "",
                                    tuple(t for t, _ in mid_texts), "ocr")
                self._remember(frame, state)
                return state
            if len(mid_hits) == 1:
                tl_texts = read_texts(ocr, frame, TOPLEFT)
                if map_level_from_texts(tl_texts) == WORLD_MAP:
                    state = ScreenState("bigmap", WORLD_MAP, "",
                                        tuple(t for t, _ in mid_texts), "ocr")
                    self._remember(frame, state)
                    return state

        # 3) 顶部居中横幅兜底（防止右下角被临时浮层遮挡时仍能识别冒险地图）
        banner_name, banner_conflict = _adventure_title(ocr, frame)
        if banner_name and not banner_conflict:
            state = ScreenState("bigmap", ADVENTURE_MAP, banner_name,
                                tuple(t for t, _ in br_texts), "ocr", title_conflict=False)
            self._remember(frame, state)
            return state

        state = ScreenState("world", None, "", tuple(t for t, _ in br_texts), "ocr")
        self._remember(frame, state)
        return state

    def _remember(self, frame, state):
        self._put(frame, state)
        self._last = (time.monotonic(), state)


def name_matches(name: str, target: str, *, min_chars: int = 2) -> bool:
    """顶部地名容错匹配：整名/前缀命中，或目标里任意 ``min_chars`` 个字出现。

    用户需求（2026-10）：**"地图上面取几个字里有 2 个字对上（即使不连贯）"**。
    担心的是 OCR 把 ``弗利斯城邦`` 拆成一堆单字 box，拼接顺序不可靠，所以
    不做连续子串匹配，而是**按字符集合计数**：目标名 5 个字里命中 2 个即可。

    但单纯的"命中 2 字"会把通用后缀当成地图身份。``弗利斯城邦`` 与
    ``新芽山谷`` 是同级的两个冒险地图，若只命中 ``城邦``/``山谷`` 这类后缀，
    说明不了是哪张图，必须排除——否则会进错地图还自认为正确。

    实测（2026-10-26 实机 + 45 个历史帧）：OCR 稳定输出整词
    ``弗利斯城邦``(0.98~1.0) / ``新芽山谷``(0.997)，从未真的拆成单字；
    字符计数只是对错字/漏字的冗余，不承担主要判据。
    """
    if not name or not target:
        return False
    if target in name:
        return True
    # OCR 只读出目标的前缀（尾巴丢了）也算命中。
    if len(name) >= 2 and target.startswith(name):
        return True
    # 按字符计数：目标里的"特征字"（排除 城/邦/山/谷 这类通用字）出现在
    # name 里就记一分。特征字少于 min_chars 的短名（如"新芽山谷"只有
    # 新/芽 两字）自动降到"全部命中"，否则永远配不上。
    distinct = list(dict.fromkeys(target))
    distinctive = [ch for ch in distinct if ch not in GENERIC_MAP_CHARS]
    pool = distinctive or distinct
    need = max(1, min(min_chars, len(pool)))
    hit = sum(1 for ch in pool if ch in name)
    return hit >= need
