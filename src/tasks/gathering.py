"""采集路线执行与成果统计框架。

流程：到达带 gather_seconds > 0 的航点后，在交互提示区域 OCR 检测 "F" 提示，
按住 F 采集 N 秒，随后 OCR 左侧收获提示区解析采集物名称与数量并写入统计库。
画面区域坐标（interact_roi / loot_roi）支持后续实测后通过接口或界面直接校准。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
import time
from uuid import uuid4


# 1920×1080 客户区实测标定坐标 [x1, y1, x2, y2]：
# - interact_roi: 覆盖中间偏右 F 键帽 (1120, 556) 及 1~4 条滚动交互选项；
# - loot_roi: 覆盖画面最左侧收获提示区（加杜莲x1 / 尘石x8），避开上方 y<=440 挑战目标区。
DEFAULT_GATHER_CONFIG = {
    'interact_roi': [1100, 530, 1460, 740],
    'loot_roi': [25, 490, 380, 770],
    'interact_key': 'f',
    'prompt_text': 'F',
    'default_gather_seconds': 2.0,
    'prompt_wait_timeout': 4.0,
    'loot_read_delay': 0.6,
    'calibrated': True,
}

INTERACT_F_TEMPLATE_REL = 'images/interact_f_key.png'
INTERACT_F_THRESHOLD = 0.88
_INTERACT_F_CACHE: dict[str, object] = {}

_GATHER_LOCK = threading.RLock()
_LOOT_PREFIX = re.compile(r'^(?:获得|拾取|采集获得|已获得|获取)[:：\s]*')
_LOOT_QTY = re.compile(r'^(?P<name>.+?)\s*(?:[×xX\*＋+]\s*(?P<count>\d+)|(?P<count2>\d+)\s*个)\s*$')


def _valid_roi(roi) -> list[int]:
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise ValueError('识别区域必须为 4 个像素坐标 [x1, y1, x2, y2]。')
    vals = []
    for v in roi:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError('识别区域坐标必须为有效数字。')
        vals.append(int(round(v)))
    x1, y1, x2, y2 = vals
    if not (0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080):
        raise ValueError('识别区域须落在 1920×1080 画面内且满足 x1 < x2、y1 < y2。')
    return [x1, y1, x2, y2]


def normalize_gather_config(raw: dict | None, *, base: dict | None = None) -> dict:
    cfg = deepcopy(base or DEFAULT_GATHER_CONFIG)
    if not isinstance(raw, dict):
        return cfg
    if 'interact_roi' in raw:
        cfg['interact_roi'] = _valid_roi(raw['interact_roi'])
    if 'loot_roi' in raw:
        cfg['loot_roi'] = _valid_roi(raw['loot_roi'])
    if 'interact_key' in raw:
        key = str(raw['interact_key'] or '').strip().lower()
        if not key or len(key) > 12:
            raise ValueError('交互按键不能为空且不超过 12 个字符。')
        cfg['interact_key'] = key
    if 'prompt_text' in raw:
        text = str(raw['prompt_text'] or '').strip()
        if not text or len(text) > 24:
            raise ValueError('交互提示识别字不能为空且不超过 24 个字符。')
        cfg['prompt_text'] = text
    for field, lo, hi, label in (
        ('default_gather_seconds', 0.1, 30.0, '默认采集时长'),
        ('prompt_wait_timeout', 0.5, 15.0, '等待交互提示超时'),
        ('loot_read_delay', 0.1, 5.0, '收获读取延迟'),
    ):
        if field in raw:
            val = raw[field]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= val <= hi:
                raise ValueError(f'{label}须在 {lo:g}～{hi:g} 秒之间。')
            cfg[field] = round(float(val), 2)
    if 'calibrated' in raw and isinstance(raw['calibrated'], bool):
        cfg['calibrated'] = raw['calibrated']
    elif 'interact_roi' in raw or 'loot_roi' in raw:
        cfg['calibrated'] = True
    return cfg


def crop_roi(frame, roi):
    """按 [x1, y1, x2, y2] 安全裁切客户区画面；异常时返回 None。"""
    if frame is None or not hasattr(frame, 'shape') or len(frame.shape) < 2:
        return None
    h, w = int(frame.shape[0]), int(frame.shape[1])
    x1, y1, x2, y2 = _valid_roi(roi)
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def _extract_ocr_boxes(ocr_result, *, min_confidence: float = 0.50) -> list[dict]:
    """统一解析本地 OcrBox / dict / tuple / str，返回 [{'text', 'y', 'conf'}, ...]。"""
    if not ocr_result:
        return []
    out = []
    for item in ocr_result:
        text = ''
        conf = 1.0
        cy = 0.0
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get('text') or item.get('name') or item.get('label') or '').strip()
            conf = float(item.get('confidence', item.get('score', 1.0)) or 1.0)
            cy = float(item.get('y', 0.0) or 0.0)
        elif hasattr(item, 'name'):
            text = str(getattr(item, 'name', '') or '').strip()
            try:
                conf = float(getattr(item, 'confidence', 1.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            try:
                cy = float(getattr(item, 'y', 0.0) or 0.0) + float(getattr(item, 'height', 0.0) or 0.0) * 0.5
            except (TypeError, ValueError):
                cy = 0.0
        elif isinstance(item, (list, tuple)) and item:
            text = str(item[1] if len(item) >= 2 and isinstance(item[1], str) else item[0]).strip()
            if len(item) >= 3 and isinstance(item[2], (int, float)):
                conf = float(item[2])
        else:
            text = str(item).strip()
        if text and conf >= min_confidence:
            out.append({'text': text, 'y': cy, 'conf': conf})
    return out


def _extract_ocr_texts(ocr_result) -> list[str]:
    return [row['text'] for row in _extract_ocr_boxes(ocr_result)]


def load_interact_f_template(assets_dir: Path | None = None):
    """加载交互菜单 F 键帽灰度模板（24×24），缺失或非 OpenCV 环境返回 None。"""
    import cv2
    import numpy as np
    candidates = []
    if assets_dir is not None:
        candidates.append(Path(assets_dir) / INTERACT_F_TEMPLATE_REL)
    # 自动定位 data/assets/images/interact_f_key.png
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / 'data' / 'assets' / INTERACT_F_TEMPLATE_REL)
        candidates.append(parent / 'assets' / INTERACT_F_TEMPLATE_REL)
    for path in candidates:
        key = str(path)
        if key in _INTERACT_F_CACHE:
            return _INTERACT_F_CACHE[key]
        if path.is_file():
            data = np.fromfile(key, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                _INTERACT_F_CACHE[key] = img
                return img
    return None


def _match_interact_f_keycap(patch, template=None) -> tuple[bool, float, float | None]:
    """在交互区左侧条带匹配 F 键帽图标，返回 (命中, 最高分, 键帽中心相对 y)。"""
    if patch is None or not hasattr(patch, 'shape') or len(patch.shape) < 2:
        return False, 0.0, None
    try:
        import cv2
        import numpy as np
        if not isinstance(patch, np.ndarray) or patch.dtype != np.uint8:
            return False, 0.0, None
        tpl = template if template is not None else load_interact_f_template()
        if tpl is None:
            return False, 0.0, None
        th, tw = tpl.shape[:2]
        # F 键帽始终在交互菜单左侧 80px 内
        strip_w = min(patch.shape[1], max(tw + 8, 80))
        if patch.shape[0] < th or strip_w < tw:
            return False, 0.0, None
        gray = cv2.cvtColor(patch[:, :strip_w], cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch[:, :strip_w]
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        return score >= INTERACT_F_THRESHOLD, score, float(max_loc[1]) + th * 0.5
    except Exception:
        return False, 0.0, None


def read_interact_menu(frame, ocr_fn, config: dict | None = None, *, f_template=None) -> dict:
    """读取交互菜单状态：是否出现 F 键帽/提示、当前激活选项与全部可见选项列表。"""
    cfg = normalize_gather_config(config)
    patch = crop_roi(frame, cfg['interact_roi'])
    if patch is None:
        return {'found': False, 'f_keycap': False, 'f_score': 0.0, 'options': [], 'texts': []}
    f_ok, f_score, f_y = _match_interact_f_keycap(patch, template=f_template)
    boxes = _extract_ocr_boxes(ocr_fn(patch)) if ocr_fn is not None else []
    texts = [b['text'] for b in boxes]
    needle = cfg['prompt_text'].casefold()
    ocr_f = any(needle in line.casefold() for line in texts)
    options = []
    for b in sorted(boxes, key=lambda r: r['y']):
        if b['text'].casefold() == needle:
            continue
        active = bool(f_ok and f_y is not None and abs(b['y'] - f_y) <= 22.0)
        options.append({'text': b['text'], 'y': round(b['y'], 1), 'active': active})
    if options and not any(o['active'] for o in options) and (f_ok or ocr_f):
        options[0]['active'] = True
    return {
        'found': bool(f_ok or ocr_f),
        'f_keycap': f_ok,
        'f_score': round(f_score, 3),
        'options': options,
        'texts': texts,
    }


def detect_interact_prompt(frame, ocr_fn, config: dict | None = None) -> tuple[bool, list[str]]:
    """在交互提示区域检测 F 键帽模板或目标按键 OCR 提示（默认 'F'）。"""
    menu = read_interact_menu(frame, ocr_fn, config)
    return menu['found'], menu['texts']


def fast_read_interact_menu(
    frame,
    ocr_fn,
    config: dict | None = None,
    *,
    force_ocr: bool = False,
    f_template=None,
) -> dict:
    """轻量读取交互菜单：先做 <1ms F 键帽模板匹配，命中或 force_ocr 时再跑局部 OCR。"""
    cfg = normalize_gather_config(config)
    patch = crop_roi(frame, cfg['interact_roi'])
    if patch is None:
        return {'found': False, 'f_keycap': False, 'f_score': 0.0, 'options': [], 'texts': []}
    f_ok, f_score, _ = _match_interact_f_keycap(patch, template=f_template)
    if not f_ok and not force_ocr:
        return {'found': False, 'f_keycap': False, 'f_score': round(f_score, 3), 'options': [], 'texts': []}
    return read_interact_menu(frame, ocr_fn, cfg, f_template=f_template)


def extract_interact_option_text(menu: dict | None) -> str:
    """从 read_interact_menu 结果中提取当前激活（或首个）交互选项文字。"""
    if not isinstance(menu, dict) or not menu.get('found'):
        return ''
    options = menu.get('options') or ()
    for opt in options:
        if isinstance(opt, dict) and opt.get('active'):
            text = str(opt.get('text') or '').strip()
            if text:
                return text[:80]
    for opt in options:
        text = str((opt.get('text') if isinstance(opt, dict) else opt) or '').strip()
        if text:
            return text[:80]
    return ''


def _norm_interact_text(text: str) -> str:
    return re.sub(r'[\s·•\-—:：\[\]【】()（）]+', '', str(text or '')).casefold()


def interact_menu_matches(menu: dict | None, expected_item: str = '') -> bool:
    """判断交互菜单是否出现 F 提示且命中预期采集物文字（允许少量 OCR 单字误差）。"""
    if not isinstance(menu, dict) or not menu.get('found'):
        return False
    target = _norm_interact_text(expected_item)
    if not target:
        return True
    candidates = []
    for opt in menu.get('options') or ():
        t = str((opt.get('text') if isinstance(opt, dict) else opt) or '').strip()
        if t:
            candidates.append(t)
    for t in menu.get('texts') or ():
        s = str(t or '').strip()
        if s and s not in candidates:
            candidates.append(s)
    if not candidates:
        return False
    for raw in candidates:
        norm = _norm_interact_text(raw)
        if not norm:
            continue
        if target in norm or (len(norm) >= 2 and norm in target):
            return True
        if len(target) >= 2:
            common = sum(1 for ch in set(target) if ch in norm)
            if common >= max(2, math.ceil(len(set(target)) * 0.6)):
                return True
    return False


def parse_loot_lines(lines: list[str]) -> list[dict]:
    """解析画面左侧收获提示文本，返回 [{'item': 名称, 'count': 数量}, ...]。"""
    merged: dict[str, int] = {}
    for raw in lines or ():
        line = _LOOT_PREFIX.sub('', str(raw or '').strip())
        if not line:
            continue
        m = _LOOT_QTY.match(line)
        if not m:
            continue
        name = m.group('name').strip(' ·-—:：[]【】()（）')
        count = int(m.group('count') or m.group('count2') or 0)
        if not name or count <= 0 or count > 9999:
            continue
        merged[name] = merged.get(name, 0) + count
    return [{'item': k, 'count': v} for k, v in merged.items()]


@dataclass(frozen=True)
class GatherResult:
    prompt_found: bool
    items: tuple[dict, ...]
    gather_seconds: float
    prompt_texts: tuple[str, ...] = ()
    loot_texts: tuple[str, ...] = ()


class GatherStore:
    """采集配置与成果记录持久化（隔离存放在对应版本的 data 目录下）。"""
    def __init__(self, root: Path):
        self.root = Path(root)
        self.out_dir = self.root / 'special_kibo_outputs'
        self.config_path = self.out_dir / 'gather_config.json'
        self.records_path = self.out_dir / 'gather_records.json'

    def load_config(self) -> dict:
        with _GATHER_LOCK:
            if not self.config_path.is_file():
                return deepcopy(DEFAULT_GATHER_CONFIG)
            try:
                raw = json.loads(self.config_path.read_text(encoding='utf-8'))
                return normalize_gather_config(raw)
            except (OSError, ValueError, TypeError):
                return deepcopy(DEFAULT_GATHER_CONFIG)

    def save_config(self, patch: dict) -> dict:
        with _GATHER_LOCK:
            current = self.load_config()
            updated = normalize_gather_config(patch, base=current)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.config_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(self.config_path)
            return updated

    def _read_records(self) -> list[dict]:
        if not self.records_path.is_file():
            return []
        try:
            data = json.loads(self.records_path.read_text(encoding='utf-8'))
            rows = data.get('records', []) if isinstance(data, dict) else []
            return [r for r in rows if isinstance(r, dict)]
        except (OSError, ValueError, TypeError):
            return []

    def _write_records(self, records: list[dict]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        payload = {'schema_version': 1, 'records': records[-1000:]}
        tmp = self.records_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(self.records_path)

    def append_record(
        self,
        *,
        map_id: str,
        route_id: str,
        route_name: str,
        waypoint_name: str,
        items: list[dict],
        gather_seconds: float,
        prompt_found: bool,
    ) -> dict:
        entry = {
            'id': f'g-{uuid4().hex[:10]}',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'map_id': str(map_id or ''),
            'route_id': str(route_id or ''),
            'route_name': str(route_name or route_id or ''),
            'waypoint_name': str(waypoint_name or ''),
            'items': [{'item': str(r['item']), 'count': int(r['count'])} for r in items if r.get('item') and int(r.get('count', 0)) > 0],
            'gather_seconds': round(float(gather_seconds), 2),
            'prompt_found': bool(prompt_found),
        }
        with _GATHER_LOCK:
            rows = self._read_records()
            rows.append(entry)
            self._write_records(rows)
        return entry

    def clear_records(self) -> None:
        with _GATHER_LOCK:
            self._write_records([])

    def summary(self, map_id: str | None = None) -> dict:
        with _GATHER_LOCK:
            rows = self._read_records()
        if map_id:
            rows = [r for r in rows if r.get('map_id') == map_id]
        by_item: dict[str, dict] = {}
        total_items = 0
        for row in rows:
            ts = row.get('timestamp') or ''
            mid = row.get('map_id') or ''
            for item_row in row.get('items') or ():
                name = str(item_row.get('item') or '').strip()
                cnt = int(item_row.get('count') or 0)
                if not name or cnt <= 0:
                    continue
                total_items += cnt
                bucket = by_item.setdefault(name, {'item': name, 'total_count': 0, 'actions': 0, 'last_at': '', 'maps': []})
                bucket['total_count'] += cnt
                bucket['actions'] += 1
                if ts > bucket['last_at']:
                    bucket['last_at'] = ts
                if mid and mid not in bucket['maps']:
                    bucket['maps'].append(mid)
        ranked = sorted(by_item.values(), key=lambda x: (-x['total_count'], -x['actions'], x['item']))
        recent = list(reversed(rows[-100:]))
        return {
            'total_actions': len(rows),
            'total_items': total_items,
            'unique_items': len(ranked),
            'by_item': ranked,
            'recent': recent,
        }


def execute_gather_action(
    *,
    gather_seconds: float,
    gather_item: str = '',
    capture_fn,
    ocr_fn,
    hold_key_fn,
    sleep_fn=time.sleep,
    clock_fn=time.perf_counter,
    store: GatherStore | None = None,
    map_id: str = '',
    route_id: str = '',
    route_name: str = '',
    waypoint_name: str = '',
    config: dict | None = None,
    max_repeats: int = 1,
) -> GatherResult:
    """到达采集点后执行：检测 F 提示 -> 按 F 采集 N 秒 -> OCR 左侧收获区 -> 记入采集成果。"""
    cfg = normalize_gather_config(config or (store.load_config() if store else None))
    duration = float(gather_seconds if gather_seconds and gather_seconds > 0 else cfg['default_gather_seconds'])
    deadline = clock_fn() + cfg['prompt_wait_timeout']
    prompt_found = False
    prompt_texts: list[str] = []
    while clock_fn() <= deadline:
        frame = capture_fn() if capture_fn else None
        menu = read_interact_menu(frame, ocr_fn, cfg)
        texts = menu['texts']
        if texts:
            prompt_texts = texts
        if interact_menu_matches(menu, gather_item):
            prompt_found = True
            break
        sleep_fn(0.2)
    if not prompt_found:
        if store is not None:
            store.append_record(
                map_id=map_id, route_id=route_id, route_name=route_name,
                waypoint_name=waypoint_name, items=[], gather_seconds=0.0, prompt_found=False,
            )
        return GatherResult(False, (), 0.0, tuple(prompt_texts), ())
    def _read_loot(frame):
        loot_patch = crop_roi(frame, cfg['loot_roi'])
        texts = _extract_ocr_texts(ocr_fn(loot_patch)) if (loot_patch is not None and ocr_fn is not None) else []
        return texts, parse_loot_lines(texts)

    # 支持同一采集点有多条采集项（如 3 个「加杜莲」）：按 F 后顶部选项消失、下方自动上滚；
    # 若是非采集交互（按 F 后选项列表与数量无变化且无新收获），自动停止避免死循环。
    merged: dict[str, int] = {}
    all_loot_texts: list[str] = []
    total_duration = 0.0
    repeats = max(1, int(max_repeats))
    for step in range(repeats):
        if step > 0:
            cur = capture_fn() if capture_fn else None
            menu_now = read_interact_menu(cur, ocr_fn, cfg)
            if not interact_menu_matches(menu_now, gather_item):
                break
        if hold_key_fn is not None:
            hold_key_fn(cfg['interact_key'], duration)
        else:
            sleep_fn(duration)
        total_duration += duration
        sleep_fn(cfg['loot_read_delay'])
        after = capture_fn() if capture_fn else None
        loot_texts, parsed_step = _read_loot(after)
        if loot_texts:
            all_loot_texts = loot_texts
        for row in parsed_step:
            merged[row['item']] = merged.get(row['item'], 0) + int(row['count'])
        if repeats > 1 and not parsed_step:
            # 非采集交互（无收获产出）不再盲目连按
            break
    parsed = [{'item': k, 'count': v} for k, v in merged.items()]
    if not parsed and gather_item.strip():
        parsed = [{'item': gather_item.strip(), 'count': 1}]
    if store is not None:
        store.append_record(
            map_id=map_id, route_id=route_id, route_name=route_name,
            waypoint_name=waypoint_name, items=parsed, gather_seconds=total_duration, prompt_found=True,
        )
    return GatherResult(True, tuple(parsed), total_duration, tuple(prompt_texts), tuple(all_loot_texts))
