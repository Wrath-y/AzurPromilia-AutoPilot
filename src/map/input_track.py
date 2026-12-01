"""v1 手飞输入轨：只校验证据，不从航点推导输入，也不操作设备。"""
from __future__ import annotations

import re
from bisect import bisect_left
from copy import deepcopy

from src.map.input_origin import ORIGIN_ISSUE, POLICY, track_origin

KEYS = ('W', 'A', 'S', 'D', 'Shift', 'Space', 'Ctrl', 'T')
PHASES = ('air', 'ground', 'unknown')
MAX_TIME = 1800.
MAX_SAMPLES = 4096
MAX_INTERVALS = 8192
MAX_TURNS = 32768
MAX_SAMPLE_GAP = 5.0
_ID = re.compile(r'[A-Za-z0-9_-]{1,80}')


def _require(test, message):
    if not test:
        raise ValueError('输入轨：' + message)


def number(v, lo, hi):
    # 先限制范围，避免任意长 int 转 float 溢出；同时拒绝布尔、NaN 和无穷。
    return type(v) in (float, int) and lo <= v <= hi


def _fields(row, required, optional=()):
    _require(type(row) is dict and required <= row.keys() <= required.union(optional), '对象有未知或缺失字段')


def validate_input_track(raw):
    """严格校验后返回深副本；部分采集失败的证据也能保存，但不能据此放行。"""
    _fields(raw, {'version', 'reference_speed', 'duration', 'samples', 'intervals', 'turns', 'turn_source', 'issues'},
            {'ground_reference_speed', 'origin_policy'})
    _require('origin_policy' not in raw or raw['origin_policy'] == POLICY, '未知原点证据规则')
    _require(type(raw['version']) is int and raw['version'] == 1, '未知版本')
    for key in ('reference_speed', 'ground_reference_speed'):
        _require(raw.get(key) is None or number(raw[key], 1, 9999), f'{key} 应为 1～9999 的面板值或 null')
    duration = raw['duration']
    _require(number(duration, 0, MAX_TIME), '时长不在 0～1800 秒内')
    for key, cap in (('samples', MAX_SAMPLES), ('intervals', MAX_INTERVALS), ('turns', MAX_TURNS), ('issues', 64)):
        _require(type(raw[key]) is list and len(raw[key]) <= cap, f'{key} 格式或容量无效')
    _require(all(type(s) is str and 0 < len(s) <= 160 for s in raw['issues']), '问题说明格式无效')
    _require(raw['turn_source'] in ('raw_relative', 'unavailable'), '未知的转向来源')
    _require(raw['turn_source'] == 'raw_relative' or not raw['turns'], '无可靠来源时不能含转向')
    bounds = {}
    last_t, last_seg = -1, -1
    for row in raw['samples']:
        _fields(row, {'t', 'x', 'y', 'phase', 'segment'}, {'heading'})
        t, seg = row['t'], row['segment']
        _require(number(t, 0, duration) and t > last_t, '样本时间必须严格递增')
        _require(type(seg) is int and 0 <= seg <= 65535 and seg >= last_seg, '样本分段无效或倒序')
        _require(all(number(row[k], -100000, 100000) for k in ('x', 'y')) and row['phase'] in PHASES, '位置或阶段无效')
        _require('heading' not in row or number(row['heading'], -360, 360), '航向无效')
        bounds[seg] = (bounds.get(seg, (t, t))[0], t)
        last_t, last_seg = t, seg
    def clock(row, key):
        seg = row['segment']
        _require(type(seg) is int and seg in bounds and number(row[key], *bounds[seg]), '动作不在本分段的实测范围内')
    ids, ends = set(), {}
    last_t = -1
    for row in raw['intervals']:
        _fields(row, {'id', 'key', 'start', 'end', 'phase', 'segment'})
        rid, key, a, b = (row[k] for k in ('id', 'key', 'start', 'end'))
        _require(type(rid) is str and _ID.fullmatch(rid) and rid not in ids, '动作 ID 无效或重复')
        ids.add(rid)
        _require(key in KEYS and row['phase'] in (*PHASES, 'takeoff', 'landing'), '不支持的动作键或阶段')
        _require((row['phase']!='takeoff' or key=='Space') and (row['phase']!='landing' or key in ('Ctrl', 'T')), '起落手势与按键不符')
        clock(row, 'start'); clock(row, 'end')
        _require(last_t <= a < b and a >= ends.get((row['segment'], key), -1), '动作倒序、无时长或同键重叠')
        last_t = a
        ends[row['segment'], key] = b
    last_t = -1
    for row in raw['turns']:
        _fields(row, {'t', 'dx', 'dy', 'segment'})
        clock(row, 't')
        _require(row['t'] >= last_t and all(type(row[k]) is int and -2147483648 <= row[k] <= 2147483647
                                            for k in ('dx', 'dy')), '相对计数或时间无效')
        last_t = row['t']
    return deepcopy(raw)


def input_track_replay_issues(raw_or_none):
    """只给出证据层拒放原因；空列表不替代执行端对现场的安全检查。"""
    if raw_or_none is None:
        return ['旧航线没有输入轨，不能按输入回放。']
    try:
        raw = validate_input_track(raw_or_none)
    except ValueError as exc:
        return [str(exc)]
    issues = dict.fromkeys(raw['issues'])
    samples, actions = raw['samples'], raw['intervals']
    if len(samples) < 2 or samples[0]['t'] != 0 or samples[-1]['t'] != raw['duration']:
        issues['没有覆盖首尾的完整实测位置。'] = None
    origin = track_origin(raw)
    if origin is None:
        issues[ORIGIN_ISSUE] = None
    # 同一连续采集段内，可去掉第一次操作之前的定位收敛准备帧；绝不跨定位缺口接管。
    if any(b['segment'] != a['segment'] or b['t']-a['t'] > MAX_SAMPLE_GAP for a, b in zip(samples, samples[1:])):
        issues['实测位置有分段或时间缺口，不能连续回放。'] = None
    samples = samples[origin.index:] if origin is not None else samples
    if any(p['phase'] == 'unknown' for p in (*samples, *actions)):
        issues['部分输入或位置的空地阶段未确认。'] = None
    transitions = [(q['segment'], q['t'], 'takeoff' if q['phase']=='air' else 'landing')
                   for p,q in zip(samples, samples[1:]) if p['segment']==q['segment'] and
                   {p['phase'],q['phase']}=={'air','ground'}]
    gestures = {}
    for row in actions:
        if row['phase'] in ('landing','takeoff'):
            gestures.setdefault((row['segment'],row['phase']), []).append(row)
    gesture_starts = {k:[r['start'] for r in rows] for k,rows in gestures.items()}
    for seg, t, kind in transitions:
        key = seg,kind
        i = bisect_left(gesture_starts.get(key, ()), t)-1
        if i < 0 or t > gestures[key][i]['end']+.35:
            issues['空地切换未观测到对应的起飞或降落手势。'] = None
    if not actions:
        issues['没有可靠的按键区间。'] = None
    if raw['turn_source'] != 'raw_relative':
        issues['缺少可靠相对转向来源。'] = None
    if raw.get('reference_speed') is None and any(p['key'] in ('W', 'A', 'S', 'D') and p['phase'] == 'air' for p in actions):
        issues['缺少空中平移参考速度。'] = None
    return list(issues)
