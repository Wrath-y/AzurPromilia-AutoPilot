"""录制的独立升降草稿：原始键鼠始终保留，只在明确选跟飞时消费。"""
from bisect import bisect_left, bisect_right
import math

from src.map.input_track import MAX_SAMPLE_GAP, number
from src.map.recorded_route_edit import source_digest


_KEYS = ('Space', 'Ctrl')
_FLOAT_SLOP = 1e-8


def _actions(track):
    return [a for a in track['intervals'] if a['key'] in _KEYS]


def _editable(track):
    actions = _actions(track)
    first_space = next((row['id'] for row in actions if row['key'] == 'Space'), None)
    # 相邻同键属于一个物理长按；不把起飞尾段或其它合并动作拆出单独编辑。
    adjacent = set()
    last = {}
    for action in actions:
        key = action['key']
        previous = last.get(key)
        if previous is not None and previous['end'] == action['start']:
            adjacent.update((previous['id'], action['id']))
        last[key] = action
    return {a['id']: a for a in actions if a['phase'] == 'air' and a['id'] != first_space and a['id'] not in adjacent}


def canonical_vertical(track, overlay):
    if (not track or type(overlay) is not dict or set(overlay) != {'version','source_digest','overrides'}
            or type(overlay['version']) is not int or overlay['version'] != 1):
        raise ValueError('升降编辑需要完整录制和正确版本。')
    if overlay['source_digest'] != source_digest(track):
        raise ValueError('升降编辑对应的原始录制已变化。')
    if track['issues']:
        raise ValueError('原录制存在证据缺口，不能编辑升降。')
    editable = _editable(track)
    rows = overlay['overrides']
    if type(rows) is not list or not 1 <= len(rows) <= len(editable):
        raise ValueError('升降编辑条数无效。')
    effective = {}
    samples = track['samples']
    times = [p['t'] for p in samples]
    for row in rows:
        if (type(row) is not dict or set(row) != {'source_id','start','seconds'}
                or type(row['source_id']) is not str or row['source_id'] not in editable
                or row['source_id'] in effective):
            raise ValueError('只可编辑独立空中升降；起飞、落地和合并长按保持原样。')
        key, start, seconds = row['source_id'], row['start'], row['seconds']
        if not number(start,0.,track['duration']) or not number(seconds,.05,15.):
            raise ValueError('起始位置须在录制时间内，持续时间须为 0.05–15 秒。')
        original = editable[key]
        end = start+seconds
        if not any(a['key']=='W' and a['phase']=='air' and a['segment']==original['segment']
                   and a['start'] <= start and end <= a['end']+_FLOAT_SLOP for a in track['intervals']):
            raise ValueError('编辑后的升降必须在同一空中连续前进段内。')
        left, right = bisect_right(times,start)-1, bisect_left(times,end-_FLOAT_SLOP)
        if (left < 0 or right >= len(samples) or left >= right or any(
                a['phase'] != 'air' or b['phase'] != 'air' or a['segment'] != original['segment']
                or b['segment'] != original['segment'] or b['t']-a['t'] > MAX_SAMPLE_GAP
                for a,b in zip(samples[left:right],samples[left+1:right+1]))):
            raise ValueError('升降位置缺少连续空中实测样本。')
        effective[key] = dict(source_id=key,start=float(start),seconds=float(seconds))
    previous = -math.inf
    for action in _actions(track):
        row = effective.get(action['id'])
        start, end = (row['start'],row['start']+row['seconds']) if row else (action['start'],action['end'])
        if start < previous-_FLOAT_SLOP:
            raise ValueError('升降动作不能重叠或改变原顺序。')
        previous = end
    return dict(version=1,source_digest=overlay['source_digest'],
                overrides=[effective[a['id']] for a in _actions(track) if a['id'] in effective])


def preview_vertical(route, source_id, start, seconds, *, world_map):
    from src.map.patrol_routes import validate_route
    original = validate_route(route, world_map).to_dict()
    track = original.get('input_track')
    editable = _editable(track) if track else {}
    if source_id not in editable:
        raise ValueError('该动作不能单独编辑；起飞、落地和合并长按保持原样。')
    if (start is None) != (seconds is None):
        raise ValueError('请填写完整的起始位置和持续时间，或一起恢复原值。')
    current = [r for r in original.get('recorded_vertical',{}).get('overrides',[]) if r['source_id'] != source_id]
    a = editable[source_id]
    same = (type(start) in (int, float) and type(seconds) in (int, float)
            and start == a['start'] and math.isclose(seconds,a['end']-a['start'],abs_tol=1e-8))
    if start is not None and not same:
        current.append(dict(source_id=source_id,start=start,seconds=seconds))
    original.pop('recorded_vertical',None)
    if current:
        original['recorded_vertical'] = dict(version=1,source_digest=source_digest(track),overrides=current)
    return {'ok':True,'route':validate_route(original,world_map).to_dict()}
