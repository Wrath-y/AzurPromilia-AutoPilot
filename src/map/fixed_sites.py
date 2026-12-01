"""固定来源点表的只读加载与保守关联；目录缺项不否定真实发现。

调用方在启动时调用一次 ``load_fixed_sites``，把返回的快照交给 journal。
两个关联 helper 只消费该快照，不读盘、不联网，不改变导航的每米单位。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_SITES = 4096
MAX_CANDIDATES = 16
MAX_MAP_COORDINATE = 32768.0
PROJECTION_TOLERANCE = .11
PROJECTION = {
    'id': 'ap-map-8k-pixel-center-v1', 'width': 8192, 'height': 8192,
    'formula': 'x=pixel_x-4096;y=4096-pixel_y',
}
COVERAGE = 'source_snapshot_not_exhaustive'
BOSS_KINDS = frozenset(('boss_world', 'boss_elite', 'boss_minor'))
PUZZLE_KINDS = frozenset(('exploration_challenge', 'kibo_puzzle'))
SITE_KINDS = BOSS_KINDS | PUZZLE_KINDS | {'egg', 'habitat'}
_MAP_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z')
_SHA256 = re.compile(r'[a-fA-F0-9]{64}\Z')
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {
    f'{name}{number}' for name in ('COM', 'LPT') for number in range(1, 10)
}


class _Invalid(ValueError):
    """仅在模块内部传递固定短原因，不将路径或原始异常暴露给调用方。"""


def _require(condition, reason):
    if not condition:
        raise _Invalid(reason)


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _vector(value, length, *, bound=None):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    if not all(_finite(v) and (bound is None or abs(v) <= bound) for v in value):
        return None
    return tuple(float(v) for v in value)


def _text(value, limit):
    return (isinstance(value, str) and 0 < len(value) <= limit and bool(value.strip())
            and not any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value))


def _map_id(value):
    return isinstance(value, str) and bool(_MAP_ID.fullmatch(value)) and value.upper() not in _RESERVED


def _empty(status, reason, map_id):
    return dict(status=status, reason=reason, map_id=map_id if _map_id(map_id) else None,
                sites=(), eggs=(), bosses=(), habitats=(), puzzles=(), fingerprint=None)


def _catalog_path(data_root, map_id):
    _require(_map_id(map_id), 'invalid_map_id')
    root = Path(data_root)
    _require('..' not in root.parts, 'unsafe_path')
    # UNC/设备路径会访问远端或特殊设备，不属于本地数据根。
    _require(not str(root).startswith(('\\\\', '//')), 'unsafe_path')
    _require(not any(':' in part for part in root.parts if part != root.anchor), 'unsafe_path')
    return Path(os.path.abspath(root)) / 'assets' / 'map' / 'fixed_sites' / f'{map_id}.json'


def _path_state(path):
    """自根逐级 lstat，拒绝所有祖先链接、Windows junction/reparse 和特殊文件。"""
    states = []
    components = (*reversed(path.parents), path)
    for component in components:
        info = component.lstat()
        _require(not stat.S_ISLNK(info.st_mode)
                 and not (getattr(info, 'st_file_attributes', 0) & 0x400), 'unsafe_path')
        _require(stat.S_ISREG(info.st_mode) if component == path else stat.S_ISDIR(info.st_mode),
                 'not_regular_file' if component == path else 'unsafe_path')
        states.append(info)
    return states


def _identity(info):
    # Windows lstat/fstat 的 ctime 语义曾不一致；这里只比较文件身份。
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)


def _same_file(before, after):
    return (_identity(before) == _identity(after) and before.st_size == after.st_size
            and before.st_mtime_ns == after.st_mtime_ns)


def _read_snapshot(path, before):
    _require(before[-1].st_size <= MAX_FILE_BYTES, 'file_too_large')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        opened = os.fstat(stream.fileno())
        _require(stat.S_ISREG(opened.st_mode)
                 and not (getattr(opened, 'st_file_attributes', 0) & 0x400), 'unsafe_path')
        _require(_same_file(before[-1], opened), 'file_changed')
        current = _path_state(path)
        _require([_identity(info) for info in before] == [_identity(info) for info in current]
                 and _same_file(current[-1], opened), 'file_changed')
        raw = stream.read(MAX_FILE_BYTES + 1)  # 唯一一次内容读取；不信任预读 stat 大小。
        _require(len(raw) <= MAX_FILE_BYTES, 'file_too_large')
        _require(len(raw) == opened.st_size and _same_file(opened, os.fstat(stream.fileno())),
                 'file_changed')
        after = _path_state(path)
        _require([_identity(info) for info in before] == [_identity(info) for info in after]
                 and _same_file(opened, after[-1]), 'file_changed')
    return raw


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'duplicate_json_key')
        result[key] = value
    return result


def _nonfinite_constant(_value):
    raise _Invalid('nonfinite_json')


def _finite_json(value, depth=0):
    _require(depth <= 16, 'json_too_deep')
    if isinstance(value, dict):
        for child in value.values():
            _finite_json(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _finite_json(child, depth + 1)
    elif type(value) is float:
        _require(math.isfinite(value), 'nonfinite_json')
    elif type(value) is int:
        _require(abs(value) <= 2**53 - 1, 'integer_out_of_range')


def _validate(document, map_id):
    _require(isinstance(document, dict), 'invalid_schema')
    _require(type(document.get('schema')) is int and document['schema'] == 1, 'invalid_schema')
    _require(document.get('map_id') == map_id, 'map_id_mismatch')
    source = document.get('source')
    _require(isinstance(source, dict), 'invalid_source')
    _require(_text(source.get('url'), 2048), 'invalid_source_url')
    url = urlsplit(source['url'])
    _require(url.scheme in ('http', 'https') and bool(url.hostname)
             and url.username is None and url.password is None, 'invalid_source_url')
    _require(isinstance(source.get('sha256'), str) and bool(_SHA256.fullmatch(source['sha256'])),
             'invalid_source_sha256')
    _require(source.get('version') == '0.3.0' and _text(source.get('acquired_at'), 128), 'invalid_source')
    projection = document.get('projection')
    _require(isinstance(projection, dict) and all(projection.get(k) == v for k, v in PROJECTION.items())
             and type(projection.get('width')) is int and type(projection.get('height')) is int,
             'invalid_projection')
    _require(document.get('coverage') == COVERAGE, 'invalid_coverage')
    entries = document.get('sites')
    _require(isinstance(entries, list) and len(entries) <= MAX_SITES, 'invalid_sites_count')
    sites, source_ids, site_ids = [], set(), set()
    for entry in entries:
        _require(isinstance(entry, dict), 'invalid_site')
        site_id, source_id, kind = entry.get('site_id'), entry.get('source_id'), entry.get('kind')
        _require(_text(site_id, 160), 'invalid_site_id')
        _require(type(source_id) is int and source_id >= 0, 'invalid_source_id')
        _require(source_id not in source_ids and site_id not in site_ids, 'duplicate_site_id')
        _require(isinstance(kind, str) and kind in SITE_KINDS, 'invalid_site_kind')
        _require(_text(entry.get('name'), 512), 'invalid_site_name')
        position = _vector(entry.get('position'), 2, bound=MAX_MAP_COORDINATE)
        pixel = _vector(entry.get('source_pixel'), 2, bound=MAX_MAP_COORDINATE)
        world = _vector(entry.get('source_world'), 3)
        _require(position is not None and pixel is not None and world is not None, 'invalid_coordinates')
        _require(abs(position[0] - (pixel[0] - 4096)) <= PROJECTION_TOLERANCE + 1e-9
                 and abs(position[1] - (4096 - pixel[1])) <= PROJECTION_TOLERANCE + 1e-9,
                 'projection_mismatch')
        _require('icon' in entry and (entry['icon'] is None or _text(entry['icon'], 512)), 'invalid_icon')
        category = entry.get('category')
        _require(isinstance(category, list) and len(category) == 2
                 and all(_text(v, 128) or (type(v) is int and v >= 0) for v in category), 'invalid_category')
        sites.append(dict(site_id=site_id, source_id=source_id, kind=kind, name=entry['name'],
                          position=list(position), source_pixel=list(pixel), source_world=list(world),
                          icon=entry['icon'], category=list(category)))
        source_ids.add(source_id)
        site_ids.add(site_id)
    return dict(status='ok', reason='loaded', map_id=map_id, schema=1,
                source={key: source[key] for key in ('url', 'sha256', 'version', 'acquired_at')},
                projection=dict(PROJECTION), coverage=COVERAGE, sites=tuple(sites),
                eggs=tuple(s for s in sites if s['kind'] == 'egg'),
                bosses=tuple(s for s in sites if s['kind'] in BOSS_KINDS),
                habitats=tuple(s for s in sites if s['kind'] == 'habitat'),
                puzzles=tuple(s for s in sites if s['kind'] in PUZZLE_KINDS))


def load_fixed_sites(data_root, map_id) -> dict:
    """读取固定路径的 schema 1 快照；缺失/无效均返回空分类和短原因，不写盘。

    ``fingerprint`` 是本次实际读取的完整 JSON 字节的 SHA256；与来源下载物的
    ``source.sha256`` 分开。成功后由调用方持有快照，禁止在逐帧路径重复调用。
    """
    try:
        path = _catalog_path(data_root, map_id)
        try:
            before = _path_state(path)
        except FileNotFoundError:
            return _empty('missing', 'not_found', map_id)
        raw = _read_snapshot(path, before)
        document = json.loads(raw.decode('utf-8'), object_pairs_hook=_object,
                              parse_constant=_nonfinite_constant)
        _finite_json(document)
        result = _validate(document, map_id)
        result['fingerprint'] = hashlib.sha256(raw).hexdigest()
        return result
    except _Invalid as exc:
        return _empty('invalid', str(exc), map_id)
    except (UnicodeError, ValueError, RecursionError):
        return _empty('invalid', 'invalid_json_or_path', map_id)
    except (OSError, TypeError, OverflowError):
        return _empty('invalid', 'unreadable_catalog', map_id)


def _entries(catalog, group, kinds):
    if not isinstance(catalog, dict) or catalog.get('status') != 'ok':
        return ()
    rows = catalog.get(group)
    if not isinstance(rows, (list, tuple)) or len(rows) > MAX_SITES:
        return ()
    return (row for row in rows if isinstance(row, dict) and isinstance(row.get('kind'), str)
            and row['kind'] in kinds and _text(row.get('site_id'), 160)
            and _vector(row.get('position'), 2, bound=MAX_MAP_COORDINATE) is not None)


def merge_boss_sites(existing, catalog) -> list:
    """保留旧 Boss 所有字段；1 地图单位内仅补目录身份，新增来源 Boss 按旧 kind 映射。"""
    merged = deepcopy(list(existing or ()))
    for site in _entries(catalog, 'bosses', BOSS_KINDS):
        matches = []
        for old in merged:
            point = _vector((old.get('x'), old.get('y')), 2) if isinstance(old, dict) else None
            if point is not None and math.dist(point, site['position']) <= 1.0 + 1e-9:
                matches.append(old)
        if matches:
            for old in matches:
                old.setdefault('catalog_site_id', site['site_id'])
                old.setdefault('catalog_kind', site['kind'])
        else:
            merged.append(dict(name=site.get('name', ''), x=site['position'][0], y=site['position'][1],
                               kind='minor' if site['kind'] == 'boss_minor' else 'teleport',
                               catalog_site_id=site['site_id'], catalog_kind=site['kind']))
    return merged


def _record_projection(record, units):
    """仅复验记录自己的原帧几何与位姿，不借用旧锚/历史帧/当前玩家位置。"""
    _require(record.get('player_pose_verified') is True, 'pose_unverified')
    pose = _vector(record.get('player_pose'), 2)
    error = record.get('player_pose_uncertainty_units')
    _require(pose is not None, 'pose_unavailable')
    _require(_finite(error) and 0 <= error / units <= 10., 'pose_uncertain')
    icon, scale = record.get('icon'), record.get('scale_assumption')
    _require(isinstance(icon, dict) and isinstance(scale, dict), 'missing_icon_geometry')
    offset, center = _vector(icon.get('pixel_offset'), 2), _vector(icon.get('center'), 2)
    size = record.get('frame_size')
    _require(offset is not None and center is not None and isinstance(size, (list, tuple))
             and len(size) == 2 and all(type(v) is int and 0 < v <= 16384 for v in size),
             'invalid_icon_geometry')
    _require(scale.get('north_up') is True, 'unsupported_orientation')
    radius, radius_m = scale.get('effective_radius_px'), scale.get('radius_m')
    _require(_finite(radius) and radius > 0 and _finite(radius_m) and radius_m > 0,
             'invalid_icon_scale')
    _require(type(icon.get('edge_clamped')) is bool and type(record.get('edge_clamped')) is bool,
             'invalid_edge_flag')
    # 延迟导入，单纯加载点表不导入图像/配准模块，更不会加载识别模型。
    from src.image.minimap_special_icon import minimap_icon_edge_clamped, minimap_icon_geometry
    from src.map.tracker import project_minimap_icon
    map_center, expected_radius = minimap_icon_geometry(*size)
    _require(abs(radius - expected_radius) <= 1e-6
             and math.dist(offset, (center[0] - map_center[0], center[1] - map_center[1])) <= .11,
             'icon_geometry_mismatch')
    edge = (record['edge_clamped'] or icon['edge_clamped']
            or minimap_icon_edge_clamped(offset, scale=size[1] / 1080.))
    projection = project_minimap_icon(offset, pixel_radius=radius, radius_m=radius_m,
        units_per_meter=units, pose=pose, pose_error=error, pose_verified=True, edge_clamped=edge)
    _require(projection.pose_usable and projection.apparent_distance_m is not None,
             'invalid_projection')
    return projection, offset


def _candidate(site):
    return dict(site_id=site['site_id'], source_id=site.get('source_id'),
                name=site.get('name', ''), kind=site['kind'])


def associate_egg_site(record, catalog, *, units_per_meter, source_fresh=False) -> dict:
    """返回目录关联推测，不修改 record，不生成测量、人工确认或 coordinate_anchor。

    ``source_fresh`` 默认 False；只能由调用方核验这条记录的原 capture_timestamp
    后显式设置 True。要求完整同帧 icon/scale/frame_size/pose/map_id 元数据，近中心
    还须 world_estimate 及其不确定度与重新计算的投影一致。匹配门限为
    min(10m + 位姿误差, 投影不确定度)。贴边/外圈只有方向候选，无位置输出。
    """
    row = record if isinstance(record, dict) else {}
    cat = catalog if isinstance(catalog, dict) else {}
    evidence = dict(source=row.get('source'), capture_timestamp=(row.get('capture_timestamp')
                    if _finite(row.get('capture_timestamp')) else None), map_id=row.get('map_id'),
                    catalog_fingerprint=cat.get('fingerprint'), coverage=cat.get('coverage'))
    result = dict(status='unlocated', reason='invalid_record', kind='catalog_association',
                  source=row.get('source'), measurement=False, human_confirmed=False,
                  candidates=[], total_candidates=0, evidence=evidence)
    try:
        _require(isinstance(record, dict), 'invalid_record')
        _require(row.get('source') == 'minimap', 'source_not_minimap')
        _require(not row.get('world_confirmed') and row.get('world_marker_seen_at') is None
                 and row.get('coordinate_status') != 'screen_marker_only'
                 and row.get('projection_reason') != 'world_marker_no_range', 'mixed_sources')
        _require(_finite(row.get('capture_timestamp')), 'invalid_capture_timestamp')
        _require(source_fresh is True, 'source_not_fresh')
        _require(cat.get('status') == 'ok', 'catalog_unavailable')
        _require(_map_id(row.get('map_id')) and row['map_id'] == cat.get('map_id'), 'map_id_mismatch')
        _require(isinstance(cat.get('fingerprint'), str) and bool(_SHA256.fullmatch(cat['fingerprint'])),
                 'invalid_catalog_fingerprint')
        _require(_finite(units_per_meter) and units_per_meter > 0, 'invalid_units')
        units = float(units_per_meter)
        projection, offset = _record_projection(row, units)
        error_m = projection.pose_error / units
        evidence.update(source_fresh=True, catalog_source=deepcopy(cat.get('source')),
                        player_pose=list(projection.player_pose), player_pose_verified=True,
                        player_pose_uncertainty_units=projection.pose_error, units_per_meter=units,
                        pixel_offset=list(offset), scale_assumption=deepcopy(row['scale_assumption']),
                        frame_size=list(row['frame_size']), edge_clamped=projection.edge_clamped,
                        apparent_distance_m=projection.apparent_distance_m)
        hits = []
        if projection.position is not None:
            estimate = _vector(row.get('world_estimate'), 2)
            uncertainty = row.get('world_estimate_uncertainty_units')
            _require(estimate is not None and _finite(uncertainty) and uncertainty >= 0,
                     'missing_world_estimate')
            _require(math.dist(estimate, projection.position) <= .11
                     and abs(uncertainty - projection.uncertainty_units) <= .11,
                     'world_estimate_mismatch')
            gate_m = min(10. + error_m, uncertainty / units)
            _require(math.isfinite(gate_m), 'invalid_uncertainty')
            evidence.update(mode='near_center', association_gate_m=gate_m,
                            projection_uncertainty_units=projection.uncertainty_units)
            for site in _entries(cat, 'eggs', {'egg'}):
                distance_m = math.dist(estimate, site['position']) / units
                if distance_m <= gate_m:
                    hits.append((distance_m, site))
            hits.sort(key=lambda hit: (hit[0], hit[1]['site_id']))
            result['candidates'] = [dict(_candidate(site), distance_m=distance)
                                    for distance, site in hits[:MAX_CANDIDATES]]
            if len(hits) == 1:
                result.update(status='associated', reason='unique_near_center', site_id=hits[0][1]['site_id'],
                              catalog_position=list(hits[0][1]['position']))
        else:
            _require(math.hypot(*offset) > 0, 'invalid_bearing')
            bearing = math.degrees(math.atan2(offset[0], -offset[1])) % 360.
            evidence.update(mode='bearing', bearing_deg=bearing, range_prior_m=[40., 195.])
            for site in _entries(cat, 'eggs', {'egg'}):
                dx, dy = (site['position'][i] - projection.player_pose[i] for i in (0, 1))
                range_m = math.hypot(dx, dy) / units
                if not 40. <= range_m <= 195.:
                    continue
                difference = abs((math.degrees(math.atan2(dx, dy)) - bearing + 180.) % 360. - 180.)
                gate = max(6., math.degrees(math.atan2(10. + error_m, range_m)))
                if difference <= gate:
                    hits.append((difference, site, gate))
            hits.sort(key=lambda hit: (hit[0], hit[1]['site_id']))
            result['candidates'] = [dict(_candidate(site), bearing_error_deg=difference, gate_deg=gate)
                                    for difference, site, gate in hits[:MAX_CANDIDATES]]
            if len(hits) == 1:
                result.update(status='bearing_candidates', reason='bearing_only')
        result['total_candidates'] = len(hits)
        if not hits:
            result.update(status='unmatched', reason='no_catalog_candidate')
        elif len(hits) > 1:
            result.update(status='ambiguous', reason='multiple_catalog_candidates')
    except _Invalid as exc:
        result['reason'] = str(exc)
    except (ValueError, TypeError, OverflowError, KeyError):
        result['reason'] = 'invalid_record'
    return result
