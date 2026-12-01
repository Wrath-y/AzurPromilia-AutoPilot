"""特殊奇波/蛋的有界目录关联；目录坐标是推测，不是测量或导航输入。

纯内存接口，不读路径。保留原帧与位姿快照，Viewer 可重放有限候选池；
快照指纹检查一致性，不构成对外部记录的安全认证或独立位置真值。
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math

SCHEMA = 1
VERSION = 'fixed-site-binding-v1'
MAX_TRACKS = 8
MAX_HISTORY = 32
MAX_POOL = 64
MAX_SITES = 4096
MAX_CANDIDATES = 16
SOURCE_MAX_AGE = .75
SUPPORT_MAX_GAP = 3.


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _text(value, limit=160):
    return (isinstance(value, str) and 0 < len(value) <= limit
            and all(ord(c) >= 32 and not 0xD800 <= ord(c) <= 0xDFFF for c in value))


def _point(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(_number(v) and abs(v) <= 32768 for v in value)):
        return None
    return [float(v) for v in value]


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _frame(value):
    return (type(value) is int and 0 <= value <= 2**53 - 1) or _text(value, 128)


def _context(value, map_id):
    return (isinstance(value, (tuple, list)) and len(value) == 3
            and all(_text(v, 128) for v in value) and value[2] == map_id)


def _cycle(stamp):
    return math.floor((stamp + 4 * 3600) / 86400)


def _site(row, kind):
    if not isinstance(row, dict) or row.get('kind') != kind:
        return None
    position = _point(row.get('position'))
    if position is None or not _text(row.get('site_id')):
        return None
    return dict(site_id=row['site_id'], kind=kind, position=position)


def _catalog(catalog, special_sites, map_id, units):
    """只消费已加载目录；旧刷新点在目录栖息地之后补缺，排除 Boss/解谜。"""
    cat = catalog if isinstance(catalog, dict) else {}
    available = cat.get('status') == 'ok' and cat.get('map_id') == map_id and _sha(cat.get('fingerprint'))
    groups = {'egg': [], 'special': []}
    # 用户旧Boss点仍有效；只读常量，不读用户数据或目录路径。
    from src.map.boss_sites import MINOR_BOSSES
    bosses = [[x, y] for _, x, y in MINOR_BOSSES.get(map_id, ())]
    if available:
        for row in cat.get('bosses', ()):
            if isinstance(row, dict) and _point(row.get('position')) is not None:
                bosses.append(_point(row['position']))
        for label, group, kind in (('egg', 'eggs', 'egg'), ('special', 'habitats', 'habitat')):
            rows = cat.get(group, ())
            if isinstance(rows, (tuple, list)) and len(rows) <= MAX_SITES:
                groups[label] = [site for row in rows if (site := _site(row, kind)) is not None]
    # 栖息地源表按物种拆行：同一精确位置只是一处刷新地，不是竞争地点。
    # 蛋巢穴绝不使用此归并，即使两巢坐标很近也保留独立身份。
    habitats = {}
    for site in sorted(groups['special'], key=lambda item: item['site_id']):
        habitats.setdefault(tuple(site['position']), site)
    groups['special'] = list(habitats.values())
    for old in list(special_sites or ())[:MAX_SITES]:
        if isinstance(old, dict):
            kind = old.get('kind', 'habitat')
            category = str(old.get('category', '')).lower()
            if kind not in ('habitat', 'spawn', 'special') or any(
                    word in category for word in ('boss', 'puzzle', 'challenge', '首领', '解谜')):
                continue
            identity = old.get('point_id', old.get('site_id'))
            position = _point(old.get('position'))
        elif isinstance(old, (tuple, list)) and len(old) == 2:
            identity, position = old[0], _point(old[1])
        else:
            identity = getattr(old, 'point_id', None)
            position = _point(getattr(old, 'position', None))
            category = str(getattr(old, 'category', '')).lower()
            if any(word in category for word in ('boss', 'puzzle', 'challenge', '首领', '解谜')):
                continue
        if not _text(identity, 140) or position is None:
            continue
        if any(math.dist(position, boss) <= 1. for boss in bosses):
            continue
        if any(math.dist(position, site['position']) <= .11 for site in groups['special']):
            continue
        groups['special'].append(dict(site_id='legacy:' + identity, kind='habitat', position=position))
    groups['special'] = [site for site in groups['special'] if not any(
        math.dist(site['position'], boss) <= 3 * units for boss in bosses)]
    for label in groups:
        # 重复身份或超限目录不能提供唯一性证明。
        rows = groups[label]
        if len(rows) > MAX_SITES or len({r['site_id'] for r in rows}) != len(rows):
            groups[label] = []
        groups[label].sort(key=lambda row: row['site_id'])
    fingerprint = _hash(dict(map_id=map_id, source_fingerprint=cat.get('fingerprint') if available else None,
                             groups=groups))
    return groups, fingerprint


def _snapshot(*, center, frame_size, frame_id, captured_at, observation_time, context,
              pose_evidence, now, map_id):
    if not _context(context, map_id):
        raise ValueError('invalid_context')
    if not _frame(frame_id):
        raise ValueError('invalid_frame_id')
    if not all(_number(v) for v in (captured_at, observation_time, now)):
        raise ValueError('invalid_timestamp')
    if not 0 <= now - captured_at <= SOURCE_MAX_AGE:
        raise ValueError('source_not_fresh')
    point = _point(center)
    if (point is None or not isinstance(frame_size, (tuple, list)) or len(frame_size) != 2
            or not all(type(v) is int and 0 < v <= 16384 for v in frame_size)
            or not 0 <= point[0] < frame_size[0] or not 0 <= point[1] < frame_size[1]):
        raise ValueError('invalid_geometry')
    pose = pose_evidence if isinstance(pose_evidence, dict) else {}
    position, error = _point(pose.get('position')), pose.get('uncertainty_units')
    if position is None or not _number(error) or error < 0:
        raise ValueError('invalid_pose')
    if pose.get('stamp') != captured_at or pose.get('frame_id') != frame_id:
        raise ValueError('pose_frame_mismatch')
    if pose.get('north_up') is not True:
        raise ValueError('unsupported_orientation')
    source = pose.get('source')
    if source != 'minimap_sift' and not (source == 'verified_marker' and pose.get('absolute_verified') is True):
        raise ValueError('unsupported_pose_source')
    if type(pose.get('absolute_verified')) is not bool:
        raise ValueError('invalid_pose_verification')
    return dict(source='minimap', center=point, frame_size=list(frame_size), frame_id=frame_id,
        captured_at=float(captured_at), observation_time=float(observation_time),
        context=list(context), now=float(now), pose=dict(position=position, stamp=float(captured_at),
            frame_id=frame_id, source=source, uncertainty_units=float(error),
            absolute_verified=pose['absolute_verified'], north_up=True))


def _project(snapshot, units, radius_m):
    """镜像原小地图几何，避免导入识别模型；不把推测 pose 伪标 verified。"""
    width, height = snapshot['frame_size']
    scale = height / 1080.
    origin = [width * 144.5 / 1920., height * 123. / 1080.]
    offset = [snapshot['center'][i] - origin[i] for i in (0, 1)]
    radius = 84.8 * scale
    radial = math.hypot(*offset)
    # 与 minimap_icon_edge_clamped 使用同一原始中心/边界公式。
    edge = radial + 15 * scale >= (84.8 - 3) * scale
    if radial > 78 * scale:
        raise ValueError('outside_minimap_disc')
    if radial < 9 * scale:
        raise ValueError('player_cursor')
    error_m = snapshot['pose']['uncertainty_units'] / units
    if not 0 <= error_m <= 15.:
        raise ValueError('pose_uncertain')
    distance = radial / radius * radius_m
    near = not edge and distance <= 45.
    pose = snapshot['pose']['position']
    position = [pose[0] + offset[0] / radius * radius_m * units,
                pose[1] - offset[1] / radius * radius_m * units] if near else None
    gate_m = 15. + .35 * distance + error_m if near else None
    if (not _number(distance) or (position is not None and not all(_number(v) for v in position))
            or (gate_m is not None and not _number(gate_m))):
        raise ValueError('nonfinite_projection')
    return dict(mode='near_center' if near else 'bearing', position=position,
                bearing_deg=math.degrees(math.atan2(offset[0], -offset[1])) % 360.,
                apparent_distance_m=distance if near else None, edge_clamped=edge,
                gate_m=gate_m,
                pose_allowance_m=error_m)


def _candidates(snapshot, sites, units, radius_m):
    projection = _project(snapshot, units, radius_m)
    hits = []
    for site in sites:
        if projection['position'] is not None:
            distance = math.dist(projection['position'], site['position']) / units
            if distance <= projection['gate_m']:
                hits.append(dict(site, distance_m=distance))
        else:
            dx, dy = (site['position'][i] - snapshot['pose']['position'][i] for i in (0, 1))
            distance = math.hypot(dx, dy) / units
            if not 15. <= distance <= 195.:
                continue
            angle = abs((math.degrees(math.atan2(dx, dy)) - projection['bearing_deg'] + 180.) % 360. - 180.)
            gate = max(6., math.degrees(math.atan2(15. + projection['pose_allowance_m'], distance)))
            if angle <= gate:
                hits.append(dict(site, bearing_error_deg=angle))
    hits.sort(key=lambda row: row['site_id'])
    return projection, hits


class SiteBinder:
    """每实例最多8条短轨迹；context=(run_id, route_id, map_id)，now必传。

    uncertainty_units 是原 SIFT 的三倍 sigma，允许 absolute_verified=False；
    输出目录关联仅用于本次检测的显示/去重，不创建检测、不参与导航。
    """
    version = VERSION

    def __init__(self, catalog, special_sites=(), *, map_id, units_per_meter, radius_m=60.,
                 pool_egg_sites=False, max_range_m=None, discover_m=None):
        if not _text(map_id, 128) or not all(_number(v) and v > 0 for v in (units_per_meter, radius_m)):
            raise ValueError('invalid_map_or_scale')
        self.map_id, self.units, self.radius_m = map_id, float(units_per_meter), float(radius_m)
        self.sites, self.fingerprint = _catalog(catalog, special_sites, map_id, self.units)
        self.pool_egg_sites = bool(pool_egg_sites)
        from src.map.map_data import DEFAULT_FORGET_M, DEFAULT_DISCOVER_M
        self.max_range_m = float(DEFAULT_FORGET_M if max_range_m is None else max_range_m)
        self.discover_m = float(DEFAULT_DISCOVER_M if discover_m is None else discover_m)
        if (not all(_number(v) for v in (self.max_range_m, self.discover_m))
                or not 0 <= self.discover_m <= self.max_range_m <= 2000):
            raise ValueError('invalid_display_range')
        self.reset()

    def reset(self):
        self._tracks = OrderedDict()
        self._egg_sites = OrderedDict()
        self._latest_sources = OrderedDict()

    def observe(self, label, *, center, frame_size, frame_id, captured_at, observation_time,
                context, pose_evidence, now, track_id=None, range_evidence=None):
        result = dict(schema=SCHEMA, version=VERSION, label=label if label in ('egg', 'special') else None,
            status='unlocated', reason='invalid_label', map_id=self.map_id,
            catalog_fingerprint=self.fingerprint, position=None, position_source=None, site_id=None,
            measurement=False, human_confirmed=False, candidates=[], source_evidence=[])
        if label not in ('egg', 'special'):
            return result
        try:
            snapshot = _snapshot(center=center, frame_size=frame_size, frame_id=frame_id,
                captured_at=captured_at, observation_time=observation_time, context=context,
                pose_evidence=pose_evidence, now=now, map_id=self.map_id)
            source_key = tuple(context)
            previous_source = self._latest_sources.get(source_key)
            if previous_source and (captured_at < previous_source[0]
                    or observation_time < previous_source[2]
                    or (captured_at == previous_source[0] and (frame_id != previous_source[1]
                        or observation_time != previous_source[2]))
                    or (captured_at > previous_source[0] and (frame_id == previous_source[1]
                        or observation_time <= previous_source[2]))):
                raise ValueError('nonmonotonic_source')
            self._latest_sources[source_key] = (captured_at, frame_id, observation_time)
            self._latest_sources.move_to_end(source_key)
            while len(self._latest_sources) > MAX_TRACKS:
                self._latest_sources.popitem(last=False)
            projection, hits = _candidates(snapshot, self.sites[label], self.units, self.radius_m)
            result.update(source_evidence=[snapshot], candidates=deepcopy(hits[:MAX_CANDIDATES]),
                          total_candidates=len(hits), projection=projection)
            if track_id is not None and not (_text(track_id, 128) or type(track_id) is int):
                raise ValueError('invalid_track_id')
            # 无显式track时只续接唯一、近时同像素邻域轨迹；多轨竞争不取最近。
            prefix = (tuple(context), label)
            if track_id is None:
                matches = [key for key, history in self._tracks.items() if key[:2] == prefix
                    and 0 <= captured_at - history[-1]['captured_at'] <= SUPPORT_MAX_GAP
                    and history[-1]['frame_size'] == snapshot['frame_size']
                    and math.dist(history[-1]['center'], snapshot['center']) <= 25 * frame_size[1] / 1080.]
                if len(matches) > 1:
                    result.update(status='ambiguous', reason='multiple_tracks')
                    return result
                key = matches[0] if matches else (*prefix, ('auto', frame_id, tuple(snapshot['center'])))
            else:
                key = (*prefix, ('explicit', track_id))
            history = self._tracks.get(key, [])
            if history and (captured_at <= history[-1]['captured_at']
                    or observation_time <= history[-1]['observation_time']
                    or any(row['frame_id'] == frame_id for row in history)):
                raise ValueError('nonmonotonic_source')
            history = [row for row in history if 0 < captured_at - row['captured_at'] <= SUPPORT_MAX_GAP
                       and 0 < observation_time - row['observation_time'] <= SUPPORT_MAX_GAP
                       and row['frame_size'] == snapshot['frame_size']
                       and _cycle(row['observation_time']) == _cycle(observation_time)]
            history = (history + [snapshot])[-MAX_HISTORY:]
            self._tracks[key] = history
            self._tracks.move_to_end(key)
            while len(self._tracks) > MAX_TRACKS:
                self._tracks.popitem(last=False)
            if projection['mode'] == 'bearing':
                from src.map.bearing_catalog import associate_bearing
                return associate_bearing(snapshot, self.sites[label], label=label, units=self.units,
                    radius_m=self.radius_m, max_range_m=self.max_range_m, discover_m=self.discover_m,
                    catalog_fingerprint=self.fingerprint, range_evidence=range_evidence)
            if not hits:
                result.update(status='unmatched', reason='no_catalog_candidate')
                return result
            if len(hits) > 1:
                result.update(status='ambiguous', reason='multiple_catalog_candidates')
                return result
            if projection['mode'] != 'near_center':
                result.update(status='bearing_candidates', reason='bearing_only')
                return result
            result.update(status='pending', reason='needs_two_source_frames')
            if label == 'egg' and self.pool_egg_sites:
                site_key = (tuple(context), hits[0]['site_id'])
                recent = [row for row in self._egg_sites.get(site_key, [])
                    if 0 < captured_at-row['captured_at'] <= SUPPORT_MAX_GAP
                    and 0 < observation_time-row['observation_time'] <= SUPPORT_MAX_GAP
                    and row['frame_id'] != frame_id and row['frame_size'] == snapshot['frame_size']
                    and _cycle(row['observation_time']) == _cycle(observation_time)]
                history = (recent + [snapshot])[-MAX_HISTORY:]
                self._egg_sites[site_key] = history
                self._egg_sites.move_to_end(site_key)
                while len(self._egg_sites) > MAX_TRACKS:
                    self._egg_sites.popitem(last=False)
            supports, pool = [], {}
            for row in history:
                old_projection, old_hits = _candidates(row, self.sites[label], self.units, self.radius_m)
                for candidate in old_hits:
                    pool[candidate['site_id']] = {k: candidate[k] for k in ('site_id', 'kind', 'position')}
                if old_projection['mode'] != 'near_center':
                    if old_hits and hits[0]['site_id'] not in {hit['site_id'] for hit in old_hits}:
                        result.update(status='ambiguous', reason='conflicting_source_frames')
                        return result
                    continue
                if len(old_hits) != 1 or old_hits[0]['site_id'] != hits[0]['site_id']:
                    result.update(status='ambiguous', reason='conflicting_source_frames')
                    return result
                supports.append(row)
            if len(supports) < 2:
                return result
            if len(pool) > MAX_POOL:
                result.update(status='ambiguous', reason='candidate_pool_overflow')
                return result
            supports = supports[-2:]
            if math.dist(supports[0]['pose']['position'], supports[1]['pose']['position']) > 45 * self.units:
                result.update(status='ambiguous', reason='discontinuous_pose')
                return result
            pool = sorted(pool.values(), key=lambda row: row['site_id'])
            site = hits[0]
            result.update(status='catalog_associated', reason='two_unique_near_center_frames',
                site_id=site['site_id'], position=deepcopy(site['position']), position_source='fixed_site_catalog',
                context=list(context), units_per_meter=self.units, radius_m=self.radius_m,
                source_evidence=deepcopy(supports), candidate_pool=pool, candidate_pool_complete=True,
                candidate_pool_fingerprint=_hash(pool))
        except (ValueError, TypeError, OverflowError, KeyError) as exc:
            reason = str(exc)
            result.update(status='unlocated', reason=reason if reason in (
                'invalid_context', 'invalid_frame_id', 'invalid_timestamp', 'source_not_fresh',
                'invalid_geometry', 'invalid_pose', 'pose_frame_mismatch', 'unsupported_orientation',
                'unsupported_pose_source', 'invalid_pose_verification', 'outside_minimap_disc',
                'pose_uncertain', 'player_cursor', 'invalid_track_id', 'nonmonotonic_source') else 'invalid_observation')
        return result


def qualified_site_binding(record, units):
    """复验保存的两原帧及有界候选池，只返回目录推测；无文件读取。

    池完整性由生产binder提供，指纹只能查一致性，不能认证未知外部字典。
    retained源须由runtime显式保存 fixed_site_binding_source，不能借旧anchor修复。
    """
    if not isinstance(record, dict) or not _number(units) or units <= 0:
        return None
    binding = record.get('fixed_site_binding')
    if not isinstance(binding, dict):
        return None
    if binding.get('version') == 'bearing-catalog-v1':
        from src.map.bearing_catalog import qualified_bearing_catalog
        return qualified_bearing_catalog(record, units)
    try:
        allowed = {'schema', 'version', 'label', 'status', 'reason', 'map_id',
            'catalog_fingerprint', 'position', 'position_source', 'site_id', 'measurement',
            'human_confirmed', 'candidates', 'source_evidence', 'total_candidates', 'projection',
            'context', 'units_per_meter', 'radius_m', 'candidate_pool', 'candidate_pool_complete',
            'candidate_pool_fingerprint'}
        if (set(binding) != allowed or binding.get('reason') != 'two_unique_near_center_frames'
                or type(binding.get('total_candidates')) is not int or binding['total_candidates'] != 1
                or not isinstance(binding.get('candidates'), list) or len(binding['candidates']) != 1):
            return None
        if (binding.get('schema') != SCHEMA or type(binding.get('schema')) is not int
                or binding.get('version') != VERSION or binding.get('status') != 'catalog_associated'
                or binding.get('measurement') is not False or binding.get('human_confirmed') is not False
                or binding.get('position_source') != 'fixed_site_catalog'
                or binding.get('label') not in ('egg', 'special')
                or not _sha(binding.get('catalog_fingerprint'))
                or record.get('source') != 'minimap' or record.get('world_confirmed')
                or record.get('world_marker_seen_at') is not None or record.get('source_projection')
                or record.get('coordinate_status') == 'screen_marker_only'
                or record.get('projection_reason') in ('world_marker_no_range', 'legacy_mixed_sources')):
            return None
        label = binding['label']
        classification = record.get('classification')
        if (label == 'egg' and classification != 'egg') or (label == 'special' and classification not in (
                'special', 'special_kibo', 'special_kibo_candidate')):
            return None
        context = binding.get('context')
        if not _context(context, binding.get('map_id')) or list(context) != [record.get(key) for key in (
                'run_id', 'route_id', 'map_id')]:
            return None
        if binding.get('units_per_meter') != units or not _number(binding.get('radius_m')) or binding['radius_m'] <= 0:
            return None
        pool, sources = binding.get('candidate_pool'), binding.get('source_evidence')
        if (not isinstance(pool, list) or not 1 <= len(pool) <= MAX_POOL
                or binding.get('candidate_pool_complete') is not True
                or binding.get('candidate_pool_fingerprint') != _hash(pool)
                or not isinstance(sources, list) or len(sources) != 2):
            return None
        kind = 'egg' if label == 'egg' else 'habitat'
        sites = [_site(row, kind) for row in pool]
        if (any(site is None for site in sites) or pool != sites
                or len({site['site_id'] for site in sites}) != len(sites)):
            return None
        previous = None
        for source in sources:
            if not isinstance(source, dict) or source.get('source') != 'minimap' or source.get('context') != context:
                return None
            replay = _snapshot(center=source['center'], frame_size=source['frame_size'], frame_id=source['frame_id'],
                captured_at=source['captured_at'], observation_time=source['observation_time'], context=context,
                pose_evidence=source['pose'], now=source['now'], map_id=binding['map_id'])
            if source != replay:
                return None
            if previous and (source['frame_id'] == previous['frame_id']
                    or not 0 < source['captured_at'] - previous['captured_at'] <= SUPPORT_MAX_GAP
                    or not 0 < source['observation_time'] - previous['observation_time'] <= SUPPORT_MAX_GAP
                    or _cycle(source['observation_time']) != _cycle(previous['observation_time'])
                    or source['frame_size'] != previous['frame_size']
                    or math.dist(source['pose']['position'], previous['pose']['position']) > 45 * units):
                return None
            projection, hits = _candidates(source, sites, units, binding['radius_m'])
            if (projection['mode'] != 'near_center' or len(hits) != 1
                    or hits[0]['site_id'] != binding.get('site_id')
                    or hits[0]['position'] != binding.get('position')):
                return None
            previous = source
        if binding['projection'] != projection or binding['candidates'] != hits:
            return None
        current = sources[-1]
        # 顶层必须仍然是同run/route/map同周期的小地图检测；保留原帧时另存完整独立快照。
        stamp = record.get('last_seen', record.get('timestamp'))
        if not _number(stamp) or stamp < current['observation_time'] or _cycle(stamp) != _cycle(current['observation_time']):
            return None
        icon = record.get('icon') if isinstance(record.get('icon'), dict) else {}
        matches_current = (stamp == current['observation_time']
            and record.get('capture_timestamp') == current['captured_at']
            and icon.get('center') in (current['center'], tuple(current['center']))
            and record.get('frame_size') in (current['frame_size'], tuple(current['frame_size']))
            and (record.get('frame_id') is None or record['frame_id'] == current['frame_id']))
        retained = record.get('fixed_site_binding_source')
        if not matches_current and (not isinstance(retained, dict) or retained != current):
            return None
        return dict(position=deepcopy(binding['position']), site_id=binding['site_id'], label=label,
            map_id=binding['map_id'], catalog_fingerprint=binding['catalog_fingerprint'],
            timestamp=current['observation_time'], measurement=False, human_confirmed=False,
            validation='replayed_unique_catalog_candidates', binding=deepcopy(binding))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None
