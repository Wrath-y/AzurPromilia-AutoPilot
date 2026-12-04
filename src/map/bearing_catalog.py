"""同原帧方位与已知目录的推测位置；不产生实测坐标或导航输入。"""
from copy import deepcopy
import math

VERSION = 'bearing-catalog-v1'
RANGE_VERSION = 'map-display-range-v1'


def _range_evidence(value, snapshot, label):
    """3D距离只约束水平距离上界；缺失/异常增强不破坏原方位路径。"""
    from src.map.site_binding import _number
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {'schema', 'version', 'frame_id', 'captured_at',
            'context', 'source', 'association', 'category', 'horizontal_upper_bound_m', 'proof'}:
        return None
    bound = value.get('horizontal_upper_bound_m')
    if (type(value.get('schema')) is not int or value['schema'] != 1
            or value.get('version') != 'same-frame-3d-upper-bound-v1'
            or value.get('frame_id') != snapshot['frame_id']
            or value.get('captured_at') != snapshot['captured_at']
            or value.get('context') != snapshot['context']
            or value.get('source') != 'same_frame_3d_range'
            or value.get('association') != 'unique_category' or value.get('category') != label
            or not _number(bound) or not 0 < bound <= 2000
            or not isinstance(value.get('proof'), dict)):
        return None
    from src.perception.world_range import _DISTANCE
    proof = value['proof']
    if set(proof) != {'icon_center', 'text_box', 'text', 'distance_m', 'confidence',
                     'distance_semantics', 'pairing', 'tolerance'}:
        return None
    text, distance, confidence = (proof.get(key) for key in ('text', 'distance_m', 'confidence'))
    match = _DISTANCE.fullmatch(text) if isinstance(text, str) and len(text) <= 32 else None
    if (match is None or not _number(distance) or distance != int(match[1])
            or not _number(confidence) or not .70 <= confidence <= 1.
            or proof['distance_semantics'] != '3d_straight_line'
            or proof['pairing'] != 'same_frame_single_category'
            or proof['tolerance'] != 'max(3m,5%)'
            or not math.isclose(bound, distance + max(3., distance * .05),
                                rel_tol=0., abs_tol=1e-9)):
        return None
    center, box = proof['icon_center'], proof['text_box']
    if (not isinstance(center, (list, tuple)) or len(center) != 2
            or not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(_number(v) for v in (*center, *box))):
        return None
    size = snapshot.get('frame_size')
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or not all(type(v) is int and 0 < v <= 16384 for v in size)):
        return None
    width, height = size
    scale = height / 1080.
    cx, cy = center
    bx, by, bw, bh = box
    # 与采样端（主裁区 84x42 / 兜底 108x56）共用一致的坐标契约，不因旧窄窗互相否决。
    if not (0 <= cx < width and 0 <= cy < height):
        return None
    x, y = max(0, int(cx - 58 * scale)), max(0, int(cy + 6 * scale))
    w, h = min(width - x, round(116 * scale)), min(height - y, round(64 * scale))
    if (w <= 0 or h <= 0 or not 6 * scale <= bh <= 42 * scale
            or not 0 < bw <= 112 * scale
            or not x <= bx < bx + bw <= x + w or not y <= by < by + bh <= y + h
            or abs(bx + bw / 2 - cx) > 46 * scale):
        return None
    import json
    try:
        encoded = json.dumps(value, allow_nan=False)
    except (ValueError, TypeError, OverflowError, RecursionError):
        return None
    if len(encoded) > 16384:
        return None
    return deepcopy(value)


def _hits(snapshot, sites, units, policy):
    from src.map.site_binding import _project
    projection = _project(snapshot, units, policy['radius_m'])
    if projection['mode'] != 'bearing':
        return projection, []
    upper = policy['max_range_m']
    evidence = policy['range_evidence']
    lower = max(35., float(policy.get('discover_m') or 50.) - 15.)
    if evidence is not None:
        upper = min(upper, evidence['horizontal_upper_bound_m'])
        ev_dist = (evidence.get('proof') or {}).get('distance_m', evidence.get('distance_m'))
        if isinstance(ev_dist, (int, float)) and math.isfinite(ev_dist) and ev_dist > 0:
            lower = max(lower, float(ev_dist) * 0.5 - projection['pose_allowance_m'])
    rows = []
    for site in sites:
        dx, dy = (site['position'][i] - snapshot['pose']['position'][i] for i in (0, 1))
        distance = math.hypot(dx, dy) / units
        # 贴边图标必然在小地图边缘外（>= ~35m），不能误绑到十几米内的近处目录点；有3D浮标测距时同步约束下界。
        if not lower <= distance <= upper + projection['pose_allowance_m']:
            continue
        angle = abs((math.degrees(math.atan2(dx, dy)) - projection['bearing_deg'] + 180.) % 360. - 180.)
        gate = max(6., math.degrees(math.atan2(15. + projection['pose_allowance_m'], distance)))
        if angle <= gate:
            rows.append(dict(site, bearing_error_deg=angle, distance_m=distance, angle_gate_deg=gate))
    return projection, sorted(rows, key=lambda row: row['site_id'])


def associate_bearing(snapshot, sites, *, label, units, radius_m, max_range_m, discover_m,
                      catalog_fingerprint, range_evidence=None):
    from src.map.site_binding import MAX_POOL, MAX_CANDIDATES, _hash
    evidence = _range_evidence(range_evidence, snapshot, label)
    policy = dict(version=RANGE_VERSION, radius_m=radius_m, max_range_m=max_range_m,
                  discover_m=discover_m, range_evidence=evidence,
                  distance_semantics='configured_display_limit_not_measured_range')
    projection, hits = _hits(snapshot, sites, units, policy)
    result = dict(schema=2, version=VERSION, method='same_frame_bearing_catalog', label=label,
        status='bearing_candidates', reason='no_catalog_candidate', map_id=snapshot['context'][2],
        catalog_fingerprint=catalog_fingerprint, position=None, position_source=None, site_id=None,
        measurement=False, human_confirmed=False, candidates=deepcopy(hits[:MAX_CANDIDATES]),
        total_candidates=len(hits), source_evidence=[deepcopy(snapshot)], projection=projection,
        context=list(snapshot['context']), units_per_meter=units, radius_m=radius_m,
        range_policy=policy, catalog_scope='known_catalog_only_not_exhaustive',
        candidate_pool=[], candidate_pool_complete=False, candidate_pool_fingerprint=None)
    # 保存整个距离窗内目录，而非仅角度命中点，Viewer重放仍可发现竞争方向。
    allowance = projection['pose_allowance_m']
    pool = [deepcopy(site) for site in sites if math.dist(site['position'], snapshot['pose']['position'])
            / units <= max_range_m + allowance]
    if len(pool) > MAX_POOL:
        result.update(status='ambiguous', reason='candidate_pool_overflow')
        return result
    pool.sort(key=lambda row: row['site_id'])
    result.update(candidate_pool=pool, candidate_pool_complete=True, candidate_pool_fingerprint=_hash(pool))
    if len(hits) > 1:
        result.update(status='ambiguous', reason='multiple_bearing_catalog_candidates')
    elif len(hits) == 1:
        site = hits[0]
        result.update(status='catalog_associated', reason='unique_same_frame_bearing_catalog',
                      site_id=site['site_id'], position=list(site['position']), position_source='fixed_site_catalog')
    return result


def qualified_bearing_catalog(record, units):
    """只重放明确方法；不能以status字符串或OCR数字单独授权坐标。"""
    from src.map.site_binding import (_number, _sha, _context, _site, _snapshot, _cycle,
                                      MAX_POOL)
    try:
        binding = record.get('fixed_site_binding')
        if not isinstance(binding, dict) or not _number(units) or units <= 0:
            return None
        if (binding.get('schema') != 2 or type(binding.get('schema')) is not int
                or binding.get('version') != VERSION or binding.get('status') != 'catalog_associated'
                or binding.get('reason') != 'unique_same_frame_bearing_catalog'
                or binding.get('measurement') is not False or binding.get('human_confirmed') is not False
                or not _sha(binding.get('catalog_fingerprint')) or binding.get('units_per_meter') != units
                or record.get('source') != 'minimap' or record.get('world_confirmed')
                or record.get('world_marker_seen_at') is not None or record.get('source_projection')
                or record.get('coordinate_status') == 'screen_marker_only'
                or record.get('projection_reason') in ('world_marker_no_range', 'legacy_mixed_sources')):
            return None
        label, context = binding.get('label'), binding.get('context')
        allowed = ('egg',) if label == 'egg' else ('special', 'special_kibo', 'special_kibo_candidate')
        if label not in ('egg', 'special') or record.get('classification') not in allowed:
            return None
        if (not _context(context, binding.get('map_id')) or context != [record.get(k) for k in
                ('run_id', 'route_id', 'map_id')]):
            return None
        sources, policy = binding.get('source_evidence'), binding.get('range_policy')
        if not isinstance(sources, list) or len(sources) != 1 or not isinstance(policy, dict):
            return None
        source = sources[0]
        replay = _snapshot(center=source['center'], frame_size=source['frame_size'], frame_id=source['frame_id'],
            captured_at=source['captured_at'], observation_time=source['observation_time'], context=context,
            pose_evidence=source['pose'], now=source['now'], map_id=binding['map_id'])
        if source != replay:
            return None
        radius, limit, discover = (policy.get(k) for k in ('radius_m', 'max_range_m', 'discover_m'))
        if not all(_number(v) for v in (radius, limit, discover)) or not (radius > 0 and 0 <= discover <= limit <= 2000):
            return None
        evidence = policy.get('range_evidence')
        if evidence is not None and _range_evidence(evidence, source, label) != evidence:
            return None
        pool = binding.get('candidate_pool')
        kind = 'egg' if label == 'egg' else 'habitat'
        if not isinstance(pool, list) or not 1 <= len(pool) <= MAX_POOL:
            return None
        if any(_site(row, kind) != row for row in pool) or len({row['site_id'] for row in pool}) != len(pool):
            return None
        expected = associate_bearing(source, pool, label=label, units=units, radius_m=radius,
            max_range_m=limit, discover_m=discover, catalog_fingerprint=binding['catalog_fingerprint'],
            range_evidence=evidence)
        if binding != expected:
            return None
        stamp = record.get('last_seen', record.get('timestamp'))
        if not _number(stamp) or stamp < source['observation_time'] or _cycle(stamp) != _cycle(source['observation_time']):
            return None
        icon = record.get('icon') or {}
        same = (stamp == source['observation_time'] and record.get('capture_timestamp') == source['captured_at']
                and record.get('frame_id') == source['frame_id']
                and list(icon.get('center', ())) == source['center']
                and list(record.get('frame_size', ())) == source['frame_size'])
        if not same and record.get('fixed_site_binding_source') != source:
            return None
        return dict(position=list(binding['position']), site_id=binding['site_id'], label=label,
            map_id=binding['map_id'], catalog_fingerprint=binding['catalog_fingerprint'],
            timestamp=source['observation_time'], measurement=False, human_confirmed=False,
            validation='replayed_bearing_catalog_candidates', method=binding['method'],
            catalog_scope=binding['catalog_scope'], binding=deepcopy(binding))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None
