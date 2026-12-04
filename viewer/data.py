"""本地地图 reviewer 的数据层。

包含以下纯数据逻辑（逐函数保真，含全部 45m 坐标门槛 / 分组 / 隐藏 / 人工修正语义）：

1. 纯本地数据层，新应用的 reviewer 模块直接以 Python 调用，读文件在工作线程执行。
2. 巡航由全景中枢与扫描面板直接驱动真实引擎（skibo.engine.EngineRuntime）。

数据目录布局：assets/map、checkpoints/short_full_patrol、special_kibo_outputs、configs。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
import re
from pathlib import Path
from uuid import uuid4
import threading
import time
from urllib.parse import quote

from viewer.cache import JsonFileCache, indexed_json_files
from viewer.result import (project_result, published_waypoints, recorded_follow_attempt,
                           recorded_follow_stop_reason)
from viewer.archive import RunArchiveStore, safe_index_path
from src.core.file_util import atomic_write_json

from src.map.altitude_diagnostics import ALTITUDE_INTERRUPTION_REASONS
from src.map.boss_sites import boss_sites
from src.map.map_data import load_map, load_maps, MapDataError
from src.map.daily_patrol import SCAN_RADIUS_METERS, kibo_day, map_identity, load_patrol_points
from src.map.patrol_drafts import generate_drafts, landmark_tp_names
from src.map.patrol_routes import (_LOCK, list_routes, save_route, set_active_route,
                                   baseline_path, delete_route, reset_route,
                                   reset_default_routes, DEFAULT_ROUTE_IDS, is_recorded_path, validate_route)

ROOT = Path(__file__).resolve().parents[1]
_LIVE_UNSET = object()


def read_json(path, default=None):
    if not path.exists():
        return default
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('JSON 文件超过读取上限')
    return json.loads(path.read_text(encoding='utf-8'))


def normalize_route_id(rid, mid=None) -> str:
    """归一化旧版航线 ID 兼容历史巡航记录（如 generated-101..112 -> 201..212）。"""
    if not rid:
        return ''
    s = str(rid).strip()
    if mid == 'sprout_valley':
        match = re.fullmatch(r'generated-(\d+)', s)
        if match:
            number = int(match.group(1))
            if 221 <= number <= 232:
                return str(number - 120)
            if 101 <= number <= 112:
                return str(number)
        return s
    match = re.fullmatch(r'generated-(?:1|00?|2)(\d{2})', s)
    if match:
        return f"2{match.group(1)}"
    if s.isdigit() and len(s) == 3 and s.startswith('1'):
        return f"2{s[1:]}"
    return s


def classification_records(path, reader=read_json):
    """Optional, read-only evidence sidecars; unknown/broken data changes nothing."""
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        return {}
    try:
        data = reader(path, {})
        if not isinstance(data, dict) or type(data.get('schema')) is not int or data.get('schema') != 1:
            return {}
        records = data.get('records')
        return records if isinstance(records, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def record_classification(record, overrides, key):
    allowed = ('egg', 'puzzle', 'background', 'special', 'unknown')
    override = overrides.get(str(key))
    if not isinstance(override, dict) or override.get('classification') not in allowed:
        override = None
    if override is not None and override['classification'] != 'unknown':
        return override['classification'], override
    value = record.get('classification')
    return (value if value in allowed else 'unknown'), override


def classification_provenance(record, evidence, key, path, pointer, sidecar):
    """记录已采用的分类来源；不增加分类规则，也不推断sidecar的分数门槛。"""
    escaped = str(key).replace('~', '~0').replace('/', '~1')
    sidecar_pointer = f'/records/{escaped}'
    applied = evidence is not None and evidence.get('classification') != 'unknown'
    declared = record.get('classification')
    return {
        'kind': 'sidecar' if applied else 'record' if declared in
                ('egg', 'puzzle', 'background', 'special', 'unknown') else 'unknown',
        'file': str(sidecar if applied else path),
        'json_pointer': sidecar_pointer + '/classification' if applied else
                        pointer + ('/classification' if 'classification' in record else ''),
        'declared_classification': declared,
        'sidecar': {'file': str(sidecar), 'json_pointer': sidecar_pointer,
                    'classification': evidence['classification'], 'applied': bool(applied)}
                   if evidence is not None else None,
    }


class DismissalStore:
    """Viewer-side hide list for discovery records; raw evidence stays untouched.

    隐藏 ≠ 删除文件：sightings.json / eggs.json 与截图证据不动，只在这份
    ``viewer_dismissals.json`` 里按 ref 记录。键与聚合响应一致：
    发现 = ``run:index:id``，蛋 = ``run:egg:index``（重分类蛋沿用其发现 ref）。
    条目记录 map_id，恢复可按图过滤；线程锁保护并发写。
    """

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        try:
            data = read_json(self.path, {})
        except (OSError, ValueError, TypeError):
            data = None
        self._invalid = self.path.exists() and (not isinstance(data, dict) or data.get('schema') != 1
                or not isinstance(data.get('sightings'), dict)
                or not isinstance(data.get('eggs'), dict))
        if self._invalid or not data:
            data = {'schema': 1, 'sightings': {}, 'eggs': {}}
        self.data = data

    def _flush_locked(self):
        if self._invalid:
            raise ValueError('隐藏索引损坏，拒绝覆盖')
        safe_index_path(self.path.parent.parent, self.path.name)
        atomic_write_json(self.path, self.data)

    def dismissed(self, kind):
        with self._lock:
            return {ref: dict(entry) for ref, entry in self.data.get(kind, {}).items()
                    if isinstance(entry, dict) and entry.get('map_id')}

    def dismiss(self, kind, refs, *, map_id):
        if kind not in ('sightings', 'eggs'):
            raise ValueError('不支持的忽略类型')
        with self._lock:
            previous = dict(self.data.get(kind, {}))
            table = self.data.setdefault(kind, {})
            stamp = time.time()
            for ref in refs:
                table[ref] = {'map_id': map_id, 'dismissed_at': stamp}
            if refs:
                try:
                    self._flush_locked()
                except Exception:
                    self.data[kind] = previous
                    raise

    def restore(self, kind, refs):
        if kind not in ('sightings', 'eggs'):
            raise ValueError('不支持的忽略类型')
        with self._lock:
            previous = dict(self.data.get(kind, {}))
            table = self.data.setdefault(kind, {})
            targets = [ref for ref in refs if ref in table]
            for ref in targets:
                table.pop(ref, None)
            if targets:
                try:
                    self._flush_locked()
                except Exception:
                    self.data[kind] = previous
                    raise


def xy(value):
    if isinstance(value, dict):
        value = [value.get('x'), value.get('y')]
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) for n in value
    ):
        return list(value)
    return None


def _is_preflight_trajectory_record(record, evidence_stem=None):
    """准备阶段坐标仅供诊断；兼容旧报告及同名重试帧，不误伤传送后原点。"""
    if record.get('stage') == 'preflight' or record.get('trajectory_eligible') is False:
        return True
    return any(isinstance(label, str) and re.fullmatch(r'ground_origin(?:_\d+)?', label)
               for label in (record.get('label'), evidence_stem))


def _native_display_connection(previous, point):
    """同源短缺口只用于显示连接；帧拒绝与按键换代本身不等于传送/暂停。"""
    if not previous or previous.get('kind') != 'input_track_fix' or point.get('kind') != 'input_track_fix':
        return False
    identity = ('run_id', 'map_id', 'route_id', 'source', 'phase', 'capture_clock', 'frame_clock')
    if (point.get('source') != 'input_track_sift' or point.get('capture_clock') != 'perf_counter'
            or point.get('frame_clock') != 'perf_counter'
            or not all(isinstance(point.get(key), str) and point[key]
                       and point[key] == previous.get(key) for key in identity)):
        return False
    stamp, old_stamp = point.get('capture_timestamp'), previous.get('capture_timestamp')
    frame, old_frame = point.get('frame_seq'), previous.get('frame_seq')
    return (finite_number(stamp) and finite_number(old_stamp) and 0 < stamp - old_stamp < .45
            and type(frame) is int and type(old_frame) is int and frame > old_frame)


def display_trajectory(records, map_id, *, run_id=None, route_id=None):
    """历史与增量共用只读投影；保留每个原始点和来源，断段不充定位/访问。"""
    points, previous = [], None
    for row in records:
        if (not isinstance(row, dict) or _is_preflight_trajectory_record(row) or not xy(row)
                or row.get('kind') not in ('verified', 'estimated', 'input_track_fix')
                or row.get('map_id', map_id) != map_id
                or run_id is not None and row.get('run_id', run_id) != run_id):
            previous = None
            continue
        point = dict(row)
        point.setdefault('segment_id', 0)
        point.setdefault('map_id', map_id)
        if run_id is not None:
            point.setdefault('run_id', run_id)
        if route_id is not None:
            point.setdefault('route_id', route_id)
        point.setdefault('source', 'input_track_sift' if point['kind'] == 'input_track_fix' else
                         'fused_estimate' if str(point.get('label', '')).startswith('autopilot:') else
                         'navigation_estimate' if point['kind'] == 'estimated' else 'verified_observation')
        stamp, error, frame_seq = (point.get(k) for k in ('capture_timestamp', 'uncertainty_world', 'frame_seq'))
        if point['kind'] == 'input_track_fix':
            tagged = any(k in row for k in ('source', 'map_id', 'route_id', 'frame_seq'))
            if (not finite_number(stamp) or stamp <= 0 or not finite_number(error) or error < 0
                    or tagged and (point['source'] != 'input_track_sift' or not point.get('route_id')
                                   or type(frame_seq) is not int or frame_seq < 1)):
                previous = None
                continue
        reasons = list(point.get('break_reasons') or [])
        if point.get('break_before'):
            reasons.append('explicit')
        if previous is None:
            reasons.append('start_or_invalid')
        else:
            native_connection = _native_display_connection(previous, point)
            for key, reason in (('kind', 'kind'), ('source', 'source'), ('segment_id', 'segment'),
                                ('run_id', 'run'), ('map_id', 'map'), ('route_id', 'route'),
                                ('pause_epoch', 'pause'), ('anchor_epoch', 'reanchor'),
                                ('resume_epoch', 'resume'), ('phase', 'phase'), ('action_epoch', 'action'),
                                ('capture_clock', 'capture_clock'), ('frame_clock', 'frame_clock')):
                if point.get(key) != previous.get(key) and not (key == 'action_epoch' and native_connection):
                    reasons.append(reason)
            old_stamp = previous.get('capture_timestamp')
            if finite_number(stamp) and finite_number(old_stamp):
                if not 0 < stamp - old_stamp < (.45 if point['kind'] == 'input_track_fix' else 2.):
                    reasons.append('frame_clock_gap')
            elif point['kind'] != 'verified' and previous['kind'] == point['kind']:
                reasons.append('missing_clock')
            if point['kind'] == 'input_track_fix' and previous['kind'] == point['kind']:
                old_seq = previous.get('frame_seq')
                if (frame_seq is not None or old_seq is not None) and not native_connection and (
                        frame_seq is None or old_seq is None or frame_seq != old_seq + 1):
                    reasons.append('frame_sequence_gap')
            if 'seq' in point and 'seq' in previous and point['seq'] != previous['seq'] + 1:
                reasons.append('sequence_gap')
        if point['kind'] == 'verified':
            reasons.append('verified_point')
        if reasons:
            point.update(break_before=True, break_reasons=list(dict.fromkeys(reasons)))
        previous = point
        points.append(point)
    return points


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def kibo_cycle_start(timestamp):
    """Epoch seconds for the Beijing 04:00 refresh, independent of host timezone."""
    return math.floor((timestamp + 4 * 3600) / 86400) * 86400 - 4 * 3600 if finite_number(timestamp) else None


# Archived policy-v1 validation mirrors src.map.tracker ICON_TRUSTED_RADIUS_M /
# ICON_MAX_POSE_ERROR_M without importing its image-registration dependencies.
# Separate from route coverage and sensing-lifetime distances.
# 45m since G52; old records keep their own recorded trusted_radius_m (35).
COORDINATE_RADIUS_M = 45.0
ANCHOR_POSE_ERROR_M = 10.0


def mapping(value):
    return value if isinstance(value, dict) else {}


def minimap_coordinate_gate(observation, units, geometry=None, *, policy=False):
    """Validate raw pixels, never infer eligibility from an existing world point."""
    icon = mapping(observation.get('icon'))
    geometry = geometry or {}
    scale = mapping(observation.get('scale_assumption')) or mapping(geometry.get('scale_assumption'))
    offset = xy(icon.get('pixel_offset')) or xy(observation.get('pixel_offset')) or xy(geometry.get('pixel_offset'))
    radius, pixels = scale.get('radius_m'), scale.get('effective_radius_px')
    distance = (math.hypot(*offset) / pixels * radius if offset is not None
                and finite_number(radius) and radius > 0 and finite_number(pixels) and pixels > 0 else None)
    if distance is not None and not math.isfinite(distance):
        distance = None
    result = {'eligible': False, 'trusted_radius_m': COORDINATE_RADIUS_M,
              'apparent_distance_m': distance, 'pixel_offset': offset,
              'scale_assumption': scale, 'geometry_source': geometry.get('source', 'record_pixels')}
    reason = None
    if observation.get('source') == 'world_marker':
        reason = 'screen_marker_only'
    elif observation.get('edge_clamped') is True or icon.get('edge_clamped') is True:
        reason = 'edge_bearing_only'
    elif distance is None:
        reason = 'missing_minimap_pixel_geometry'
    elif distance > COORDINATE_RADIUS_M:
        reason = 'outside_trusted_radius'
    elif observation.get('coordinate_eligible') is False:
        reason = observation.get('projection_reason') or 'coordinate_ineligible'
    elif policy:
        limit = observation.get('trusted_radius_m')
        error = observation.get('player_pose_uncertainty_units')
        apparent = observation.get('apparent_distance_m')
        if (type(observation.get('coordinate_policy_version')) is not int
                or observation['coordinate_policy_version'] != 1
                or observation.get('coordinate_eligible') is not True
                or observation.get('coordinate_status') != 'near_center_anchor'
                or icon.get('edge_clamped') is not False
                or not finite_number(limit) or not 0 < limit <= COORDINATE_RADIUS_M
                or distance > limit):
            reason = 'invalid_coordinate_policy'
        elif observation.get('player_pose_verified') is not True:
            reason = 'pose_unverified'
        elif not finite_number(error) or not 0 <= error <= ANCHOR_POSE_ERROR_M * units:
            reason = 'pose_uncertain'
        elif not finite_number(apparent) or not math.isclose(apparent, distance, rel_tol=1e-6, abs_tol=1e-6):
            reason = 'inconsistent_pixel_distance'
    result.update(eligible=reason is None, reason=reason or 'within_trusted_radius')
    return result


def legacy_egg_geometry(record, directory):
    """Version-2 egg pixels used this layout; image dimensions supply the scale.

    A first-frame screenshot is resolution evidence only, NOT evidence that the
    retained world coordinate was acquired in that frame. coordinate_view also
    requires the coordinate to reproduce from the last observation's raw pixels.
    Older/missing evidence never defaults to a 1080p frame or to an inner icon.
    """
    if record.get('source') != 'minimap' or record.get('detector_version') != 2:
        return None
    center = xy(record.get('screen_xy'))
    image = record.get('image')
    if center is None or not isinstance(image, str):
        return None
    path = directory / image
    if (not path.resolve().is_relative_to(directory.resolve()) or path.suffix.lower() != '.png'
            or path.is_symlink() or any(p.is_symlink() for p in path.parents)):
        return None
    try:
        with path.open('rb') as handle:
            header = handle.read(24)
        if len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
            return None
        width, height = int.from_bytes(header[16:20], 'big'), int.from_bytes(header[20:24], 'big')
        if not 0 < width <= 16384 or not 0 < height <= 16384:
            return None
    except OSError:
        return None
    scale = height / 1080
    return {'pixel_offset': [center[0] - 144.5 * scale, center[1] - 123 * scale],
            'scale_assumption': {'radius_m': 60, 'effective_radius_px': 84.8 * scale,
                                 'north_up': True, 'calibrated': False},
            'source': {'kind': 'legacy_v2_egg_screen_pixels', 'screen_xy_field': 'screen_xy',
                       'resolution_image': str(path), 'frame_size': [width, height],
                       'image_timestamp': record.get('image_timestamp'),
                       'note': 'Image provides resolution only; position must match the current pixel projection.'}}


def coordinate_view(record, units, *, egg=False, geometry=None, cycle=None, spans_refresh=False):
    """One source-specific 45m gate for eggs and specials, old and new records."""
    if egg:
        from src.map.special_kibo_sightings import project_egg_record
        record = project_egg_record(record)
        if record.get('source_projection'):
            geometry = None  # 旧混杂 screen_xy 不再配上另一帧位姿重投影。
    latest_gate = minimap_coordinate_gate(record, units, geometry)
    proposals, decisions = [], []
    if 'coordinate_anchor' in record:
        anchor = mapping(record.get('coordinate_anchor'))
        # A new writer's null/invalid anchor is authoritative. Never revive a
        # deprecated estimate or a stale best_interior_estimate behind its back.
        proposals.append(('coordinate_anchor', xy(anchor.get('position')), anchor, anchor.get('timestamp'),
                          anchor.get('uncertainty_units'), None, True))
    else:
        if not egg:
            best = mapping(record.get('best_interior_estimate'))
            if xy(best.get('position')) is not None:
                evidence = best
                if not mapping(best.get('icon')):
                    # Legacy best snapshots omitted pixels/pose. Only the SAME
                    # timestamp + SAME position can borrow the current pixels.
                    evidence = record if (finite_number(best.get('timestamp'))
                        and best['timestamp'] == record.get('last_seen')
                        and xy(best.get('position')) == xy(record.get('estimated_world'))) else {}
                proposals.append(('best_interior_estimate', xy(best.get('position')), evidence,
                                  best.get('timestamp'), best.get('uncertainty_units'), None, False))
        source = 'world_estimate' if egg else 'estimated_world'
        uncertainty = record.get('uncertainty_units', record.get(f'{source}_uncertainty_units'))
        proposals.append((source, xy(record.get(source)), record, record.get('last_seen'),
                          uncertainty, geometry, False))
    estimates = []
    for source, position, evidence, stamp, uncertainty, pixels, policy in proposals:
        gate = minimap_coordinate_gate(evidence, units, pixels, policy=policy)
        reason = 'screen_marker_only' if record.get('source') == 'world_marker' else (
            gate['reason'] if not gate['eligible'] else None)
        if egg and gate['eligible']:
            error = evidence.get('player_pose_uncertainty_units', evidence.get('pose_error'))
            if evidence.get('player_pose_verified') is not True:
                reason = 'pose_unverified'
            elif not finite_number(error) or not 0 <= error <= ANCHOR_POSE_ERROR_M * units:
                reason = 'pose_uncertain'
        pose = xy(evidence.get('player_pose'))
        if position is None:
            reason = reason or 'no_recorded_coordinate'
        elif not finite_number(stamp):
            reason = reason or 'missing_coordinate_timestamp'
        elif spans_refresh and kibo_cycle_start(stamp) != cycle:
            reason = reason or 'cross_refresh_coordinate'
        elif pose is None:
            reason = reason or 'missing_source_player_pose'
        elif gate['eligible']:
            scale = gate['scale_assumption']
            dx, dy = gate['pixel_offset']
            factor = scale['radius_m'] * units / scale['effective_radius_px']
            projected = [pose[0] + dx * factor, pose[1] - dy * factor]
            if scale.get('north_up') is not True or math.dist(position, projected) > .01:
                reason = 'coordinate_observation_mismatch'
        if reason:
            gate = {**gate, 'eligible': False, 'reason': reason}
        decisions.append({'source': source, 'timestamp': stamp, 'gate': gate})
        if not gate['eligible']:
            continue
        uncertainty = uncertainty if finite_number(uncertainty) and uncertainty >= 0 else None
        icon = mapping(evidence.get('icon'))
        confidence = evidence.get('confidence', icon.get('confidence'))
        provenance = {'source_field': source, 'timestamp': stamp,
                      'observation_binding': 'snapshot' if evidence is not record else 'matching_current_pixels',
                      'player_pose': pose, 'player_pose_verified': evidence.get('player_pose_verified'),
                      'icon': icon, 'screen_xy': evidence.get('screen_xy'), 'gate': gate,
                      'confidence': confidence}
        quality = (not policy, uncertainty if uncertainty is not None else math.inf,
                   evidence.get('player_pose_verified') is not True,
                   -confidence if finite_number(confidence) else 0, -stamp)
        estimates.append((quality, {'position': position, 'uncertainty_units': uncertainty,
                                   'position_source': source, 'position_timestamp': stamp,
                                   'position_provenance': provenance, 'position_gate': gate}))
    chosen = min(estimates, key=lambda p: p[0])[1] if estimates else {}
    if not egg and 'candidate_spawns' in record and not record.get('candidate_spawns'):
        snap = (record.get('bearing_fix') or {}).get('snap') or {}
        if snap.get('status') not in ('unique', 'ambiguous'):
            chosen = {}
    tri_choice = None
    if record.get('triangulated_position'):
        if egg:
            from src.map.special_kibo_sightings import qualified_egg_triangulation
            tri = qualified_egg_triangulation(record, units) or {}
        else:
            tri = record['triangulated_position']
        pos = xy(tri.get('position'))
        if pos is not None:
            tri_choice = {
                'position': pos,
                'uncertainty_units': tri.get('uncertainty_units'),
                'position_source': 'bearing_triangulation',
                'position_timestamp': tri.get('timestamp', record.get('last_seen')) if egg else record.get('last_seen'),
                'position_provenance': {'source_field': 'triangulated_position', 'triangulation': tri},
                'position_gate': {'eligible': True, 'reason': None, 'method': 'bearing_triangulation'},
                'coordinate_status': 'bearing_triangulated',
            }
    buoy_choice = None
    if record.get('world_buoy_confirmed') and isinstance(record.get('world_3d_range'), dict):
        buoy_pos = xy(record.get('position')) or xy(record.get('estimated_world'))
        if buoy_pos is not None:
            buoy_choice = {
                'position': [round(float(buoy_pos[0]), 1), round(float(buoy_pos[1]), 1)],
                'uncertainty_units': round(12.0 * float(units or 3.2768), 2),
                'position_source': 'world_3d_buoy',
                'coordinate_status': 'world_3d_projected',
                'position_timestamp': record.get('last_seen') or record.get('first_seen'),
                'position_provenance': {
                    'source_field': 'world_3d_range',
                    'measurement': True,
                    'human_confirmed': False,
                    'method': 'world_3d_buoy',
                    'world_3d_range': record.get('world_3d_range'),
                    'note': '3D 浮标距离与小地图方位角实测投影确认。',
                },
                'position_gate': {'eligible': True, 'reason': None, 'method': 'world_3d_buoy'},
            }
    if not chosen and (tri_choice is not None or buoy_choice is not None):
        if buoy_choice is not None and tri_choice is not None:
            u = float(units or 3.2768)
            gap_m = math.dist(buoy_choice['position'], tri_choice['position']) / max(1e-6, u)
            tri_meta = mapping(tri_choice['position_provenance'].get('triangulation'))
            tri_unc = tri_choice.get('uncertainty_units')
            angle_span = tri_meta.get('angle_span_deg') or tri_meta.get('parallax_deg')
            baseline_m = tri_meta.get('baseline_m')
            tri_strong = (
                (finite_number(angle_span) and float(angle_span) >= 15.0
                 and (not finite_number(baseline_m) or float(baseline_m) >= 30.0))
                or (finite_number(tri_unc) and float(tri_unc) <= 12.0 * u
                    and int(record.get('observations') or 1) >= 2)
            )
            if gap_m <= 20.0:
                chosen = buoy_choice
                chosen['position_provenance'] = {
                    **chosen['position_provenance'],
                    'arbitration': 'dual_consistent',
                    'triangulation_gap_m': round(gap_m, 1),
                    'note': f'3D 浮标与 2D 方位交会一致（偏差 {gap_m:.1f}m），双源交叉确认。',
                }
            elif tri_strong:
                chosen = tri_choice
                chosen['position_provenance'] = {
                    **chosen['position_provenance'],
                    'arbitration': '2d_geometry_rescue',
                    'buoy_gap_m': round(gap_m, 1),
                    'note': f'2D 多帧方位交会几何稳定（与 3D 浮标偏差 {gap_m:.1f}m），自动由 2D 交会兜底接管。',
                }
            else:
                chosen = buoy_choice
                chosen['position_provenance'] = {
                    **chosen['position_provenance'],
                    'arbitration': '3d_buoy_preferred',
                    'triangulation_gap_m': round(gap_m, 1),
                    'note': f'2D 交会张角不足，采用游戏实测 3D 浮标投影（偏差 {gap_m:.1f}m）。',
                }
        elif buoy_choice is not None:
            chosen = buoy_choice
        else:
            chosen = tri_choice
    # 目录位置独立于测量anchor；仅在服务器重放两原帧唯一候选后用于显示。
    from src.map.site_binding import qualified_site_binding
    fixed = qualified_site_binding(record, units)
    # P3: 防止单次观测瞬时误报借远处真目标的 3D 浮标距离矛盾绑定到近处目录点（例如 apparent<=25m 却配了 >=75m 浮标）
    if fixed and not egg and int(record.get('observations') or 1) <= 1:
        ocr_d = record.get('ocr_distance_m')
        raw_proj = mapping(mapping(record.get('fixed_site_binding')).get('projection'))
        app_m = raw_proj.get('apparent_distance_m')
        if (finite_number(ocr_d) and float(ocr_d) >= 75.0
                and finite_number(app_m) and float(app_m) <= 25.0):
            fixed = None
    if fixed and (not spans_refresh or kibo_cycle_start(fixed['timestamp']) == cycle):
        chosen = {
            'position': fixed['position'], 'uncertainty_units': None,
            'position_source': 'fixed_site_catalog', 'position_timestamp': fixed['timestamp'],
            'coordinate_status': 'catalog_associated',
            'fixed_site_id': fixed['site_id'], 'fixed_site_label': fixed['label'],
            'catalog_fingerprint': fixed['catalog_fingerprint'],
            'position_provenance': {'source_field': 'fixed_site_binding',
                'measurement': False, 'human_confirmed': False, 'validation': fixed['validation'],
                'binding': fixed['binding'],
                'note': ('方位目录推测；仅在已知目录中唯一匹配，不是实测或物种确认。'
                         if fixed.get('method') == 'same_frame_bearing_catalog'
                         else '目录关联推测；坐标来自固定站点目录，不是实测位置。'),
                'method': fixed.get('method', 'near_center_catalog')},
            'position_gate': {'eligible': True,
                'reason': fixed['binding'].get('reason', 'two_unique_near_center_frames'),
                'method': 'fixed_site_catalog'},
        }
    if not chosen and egg:
        raw_binding = mapping(record.get('fixed_site_binding'))
        proj = mapping(raw_binding.get('projection'))
        proj_pos = xy(proj.get('position'))
        apparent_m = proj.get('apparent_distance_m')
        pose_allow_m = proj.get('pose_allowance_m')
        if (proj.get('mode') == 'near_center'
                and proj.get('edge_clamped') is False
                and proj_pos is not None
                and finite_number(apparent_m) and 0.0 <= float(apparent_m) <= 46.5
                and finite_number(pose_allow_m) and 0.0 <= float(pose_allow_m) <= 10.0):
            chosen = {
                'position': [round(float(proj_pos[0]), 1), round(float(proj_pos[1]), 1)],
                'uncertainty_units': round(float(pose_allow_m) * float(units or 3.2768), 2),
                'position_source': 'minimap_near_center',
                'coordinate_status': 'near_center_sift',
                'position_timestamp': record.get('timestamp') or record.get('first_seen'),
                'position_provenance': {'source_field': 'fixed_site_binding.projection',
                    'measurement': True, 'human_confirmed': False,
                    'method': 'minimap_near_center_sift',
                    'note': '小地图中心圈实测投影（官方目录未收录点位，由同帧小地图 SIFT 定位确认）。'},
                'position_gate': {'eligible': True, 'reason': 'near_center_minimap_sift',
                    'method': 'minimap_near_center_sift'},
            }
    unlocated_reason = decisions[0]['gate']['reason'] if decisions else None
    if 'coordinate_anchor' in record and record['coordinate_anchor'] is None and not latest_gate['eligible']:
        unlocated_reason = latest_gate['reason']
    if egg and not chosen and record.get('source_projection'):
        unlocated_reason = 'legacy_mixed_sources'
    return {'position': None, 'uncertainty_units': None, 'position_source': None,
            'position_timestamp': None, 'position_provenance': None, 'position_gate': None,
            **chosen, 'position_allowed': bool(chosen), 'bearing_only': not bool(chosen),
            'coordinate_status': (chosen.get('coordinate_status') if chosen and chosen.get('coordinate_status')
                                  else 'near_center_anchor' if chosen and chosen['position_source'] == 'coordinate_anchor'
                                  else 'legacy_near_center_estimate' if chosen else 'sensed_only'),
            'projection_reason': None if chosen else unlocated_reason,
            'coordinate_decisions': decisions, 'latest_observation_gate': latest_gate}


def discovery_state(view, *, confirmed=True):
    """类别待确认优先；分类排除/隐藏不改变发现状态，定位只取既有门控结果。"""
    return ('pending' if not confirmed else
            'located' if view.get('position_allowed') and view.get('position') is not None else 'unlocated')


def _rough_estimate(record, units):
    """为未通过正式定位门控的感知记录推算粗略估计坐标，仅用于半透明疑似展示与查漏补缺。"""
    pose = xy(record.get('player_pose'))
    icon = mapping(record.get('icon'))
    bearing = icon.get('bearing_deg')
    if not finite_number(bearing):
        bearing = record.get('bearing_deg')
    # 顶层位姿只保留最后一帧；最后一帧刚好没可靠位姿时，方位轨迹里仍有同源历史位姿可用。
    track_dist = None
    if pose is None and isinstance(record.get('bearing_track'), list):
        for entry in reversed(record['bearing_track']):
            if not isinstance(entry, dict):
                continue
            candidate = xy(entry.get('player_pose'))
            if candidate is None:
                continue
            pose = candidate
            if finite_number(entry.get('bearing_deg')):
                bearing = entry.get('bearing_deg')
            track_dist = entry.get('apparent_m')
            break
    # 1. 优先取记录内已算出的未验证世界坐标估计
    for key in ('coordinate_anchor', 'best_interior_estimate'):
        sub = mapping(record.get(key))
        pos = xy(sub.get('position'))
        if pos is not None:
            return pos, 'unverified_estimate', pose
    for key in ('estimated_world', 'world_estimate'):
        pos = xy(record.get(key))
        if pos is not None:
            return pos, 'unverified_estimate', pose
    # 2. 仅有玩家位姿 + 方位角时，优先用 3D 浮标测距 / 圈内表观距离，最后才退回小地图边缘典型半径(60m)
    if pose is not None and finite_number(bearing):
        w3 = record.get('world_3d_range')
        dist_m = w3.get('distance_m') if isinstance(w3, dict) else None
        if not (finite_number(dist_m) and 1.0 <= dist_m <= 400.0):
            dist_m = record.get('ocr_distance_m')
        if not (finite_number(dist_m) and 1.0 <= dist_m <= 400.0):
            dist_m = track_dist
        if not (finite_number(dist_m) and 1.0 <= dist_m <= 400.0):
            is_edge = bool(record.get('edge_clamped', icon.get('edge_clamped')))
            app_m = record.get('apparent_distance_m')
            if not is_edge and finite_number(app_m) and 1.0 <= float(app_m) <= 60.0:
                dist_m = float(app_m)
            elif not is_edge:
                off = icon.get('pixel_offset')
                if isinstance(off, (list, tuple)) and len(off) == 2 and all(finite_number(v) for v in off):
                    scale_info = mapping(record.get('scale_assumption'))
                    eff_r = scale_info.get('effective_radius_px')
                    rad_m = scale_info.get('radius_m')
                    eff_r = float(eff_r) if finite_number(eff_r) and float(eff_r) > 0 else 84.8
                    rad_m = float(rad_m) if finite_number(rad_m) and float(rad_m) > 0 else 60.0
                    d_px = math.hypot(float(off[0]), float(off[1]))
                    cand_m = d_px * rad_m / eff_r
                    if 1.0 <= cand_m <= 60.0:
                        dist_m = cand_m
        if not (finite_number(dist_m) and 1.0 <= dist_m <= 400.0):
            dist_m = 60.0
        rad = math.radians(float(bearing))
        dist_u = float(dist_m) * float(units or 3.2768)
        est = [round(pose[0] + math.sin(rad) * dist_u, 1), round(pose[1] + math.cos(rad) * dist_u, 1)]
        return est, 'bearing_projection', pose
    # 3. 退回玩家当时位姿作为附近参考
    if pose is not None:
        return pose, 'player_pose_only', pose
    return None, None, None


def sighting_view(record, run_id, index, mid, units, *, egg=False, geometry=None, persistent=False):
    raw_record = record
    if egg:
        from src.map.special_kibo_sightings import project_egg_record, egg_category_confirmed
        record = project_egg_record(record)
    first = record.get('first_seen')
    last = record.get('last_seen', first)
    cycle = kibo_cycle_start(first if finite_number(first) else last)
    spans_refresh = not (egg or persistent) and cycle is not None and kibo_cycle_start(last) not in (None, cycle)
    icon = mapping(record.get('icon'))
    coordinates = coordinate_view(record, units, egg=egg, geometry=geometry, cycle=cycle, spans_refresh=spans_refresh)
    observations = record.get('observations')
    observations = observations if isinstance(observations, int) and not isinstance(observations, bool) and observations > 0 else 1
    ref = f'{run_id}:egg:{index}' if egg else f'{run_id}:{index}:{record.get("id", "")}'
    est_pos, est_src, est_pose = _rough_estimate(record, units)
    raw_bt = record.get('bearing_track')
    compact_bt = []
    if isinstance(raw_bt, list) and raw_bt:
        step = max(1, len(raw_bt) // 32)
        for entry in raw_bt[::step][:32]:
            if not isinstance(entry, dict):
                continue
            bp = xy(entry.get('pose') or entry.get('player_pose'))
            bd = entry.get('bearing_deg')
            if bp is not None and finite_number(bd):
                compact_bt.append({
                    't': entry.get('t') if finite_number(entry.get('t')) else None,
                    'pose': bp,
                    'bearing_deg': round(float(bd), 1),
                    'run_id': run_id,
                })
    raw_w3 = record.get('world_3d_range')
    raw_w3_hist = record.get('world_3d_history')
    compact_w3_hist = []
    if isinstance(raw_w3_hist, list) and raw_w3_hist:
        step = max(1, len(raw_w3_hist) // 32)
        for h in raw_w3_hist[::step][:32]:
            if isinstance(h, dict):
                compact_w3_hist.append({**h, 'run_id': run_id})
    elif isinstance(raw_w3, dict):
        # 兼容仅有单帧 world_3d_range 的历史记录：补齐 player_pose / target_xy / t
        hp = xy(raw_w3.get('player_pose')) or est_pose or (compact_bt[-1]['pose'] if compact_bt else None)
        ht = xy(raw_w3.get('target_xy')) or xy(record.get('position')) or est_pos
        ht_ts = raw_w3.get('t') if finite_number(raw_w3.get('t')) else (compact_bt[-1]['t'] if compact_bt else last)
        if hp is not None and ht is not None:
            compact_w3_hist.append({
                **raw_w3,
                't': ht_ts,
                'player_pose': hp,
                'target_xy': ht,
                'run_id': run_id,
            })
    tri_pos = xy(mapping(record.get('triangulated_position')).get('position'))
    return {
        'id': record.get('id'), 'run_id': run_id, 'map_id': mid, 'record_index': index, 'ref': ref,
        'first_seen': first, 'last_seen': last, 'cycle_start': cycle,
        'spans_refresh': spans_refresh, 'observations': observations, **coordinates,
        'discovery_state': discovery_state(coordinates,
            confirmed=egg_category_confirmed(raw_record) if egg else True),
        'bearing_deg': icon.get('bearing_deg'),
        'edge_clamped': record.get('edge_clamped', icon.get('edge_clamped')),
        # 蛋的玩家位姿只保留在原始证据；旧界面会把顶层 player_pose 当地图落点。
        'player_pose': xy(record.get('player_pose')) if not spans_refresh and not egg else None,
        'estimated_position': est_pos,
        'estimated_position_source': est_src,
        'estimated_player_pose': est_pose,
        'world_3d_range': raw_w3 if isinstance(raw_w3, dict) else None,
        'world_3d_history': compact_w3_hist,
        'triangulated_position': tri_pos,
        'bearing_track': compact_bt,
        'ocr_distance_m': record.get('ocr_distance_m'), 'suspected': record.get('suspected'),
        'classification': record.get('classification'),
        'suspected_reason': record.get('suspected_reason'),
        'units_per_meter': units,
        'candidates': [{'point_id': c.get('point_id'), 'position': xy(c.get('position'))}
                       for c in record.get('candidate_spawns', []) if isinstance(c, dict)],
        'raw_record': raw_record,
    }


def apply_coordinate_correction(view, corrections, kind):
    """Run-scoped, fingerprint-bound human review; never edit the raw record."""
    scope = mapping(mapping(corrections.get('kinds')).get(kind))
    if scope.get('default_action') != 'unlocated':
        return
    anchor = mapping(mapping(scope.get('anchors')).get(view['ref']))
    raw = view['raw_record']
    fingerprint = hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False,
                                           separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
    valid = (anchor.get('basis') == 'user_confirmed' and anchor.get('record_sha256') == fingerprint
             and anchor.get('record_id') == view['id'] and anchor.get('record_index') == view['record_index']
             and xy(anchor.get('position')) is not None)
    view['coordinate_correction'] = {'sidecar': corrections['sidecar'], 'run_id': view['run_id'],
        'reason': scope.get('reason'), 'action': 'user_confirmed_anchor' if valid else 'unlocated',
        'anchor': anchor or None, 'record_fingerprint_matched': bool(valid),
        'automatic_position_before_review': view['position'],
        'automatic_position_provenance': view['position_provenance']}
    view.update(position=None, world_estimate=None, position_allowed=False, bearing_only=True,
                position_source=None, position_timestamp=None, position_provenance=None,
                position_gate=None, uncertainty_units=None, coordinate_status='user_review_unlocated',
                projection_reason='run_review_unconfirmed', association_blocked=True)
    if valid:
        view.update(position=xy(anchor['position']), position_allowed=True, bearing_only=False,
                    coordinate_status='user_confirmed_anchor', projection_reason=None,
                    position_source='user_confirmed_sidecar',
                    position_provenance={'sidecar': corrections['sidecar'], 'basis': 'user_confirmed',
                                         'record_ref': view['ref'], 'source': anchor.get('source'),
                                         'note': 'Human confirmation, not a passed 45m projection or a new observation.'})


def apply_boss_verdict(view, record):
    """扫描时的 boss 点位结论（G53）。不改原始记录。

    ``boss_site``：确定是 boss 图标，排除出特殊奇波档案（证据保留在排除列表里）。
    ``boss_suspect``：boss 旁边的普通刷新点也说得通，标“疑似”。还没有合格坐标时，
    用最可能的刷新点坐标显示，并在来源里写明这不是实测。
    """
    boss = mapping(record.get('boss_site'))
    suspect = mapping(record.get('boss_suspect'))
    if record.get('world_buoy_confirmed'):
        # 3D 浮标确认的特殊奇波不再被 Boss/解密点排除或降级为疑似。
        return
    if boss and not view.get('excluded_from_special'):
        view.update(excluded_from_special=True, boss_site=boss)
        return
    if not suspect or record.get('suspected') is False:
        return
    spots = [xy(mapping(s).get('position')) for s in suspect.get('spawns') or []]
    spots = [s for s in spots if s is not None]
    view['boss_suspect'] = {'name': suspect.get('name'), 'kind': suspect.get('kind'),
                            'site': xy(suspect.get('site')), 'spawns': spots}
    view['suspected'] = True
    if view['position'] is None and spots and view.get('coordinate_status') != 'user_review_unlocated':
        view.update(position=spots[0], position_allowed=True, bearing_only=False,
                    position_source='boss_suspect_spawn', coordinate_status='boss_suspect_spawn',
                    projection_reason=None,
                    position_provenance={'source_field': 'boss_suspect', 'boss': suspect.get('name'),
                                         'spawns': spots,
                                         'note': 'Catalogue spawn next to a known boss; not a measured position.'})


def _solve_ray_landing_center(rays, landings, upm):
    """纯几何 2D 射线 + 3D 浮标水平落点的鲁棒最小二乘（Huber IRLS）交汇中心。

    返回 (pos_xy, median_err_m) 或 (None, None)。
    """
    eqs = []
    for px, py, brg in rays:
        rad = math.radians(brg)
        nx, ny = math.cos(rad), -math.sin(rad)
        eqs.append((nx, ny, nx * px + ny * py, 1.0))
    for tx, ty in landings:
        # 每个 3D 浮标实测水平落点提供 X/Y 双向约束，权重高于单条 2D 方位线
        eqs.append((1.0, 0.0, tx, 2.5))
        eqs.append((0.0, 1.0, ty, 2.5))
    if len(eqs) < 2:
        return None, None
    huber_u = 10.0 * float(upm or 3.2768)
    weights = [e[3] for e in eqs]
    sol = None
    for _ in range(4):
        a00 = a01 = a11 = b0 = b1 = 0.0
        for (nx, ny, rhs, _), w in zip(eqs, weights):
            a00 += w * nx * nx
            a01 += w * nx * ny
            a11 += w * ny * ny
            b0 += w * nx * rhs
            b1 += w * ny * rhs
        det = a00 * a11 - a01 * a01
        if abs(det) < 1e-6:
            return None, None
        sx = (a11 * b0 - a01 * b1) / det
        sy = (-a01 * b0 + a00 * b1) / det
        if not (math.isfinite(sx) and math.isfinite(sy)):
            return None, None
        sol = (sx, sy)
        new_w = []
        for nx, ny, rhs, base_w in eqs:
            r = abs(nx * sx + ny * sy - rhs)
            new_w.append(base_w if r <= huber_u else base_w * (huber_u / r))
        weights = new_w
    if sol is None:
        return None, None
    sx, sy = sol
    errs_m = []
    for px, py, brg in rays:
        rad = math.radians(brg)
        nx, ny = math.cos(rad), -math.sin(rad)
        errs_m.append(abs(nx * sx + ny * sy - (nx * px + ny * py)) / float(upm or 3.2768))
    for tx, ty in landings:
        errs_m.append(math.hypot(sx - tx, sy - ty) / float(upm or 3.2768))
    errs_m.sort()
    med_err = errs_m[len(errs_m) // 2] if errs_m else 999.0
    return [round(sx, 1), round(sy, 1)], med_err


def group_sightings(sightings, *, persistent=False, spawn_sites=None):
    """Group only allowed anchors; sensing batches are NOT creature identities."""
    def quality(s):
        uncertainty = s['uncertainty_units']
        evidence = mapping(s.get('position_provenance'))
        confidence = evidence.get('confidence')
        return (s['position'] is None, s['position_source'] != 'user_confirmed_sidecar',
                s['position_source'] == 'world_3d_buoy',
                uncertainty if uncertainty is not None else math.inf,
                evidence.get('player_pose_verified') is not True,
                -confidence if finite_number(confidence) else 0, s['ref'])

    def same_cycle(a, b):
        return (a['map_id'] == b['map_id'] and (persistent or (a['cycle_start'] is not None
                and a['cycle_start'] == b['cycle_start'] and not a['spans_refresh'] and not b['spans_refresh'])))

    def candidates(s):
        # Co-located catalog entries are multiple possible species, not distinct identities.
        return {tuple(c['position']) for c in s['candidates'] if c['position']}

    def simultaneous_conflict(a, b):
        def observation(s):
            if s['position'] is not None:
                return s['position_timestamp'], mapping(s.get('position_provenance'))
            return s['last_seen'], s['raw_record']
        ta, ra = observation(a)
        tb, rb = observation(b)
        if a['run_id'] != b['run_id'] or not finite_number(ta) or ta != tb:
            return False
        pa = xy(mapping(ra.get('icon')).get('center')) or xy(ra.get('screen_xy'))
        pb = xy(mapping(rb.get('icon')).get('center')) or xy(rb.get('screen_xy'))
        scale_info = mapping(mapping(ra.get('gate')).get('scale_assumption')) or mapping(ra.get('scale_assumption'))
        radius = scale_info.get('effective_radius_px', 84.8)
        scale = radius / 84.8 if finite_number(radius) and radius > 0 else 1
        # Different simultaneous glyphs never collapse just because their world
        # fixes are nearby. Compare the ANCHOR frame, not its latest outer icon.
        return pa is None or pb is None or math.dist(pa, pb) > 6 * scale

    def near_interior(a, b):
        if a.get('association_blocked') or b.get('association_blocked'):
            return False  # Human review must not silently endorse other records.
        fixed_a, fixed_b = a.get('fixed_site_id'), b.get('fixed_site_id')
        if fixed_a or fixed_b:
            # 同周期的同目录站点精确归组；不跨类、跨地图或跨刷新合并。
            # 不让近距离旧测量/方位记录绕过目录身份重新聚类。
            same_site = (bool(fixed_a and fixed_b) and fixed_a == fixed_b
                         and a.get('fixed_site_label') == b.get('fixed_site_label')
                         and a['map_id'] == b['map_id'] and a['cycle_start'] is not None
                         and a['cycle_start'] == b['cycle_start']
                         and not a['spans_refresh'] and not b['spans_refresh'])
            if not same_site:
                # 若两者都有明确目录 site_id 但不同，永不合并；若仅一方有 site_id 而另一方为同周期近距实测/推导落点（<=20m），归并到同一目标避免一拆二。
                if (not (fixed_a and fixed_b)
                        and same_cycle(a, b)
                        and not simultaneous_conflict(a, b)
                        and math.dist(a['position'], b['position']) <= 20 * min(a['units_per_meter'], b['units_per_meter'])):
                    return True
                return False
            if a.get('fixed_site_label') == 'egg':
                return True  # 同巢穴最多一颗；相邻但不同site_id永不合并。
            # 同刷新周期（同一天 04:00）内同站点重复发现自动去重；仅同帧双图标不合并。
            return not simultaneous_conflict(a, b)
        ca, cb = candidates(a), candidates(b)
        max_dist_m = 25 if (persistent and ('world_3d_buoy' in (a.get('position_source'), b.get('position_source')))) else 20
        return (same_cycle(a, b) and not simultaneous_conflict(a, b)
                and math.dist(a['position'], b['position']) <= max_dist_m * min(a['units_per_meter'], b['units_per_meter'])
                and (not ca or not cb or bool(ca & cb)))

    def bearing_matches(s, anchor):
        if (s.get('association_blocked') or anchor.get('association_blocked')
                or not same_cycle(s, anchor) or anchor.get('position') is None
                or simultaneous_conflict(s, anchor)):
            return False
        ca, cb = candidates(s), candidates(anchor)
        if ca and cb and not (ca & cb):
            return False
        # 同刷新周期内，未定位记录的粗估位置若落在已确认点 25m 内，直接归并入该已确认目标。
        if s.get('estimated_position') is not None:
            if math.dist(s['estimated_position'], anchor['position']) <= 25 * min(s['units_per_meter'], anchor['units_per_meter']):
                return True
        if not finite_number(s.get('bearing_deg')):
            return False
        pose = s.get('player_pose') or s.get('estimated_player_pose')
        if not pose:
            return False
        dx, dy = (anchor['position'][i] - pose[i] for i in (0, 1))
        distance_m = math.hypot(dx, dy) / s['units_per_meter']
        angle = abs((math.degrees(math.atan2(dx, dy)) - s['bearing_deg'] + 180) % 360 - 180)
        # 近距离(<=35m)位姿误差折算角度更大，放宽到 18°；中远距离(35~195m)保持 12°。
        max_angle = 18.0 if distance_m <= 35.0 else 12.0
        return 0 < distance_m <= 195 and angle <= max_angle

    groups = []
    for s in sorted((s for s in sightings if s['position']), key=quality):
        # Complete-link (8m, the existing tracker's spatial identity threshold),
        # never transitive distance chaining or uncertainty-sized creature clusters.
        matches = [g for g in groups if all(near_interior(s, member) for member in g)]
        if len(matches) == 1:
            matches[0].append(s)
        else:
            groups.append([s])
    proposals = {}
    unplaced = []
    for s in (s for s in sightings if not s['position']):
        matches = [i for i, g in enumerate(groups) if any(bearing_matches(s, a) for a in g)]
        if len(matches) == 1:
            proposals.setdefault(matches[0], []).append(s)
        else:
            unplaced.append(s)  # No anchor or ambiguous direction: keep separate, no invented location.
    for i, pending in proposals.items():
        peers = groups[i] + pending
        for s in pending:
            if any(p is not s and simultaneous_conflict(s, p) for p in peers):
                unplaced.append(s)
            else:
                groups[i].append(s)
    # 多射线 + 3D 水平落点联合几何收敛与目录吸附（特殊奇波与奇波蛋通用）：
    # 1) 汇总未定位记录的全部 2D 方位射线与 3D 浮标落点，先向已知刷新点/蛋巢投票并同时算纯几何 Huber 交汇中心；
    # 2) 高分且广视差唯一收敛（或 >=2 个 3D 落点紧凑汇聚）-> 晋升为确认点（离已知刷新点 <=20m 吸附目录点，否则用纯几何交点）；
    # 3) 低分/窄视差/歧义 -> 合并为单个保守疑似点 '?'，投影在最高分刷新点或几何中心上，绝不留多条重复鬼影或全部丢弃。
    voted_groups = []
    if unplaced and (spawn_sites or len(unplaced) >= 1):
        cycle_buckets = {}
        for s in unplaced:
            ckey = (s['map_id'], None if persistent else s['cycle_start'], s['spans_refresh'])
            cycle_buckets.setdefault(ckey, []).append(s)
        remaining_unplaced = []
        for _ckey, bucket in cycle_buckets.items():
            pool = list(bucket)
            for _ in range(8):
                if not pool:
                    break
                member_rays = []
                member_landings = []
                for idx_m, m in enumerate(pool):
                    rays = []
                    for entry in (m.get('bearing_track') or ()):
                        if isinstance(entry, dict):
                            bp = xy(entry.get('pose') or entry.get('player_pose'))
                            bd = entry.get('bearing_deg')
                            if bp is not None and finite_number(bd):
                                rays.append((float(bp[0]), float(bp[1]), float(bd)))
                    if not rays:
                        mp = m.get('player_pose') or m.get('estimated_player_pose')
                        mb = m.get('bearing_deg')
                        if mp is not None and finite_number(mb):
                            rays.append((float(mp[0]), float(mp[1]), float(mb)))
                    landings = []
                    for h in (m.get('world_3d_history') or ()):
                        if isinstance(h, dict):
                            lp = xy(h.get('target_xy'))
                            if lp is not None:
                                landings.append((float(lp[0]), float(lp[1])))
                    member_rays.append((idx_m, m, rays))
                    member_landings.append((idx_m, landings))
                all_rays = [(idx_m, r) for idx_m, _, rays in member_rays for r in rays]
                all_landings = [(idx_m, lp) for idx_m, lps in member_landings for lp in lps]
                if not all_rays and not all_landings:
                    break
                upm = float(pool[0].get('units_per_meter') or 3.2768)
                scored_sites = []
                for site in (spawn_sites or ()):
                    sx, sy = float(site['position'][0]), float(site['position'][1])
                    hits_ang = []
                    hits_err = []
                    hit_members = set()
                    landing_hits = 0
                    for idx_m, (px, py, brg) in all_rays:
                        dx, dy = sx - px, sy - py
                        dist_m = math.hypot(dx, dy) / upm
                        if not (1.0 <= dist_m <= 195.0):
                            continue
                        true_brg = math.degrees(math.atan2(dx, dy)) % 360.0
                        err = abs((true_brg - brg + 180.0) % 360.0 - 180.0)
                        gate = 18.0 if dist_m <= 35.0 else 12.0
                        if err <= gate:
                            hits_ang.append(true_brg)
                            hits_err.append(err)
                            hit_members.add(idx_m)
                    for idx_m, (lx, ly) in all_landings:
                        if math.hypot(lx - sx, ly - sy) <= 25.0 * upm:
                            landing_hits += 1
                            hit_members.add(idx_m)
                    if not hits_ang and landing_hits == 0:
                        continue
                    angs = sorted(hits_ang)
                    if len(angs) >= 2:
                        gaps = [(angs[(j + 1) % len(angs)] - angs[j]) % 360.0 for j in range(len(angs))]
                        spread = 360.0 - max(gaps)
                    else:
                        spread = 0.0
                    mean_err = (sum(hits_err) / len(hits_err)) if hits_err else 0.0
                    eff_hits = len(hits_ang) + landing_hits * 3.0
                    score = eff_hits * (1.0 + min(spread, 90.0) / 45.0) / (1.0 + mean_err / 10.0)
                    scored_sites.append((score, len(hits_ang), landing_hits, spread, mean_err, site, hit_members))
                if not scored_sites:
                    # 目录外纯几何交汇兜底（防止表外未收录新点被完全丢弃）
                    geo_pos, geo_err = _solve_ray_landing_center(
                        [r for _, r in all_rays], [lp for _, lp in all_landings], upm)
                    if geo_pos is None:
                        break
                    angs = []
                    for _, (px, py, _brg) in all_rays:
                        angs.append(math.degrees(math.atan2(geo_pos[0] - px, geo_pos[1] - py)) % 360.0)
                    angs.sort()
                    spread = (360.0 - max((angs[(j + 1) % len(angs)] - angs[j]) % 360.0 for j in range(len(angs)))) if len(angs) >= 2 else 0.0
                    tight_geo = ((len(all_rays) >= 4 and spread >= 25.0 and geo_err <= 8.0)
                                 or (len(all_landings) >= 2 and geo_err <= 12.0))
                    if not tight_geo:
                        break
                    voted_groups.append((list(pool), {
                        'position': geo_pos,
                        'site_id': None,
                        'score': round(float(len(all_rays) + len(all_landings) * 3), 1),
                        'runner_up_score': 0.0,
                        'hits': len(all_rays),
                        'landing_hits': len(all_landings),
                        'spread_deg': round(spread, 1),
                        'mean_err_deg': round(geo_err, 1),
                        'geometric_center': geo_pos,
                        'geometric_err_m': round(geo_err, 1),
                        'confirmed': True,
                        'source_mode': 'multi_ray_geometric_fit',
                    }))
                    pool = []
                    break
                scored_sites.sort(key=lambda item: item[0], reverse=True)
                score, hit_cnt, landing_hits, spread, mean_err, top_site, hit_members = scored_sites[0]
                sx, sy = float(top_site['position'][0]), float(top_site['position'][1])
                runner_up = 0.0
                for sc2, _, _, _, _, site2, _ in scored_sites[1:]:
                    if math.hypot(float(site2['position'][0]) - sx, float(site2['position'][1]) - sy) > 25.0 * upm:
                        runner_up = sc2
                        break
                matched_members = [pool[idx_m] for idx_m in sorted(hit_members)]
                matched_rays = [r for idx_m, r in all_rays if idx_m in hit_members]
                matched_landings = [lp for idx_m, lp in all_landings if idx_m in hit_members]
                geo_pos, geo_err = _solve_ray_landing_center(matched_rays, matched_landings, upm)
                pool = [m for idx_m, m in enumerate(pool) if idx_m not in hit_members]
                high_consensus = (
                    (hit_cnt >= 4 and spread >= 25.0 and mean_err <= 8.0
                     and (runner_up <= 0.0 or score >= 2.2 * runner_up))
                    or (hit_cnt >= 8 and mean_err <= 4.0 and geo_err is not None and geo_err <= 2.0)
                    or (landing_hits >= 2 and (runner_up <= 0.0 or score >= 1.8 * runner_up))
                )
                # 若纯几何交汇极紧致但距目录点 >20m，说明真实目标在表外，直接采信纯几何交点不硬吸附错点
                use_geo = (
                    geo_pos is not None and geo_err is not None and geo_err <= 7.0
                    and ((hit_cnt >= 4 and spread >= 25.0) or landing_hits >= 2)
                    and math.hypot(geo_pos[0] - sx, geo_pos[1] - sy) > 20.0 * upm
                )
                final_pos = geo_pos if use_geo else [round(sx, 1), round(sy, 1)]
                vote_meta = {
                    'position': final_pos,
                    'site_id': None if use_geo else top_site.get('site_id'),
                    'score': round(score, 1),
                    'runner_up_score': round(runner_up, 1),
                    'hits': hit_cnt,
                    'landing_hits': landing_hits,
                    'spread_deg': round(spread, 1),
                    'mean_err_deg': round(mean_err, 1),
                    'geometric_center': geo_pos,
                    'geometric_err_m': round(geo_err, 1) if geo_err is not None else None,
                    'confirmed': high_consensus or use_geo,
                    'source_mode': 'multi_ray_geometric_fit' if use_geo else 'multi_ray_spawn_vote',
                }
                voted_groups.append((matched_members, vote_meta))
            remaining_unplaced.extend(pool)
        unplaced = remaining_unplaced

    # Unlocated tracks remain inspectable, but are shown as a run/cycle sensing
    # batch, not a swarm of guessed boxes or a claimed single creature identity.
    batches = {}
    for s in unplaced:
        key = (s['map_id'], s['run_id'], None if persistent else s['cycle_start'], s['spans_refresh'])
        batches.setdefault(key, []).append(s)
    groups.extend(batches.values())
    all_grouped = [(m, None) for m in groups] + voted_groups
    out = []
    for members, vote_meta in all_grouped:
        representative = min(members, key=quality)
        group = {k: v for k, v in representative.items() if k != 'raw_record'}
        if group.get('estimated_position') is None:
            for m in members:
                if m.get('estimated_position') is not None:
                    group['estimated_position'] = m['estimated_position']
                    group['estimated_position_source'] = m.get('estimated_position_source')
                    group['estimated_player_pose'] = m.get('estimated_player_pose')
                    if group.get('bearing_deg') is None:
                        group['bearing_deg'] = m.get('bearing_deg')
                    break
        first = [s['first_seen'] for s in members if finite_number(s['first_seen'])]
        last = [s['last_seen'] for s in members if finite_number(s['last_seen'])]
        img_owner = (representative if (representative.get('evidence_image') or {}).get('status') == 'available'
                     else next((m for m in members if (m.get('evidence_image') or {}).get('status') == 'available'), representative))
        group.update(
            group_id=f'{representative["map_id"]}:{representative["cycle_start"]}:{representative["ref"]}',
            group_kind='anchor' if representative['position'] is not None else 'sensing_batch',
            representative_ref=representative['ref'],
            evidence_image=img_owner.get('evidence_image'),
            evidence_run_id=img_owner.get('run_id'),
            evidence_image_kind=img_owner.get('evidence_image_kind') or ('egg' if persistent else 'special'),
            first_seen=min(first) if first else None, last_seen=max(last) if last else None,
            observations=sum(s['observations'] for s in members), member_count=len(members),
            anchor_member_count=sum(s['position'] is not None for s in members),
            suspected=False if any(s['suspected'] is False for s in members) else
                      True if any(s['suspected'] is True for s in members) else None,
            # 组里只要有一条不靠近 boss 的观测，就不是 boss 疑似。
            boss_suspect=(representative.get('boss_suspect')
                          if all(s.get('boss_suspect') for s in members) else None),
            world_3d_range=(representative.get('world_3d_range')
                            or next((m.get('world_3d_range') for m in members if isinstance(m.get('world_3d_range'), dict)), None)),
            world_3d_history=sorted(
                [h for m in members for h in (m.get('world_3d_history') or ())],
                key=lambda e: float(e.get('t') or 0), reverse=True,
            )[:64],
            triangulated_position=(representative.get('triangulated_position')
                                   or next((m.get('triangulated_position') for m in members if m.get('triangulated_position') is not None), None)),
            bearing_track=sorted(
                [entry for m in members for entry in (m.get('bearing_track') or ())],
                key=lambda e: float(e.get('t') or 0), reverse=True,
            )[:64],
            members=[{k: s.get(k) for k in ('ref', 'id', 'run_id', 'record_index', 'observations', 'discovery_state',
                                            'position_source', 'position_provenance', 'coordinate_status',
                                            'estimated_position', 'estimated_position_source', 'estimated_player_pose', 'bearing_deg',
                                            'world_3d_range')} for s in members],
        )
        # P5: 持续锁定一致性规则——真特殊奇波在 100m 内发现后会持续锁定到约 180~200m；
        # 若非贴边且无 3D 浮标确认，仅 1~2 帧瞬时闪现（<=1.5s）即消失，自动降级为疑似瞬时闪现，不作为已确认发现。
        if (not persistent
                and group.get('position_source') != 'user_confirmed_sidecar'
                and group.get('suspected') is not False
                and group['observations'] <= 2
                and all(m.get('edge_clamped') is False for m in members)
                and not group.get('world_3d_range')
                and not group.get('ocr_distance_m')
                and not group.get('world_3d_history')):
            dur = (float(group['last_seen']) - float(group['first_seen'])
                   if finite_number(group.get('first_seen')) and finite_number(group.get('last_seen')) else 0.0)
            if dur <= 1.5:
                group['suspected'] = True
                if not group.get('suspected_reason'):
                    group['suspected_reason'] = 'transient_unpersisted_flash'
        if vote_meta is not None:
            group['multi_ray_vote'] = vote_meta
            if vote_meta['confirmed']:
                group['position'] = vote_meta['position']
                group['position_allowed'] = True
                group['bearing_only'] = False
                group['discovery_state'] = 'located'
                group['group_kind'] = 'anchor'
                src_mode = vote_meta.get('source_mode') or 'multi_ray_spawn_vote'
                group['position_source'] = src_mode
                group['coordinate_status'] = src_mode
                group['suspected'] = False
                group['suspected_reason'] = None
                group['estimated_position'] = vote_meta['position']
                group['estimated_position_source'] = src_mode
            else:
                group['estimated_position'] = vote_meta['position']
                group['estimated_position_source'] = 'multi_ray_spawn_vote_suspected'
                group['suspected'] = True
                group['suspected_reason'] = 'ray_vote_low_consensus'
        out.append(group)
    out = _merge_nearby_regional_groups(out, persistent=persistent)
    return sorted(out, key=lambda s: s['first_seen'] or 0, reverse=True)


def _merge_nearby_regional_groups(groups, *, persistent=False, radius_m=35.0):
    """将同一刷新周期内空间接近（<=35m）的同类发现证据合并为区域大图标，消除相邻点位权重分裂导致的双疑似鬼影。"""
    if len(groups) <= 1:
        return groups

    def _display_pos(g):
        return xy(g.get('position')) or xy(g.get('estimated_position'))

    def _is_confirmed(g):
        return (
            xy(g.get('position')) is not None
            and g.get('position_allowed') is not False
            and not g.get('suspected')
            and not g.get('boss_suspect')
        )

    def _priority(g):
        return (
            0 if g.get('position_source') == 'user_confirmed_sidecar' else 1,
            0 if _is_confirmed(g) else 1,
            -int(g.get('observations') or 0),
            -(float(g.get('last_seen') or 0.0)),
        )

    ordered = sorted(groups, key=_priority)
    kept = []
    for g in ordered:
        if g.get('classification') == 'unknown_flashing':
            kept.append(g)
            continue
        pos = _display_pos(g)
        if pos is None:
            kept.append(g)
            continue
        upm = float(g.get('units_per_meter') or 3.2768)
        limit = radius_m * upm
        target = None
        for base in kept:
            if base.get('classification') == 'unknown_flashing':
                continue
            if base.get('map_id') != g.get('map_id'):
                continue
            if not persistent and (base.get('cycle_start') != g.get('cycle_start')
                                   or base.get('spans_refresh') != g.get('spans_refresh')):
                continue
            if base.get('position_source') == 'user_confirmed_sidecar' and g.get('position_source') == 'user_confirmed_sidecar':
                continue
            # 已确认精确定位点不吞并单帧未投票的纯感应批次（如超半径单帧估算），避免污染已确认观测计数
            if (_is_confirmed(base) and g.get('group_kind') == 'sensing_batch'
                    and not g.get('multi_ray_vote') and int(g.get('observations') or 0) <= 1):
                continue
            bpos = _display_pos(base)
            if bpos is None:
                continue
            if math.hypot(bpos[0] - pos[0], bpos[1] - pos[1]) <= limit:
                target = base
                break
        if target is None:
            kept.append(g)
            continue

        bpos = _display_pos(target)
        bw = max(1.0, float(target.get('observations') or 1)) * (2.0 if _is_confirmed(target) else 1.0)
        gw = max(1.0, float(g.get('observations') or 1)) * (2.0 if _is_confirmed(g) else 1.0)
        if target.get('position_source') == 'user_confirmed_sidecar':
            merged_pos = [round(bpos[0], 1), round(bpos[1], 1)]
        else:
            merged_pos = [
                round((bpos[0] * bw + pos[0] * gw) / (bw + gw), 1),
                round((bpos[1] * bw + pos[1] * gw) / (bw + gw), 1),
            ]
        target['observations'] = int(target.get('observations') or 0) + int(g.get('observations') or 0)
        target['members'] = list(target.get('members') or ()) + list(g.get('members') or ())
        target['member_count'] = len(target['members']) or (int(target.get('member_count') or 1) + int(g.get('member_count') or 1))
        target['anchor_member_count'] = int(target.get('anchor_member_count') or 0) + int(g.get('anchor_member_count') or 0)
        fs = [v for v in (target.get('first_seen'), g.get('first_seen')) if finite_number(v)]
        ls = [v for v in (target.get('last_seen'), g.get('last_seen')) if finite_number(v)]
        if fs:
            target['first_seen'] = min(fs)
        if ls:
            target['last_seen'] = max(ls)
        if (target.get('evidence_image') or {}).get('status') != 'available' and (g.get('evidence_image') or {}).get('status') == 'available':
            target['evidence_image'] = g.get('evidence_image')
            target['evidence_run_id'] = g.get('evidence_run_id')
            target['evidence_image_kind'] = g.get('evidence_image_kind')
        if not target.get('world_3d_range') and g.get('world_3d_range'):
            target['world_3d_range'] = g.get('world_3d_range')
        target['world_3d_history'] = sorted(
            list(target.get('world_3d_history') or ()) + list(g.get('world_3d_history') or ()),
            key=lambda e: float(e.get('t') or 0), reverse=True,
        )[:64]
        target['bearing_track'] = sorted(
            list(target.get('bearing_track') or ()) + list(g.get('bearing_track') or ()),
            key=lambda e: float(e.get('t') or 0), reverse=True,
        )[:64]
        target['region_merged'] = True
        target['region_site_count'] = max(2, int(target.get('region_site_count') or 1) + int(g.get('region_site_count') or 1))
        has_confirmed = _is_confirmed(target) or _is_confirmed(g)
        has_vote = bool(target.get('multi_ray_vote') or g.get('multi_ray_vote'))
        strong_combined = (
            has_confirmed
            or (has_vote and target['observations'] >= 4)
            or len(target['bearing_track']) >= 4
            or bool(target.get('world_3d_range'))
            or bool(target.get('world_3d_history'))
        )
        if strong_combined:
            target['position'] = merged_pos
            target['estimated_position'] = merged_pos
            target['position_allowed'] = True
            target['bearing_only'] = False
            target['discovery_state'] = 'located'
            target['group_kind'] = 'anchor'
            target['suspected'] = False
            target['suspected_reason'] = None
            if not (target.get('boss_suspect') and g.get('boss_suspect')):
                target['boss_suspect'] = None
            if target.get('position_source') != 'user_confirmed_sidecar':
                target['position_source'] = 'region_merged_evidence'
                target['coordinate_status'] = 'region_merged_evidence'
                target['estimated_position_source'] = 'region_merged_evidence'
        else:
            target['estimated_position'] = merged_pos
            target['estimated_position_source'] = 'region_merged_suspected'
    return kept


# 历史记录里的地图名别名（改名前旧数据按旧名落盘）
MAP_NAME_ALIASES = {
    'felis': ('弗利斯', '弗利斯城邦'),
    'sprout_valley': ('新芽山谷',),
}


def route_items(value):
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def report_route_ids(report, mid=None):
    """Read both historical metadata lists and modern route snapshots."""
    ids = []

    def add(value):
        if isinstance(value, dict):
            value = value.get('route_id') or value.get('id')
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            rid = normalize_route_id(value, mid)
            if rid and rid not in ids:
                ids.append(rid)

    for key in ('planned_routes', 'planned_route', 'camera_steering_routes'):
        for item in route_items(report.get(key)):
            if isinstance(item, dict) and (xy(item) is None or 'route_id' in item):
                add(item)
    config = mapping(report.get('task_config'))
    selected = config.get('selected_routes') or config.get('巡航航线') or []
    for item in ([selected] if isinstance(selected, str) else route_items(selected)):
        add(item)
    add(report.get('current_route'))
    source = mapping(report.get('route_source'))
    add(source.get('route_id'))
    for key, value in (('route_ids', source.get('route_ids')),
                       ('routes_completed', report.get('routes_completed')),
                       ('routes_failed', report.get('routes_failed')),
                       ('skipped_routes', report.get('skipped_routes'))):
        for item in ([value] if isinstance(value, str) else route_items(value)):
            add(item)
    add(recorded_follow_attempt(report)[0])
    return ids


def route_points(values):
    """Normalize mixed point encodings without fabricating any coordinates."""
    out = []
    for value in route_items(values):
        point = xy(value)
        if point is not None:
            out.append({**(value if isinstance(value, dict) else {}), 'x': point[0], 'y': point[1]})
    return out


def read_planned_routes(report, store_routes, mid=None):
    """Report geometry wins per route; current geometry is explicitly a fallback."""
    ids = report_route_ids(report, mid)
    groups = []
    seen = set()

    def append(rid, name, points, source, mode=None, document=None):
        if not points or rid in seen:
            return
        seen.add(rid)
        groups.append({'route_id': rid, 'name': name or f'航线 {rid}',
                       **({'follow_mode': mode} if mode is not None else {}),
                       **({key: deepcopy(document[key]) for key in ('input_track', 'actions_version', 'recorded_edit', 'recorded_vertical')
                           if document and key in document}),
                       'waypoints': points, 'geometry_source': source})

    for key in ('planned_routes', 'planned_route'):
        for item in route_items(report.get(key)):
            if not isinstance(item, dict) or xy(item) is not None:
                continue
            points = route_points(item.get('waypoints'))
            rid = normalize_route_id(item.get('route_id') or item.get('id'), mid)
            if points:
                rid = rid or f'report_snapshot_{len(groups)}'
                append(rid, item.get('name'), points, 'report_snapshot', item.get('follow_mode'), item)
    plan = route_items(report.get('planned_route'))
    direct = {}
    for item in plan:
        point = xy(item)
        if point is None:
            continue
        rid = normalize_route_id(item.get('route_id'), mid) if isinstance(item, dict) else ''
        rid = rid or (ids[0] if len(ids) == 1 else 'direct_pts')
        direct.setdefault(rid, []).append(item)
    for rid, points in direct.items():
        append(rid, '计划航线点集', route_points(points), 'report_snapshot')

    routes_map = {normalize_route_id(r.get('id'), mid): r for r in store_routes if isinstance(r, dict)}
    inferred = False
    if not ids and not groups:
        ref_pts = route_points(report.get('trajectory'))
        if not ref_pts:
            ref_pts = route_points([mapping(mapping(o).get('measurement')).get('position')
                                   for o in route_items(report.get('observations'))])
        if not ref_pts:
            confirmed = mapping(mapping(report.get('daily_progress')).get('confirmed'))
            ref_pts = route_points([mapping(v).get('point_position') for v in confirmed.values()])
        for rid, route in routes_map.items():
            wps = route_points(route.get('waypoints'))
            hits = sum(any(math.dist((wp['x'], wp['y']), (p['x'], p['y'])) <= 220
                           for p in ref_pts) for wp in wps)
            if wps and (hits >= 3 or hits / len(wps) >= .35):
                ids.append(rid)
                inferred = True
    missing = []
    for rid in ids:
        if rid in seen:
            continue
        route = routes_map.get(rid)
        points = route_points(route.get('waypoints')) if route else []
        if not points:
            missing.append(rid)
            continue
        append(rid, route.get('name'), points,
               'spatial_inference' if inferred else 'current_route_store', route.get('follow_mode'))
    sources = list(dict.fromkeys(g['geometry_source'] for g in groups))
    notes = {'report_snapshot': '报告航线快照',
             'current_route_store': '当前航线库补全（非当时坐标）',
             'spatial_inference': '按历史观测空间推断当前航线（非当时坐标）'}
    note = '；'.join(notes[s] for s in sources)
    if missing:
        note += ('；' if note else '') + '缺少快照且现库无此航线：' + ', '.join(missing)
    return {'planned_routes': groups, 'planned_route': groups[0]['waypoints'] if len(groups) == 1 else [],
            'run_route_id': next((g['route_id'] for g in groups if g['route_id'] != 'direct_pts'), None),
            'geometry_sources': sources, 'geometry_source': sources[0] if len(sources) == 1 else 'mixed' if sources else None,
            'geometry_source_note': note, 'missing_route_ids': missing}


def annotate_route_execution(planned_routes, report, mid=None):
    """根据历史巡航报告标注每条规划航线及其航点的实际到达/跳过/未执行状态。"""
    route_attempts = [row for key in ('routes_completed', 'routes_failed')
                      for row in (report.get(key) or []) if isinstance(row, dict)]
    def route_id(row):
        return normalize_route_id((row.get('route_id') or row.get('id')) if isinstance(row, dict) else row, mid)

    completed_by_id = {route_id(c): c for c in route_attempts if route_id(c)}
    cur_rid = route_id(report.get('current_route'))
    published_rid = route_id(mapping(report.get('autopilot')).get('route_id'))
    route_cursor = report.get('route_cursor')
    run_passed = report.get('run_passed')

    total_wps = 0
    reached_wps = 0
    unreached_wps = 0
    unconfirmed_wps = 0
    follow_rid = route_id(recorded_follow_attempt(report)[0])

    for r in planned_routes:
        rid = route_id(r)
        is_follow = bool(follow_rid and rid == follow_rid)
        wps = r.get('waypoints') or []
        completed = completed_by_id.get(rid)
        # 切线时当前目标可能已换而公开清单仍属上条线。不把无归属记录分给多线首项。
        live_matches = (not published_rid or published_rid == rid) and (not cur_rid or cur_rid == rid) and (
            bool(published_rid or cur_rid) or (len(planned_routes) == 1 and not completed_by_id))
        rows = completed.get('passed') if completed is not None else run_passed if live_matches else None
        # 早期失败归档只存恢复 ID；仅当同一执行线仍有公开清单时可恢复显示，不能猜测历史。
        if (completed is not None and completed in (report.get('routes_failed') or [])
                and cur_rid == published_rid == rid and isinstance(rows, list)
                and all(isinstance(item, str) for item in rows) and isinstance(run_passed, list)):
            rows = run_passed
        # 跟飞按位置进度控制，没有旧逐序号航点回执；仅接受明确绑定航点的记录。
        matches = published_waypoints(wps, rows, rid, allow_legacy=not is_follow)

        r_reached = 0
        r_unreached = 0
        r_unconfirmed = 0

        for wp_idx, wp in enumerate(wps):
            total_wps += 1
            wp.pop('arrival_evidence', None)
            if is_follow:
                wp.pop('skip_reason', None)
            if wp_idx in matches:
                status, passed_item = matches[wp_idx]
                p_kind = str(passed_item.get('kind', ''))
                if status == 'skipped':
                    wp['reached'] = False
                    wp['status'] = 'skipped'
                    wp['skip_reason'] = passed_item.get('reason', '航点被跳过')
                    r_unreached += 1
                    unreached_wps += 1
                else:
                    wp['reached'] = True
                    wp['status'] = 'reached'
                    wp['kind'] = p_kind
                    if (p_kind == 'minimap_navigation_arrival'
                            and passed_item.get('arrival_evidence') == 'native_sift_ordered_cross_section'):
                        wp['arrival_evidence'] = passed_item['arrival_evidence']
                    r_reached += 1
                    reached_wps += 1
            elif is_follow:
                wp.pop('reached', None)
                wp['status'] = 'unconfirmed'
                r_unconfirmed += 1
                unconfirmed_wps += 1
            else:
                wp['reached'] = False
                if rid and rid == cur_rid and route_cursor is not None and wp_idx == route_cursor:
                    wp['status'] = 'target'
                else:
                    wp['status'] = 'unreached'
                r_unreached += 1
                unreached_wps += 1

        r['attempted'] = completed is not None or bool(cur_rid and cur_rid == rid)
        r['total_waypoints'] = len(wps)
        r['reached_count'] = r_reached
        r['unreached_count'] = r_unreached
        if is_follow:
            r['unconfirmed_count'] = r_unconfirmed
        r['execution_status'] = ('unconfirmed' if r_unconfirmed else 'completed' if r_unreached == 0
                                 else 'partially_completed' if r_reached > 0 else 'unreached')

    return {
        'total_planned_waypoints': total_wps,
        'total_reached_waypoints': reached_wps,
        'total_unreached_waypoints': unreached_wps,
        **({'total_unconfirmed_waypoints': unconfirmed_wps} if follow_rid else {}),
    }


def recorded_follow_history(report, mid):
    rid, row = recorded_follow_attempt(report)
    if not rid:
        return None
    row = row or {}

    def nonnegative(value):
        return value if finite_number(value) and value >= 0 else None

    def diagnostic(key):
        value = row.get(key)
        return value.strip()[:300] if isinstance(value, str) and value.strip() else None

    # released / brake_confirmed 是执行器取得松键回执后才写入的标记。
    releases = [dict(key=action['key'], held_seconds=nonnegative(action.get('held_seconds')))
                for action in route_items(row.get('vertical_actions'))
                if isinstance(action, dict) and action.get('key') in ('Space', 'Ctrl')
                and action.get('released') is True]
    if row.get('brake_confirmed') is True:
        releases.append(dict(key='S', held_seconds=None))
    return dict(route_id=normalize_route_id(rid, mid), status=diagnostic('status'),
                stop_reason=recorded_follow_stop_reason(row), progress_m=nonnegative(row.get('progress_m')),
                confirmed_releases=releases, release_error=diagnostic('release_error'),
                cleanup_error=diagnostic('cleanup_error'), raw=row or None)


_STOP_REASONS = {
    'point_not_eligible': '航点类型或状态不支持平滑升降', 'duration_not_eligible': '升降时长超出平滑范围',
    'not_stable_flight': '没有稳定直航和新鲜飞行证据', 'next_action_or_ground': '当前或下一段为陆行',
    'approach_ended': '到点取证窗口已结束', 'not_straight': '航向或转弯空间不满足要求',
    'arrival_not_verified': '缺少可靠的到点定位', 'no_stopping_room': '下一航段未留出足够安全停车距离',
    'dispatch_not_admitted': '导航未许可平滑升降', 'dispatch_not_fresh': '派发前飞行条件已变化',
    'no_dispatch': '平滑升降未发出', 'legacy_turn': '当前转身方式不支持平滑升降',
    'smooth_disabled': '航点指定停车升降',
    'hold_not_owned': '未保持同一次 W 持键', 'hold_not_settled': '前进起步或转向尚未稳定',
    'flight_guard': '缺少新鲜的世界飞行画面', 'frame_stale': '当前控制帧已过期',
    'current_arrow_missing': '本帧角色箭头未通过识别', 'arrow_support_lost': '到点窗口内未及时重获箭头',
    'before_approach': '尚未进入升降动作区', 'native_fix_missing': '缺少原生小地图到点定位',
    'navigation_interrupted': '定位或当前动作被中断', 'watchdog_denied': '前进键安全截止未确认',
}
_POLICY_REASONS = {
    '航点指定停车升降', '起飞或陆行交接点须停车升降', '当前导航无法在此前进段同持升降',
    '未选择平滑升降，按原方式停车升降', '基础转身控制不支持平滑升降，按原方式停车升降',
}
_SPEED_VETO = {'startup': '刚开始复飞', 'gap_or_ground': '录制缺口或陆行段', 'fix': '缺少新鲜定位',
               'arrow_or_guard': '箭头或飞行条件未确认', 'flight_guard': '世界飞行状态未确认',
               'current_arrow_missing': '当前帧未读到角色朝向', 'arrow_sigma': '当前箭头精度不足',
               'phase': '当前阶段不适合测速',
               'not_cruising': '尚未稳定巡航', 'no_stable_window': '尚无稳定测速区间'}


def _confirmed_w_overlap(actions, events):
    """只配对同一航线、同一方向代次、同一 monotonic 时钟的已结束回执；不从位置或航点设置推断。"""
    windows = {}
    for event in events:
        if (not isinstance(event, dict) or event.get('event') != 'W_motion_receipt'
                or event.get('clock') != 'monotonic' or type(event.get('epoch')) is not int
                or event.get('release_confirmed') is not True):
            continue
        start, end, up = (event.get(k) for k in ('pressed_at', 'ended_at', 'released_at'))
        if all(finite_number(v) for v in (start, end, up)) and start <= end <= up:
            windows.setdefault(event['epoch'], []).append((start, end))
    counts = {'ascend': 0, 'descend': 0, 'unproven': 0}
    for action in actions:
        if action.get('actual_mode') != 'smooth':
            continue
        receipt = mapping(action.get('hold_receipt'))
        epoch, direction = receipt.get('direction_epoch'), receipt.get('direction')
        down, up, requested = (receipt.get(k) for k in ('dispatch_started_at', 'released_at', 'requested_seconds'))
        pressed = receipt.get('pressed_at')
        if (action.get('status') == 'completed' and direction in ('ascend', 'descend')
                and receipt.get('key') == ('space' if direction == 'ascend' else 'ctrl')
                and receipt.get('down_confirmed') is True and receipt.get('release_confirmed') is True
                and type(epoch) is int and all(finite_number(v) for v in (down, pressed, up, requested))
                and down <= pressed <= up and requested > 0 and up-pressed+1e-6 >= requested
                and any(a <= down <= up <= b for a,b in windows.get(epoch, ()))):
            counts[direction] += 1
        else:
            counts['unproven'] += 1
    return counts


def _vertical_interruption(actions):
    for action in reversed(actions):
        if action.get('actual_mode') != 'smooth' or action.get('status') != 'interrupted':
            continue
        code = action.get('interruption_reason')
        text = ALTITUDE_INTERRUPTION_REASONS.get(code) if isinstance(code, str) else None
        if not text:
            text = '该记录未区分具体中断原因'
        index = action.get('waypoint_index')
        return dict(waypoint=index+1 if type(index) is int and index >= 0 else None, reason=text)
    return None


def annotate_recorded_playback(routes, report):
    """仅向本次报告中同 ID 的航线附上小摘要，不读取现库配置或返回采样明细。"""
    by_id = {r['route_id']: r for r in routes}
    for row in route_items(report.get('input_track_runs')):
        if not isinstance(row, dict) or row.get('mode') != 'input_track_v1' or not isinstance(rid := row.get('route_id'), str) or rid not in by_id:
            continue
        count = row.get('dispatched')
        summary = dict(processed=count if type(count) is int and count >= 0 else None,
                       reason=row['reason'][:220] if isinstance(row.get('reason'), str) else None)
        failure = mapping(mapping(row.get('dispatch_diagnostics')).get('first_failure'))
        seq, batch_seq, late = (failure.get(k) for k in ('seq','same_time_seq','late_ms'))
        if (type(seq) is int and seq > 0 and type(batch_seq) is int and 0 < batch_seq <= seq
                and failure.get('kind') in ('down','up','turn')
                and failure.get('state') in ('sent','not_sent','unconfirmed')):
            summary['failure'] = dict(seq=seq, same_time_seq=batch_seq, kind=failure['kind'], state=failure['state'],
                                      late_ms=late if finite_number(late) and late >= 0 else None)
        by_id[rid]['dispatch_summary'] = summary
    latest = {}
    for row in (*route_items(report.get('autopilot_routes')), report.get('autopilot')):
        if isinstance(row, dict) and isinstance(rid := row.get('route_id'), str) and rid in by_id:
            latest[rid] = row
    actions = report.get('altitude_actions')
    counts, reasons, by_route = {}, {}, {}
    for action in actions if isinstance(actions, list) else ():
        if not isinstance(action, dict) or not isinstance(rid := action.get('route_id'), str) or rid not in by_id:
            continue
        mode = action.get('actual_mode')
        if mode not in ('stopped', 'smooth'):
            continue
        by_route.setdefault(rid, []).append(action)
        counts.setdefault(rid, {'stopped': 0, 'smooth': 0})[mode] += 1
        if mode == 'stopped':
            code, text = action.get('fallback_reason'), action.get('mode_reason')
            if isinstance(code, str) and code in _STOP_REASONS:
                reasons[rid] = _STOP_REASONS[code]  # 优先最近一次实际回退，而非指定停车。
            elif isinstance(text, str) and text in _POLICY_REASONS:
                reasons.setdefault(rid, text)

    for rid, route in by_id.items():
        auto = latest.get(rid, {})
        plan = mapping(auto.get('recorded_planning'))
        snapshot_mode = route.get('follow_mode') if route.get('geometry_source') == 'report_snapshot' else None
        if not plan and not (is_recorded_path(rid, snapshot_mode) and (auto or rid in counts)):
            continue

        def speed(key):
            value = plan.get(key)
            return value if finite_number(value) and value > 0 else None

        observed = (speed('last_sift_m_s') if type(plan.get('windows')) is int and plan['windows'] > 0
                    and finite_number(plan.get('captured_at')) else None)
        source = plan.get('source')
        source = source if source in ('prior', 'prior_or_vo', 'native_sift') else None
        if source == 'native_sift' and (observed is None or plan.get('veto')):
            source = None
        veto = plan.get('veto')
        route['recorded_playback'] = dict(prior_m_s=speed('prior_m_s'), planning_m_s=speed('planning_m_s'),
            observed_m_s=observed, source=source, speed_note=_SPEED_VETO.get(veto) if isinstance(veto, str) else None,
            counts=counts.get(rid, {'stopped': 0, 'smooth': 0}) if isinstance(actions, list) else None,
            w_overlap=_confirmed_w_overlap(by_route.get(rid, ()), route_items(auto.get('events')))
                if isinstance(actions, list) and isinstance(auto.get('events'), list) else None,
            stop_reason=reasons.get(rid), arrow_wait=(mapping(auto.get('altitude_resume_failure')).get('stage')
                == 'waiting_fresh_arrow' or mapping(auto.get('altitude_resume')).get('reason') == 'waiting_fresh_arrow'))
        if interrupted := _vertical_interruption(by_route.get(rid, ())):
            route['recorded_playback']['interruption'] = interrupted


class ViewerData:
    def __init__(self, root=ROOT, route_store=None, *, create_baseline=True, live_snapshot_provider=None):
        self.root = Path(root).resolve()
        self._live_snapshot_provider = live_snapshot_provider
        self.json_cache = JsonFileCache()
        self._report_cache = JsonFileCache(max_bytes=4 * 1024 * 1024, project=self._report_metadata)
        self._fixed_catalogs = {}
        self._habitat_catalogs = {}
        self._vote_sites = {}
        self._resp_cache_lock = threading.Lock()
        self._resp_cache = {}
        self._read_json = self.json_cache.read
        self.maps = {map_identity(m): m for m in load_maps(self.root / 'assets/map')}
        self._map_names = {mid: (mid, m.name, *MAP_NAME_ALIASES.get(mid, ()))
                           for mid, m in self.maps.items()}
        self.route_store = Path(route_store) if route_store else self.root / 'special_kibo_outputs/patrol_routes.json'
        self.catalog = self._read_json(self.root / 'assets/map/patrol_species.json', {'types': {}})
        self.dismissals = DismissalStore(safe_index_path(self.root, 'viewer_dismissals.json'))
        self.archives = RunArchiveStore(self.root)
        if create_baseline:
            self._ensure_route_baseline()
            self._seed_missing_quickscan_routes()

    def reload_maps(self) -> list:
        """只重扫数据与内存缓存；只读会话也不在这里写盘。"""
        self.json_cache = JsonFileCache()
        self._report_cache = JsonFileCache(max_bytes=4 * 1024 * 1024, project=self._report_metadata)
        self._fixed_catalogs = {}
        self._habitat_catalogs = {}
        self._vote_sites = {}
        self._resp_cache_lock = threading.Lock()
        self._resp_cache = {}
        self._read_json = self.json_cache.read
        self.maps = {map_identity(m): m for m in load_maps(self.root / 'assets/map')}
        self._map_names = {mid: (mid, m.name, *MAP_NAME_ALIASES.get(mid, ()))
                           for mid, m in self.maps.items()}
        self.catalog = self._read_json(self.root / 'assets/map/patrol_species.json', {'types': {}})
        return list(self.maps.values())

    def map_issues(self):
        issues = []
        for path in sorted((self.root / 'assets/map').glob('*.json')):
            if path.stem.startswith('patrol_'):
                continue
            try:
                world_map = load_map(path)
                if world_map.base_image and world_map.base_image_path is None:
                    issues.append({'file': path.name, 'error': '底图缺失，请导入该定义引用的图片'})
            except MapDataError as exc:
                issues.append({'file': path.name, 'error': str(exc)})
        return issues

    def import_maps(self, files, *, preview=True, replace=False, revision=None):
        from src.map.map_upload import _LOCK as import_lock, prepare_map_upload, commit_map_upload
        with import_lock:
            plan = prepare_map_upload(self.root, files)
            result = {'ok': True, 'preview': preview, 'plan_revision': plan['revision'], **plan['preview']}
            if not preview:
                result['copied'] = commit_map_upload(plan, replace=replace, expected_revision=revision)
            return result

    def _ensure_route_baseline(self):
        """Build the pristine 24-default snapshot once; never overwrite an existing one.

        来源：迁移前备份（scripts/migrate_routes_20x.py 的 backup）按同一映射
        确定性重编号/改名——用户编辑无法污染。备份缺失时退回现库默认 ID 航线
        （此时基线只能反映编辑后的状态，重置语义退化为"恢复到建基线时"）。
        """
        baseline = baseline_path(self.route_store)
        if baseline.exists():
            return
        try:
            sources = []
            backups = sorted((self.route_store.parent).glob('patrol_routes.backup-*.json'),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            if backups:
                backup = self._read_json(backups[0], {})
                if isinstance(backup, dict) and isinstance(backup.get('maps'), dict):
                    sources.append(backup)
            # 随包默认航线基线（冻结包在 _internal/special_kibo_outputs/）：
            # 全新数据目录没有任何本地来源时，从发行默认恢复 24 条航线。
            from skibo.desktop import resource_root
            bundled = resource_root() / 'special_kibo_outputs' / 'patrol_routes_baseline.json'
            if bundled.is_file() and not self.route_store.exists():
                bundled_data = self._read_json(bundled, {})
                if isinstance(bundled_data, dict) and isinstance(bundled_data.get('maps'), dict):
                    sources.append(bundled_data)
            try:
                store = self._read_json(self.route_store, {})
                if isinstance(store, dict) and isinstance(store.get('maps'), dict):
                    sources.append(store)
            except (OSError, ValueError, TypeError):
                pass
            renumber = {
                'felis': {f'generated-{200 + i}': f'101{i:03d}' for i in range(1, 13)},
                'sprout_valley': {f'generated-{220 + i}': f'100{i:03d}' for i in range(1, 13)},
            }
            maps = {}
            for mid, mapping in renumber.items():
                world_map = self.maps.get(mid)
                if world_map is None:
                    continue
                names = landmark_tp_names(world_map)
                tps = [(float(t['x']), float(t['y']), str(t.get('name') or ''))
                       for t in [*world_map.teleports, *world_map.bosses]]
                bucket = maps.setdefault(mid, {})
                for source in sources:
                    stored = (source.get('maps') or {}).get(mid, {}).get('routes') or {}
                    if isinstance(stored, list):
                        stored = {r.get('id'): r for r in stored if isinstance(r, dict)}
                    for old_id, new_id in mapping.items():
                        if new_id in bucket:
                            continue
                        raw = (stored.get(old_id) or stored.get(old_id.removeprefix('generated-'))
                               or stored.get(new_id))
                        if not isinstance(raw, dict) or new_id not in DEFAULT_ROUTE_IDS:
                            continue
                        raw = {**raw, 'id': new_id}
                        waypoints = raw.get('waypoints') or []
                        if waypoints:
                            start = waypoints[0]
                            near = min(tps, key=lambda t: math.dist(t[:2], (start['x'], start['y'])),
                                       default=None)
                            real = None
                            if near is not None and math.dist(near[:2], (start['x'], start['y'])) <= 10:
                                real = names.get((round(near[0], 2), round(near[1], 2))) or near[2] or None
                            raw['name'] = f'{new_id} · {real}' if real else str(new_id)
                            if real:
                                raw['waypoints'] = [{**start, 'name': f'TP 起点 · {real}'},
                                                    *waypoints[1:]]
                        bucket[new_id] = raw
            if not any(maps.values()):
                return  # no source: reset buttons will report the missing baseline
            payload = {'schema_version': 1, 'maps': {
                mid: {'routes': routes} for mid, routes in maps.items() if routes}}
            atomic_write_json(baseline, payload)
        except (OSError, ValueError, TypeError, KeyError):
            return  # baseline stays absent; reset endpoints report it on use

    def _seed_missing_quickscan_routes(self):
        """升级自旧版（v75/v76）的用户已有 patrol_routes.json 但不含 qs-* 快扫航线时，无损补入默认快扫航线。"""
        if not self.route_store.is_file():
            return
        try:
            from skibo.desktop import resource_root
            cand_paths = [
                baseline_path(self.route_store),
                resource_root() / 'special_kibo_outputs' / 'patrol_routes_baseline.json',
            ]
            base_maps = None
            for bp in cand_paths:
                if bp.is_file():
                    bd = self._read_json(bp, {})
                    if isinstance(bd, dict) and isinstance(bd.get('maps'), dict):
                        if any(
                            any(str(k).startswith('qs-') for k in (m.get('routes') or {}))
                            for m in bd['maps'].values() if isinstance(m, dict)
                        ):
                            base_maps = bd['maps']
                            break
            if not base_maps:
                return
            store = json.loads(self.route_store.read_text(encoding='utf-8'))
            if not isinstance(store, dict) or not isinstance(store.get('maps'), dict):
                return
            changed = False
            for mid, bstate in base_maps.items():
                if not isinstance(bstate, dict) or not isinstance(bstate.get('routes'), dict):
                    continue
                qs_base = {k: v for k, v in bstate['routes'].items() if str(k).startswith('qs-')}
                if not qs_base:
                    continue
                mstate = store['maps'].setdefault(mid, {'routes': {}})
                if not isinstance(mstate, dict) or not isinstance(mstate.get('routes'), dict):
                    continue
                # 仅当该地图当前尚无任何 qs-* 航线时自动补入，不覆盖用户后续编辑或删除
                if not any(str(k).startswith('qs-') for k in mstate['routes']):
                    mstate['routes'].update(qs_base)
                    changed = True
            if changed:
                atomic_write_json(self.route_store, store)
        except Exception:
            return

    def units_per_meter(self, report=None):
        config = self._read_json(self.root / 'configs/SpecialKiboScanTask.json', {})
        for value in [(report or {}).get('units_per_meter'), config.get('米↔单位换算'), 3.2768]:
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
                return value

    def ensure_corridor(self, mid, route):
        """保存航线后同步生成/更新该航线的走廊图（从本地底图裁剪存盘）。

        走廊图 = 航线 bbox+margin 裁剪的原始底图像素，存
        ``special_kibo_outputs/route_corridors/<map_id>/<route_id>.png`` + JSON
        元数据（源底图 sha256/mtime）。任务飞前会校验 sha256，底图升级后自动
        重裁。只写磁盘文件，不改航线库；失败仅记录，不阻断保存。
        """
        from src.map.route_corridor import (CorridorError, capture_corridor, check_corridor,
                                            corridor_path)
        world_map = self.maps[mid]
        base = world_map.base_image_path
        route_id = str(route['id'])
        out_path = corridor_path(self.root / 'special_kibo_outputs', mid, route_id)
        try:
            waypoints = [(float(p['x']), float(p['y'])) for p in (route.get('waypoints') or [])]
        except (TypeError, ValueError):
            return {'status': 'invalid_route', 'path': str(out_path)}
        if base is None or not waypoints:
            return {'status': 'no_base_image' if base is None else 'invalid_route',
                    'path': str(out_path)}
        status = check_corridor(out_path, base, waypoints)
        if status['status'] == 'valid':
            return {'status': 'valid', 'reason': status['reason'], 'path': str(out_path)}
        try:
            info = capture_corridor(base, world_map.world_size, waypoints,
                                    self.units_per_meter(), out_path)
        except (CorridorError, OSError, ValueError, TypeError) as exc:
            return {'status': 'failed', 'reason': str(exc), 'path': str(out_path)}
        return {'status': 'captured', 'captured_from': status['status'],
                'bbox_world': list(info['bbox_world']), 'width': info['width'],
                'height': info['height'], 'path': str(out_path)}

    def _fresh_route_draft(self, mid, route, name):
        from src.map.patrol_routes import is_recorded_path, parse_route_document
        recorded = bool(route.get('input_track')) or is_recorded_path(route.get('route_id') or route.get('id') or '', route.get('follow_mode'))
        points = []
        for point in route['waypoints']:
            source_id = point.get('id') or point.get('point_id') or point.get('waypoint_id')
            # 航点 ID 只在所属航线内唯一。录制首样本 w1 的身份不能在复制时丢失。
            pid = source_id if recorded and source_id else f'wp-{uuid4().hex}'
            points.append({**point, 'id': pid})
        return parse_route_document({'id': f'{"r" if recorded else "custom"}-{uuid4().hex}', 'name': str(name)[:160],
                                     **({'follow_mode': 'recorded_path'} if recorded else {}),
                                     **({key: deepcopy(route[key]) for key in ('input_track', 'actions_version', 'recorded_edit', 'recorded_vertical')
                                         if key in route}),
                                     'waypoints': points}, mid, self.maps[mid])

    def generate_route_previews(self, mid, scope='pending', units_per_meter=None):
        if scope not in ('pending', 'all'):
            raise ValueError('生成范围必须是pending或all')
        world_map = self.maps[mid]
        points = load_patrol_points(world_map).points
        if scope == 'pending':
            visited = self.state(mid)['visited']
            points = tuple(point for point in points if point.point_id not in visited)
        units = self.units_per_meter() if units_per_meter is None else units_per_meter
        if not finite_number(units) or units <= 0:
            raise ValueError('单位换算必须是有限正数，请先核对任务参数')
        result = generate_drafts(world_map, points, units_per_meter=units,
                                 max_routes=100, max_waypoints=16, cluster_mode=False)
        routes = [self._fresh_route_draft(mid, route, route['name']) for route in result['routes']]
        return {'routes': routes, 'scope': scope, 'units_per_meter': units, 'requested_count': result['requested_count'],
                'covered_count': result['covered_count'], 'deferred_ids': result['deferred_ids'],
                'note': result['note'] + ' 本批最多100条、每条16航点；生成仅是候选草稿，不改写航线库或访问记录。'}

    def route_draft_from_report(self, mid, run_id, route_id):
        state = self.state(mid, run_id)
        if not run_id or state.get('run_id') != run_id:
            raise ValueError('请选择当前地图内的运行记录')
        route = next((route for route in state['planned_routes'] if route['route_id'] == route_id), None)
        if route is None or route.get('geometry_source') != 'report_snapshot':
            raise ValueError('该路线缺少报告计划快照，不能以当前库或空间推断替代历史坐标')
        report = self._read_json(self.root / 'checkpoints/short_full_patrol' / run_id / 'summary.json', {})
        names = self._map_names.get(mid, (mid, self.maps[mid].name))
        if report.get('map_id') and report['map_id'] not in names:
            raise ValueError('记录声明的地图与当前地图不一致，未猜测或转换快照坐标')
        contexts = [mapping(mapping(mapping(item).get('measurement')).get('context')).get('map_id') for item in route_items(report.get('observations'))]
        if any(context and context not in names for context in contexts):
            raise ValueError('记录含其他地图上下文，未载入有歧义的计划快照')
        direct = route_items(report.get('planned_route'))
        if any(xy(item) is not None for item in direct) and any(xy(item) is None and not (isinstance(item, dict) and 'waypoints' in item) for item in direct):
            raise ValueError('报告直接点集存在空项或无效坐标，未跳点拼接')
        for key in ('planned_routes', 'planned_route'):
            for item in route_items(report.get(key)):
                if isinstance(item, dict) and isinstance(item.get('waypoints'), list):
                    identity = normalize_route_id(item.get('route_id') or item.get('id'), mid)
                    if (identity == route_id or not identity) and any(xy(point) is None for point in item['waypoints']):
                        raise ValueError('报告快照含无效坐标，未跳点拼接或修改原始记录')
                elif key == 'planned_route' and ((isinstance(item, dict) and ('x' in item or 'y' in item)) or isinstance(item, (list, tuple))):
                    if xy(item) is None:
                        raise ValueError('报告直接点集含无效坐标，未载入')
        draft = self._fresh_route_draft(mid, route, f"记录 {run_id[:8]} · {route['name']}")
        return {'route': draft, 'run_id': run_id, 'source_route_id': route_id,
                'note': '来自报告计划快照；不是实际执行轨迹。保存前请核对TP首点、必达与升降动作。'}

    def generate(self, mid, scope='pending', forty_five=False):
        if scope not in ('pending', 'all'):
            raise ValueError('范围必须是 pending 或 all')
        m = self.maps[mid]
        # Serialize the check and saves with the route store lock: never replace an existing draft.
        with _LOCK:
            existing = list_routes(m, self.route_store)
            if existing['routes']:
                return {**existing, 'generated': False, 'note': '已有保存路线，保留所有用户修改；未覆盖。'}
            points = load_patrol_points(m).points
            if scope == 'pending':
                visited = self.state(mid)['visited']
                points = tuple(p for p in points if p.point_id not in visited)
            result = generate_drafts(m, points, units_per_meter=self.units_per_meter(),
                                     forty_five=forty_five, cluster_mode=not forty_five)
            for route in result['routes']:
                save_route(m, route, activate=False, path=self.route_store)
            return {**result, **list_routes(m, self.route_store), 'generated': True, 'scope': scope}

    def map_payload(self):
        result = []
        for mid, m in self.maps.items():
            raw = self._read_json(self.root / f'assets/map/patrol_points_{mid}.json', {})
            spawns = []
            for p in raw.get('points', []):
                if not xy(p):
                    continue
                kind = self.catalog['types'].get(str(p.get('markType')), {})
                spawns.append({**p, 'point_id': f"{quote(str(p['markType']), safe='')}:{quote(str(p['id']), safe='')}",
                               'name': kind.get('markTypeName', f"未知种类 #{p.get('markType')}"),
                               'category': kind.get('type', ''), 'source_info': kind})
            from src.map.habitat_catalog import load_habitat_catalog, enrich_spawns
            from src.map.elevation import load_elevation_field, enrich_points_with_z, sample_elevation
            if mid not in self._habitat_catalogs:
                self._habitat_catalogs[mid] = load_habitat_catalog(self.root, mid)
            habitat_catalog = self._habitat_catalogs[mid]
            elevation_field = load_elevation_field(self.root, mid)
            spawns = enrich_points_with_z(enrich_spawns(spawns, habitat_catalog), elevation_field)
            landmarks = {}
            for excluded in raw.get('excluded', []):
                source = excluded.get('source', {})
                position = xy(source.get('point'))
                if position and source.get('title'):
                    landmarks[tuple(position)] = source['title']
            teleports = enrich_points_with_z([{**tp, 'name': landmarks.get((tp['x'], tp['y']), tp['name'])} for tp in m.teleports], elevation_field)
            bosses = enrich_points_with_z(m.bosses, elevation_field)
            minor_bosses = enrich_points_with_z(
                [{'name': s['name'], 'x': s['x'], 'y': s['y']} for s in boss_sites(mid) if s['kind'] == 'minor'],
                elevation_field,
            )
            if isinstance(habitat_catalog, dict) and isinstance(habitat_catalog.get('habitats'), list) and elevation_field:
                habitat_catalog = {
                    **habitat_catalog,
                    'habitats': [
                        {**h, 'z': sample_elevation(elevation_field, h['position'][0], h['position'][1])}
                        if isinstance(h, dict) and isinstance(h.get('position'), list) and len(h['position']) == 2
                        else h
                        for h in habitat_catalog['habitats']
                    ],
                }
            # 显示优先用 4096 显示图（*_display.png）：8192 原图解码/绘制卡顿，
            # 坐标系同为世界中心原点（4096 下 1px=2 单位），前端按 world_size 归一化，映射不变。
            display = m.base_image_path
            if display is not None:
                candidate = display.with_name(f'{display.stem}_display.png')
                if candidate.exists() and candidate.stat().st_mtime_ns >= display.stat().st_mtime_ns:
                    display = candidate
            image_version = None
            if display is not None:
                try:
                    stat = display.stat()
                    image_version = [str(display), stat.st_mtime_ns, stat.st_size]
                except OSError:
                    display = None
            result.append({'id': mid, 'name': m.name, 'boundary': m.boundary, 'holes': m.holes,
                           'world_size': m.world_size or [8192, 8192],
                           'image': f'file://{display.as_posix()}' if display else None,
                           'image_path': str(display) if display else None,
                           'image_version': image_version,
                           'teleports': teleports, 'bosses': bosses, 'spawns': spawns,
                           'habitat_catalog': habitat_catalog,
                           'elevation': elevation_field,
                           # 不可 TP 的小 boss（扫描黑名单同一份坐标）：地图上画成较大的黄点。
                           'minor_bosses': minor_bosses,
                           'sources': raw.get('sources', []), 'species_source': self.catalog.get('source'),
                           'units_per_meter': raw.get('units_per_meter'), 'source_counts': raw.get('source_counts', {})})
        return {'maps': result}

    @staticmethod
    def _report_run_ok(report) -> bool:
        if not isinstance(report, dict):
            return False
        status = str(report.get('status') or '')
        if not status:
            return False
        if report.get('routes_failed') or report.get('skipped_routes') or report.get('cleanup_error'):
            return False
        ap_routes = report.get('autopilot_routes')
        if isinstance(ap_routes, list) and any(
            isinstance(r, dict) and str(r.get('status') or '') not in ('complete', 'completed', '')
            for r in ap_routes
        ):
            return False
        planned = report.get('planned_routes') or report.get('planned_route')
        completed = report.get('routes_completed')
        if (isinstance(planned, list) and len(planned) > 1
                and all(isinstance(r, dict) and 'route_id' in r for r in planned)
                and isinstance(completed, list) and len(completed) < len(planned)):
            return False
        low = status.lower()
        if any(tok in low for tok in ('error', 'fail', 'denied', 'skipped', 'deferred', 'abort', 'cancel')):
            return False
        if any(tok in status for tok in ('失败', '拒绝', '中止', '中断', '取消', '异常', '超时', '未完成')):
            return False
        return low.endswith('complete') or low == "today's spawn sites already visited"

    @staticmethod
    def _collect_report_scan_pulses(report) -> list[dict]:
        if not isinstance(report, dict):
            return []
        raw = []
        ap_routes = report.get('autopilot_routes')
        if isinstance(ap_routes, list):
            for r in ap_routes:
                if isinstance(r, dict):
                    ps = (r.get('scan_pulse') or {}).get('pulses') if isinstance(r.get('scan_pulse'), dict) else None
                    if isinstance(ps, list):
                        raw.extend(ps)
        if not raw:
            ps = ((report.get('autopilot') or {}).get('scan_pulse') or {}).get('pulses')
            if isinstance(ps, list):
                raw.extend(ps)
        return [
            p for p in raw
            if isinstance(p, dict) and finite_number(p.get('x')) and finite_number(p.get('y')) and finite_number(p.get('radius_units'))
        ]

    def _report_metadata(self, report):
        """只缓存列表/地图归属/终态小投影；不保留轨迹、事件或发现大对象。"""
        if not isinstance(report, dict):
            return {}
        contexts = [mapping(mapping(mapping(o).get('measurement')).get('context')).get('map_id')
                    for o in route_items(report.get('observations'))]
        contexts = list(dict.fromkeys(v for v in contexts if isinstance(v, str)))
        run_ok = self._report_run_ok(report)
        maps = {}
        for mid, m in self.maps.items():
            names = self._map_names.get(mid, (mid, m.name))
            if report.get('map_id') not in names and not any(v in names for v in contexts):
                continue
            ids = report_route_ids(report, mid)
            maps[mid] = dict(status=report.get('status', ''), route_ids=ids, ok=run_ok,
                result=project_result(report, run_id='', map_id=mid, map_name=m.name,
                                      modified=0, route_ids=ids))
        return dict(map_id=report.get('map_id'), contexts=contexts, maps=maps)

    def _reports(self, mid):
        """按版本扫描小索引，不以全局最近200份截断地图、历史或证据跳转。"""
        self.maps[mid]
        runs = []
        base = self.root / 'checkpoints/short_full_patrol'
        modified = {}
        for path, stat in indexed_json_files(base, '*/summary.json'):
            try:
                if (not path.resolve().is_relative_to(self.root)
                        or any(getattr(p, 'is_junction', lambda: False)() for p in path.parents)):
                    continue
                # 大报告顺序扫描一旦超过64MiB LRU，会每轮全量失效；这里独立保留小投影。
                metadata = self._report_cache.read(path, {}, copy=False)
                report = metadata.get('maps', {}).get(mid)
                if report is not None:
                    runs.append((path, report))
                    modified[path] = stat.st_mtime
            except (ValueError, OSError, TypeError):
                continue
        return runs, modified

    def _stat_sig(self, *rel_paths):
        base = self.root / 'checkpoints/short_full_patrol'
        corr = self.root / 'special_kibo_outputs/viewer_coordinate_corrections'
        now = time.monotonic()
        try:
            base_mtime = os.stat(base).st_mtime_ns if base.exists() else None
        except OSError:
            base_mtime = None
        try:
            corr_mtime = os.stat(corr).st_mtime_ns if corr.exists() else None
        except OSError:
            corr_mtime = None
        cache = getattr(self, '_stat_sig_cache', None)
        if cache is None:
            cache = self._stat_sig_cache = {}
        cached = cache.get(rel_paths)
        # 当历史目录较多（>=12 个）且父目录未增删时，仅重查最近 3 个活跃目录，避免每 3.5s 线性 stat 全历史导致第二天越用越卡
        if (cached is not None and cached['n_dirs'] >= 12
                and cached['base_mtime'] == base_mtime and cached['corr_mtime'] == corr_mtime
                and (now - cached['at']) < 15.0):
            hot_sig = []
            for run_path in cached['hot_dirs']:
                for rel in rel_paths:
                    target = os.path.join(run_path, rel)
                    try:
                        st = os.stat(target, follow_symlinks=False)
                        hot_sig.append((target, st.st_mtime_ns, st.st_size))
                    except OSError:
                        pass
            return (cached['cold_sig'], tuple(hot_sig), cached['corr_sig'])

        entries = []
        if base.exists():
            try:
                for e in os.scandir(base):
                    if e.is_dir(follow_symlinks=False):
                        try:
                            mt = e.stat(follow_symlinks=False).st_mtime_ns
                        except OSError:
                            mt = 0
                        entries.append((e.name, e.path, mt))
            except OSError:
                entries = []
        entries.sort(key=lambda x: x[0])
        hot_set = {p for _, p, _ in sorted(entries, key=lambda x: x[2], reverse=True)[:3]} if len(entries) >= 12 else set()
        cold_sig, hot_sig = [], []
        for _, run_path, _ in entries:
            bucket = hot_sig if run_path in hot_set else cold_sig
            for rel in rel_paths:
                target = os.path.join(run_path, rel)
                try:
                    st = os.stat(target, follow_symlinks=False)
                    bucket.append((target, st.st_mtime_ns, st.st_size))
                except OSError:
                    pass
        corr_sig = []
        if corr.exists():
            try:
                for e in sorted(os.scandir(corr), key=lambda x: x.name):
                    if e.name.endswith('.json') and e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        corr_sig.append((e.path, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
        cold_t, hot_t, corr_t = tuple(cold_sig), tuple(hot_sig), tuple(corr_sig)
        cache[rel_paths] = dict(
            at=now, base_mtime=base_mtime, corr_mtime=corr_mtime,
            n_dirs=len(entries), hot_dirs=tuple(sorted(hot_set)),
            cold_sig=cold_t, corr_sig=corr_t,
        )
        return (cold_t, hot_t, corr_t)

    @staticmethod
    def _live_sig(snapshot, kind):
        if snapshot is None:
            return None
        rows = getattr(snapshot, kind, ()) or ()
        payload = rows if isinstance(rows, tuple) else tuple(rows)
        return (
            getattr(snapshot, 'run_id', None),
            getattr(snapshot, 'map_id', None),
            getattr(snapshot, 'route_id', None),
            getattr(snapshot, 'published_at', None),
            getattr(snapshot, kind + '_total', 0),
            getattr(snapshot, 'record_limit', None),
            getattr(snapshot, 'kind_byte_limit', None),
            payload,
        )

    def _resp_cache_get(self, key, sig):
        with self._resp_cache_lock:
            hit = self._resp_cache.get(key)
            if hit is not None and hit[0] == sig:
                return json.loads(hit[1])
        return None

    def _resp_cache_get_bytes(self, key, sig):
        with self._resp_cache_lock:
            hit = self._resp_cache.get(key)
            if hit is not None and hit[0] == sig:
                return hit[2]
        return None

    def _resp_cache_put(self, key, sig, value):
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return
        kind = key[0]
        if kind == 'last_result' and encoded.startswith('{'):
            wrapped = ('{"ok":true,' + encoded[1:]).encode('utf-8')
        else:
            wrapped = ('{"ok":true,"data":' + encoded + '}').encode('utf-8')
        with self._resp_cache_lock:
            self._resp_cache[key] = (sig, encoded, wrapped)

    def _endpoint_sig(self, kind, mid):
        if kind == 'last_result':
            return (mid, self._stat_sig('summary.json'))
        if kind == 'sightings':
            snapshot = self._live_discoveries(mid)
            hidden = self.dismissals.dismissed('sightings')
            return (mid, self.units_per_meter(), frozenset(hidden),
                    self._live_sig(snapshot, 'sightings'),
                    self._stat_sig(os.path.join('special_icons', 'sightings.json'), 'weak_signals.json',
                                   os.path.join('special_icons', 'classifications.json'), 'summary.json'))
        if kind == 'eggs':
            self.maps[mid]
            default_units = self.units_per_meter() or 3.2768
            snapshot = self._live_discoveries(mid)
            hidden_eggs = self.dismissals.dismissed('eggs')
            vanished_p = self.root / 'special_kibo_outputs' / 'vanished_eggs.json'
            try:
                vst = vanished_p.stat()
                vanished_sig = (vst.st_mtime_ns, vst.st_size)
            except OSError:
                vanished_sig = None
            return (mid, default_units, frozenset(hidden_eggs), vanished_sig,
                    self._live_sig(snapshot, 'eggs'), self._live_sig(snapshot, 'sightings'),
                    self._stat_sig('eggs.json', os.path.join('special_icons', 'sightings.json'),
                                   'egg_classifications.json', os.path.join('special_icons', 'classifications.json'),
                                   'summary.json'))
        return None

    def cached_http_json_bytes(self, kind, mid):
        """Zero-copy HTTP JSON bytes for read-only polling endpoints (avoids GIL-bound json.loads/jsonable/json.dumps)."""
        sig = self._endpoint_sig(kind, mid)
        if sig is None:
            return None
        hit = self._resp_cache_get_bytes((kind, mid), sig)
        if hit is not None:
            return hit
        if kind == 'sightings':
            self.all_sightings(mid)
        elif kind == 'eggs':
            self.all_eggs(mid)
        elif kind == 'last_result':
            self.last_result(mid)
        return self._resp_cache_get_bytes((kind, mid), sig)

    def last_result(self, mid):
        """比较全部小投影的真实结束时间；mtime较新不保证finished_at较新。"""
        sig = (mid, self._stat_sig('summary.json'))
        cached = self._resp_cache_get(('last_result', mid), sig)
        if cached is not None:
            return cached
        runs, modified = self._reports(mid)
        results = []
        for path, report in runs:
            result = report['result']
            if result is not None:
                result = deepcopy(result)
                result['run_id'] = path.parent.name
                if result['finished_at'] is None:
                    result['_order'] = modified[path]  # 旧终态沿用mtime排序，不伪造结束时间。
                results.append(result)
        latest = max(results, key=lambda r: (r['_order'], r['run_id']), default=None)
        if latest is not None:
            latest.pop('_order')
        res = {'map_id': mid, 'result': latest}
        self._resp_cache_put(('last_result', mid), sig, res)
        return res

    def report_index(self, mid):
        runs, modified = self._reports(mid)
        archived = self.archives.archived(mid)
        entries = [{'id': p.parent.name, 'modified': modified[p], 'status': d.get('status', ''),
                    'archived_at': archived.get(p.parent.name, {}).get('archived_at')}
                   for p, d in runs]
        return {'map_id': mid, 'runs': [r for r in entries if r['archived_at'] is None],
                'archived_runs': [r for r in entries if r['archived_at'] is not None]}

    def archive_runs(self, mid, action, ids):
        if action not in ('archive', 'restore'):
            raise ValueError('action 必须是 archive 或 restore')
        if (not isinstance(ids, list) or not ids or any(
                not isinstance(rid, str) or not 0 < len(rid) <= 200 for rid in ids)):
            raise ValueError('必须明确提供待操作的报告ID集合')
        ids = list(dict.fromkeys(ids))
        reports, _ = self._reports(mid)
        allowed = {p.parent.name for p, _ in reports}
        if any(rid not in allowed for rid in ids):
            raise ValueError('只能归档/恢复当前地图内存在的报告')
        changed = self.archives.change(mid, ids, action)
        return {'map_id': mid, 'action': action, 'changed': len(changed), 'ids': changed}

    def state(self, mid, run_id=None):
        m = self.maps[mid]
        all_runs, modified = self._reports(mid)
        archived = self.archives.archived(mid)
        runs = [(p, d) for p, d in all_runs if p.parent.name not in archived]
        selected = next((v for v in all_runs if v[0].parent.name == run_id), None) if run_id else next(iter(runs), None)
        if run_id and selected is None:
            raise ValueError('该地图没有这个巡航记录 ID')
        if selected:
            selected = (selected[0], self._read_json(selected[0], {}))
        store_data = list_routes(m, self.route_store)
        store_routes = store_data.get('routes', [])

        def _extract_run_summary(d):
            ids = d['route_ids']
            return f"航线 {', '.join(ids[:3])}" if ids else ''

        result = {'map_id': mid, 'runs': [{'id': p.parent.name, 'modified': modified[p],
                  'status': d.get('status', ''), 'ok': d.get('ok'),
                  'route_summary': _extract_run_summary(d)} for p, d in runs], 'run_id': None,
                  'planned_route': [], 'trajectory': [], 'sightings': [], 'status': '暂无巡逻记录',
                  'trajectory_note': '实测点之间的连线仅为观测连接，不代表完整运动轨迹。按键脉冲不推算位置。',
                  'route_store': store_data, 'run_route_id': None,
                  **read_planned_routes({}, [])}
        result['archived_runs'] = [{'id': p.parent.name, 'modified': modified[p],
                                   'status': d.get('status', ''),
                                   'archived_at': archived[p.parent.name]['archived_at']}
                                  for p, d in all_runs if p.parent.name in archived]
        result['run_archived'] = bool(selected and selected[0].parent.name in archived)
        if selected:
            path, report = selected
            result.update(run_id=path.parent.name, status=report.get('status', ''),
                          stage=report.get('stage', ''), current_target=report.get('current_target'),
                          route_cursor=report.get('route_cursor'), route_source=report.get('route_source'),
                          units_per_meter=report.get('units_per_meter'), run_passed=report.get('run_passed'),
                          pulse_count=report.get('pulse_count', len(report.get('pulses', []))))
            result.update(read_planned_routes(report, store_routes, mid))
            result.update(annotate_route_execution(result.get('planned_routes', []), report, mid))
            result['run_ok'] = (
                self._report_run_ok(report)
                and int(result.get('total_unreached_waypoints') or 0) == 0
            )
            annotate_recorded_playback(result['planned_routes'], report)
            if follow := recorded_follow_history(report, mid):
                result['recorded_follow'] = follow
            result['routes_completed'] = report.get('routes_completed', [])
            result['current_route'] = report.get('current_route')

            trajectory = report.get('trajectory', [])
            if trajectory:
                from skibo.live_trajectory import single_route
                result['trajectory'] = display_trajectory(
                    [dict(row, seq=index) if isinstance(row, dict) else row
                     for index, row in enumerate(trajectory, 1)], mid,
                    run_id=path.parent.name, route_id=single_route(report))
            else:
                # Old reports: explicit verified endpoint observations only; never derive positions from pulses.
                segment = 0
                seen = set()
                for item in report.get('observations', []):
                    if _is_preflight_trajectory_record(item):
                        continue
                    measurement = item.get('measurement', {})
                    position = xy(measurement.get('position'))
                    label = item.get('label', '')
                    if 'teleport' in label or measurement.get('verified') is not True:
                        segment += 1
                    if position and measurement.get('verified') is True:
                        result['trajectory'].append({'kind': 'verified', 'x': position[0], 'y': position[1],
                            'capture_timestamp': measurement.get('captured_at'), 'segment_id': segment, 'label': label})
                        seen.add(label)
                # Standalone frame evidence supplements only when no summary fixes exist; keep disconnected.
                if not result['trajectory']:
                    for evidence in sorted(path.parent.glob('*.json'))[:500]:
                        if evidence.name == 'summary.json' or evidence.is_symlink():
                            continue
                        try:
                            item = self._read_json(evidence, {})
                            if _is_preflight_trajectory_record(item, evidence.stem):
                                continue
                            position = xy(item.get('world'))
                            if position and item.get('marker', {}).get('verified') is True:
                                result['trajectory'].append({'kind': 'verified', 'x': position[0], 'y': position[1],
                                    'capture_timestamp': item.get('capture_timestamp'), 'segment_id': evidence.stem,
                                    'label': evidence.stem})
                        except (OSError, ValueError, TypeError):
                            continue
            # Keep the selected-run endpoint on the same gate as all_sightings;
            # raw coordinates remain diagnostics only, never a second drawing path.
            result['sightings'] = self._sighting_records(mid, path.parent.name)
        daily = self._read_json(self.root / 'special_kibo_outputs/daily_patrol.json', {})
        # 游戏日以北京时间 04:00 为界，与写入端 DailyPatrolStore 同一函数。
        today = kibo_day().isoformat()
        histories = daily.get('days', {})
        result['today'] = today
        result['history'] = {day: sum(len(s.get('confirmed', {})) for s in maps.get(mid, {}).values())
                             for day, maps in histories.items()}
        confirmed = {}
        current_units = self.units_per_meter()
        current_version = f'daily-scan45-v3-units-{current_units:g}'
        units_suffix = f'-v3-units-{current_units:g}'
        for version, day_state in histories.get(today, {}).get(mid, {}).items():
            if version == current_version or (isinstance(version, str) and version.startswith('daily-scan') and version.endswith(units_suffix)):
                confirmed.update(day_state.get('confirmed', {}))
        result['visited'] = confirmed
        result['visited_version'] = current_version
        trail_doc = self._read_json(self.root / 'special_kibo_outputs/persistent_scan_trail.json', {})
        if isinstance(trail_doc, dict) and trail_doc.get('day') == today:
            raw_trail = (trail_doc.get('maps') or {}).get(mid, [])
            result['persistent_scan_trail'] = raw_trail if isinstance(raw_trail, list) else []
        else:
            result['persistent_scan_trail'] = []
        result['route_store'] = store_data
        result['units_per_meter'] = self.units_per_meter(selected[1] if selected else None)
        result['coverage'] = {'radius_m': SCAN_RADIUS_METERS,
                              'radius_units': SCAN_RADIUS_METERS * current_units,
                              'note': '当前扫描规划覆盖示意，非实测访问；地形未知'}
        # Historical reports retain their recorded geometry; never relabel an old
        # 50m execution as a 45m scan. Without metadata, omit its coverage band.
        report_radius = (selected[1].get('daily_progress') or {}).get('radius_units') if selected else None
        report_pulses = self._collect_report_scan_pulses(selected[1]) if selected else []
        if finite_number(report_radius) and report_radius > 0:
            result['report_coverage'] = {'radius_units': report_radius,
                                         'radius_m': report_radius / result['units_per_meter'],
                                         'scan_pulses': report_pulses}
        elif report_pulses:
            result['report_coverage'] = {'radius_units': 55.0 * result['units_per_meter'],
                                         'radius_m': 55.0,
                                         'scan_pulses': report_pulses}
        else:
            result['report_coverage'] = None
        from skibo.live_trajectory import PROJECTION, trajectory_sweep
        result['projection_version'] = PROJECTION
        result['trajectory_sweep'] = trajectory_sweep(selected[1], result['trajectory']) if selected else None
        result['tp_profiles'] = deepcopy(self._read_json(self.root / 'special_kibo_outputs/tp_observations.json', {}))
        from src.map.tp_baseline import SAMPLES, VERSION
        profiles = result['tp_profiles']
        if not isinstance(profiles, dict) or profiles.get('schema_version', 1) != 1:
            profiles = result['tp_profiles'] = {}
        invalidations = profiles.get('baseline_invalidations', {})
        for map_id, entries in SAMPLES.items():
            for identity, sample in entries.items():
                if invalidations.get(map_id, {}).get(identity) == VERSION:
                    continue
                teleporters = profiles.setdefault('maps', {}).setdefault(map_id, dict(map_id=map_id)).setdefault('teleporters', {})
                if identity not in teleporters:
                    teleporters[identity] = dict(tp_id=identity, tp_xy=[float(v) for v in identity.split(',')],
                        samples=[deepcopy(sample)], session_count=1, consistent=False, verification_required=True,
                        reuse_policy='historical prior; current minimap evidence required')
        if selected:
            report = selected[1]
            result['tp_observations'] = report.get('tp_observations', [])
            result['estimation_errors'] = report.get('estimation_errors', [])
        return result

    def coordinate_corrections(self, run_id, mid):
        path = self.root / 'special_kibo_outputs/viewer_coordinate_corrections' / f'{run_id}.json'
        if not path.exists():
            return {}
        if path.is_symlink() or any(p.is_symlink() for p in path.parents):
            raise ValueError('坐标复核文件必须是普通本地文件')
        data = self._read_json(path, {})
        if (not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != 1
                or data.get('run_id') != run_id or data.get('map_id') != mid):
            raise ValueError('坐标复核文件的范围或数据结构不匹配')
        return {**data, 'sidecar': str(path)}

    def _live_discoveries(self, mid, *, snapshot=_LIVE_UNSET):
        if snapshot is _LIVE_UNSET:
            provider = self._live_snapshot_provider
            snapshot = provider() if callable(provider) else None
        if snapshot is None or snapshot.map_id not in self._map_names.get(mid, (mid, self.maps[mid].name)):
            return None
        # 内存来源也必须对应当前数据根下预期的原文件；不能绕过磁盘索引的目录/符号链接门。
        run_id = snapshot.run_id
        if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
            return None
        base = self.root / 'checkpoints/short_full_patrol' / run_id
        for field, relative in (('sightings_path', 'special_icons/sightings.json'), ('eggs_path', 'eggs.json')):
            path = getattr(snapshot, field)
            if path is None:
                continue
            expected = base / relative
            actual = Path(path)
            if (not actual.is_absolute() or actual != expected or actual.is_symlink()
                    or any(parent.is_symlink() for parent in actual.parents)):
                return None
        return snapshot

    def _discovery_sources(self, mid, kind, *, run_id=None, snapshot=_LIVE_UNSET):
        """同run整类替换而非追加；旧run保留，截断窗口明确标live与缺省数量。"""
        if snapshot is _LIVE_UNSET:
            snapshot = self._live_discoveries(mid)
        base = self.root / 'checkpoints/short_full_patrol'
        special = kind == 'sightings'
        relative = 'special_icons/sightings.json' if special else 'eggs.json'
        live_path = getattr(snapshot, 'sightings_path' if special else 'eggs_path', None)
        use_live = live_path is not None and (run_id is None or run_id == snapshot.run_id)
        if use_live:
            rows = getattr(snapshot, kind)
            total = getattr(snapshot, kind + '_total')
            data = {'map_id': snapshot.map_id, 'units_per_meter': snapshot.units_per_meter}
            provenance = dict(storage='live', persisted=False, published_at=snapshot.published_at,
                snapshot_record_count=len(rows), snapshot_total=total,
                truncated=total > len(rows), omitted_count=max(0, total-len(rows)),
                record_limit=snapshot.record_limit, kind_byte_limit=snapshot.kind_byte_limit)
            yield Path(live_path), data, [(index, json.loads(raw)) for index, raw in rows], provenance
        pattern = '*/' + relative
        entries = indexed_json_files(base / run_id, relative) if run_id else indexed_json_files(base, pattern)
        for path, _stat in entries:
            if use_live and path == Path(live_path):
                continue
            try:
                data = self._read_json(path, {})
                if isinstance(data, dict) and isinstance(data.get(kind, []), list):
                    yield path, data, enumerate(data.get(kind, [])), {}
            except (OSError, ValueError, TypeError):
                continue

    def _sighting_records(self, mid, run_id=None, *, snapshot=_LIVE_UNSET):
        """Original tracks with source-specific gates; never mutate history."""
        m = self.maps[mid]
        out = []
        default_units = self.units_per_meter()
        for path, data, rows, live in self._discovery_sources(mid, 'sightings', run_id=run_id, snapshot=snapshot):
            try:
                if not isinstance(data, dict) or data.get('map_id') not in self._map_names.get(mid, (mid, m.name)):
                    continue
                run_id = path.parent.parent.name
                overrides = classification_records(path.parent / 'classifications.json', self._read_json)
                corrections = self.coordinate_corrections(run_id, mid)
                units = data.get('units_per_meter')
                units = units if finite_number(units) and units > 0 else default_units
                for index, record in rows:
                    if isinstance(record, dict):
                        classification, evidence = record_classification(record, overrides, record.get('id'))
                        # Reclassification changes lifetime/display kind, never
                        # the original special-coordinate field names or ref.
                        view = sighting_view(record, run_id, index, mid, units, persistent=classification == 'egg')
                        # 生产未验证位姿会带空candidate_spawns；目录绑定（含多候选歧义）、3D浮标确认或连续稳定追踪免此旧排除，保留为疑似提示。
                        fsb_status = (record.get('fixed_site_binding') or {}).get('status')
                        tracked_confirmed = (
                            int(record.get('observations') or 0) >= 3
                            and (record.get('shared_icon_tracking') or {}).get('class_confirmed') is True
                        )
                        no_spawns = ('candidate_spawns' in record and not record.get('candidate_spawns')
                                     and (record.get('bearing_fix') or {}).get('snap', {}).get('status') not in ('unique', 'ambiguous')
                                     and fsb_status not in ('unique', 'ambiguous')
                                     and not bool(record.get('world_buoy_confirmed'))
                                     and not tracked_confirmed
                                     and view.get('position_source') != 'fixed_site_catalog')
                        is_excluded = classification in ('egg', 'puzzle', 'background') or no_spawns
                        view.update(classification=classification, classification_evidence=evidence,
                                    classification_provenance=classification_provenance(
                                        record, evidence, record.get('id'), path, f'/sightings/{index}',
                                        path.parent / 'classifications.json'),
                                    excluded_from_special=is_excluded,
                                    source_provenance={'file': str(path), 'json_pointer': f'/sightings/{index}',
                                                       'record_id': record.get('id'), **live})
                        if live and view['classification_provenance']['kind'] != 'sidecar':
                            view['classification_provenance'].update(storage='live', persisted=False)
                        if no_spawns:
                            view['exclusion_reason'] = 'no_matching_spawn'
                        apply_coordinate_correction(view, corrections, 'eggs' if classification == 'egg' else 'sightings')
                        apply_boss_verdict(view, record)
                        from viewer.trial_discoveries import image_descriptor
                        view['evidence_image'] = image_descriptor(self.root, mid, run_id, 'special', index, record)
                        view['evidence_image_kind'] = 'special'
                        view['discovery_state'] = discovery_state(view)
                        out.append(view)
            except (OSError, ValueError, TypeError):
                continue
        return out

    @staticmethod
    def _live_metadata(snapshot, kind):
        if snapshot is None:
            return {}
        total, count = getattr(snapshot, kind + '_total'), len(getattr(snapshot, kind))
        return {'live_snapshot': dict(run_id=snapshot.run_id, route_id=snapshot.route_id,
            published_at=snapshot.published_at, storage='live', persisted=False,
            record_count=count, total=total, truncated=total > count,
            omitted_count=max(0, total-count), record_limit=snapshot.record_limit,
            kind_byte_limit=snapshot.kind_byte_limit)}

    def _weak_signals(self, mid):
        """汇总本刷新周期（04:00）内各次运行记录的低置信度弱信号（>=0.45），15m 空间去重，最多 200 条。"""
        base = self.root / 'checkpoints' / 'short_full_patrol'
        if not base.exists():
            return []
        names = set(self._map_names.get(mid, (mid,)))
        now_cycle = kibo_cycle_start(time.time())
        units = self.units_per_meter()
        merge_u = 15.0 * float(units or 3.2768)
        items = []
        try:
            paths = sorted(base.glob('*/weak_signals.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:12]
        except OSError:
            return []
        for path in paths:
            try:
                data = self._read_json(path)
            except Exception:
                continue
            if not isinstance(data, dict) or data.get('map_id') not in names:
                continue
            run_id = path.parent.name
            for row in data.get('weak_signals') or ():
                if not isinstance(row, dict):
                    continue
                pos = xy(row.get('position'))
                conf = row.get('confidence')
                if pos is None or not finite_number(conf) or float(conf) < 0.45:
                    continue
                ts = row.get('last_seen') or row.get('first_seen')
                if not finite_number(ts) or float(ts) < 1_000_000_000.0:
                    try:
                        ts = path.stat().st_mtime
                    except OSError:
                        ts = None
                if finite_number(ts) and now_cycle is not None and kibo_cycle_start(ts) != now_cycle:
                    continue
                lbl = str(row.get('label') or 'unknown')
                merged = False
                for ex in items:
                    if ex['label'] == lbl and math.dist(ex['position'], pos) <= merge_u:
                        ex['observations'] += int(row.get('observations') or 1)
                        if float(conf) > ex['confidence']:
                            ex['confidence'] = round(float(conf), 3)
                            ex['position'] = pos
                            ex['run_id'] = row.get('run_id') or run_id
                        merged = True
                        break
                if not merged and len(items) < 200:
                    items.append({
                        'label': lbl,
                        'confidence': round(float(conf), 3),
                        'position': pos,
                        'observations': int(row.get('observations') or 1),
                        'run_id': row.get('run_id') or run_id,
                        'last_seen': ts,
                    })
        return items

    def _spawn_sites_for_voting(self, mid):
        """合并已知栖息地与巡航刷新点目录（按坐标去重），供未定位多射线交叉投票使用。"""
        if mid in self._vote_sites:
            return self._vote_sites[mid]
        seen = set()
        sites = []
        try:
            if mid not in self._fixed_catalogs:
                from src.map.fixed_sites import load_fixed_sites
                self._fixed_catalogs[mid] = load_fixed_sites(self.root, mid)
            cat = self._fixed_catalogs.get(mid) or {}
            for s in (cat.get('habitats') or ()):
                pos = xy(s.get('position'))
                if pos is not None:
                    key = (round(float(pos[0]), 1), round(float(pos[1]), 1))
                    if key not in seen:
                        seen.add(key)
                        sites.append({'site_id': s.get('site_id'), 'position': [key[0], key[1]]})
        except Exception:
            pass
        try:
            raw = self._read_json(self.root / f'assets/map/patrol_points_{mid}.json', {})
            for p in (raw.get('points') or ()):
                pos = xy(p)
                if pos is not None:
                    key = (round(float(pos[0]), 1), round(float(pos[1]), 1))
                    if key not in seen:
                        seen.add(key)
                        sites.append({'site_id': f"spawn:{p.get('id')}", 'position': [key[0], key[1]]})
        except Exception:
            pass
        self._vote_sites[mid] = sites
        return sites

    def all_sightings(self, mid, *, snapshot=_LIVE_UNSET):
        """Keep every raw record; only 45m-gated anchors create map coordinates.

        Unknown classifications are not guessed. Unlocated sensing batches have
        their own counts and are never presented as confirmed creature identities.
        隐藏记录保留在响应里（带 dismissed 标记）供诊断，但不参与分组。
        """
        snapshot = self._live_discoveries(mid, snapshot=snapshot)
        hidden = self.dismissals.dismissed('sightings')
        sig = (mid, self.units_per_meter(), frozenset(hidden),
               self._live_sig(snapshot, 'sightings'),
               self._stat_sig(os.path.join('special_icons', 'sightings.json'), 'weak_signals.json',
                              os.path.join('special_icons', 'classifications.json'), 'summary.json'))
        cached = self._resp_cache_get(('sightings', mid), sig)
        if cached is not None:
            return cached
        out = self._sighting_records(mid, snapshot=snapshot)
        for s in out:
            s['dismissed'] = s['ref'] in hidden
        active = [s for s in out if not s['excluded_from_special'] and not s['dismissed']]
        excluded = [s for s in out if s['excluded_from_special'] and not s['dismissed']]
        dismissed = [s for s in out if s['dismissed']]
        groups = group_sightings(active, spawn_sites=self._spawn_sites_for_voting(mid))
        weak_signals = self._weak_signals(mid)
        res = {'map_id': mid, **self._live_metadata(snapshot, 'sightings'),
                'count': len(out), 'active_count': len(active),
                'sightings': out, 'excluded_count': len(excluded), 'excluded': excluded,
                'dismissed_count': len(dismissed), 'dismissed': dismissed,
                'group_count': len(groups), 'groups': groups,
                'weak_signals': weak_signals,
                'located_count': sum(g['position'] is not None for g in groups),
                'unlocated_count': sum(s['position'] is None for s in active)}
        self._resp_cache_put(('sightings', mid), sig, res)
        return res

    def trial_discoveries(self, mid):
        from viewer.trial_discoveries import trial_discoveries
        self.maps[mid]
        return trial_discoveries(self.root, self.json_cache, mid, self._map_names[mid])

    def discovery_image(self, mid, run_id, kind, source_id):
        from viewer.trial_discoveries import evidence_image
        self.maps[mid]
        return evidence_image(self.root, self.json_cache, mid, self._map_names[mid], run_id, kind, source_id)

    def all_eggs(self, mid):
        """Eggs share the same source gate/grouping, but have no daily expiry.

        Keep original records, including rejected historical positions. A human
        review sidecar can authorize only its exact run/ref/fingerprint anchors.
        """
        m = self.maps[mid]
        default_units = self.units_per_meter() or 3.2768
        snapshot = self._live_discoveries(mid)
        hidden_eggs = self.dismissals.dismissed('eggs')
        vanished_p = self.root / 'special_kibo_outputs' / 'vanished_eggs.json'
        try:
            vst = vanished_p.stat()
            vanished_sig = (vst.st_mtime_ns, vst.st_size)
        except OSError:
            vanished_sig = None
        sig = (mid, default_units, frozenset(hidden_eggs), vanished_sig,
               self._live_sig(snapshot, 'eggs'), self._live_sig(snapshot, 'sightings'),
               self._stat_sig('eggs.json', os.path.join('special_icons', 'sightings.json'),
                              'egg_classifications.json', os.path.join('special_icons', 'classifications.json'),
                              'summary.json'))
        cached = self._resp_cache_get(('eggs', mid), sig)
        if cached is not None:
            return cached
        records, out, excluded, dismissed, pending = [], [], [], [], []
        for path, data, rows, live in self._discovery_sources(mid, 'eggs', snapshot=snapshot):
            try:
                rows = list(rows)
                raw_eggs = [e for _, e in rows]
                file_map = data.get('map_id')
                summary_path = path.parent / 'summary.json'
                if file_map is None and any(isinstance(e, dict) and e.get('map_id') is None for e in raw_eggs):
                    if not summary_path.is_symlink():
                        summary = self._report_cache.read(summary_path, {}, copy=False)
                        file_map = summary.get('map_id')
                        if file_map is None:
                            contexts = summary.get('contexts', [])
                            if len(contexts) == 1:
                                file_map = contexts[0]
                overrides = classification_records(path.parent / 'egg_classifications.json', self._read_json)
                corrections = self.coordinate_corrections(path.parent.name, mid)
                for index, e in rows:
                    if not isinstance(e, dict) or e.get('map_id', file_map) not in self._map_names.get(mid, (mid, m.name)):
                        continue
                    classification, evidence = record_classification(e, overrides, index)
                    units = e.get('units_per_meter', data.get('units_per_meter'))
                    units = units if finite_number(units) and units > 0 else default_units
                    from src.map.special_kibo_sightings import project_egg_record
                    projected = project_egg_record(e)
                    geometry = legacy_egg_geometry(projected, path.parent) if 'coordinate_anchor' not in projected else None
                    view = sighting_view(e, path.parent.name, index, mid, units, egg=True, geometry=geometry)
                    view.update(source=projected.get('source'), screen_xy=projected.get('screen_xy'),
                                classification=classification, classification_evidence=evidence,
                                classification_provenance=classification_provenance(
                                    e, evidence, index, path, f'/eggs/{index}',
                                    path.parent / 'egg_classifications.json'),
                                dismissed=view['ref'] in hidden_eggs,
                                source_provenance={'file': str(path), 'json_pointer': f'/eggs/{index}',
                                                   'record_id': e.get('id'), **live})
                    if live and view['classification_provenance']['kind'] != 'sidecar':
                        view['classification_provenance'].update(storage='live', persisted=False)
                    from viewer.trial_discoveries import image_descriptor
                    view['evidence_image'] = image_descriptor(self.root, mid, path.parent.name, 'egg', index, e)
                    view['evidence_image_kind'] = 'egg'
                    apply_coordinate_correction(view, corrections, 'eggs')
                    view['world_estimate'] = view['position']
                    records.append(view)
                    from src.map.special_kibo_sightings import egg_category_confirmed
                    confirmed = egg_category_confirmed(e)
                    view['discovery_state'] = discovery_state(view, confirmed=confirmed)
                    view['classification_excluded'] = classification in ('puzzle', 'background', 'special')
                    # 旧集合/计数合同保留；独立 pending 投影供新发现卡使用。
                    is_transient = bool(e.get('unconfirmed')) and not confirmed
                    if not view['dismissed'] and not view['classification_excluded'] and not confirmed:
                        pending.append(view)
                    if view['dismissed']:
                        dismissed.append(view)
                    elif view['classification_excluded'] or is_transient:
                        if is_transient:
                            view['exclusion_reason'] = 'single_frame_unconfirmed'
                        excluded.append(view)
                    else:
                        out.append(view)
            except (OSError, ValueError, TypeError):
                continue
        hidden_eggs = self.dismissals.dismissed('eggs')
        for s in self._sighting_records(mid, snapshot=snapshot):
            if s['classification'] == 'egg':
                # Keep the same source-specific gate and original ref/provenance
                # after classification, including the run-scoped review policy.
                # 隐藏键沿用发现 ref，与蛋层其它记录同属 eggs 类，可一并恢复。
                view = {**s, 'source': 'reclassified_special', 'world_estimate': s['position'],
                        'player_pose': None, 'dismissed': s['ref'] in hidden_eggs}
                if not view.get('coordinate_correction'):
                    egg_record = {**s['raw_record'], 'world_estimate': s['raw_record'].get('estimated_world')}
                    view.update(coordinate_view(egg_record, s['units_per_meter'], egg=True))
                    view['world_estimate'] = view['position']
                view['discovery_state'] = discovery_state(view)
                view['classification_excluded'] = False
                records.append(view)
                if view['dismissed']:
                    dismissed.append(view)
                else:
                    out.append(view)
        from src.map.fixed_sites import load_fixed_sites
        if mid not in self._fixed_catalogs:
            self._fixed_catalogs[mid] = load_fixed_sites(self.root, mid)
        catalog = self._fixed_catalogs[mid]
        fixed_catalog = dict(status='ready' if catalog['status'] == 'ok' else catalog['status'],
            reason=catalog.get('reason'), fingerprint=catalog.get('fingerprint'),
            coverage=catalog.get('coverage'), source_url=(catalog.get('source') or {}).get('url'),
            egg_sites=[{key: site.get(key) for key in ('site_id', 'name', 'position', 'source_id')}
                       for site in catalog.get('eggs', ())])
        groups = group_sightings([e for e in out if e['discovery_state'] != 'pending'],
                                 persistent=True, spawn_sites=fixed_catalog['egg_sites'])
        from src.map.egg_vanish import find_vanished_match, load_vanished_eggs
        vanished_records = load_vanished_eggs(self.root, mid)
        for g in groups:
            pos = g.get('position')
            match = (find_vanished_match(vanished_records, float(pos[0]), float(pos[1]),
                                         g.get('last_seen'), units_per_meter=default_units)
                     if isinstance(pos, (list, tuple)) and len(pos) == 2 else None)
            g['vanished'] = match is not None
            g['vanished_at'] = match['vanished_at'] if match is not None else None
        # count/active_count/eggs 保留旧记录集合语义；正式发现统计取 groups/located_count。
        res = {'map_id': mid, **self._live_metadata(snapshot, 'eggs'),
                'count': len(out), 'active_count': len(out), 'eggs': out,
                'fixed_catalog': fixed_catalog,
                'groups': groups, 'group_count': len(groups),
                'located_count': sum(g['position'] is not None and not g.get('vanished') for g in groups),
                'unlocated_count': sum(e['discovery_state'] == 'unlocated' for e in out),
                'pending_count': len(pending), 'pending': pending,
                'confirmed_record_count': sum(e['discovery_state'] != 'pending' for e in out),
                'records': records, 'excluded_count': len(excluded), 'excluded': excluded,
                'dismissed_count': len(dismissed), 'dismissed': dismissed}
        self._resp_cache_put(('eggs', mid), sig, res)
        return res

    def logs(self):
        path = self.root / 'logs/kibo.log'
        if not path.exists():
            return {'text': '', 'note': '日志不存在'}
        with path.open('rb') as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            text = handle.read(65536).decode('utf-8', errors='replace')
        lines = text.splitlines()
        if size > 65536:
            lines = lines[1:]
        return {'text': '\n'.join(lines[-250:]), 'truncated': size > 65536}

    # ── 写操作（原网页 reviewer 的 POST 端点，现在直接以方法暴露） ──

    def dismiss(self, mid, kind, action, refs=None):
        """隐藏 / 恢复。refs=None 时按原网页语义作用于当前地图当前可见集合。"""
        self.maps[mid]
        if kind not in ('sightings', 'eggs') or action not in ('dismiss', 'restore'):
            raise ValueError('kind 必须是 sightings 或 eggs；action 必须是 dismiss 或 restore')
        if refs is not None and (
                not isinstance(refs, list) or len(refs) > 5000
                or any(not isinstance(r, str) or not 0 < len(r) <= 200 for r in refs)):
            raise ValueError('refs 必须是有长度上限的短字符串列表')
        explicit_refs = refs is not None
        if refs is None:
            # “清空全部”只作用于当前地图当前可见集合；“恢复”按图过滤。
            if action == 'dismiss':
                source = self.all_sightings(mid)['sightings'] if kind == 'sightings' \
                    else self.all_eggs(mid)['records']
                refs = [r['ref'] for r in source if not r.get('dismissed')
                        and not (kind == 'sightings' and r.get('excluded_from_special'))]
            else:
                refs = [ref for ref, entry in self.dismissals.dismissed(kind).items()
                        if entry.get('map_id') == mid]
        if explicit_refs and refs:
            source = self.all_sightings(mid) if kind == 'sightings' else self.all_eggs(mid)
            records = source['sightings'] if kind == 'sightings' else [*source['eggs'], *source['dismissed']]
            allowed = {record['ref'] for record in records}
            if any(ref not in allowed for ref in refs):
                raise ValueError('隐藏/恢复只能操作当前地图内存在的观测记录')
        refs = list(dict.fromkeys(refs))
        hidden = self.dismissals.dismissed(kind)
        refs = [ref for ref in refs if (ref not in hidden if action == 'dismiss' else
                                      hidden.get(ref, {}).get('map_id') == mid)]
        if action == 'dismiss':
            self.dismissals.dismiss(kind, refs, map_id=mid)
        else:
            self.dismissals.restore(kind, refs)
        result = self.all_sightings(mid) if kind == 'sightings' else self.all_eggs(mid)
        return {'map_id': mid, 'kind': kind, 'action': action, 'changed': len(refs), **result}

    def route_store_state(self, mid):
        """只读航线库，不依赖运行记录或生成走廊图。"""
        return list_routes(self.maps[mid], self.route_store)

    def save_routes(self, mid, route, activate=False):
        with _LOCK:
            # Web 读取不建基线；显式保存前先校验，再保留编辑前的默认版本。
            validate_route(route, self.maps[mid])
            self._ensure_route_baseline()
            saved = save_route(self.maps[mid], route, activate=activate, path=self.route_store)
        # 保存成功即同步裁走廊图（飞前兜底的预生成路径）；失败不阻断保存。
        corridor = self.ensure_corridor(mid, saved.to_dict())
        store = list_routes(self.maps[mid], self.route_store)
        store['corridor'] = corridor
        return store

    def set_active(self, mid, route_id):
        set_active_route(self.maps[mid], route_id, self.route_store)
        return list_routes(self.maps[mid], self.route_store)

    def reset_routes(self, mid, route_id=None):
        if route_id is not None and (not isinstance(route_id, str) or route_id not in DEFAULT_ROUTE_IDS):
            raise ValueError('只有默认航线（100001-100012 / 101001-101012）可以重置。')
        with _LOCK:
            # 与首次保存共用锁，避免并发初始化捕获到编辑后的基线。
            self._ensure_route_baseline()
            if route_id is None:
                reset_default_routes(self.maps[mid], path=self.route_store)
            else:
                reset_route(self.maps[mid], route_id, path=self.route_store)
            return list_routes(self.maps[mid], self.route_store)

    def delete_route(self, mid, route_id):
        if not isinstance(route_id, str):
            raise ValueError('route_id 必须是字符串')
        delete_route(self.maps[mid], route_id, path=self.route_store)
        return list_routes(self.maps[mid], self.route_store)
