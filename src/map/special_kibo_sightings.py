"""Session icon evidence, separate from verified daily spawn-site visits.

Special-kibo and egg glyphs share the SAME projection and lifetime rules. Outside
45m, on the rim, or without a usable measured player pose they are sensed only.
A near-centre anchor owns its capture metadata; later edge frames cannot move it.
Task-thread only. ``observe(persist=False)`` does no IO; release keys then flush.
"""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import math
import time
import cv2

from src.image.detection_assets import write_image
from src.image.minimap_special_icon import minimap_icon_edge_clamped, minimap_icon_geometry
from src.map.map_data import DEFAULT_MINIMAP_RADIUS_M
from src.map.tracker import (
    ICON_COORDINATE_POLICY_VERSION, ICON_DISCOVER_M, ICON_PERSISTENCE_M,
    ICON_TRUSTED_RADIUS_M, project_minimap_icon,
)


_LIFETIME_GAP_SECONDS = 3.0
_ANCHOR_MATCH_METERS = 8.0


def _angle(a, b):
    return abs((a - b + 180) % 360 - 180)


def _trusted_anchor(record):
    """Never upgrade legacy edge-derived estimates to coordinate anchors."""
    anchor = record.get("coordinate_anchor")
    if (isinstance(anchor, dict) and anchor.get("coordinate_eligible") is True
            and anchor.get("coordinate_policy_version") == ICON_COORDINATE_POLICY_VERSION):
        return anchor
    return None


def _match_sighting(records, *, source, icon, projection, now, units, scale, claimed):
    """Associate lifetimes, not new world points. Bearing alone is never range.

    A sensed frame may attach to ONE existing near-centre anchor by its bearing,
    or continue a recent screen track. Ambiguous bearings do not join anchors.
    Simultaneous glyphs are claimed separately. Only eligible positions take
    part in spatial matching; no legacy estimate or sensed projection is used.
    """
    spatial, bearings, continuous = [], [], []
    for record in records:
        if record["id"] in claimed:
            continue
        rec_source = record.get("source", "minimap")
        if rec_source != source or now < record.get("last_seen", -math.inf):
            continue
        if source == "world_marker":
            # 屏幕浮标没有世界距离/相机方位，不能仅凭同时出现就确认某个小地图蛋。
            # 只允许唯一且短暂连续的同来源屏幕轨迹；多个候选时保持独立。
            old_center = (record.get("icon") or {}).get("center")
            old_pose = record.get("player_pose")
            same_pose = (projection.player_pose is None and old_pose is None) or (
                projection.player_pose is not None and old_pose is not None
                and math.dist(projection.player_pose, old_pose) <= 8.0 * units)
            if (0 <= now - record.get("last_seen", -math.inf) <= _LIFETIME_GAP_SECONDS
                    and same_pose and old_center is not None
                    and math.dist(icon["center"], old_center) <= 25.0 * scale):
                continuous.append((math.dist(icon["center"], old_center), record))
            continue

        anchor = _trusted_anchor(record)
        # 1. 空间 45m 坐标锚点匹配（<=8m 范围）
        if projection.coordinate_eligible and anchor is not None:
            distance = math.dist(projection.position, anchor["position"])
            if distance <= _ANCHOR_MATCH_METERS * units:
                spatial.append((distance, record))
            continue

        # 2. 空间三角交会估算坐标匹配（<=25m 范围）
        tri_pos = (record.get("triangulated_position") or {}).get("position")
        if projection.coordinate_eligible and tri_pos is not None:
            distance = math.dist(projection.position, tri_pos)
            if distance <= 25.0 * units:
                spatial.append((distance, record))
            continue

        old_icon = record.get("icon") or {}
        old_center = old_icon.get("center", record.get("screen_xy"))
        old_pose = record.get("player_pose")
        recent = 0 <= now - record.get("last_seen", -1e9) <= 8.0  # 放宽至 8 秒防高速掉帧断链
        same_origin = (projection.player_pose is None and old_pose is None) or (
            projection.player_pose is not None and old_pose is not None
            and math.dist(projection.player_pose, old_pose) <= 25.0 * units)
        if recent and same_origin and old_center is not None:
            pixel_distance = math.dist(icon["center"], old_center)
            if pixel_distance <= 25.0 * scale:
                continuous.append((pixel_distance, record))

        # 3. 方位线关联与贴边航迹连续性
        if source != "minimap" or not projection.pose_usable or icon.get("bearing_deg") is None:
            continue

        cur_bearing = icon["bearing_deg"]
        # 3.1 已有 anchor、tri_pos 或候选刷新点的视线匹配（防止同一只奇波贴边未消失时被拆成第二只误报）
        ref_pos = anchor["position"] if anchor is not None else tri_pos
        if ref_pos is None:
            cands = record.get("candidate_spawns") or ()
            if cands and isinstance(cands[0], dict) and isinstance(cands[0].get("position"), (list, tuple)):
                ref_pos = tuple(cands[0]["position"][:2])
        if ref_pos is not None and projection.player_pose is not None:
            dx = ref_pos[0] - projection.player_pose[0]
            dy = ref_pos[1] - projection.player_pose[1]
            dist = math.hypot(dx, dy)
            if units < dist <= (ICON_PERSISTENCE_M + 35.0) * units:
                expected_b = math.degrees(math.atan2(dx, dy)) % 360.
                diff = _angle(cur_bearing, expected_b)
                if diff <= 22.0:
                    bearings.append((diff, record))
                    continue

        # 3.2 尚无任何坐标的初始贴边航迹连续性（方位角变化合理且时间连续）
        old_b = old_icon.get("bearing_deg")
        if ref_pos is None and old_b is not None and recent:
            b_diff = _angle(cur_bearing, old_b)
            dt = max(0.1, now - record.get("last_seen", now))
            # 飞掠物体身旁时视差角速度通常在 15°/s 以内，总差值在 45° 以内
            if b_diff <= 45.0 or (b_diff / dt <= 18.0 and b_diff <= 65.0):
                bearings.append((b_diff, record))

    if source == "world_marker":
        return continuous[0][1] if len(continuous) == 1 else None
    if spatial:
        return min(spatial, key=lambda pair: pair[0])[1]
    if len(continuous) == 1:
        return continuous[0][1]
    if bearings:
        return min(bearings, key=lambda pair: pair[0])[1]
    if continuous:
        return min(continuous, key=lambda pair: pair[0])[1]
    return None


def _projection_fields(projection, icon, *, scale_assumption, pose_verified):
    return {
        "icon": icon,
        "player_pose": projection.player_pose,
        "player_pose_verified": bool(projection.player_pose is not None and pose_verified),
        "player_pose_usable": projection.pose_usable,
        "player_pose_uncertainty_units": projection.pose_error,
        "edge_clamped": projection.edge_clamped,
        "coordinate_eligible": projection.coordinate_eligible,
        "coordinate_status": projection.coordinate_status,
        "projection_reason": projection.reason,
        "apparent_distance_m": projection.apparent_distance_m,
        "trusted_radius_m": ICON_TRUSTED_RADIUS_M,
        "coordinate_policy_version": ICON_COORDINATE_POLICY_VERSION,
        "scale_assumption": scale_assumption,
        "observation_status": ("located" if projection.coordinate_eligible else
                               "edge" if projection.edge_clamped else "sensed"),
    }


def _fuse_interior_samples(samples):
    """多帧 45m 内可信观测逆方差加权 Huber 融合，压低单帧定位与图标量化抖动。"""
    if not samples:
        return None
    if len(samples) == 1:
        s = samples[0]
        return list(s["position"]), float(s["uncertainty_units"])
    xs = sorted(s["position"][0] for s in samples)
    ys = sorted(s["position"][1] for s in samples)
    mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
    # 剔除偏离中位数过远的异常单帧（以不确定度 3 倍或最小 32 世界单位为门限）
    kept = []
    for s in samples:
        u = max(1.0, float(s["uncertainty_units"]))
        d = math.hypot(s["position"][0] - mx, s["position"][1] - my)
        if d <= max(32.0, 3.0 * u):
            kept.append(s)
    if not kept:
        kept = [min(samples, key=lambda s: float(s["uncertainty_units"]))]
    w_sum = 0.0
    fx = fy = 0.0
    for s in kept:
        u = max(1.0, float(s["uncertainty_units"]))
        w = 1.0 / (u * u)
        w_sum += w
        fx += w * s["position"][0]
        fy += w * s["position"][1]
    fused_pos = [round(fx / w_sum, 2), round(fy / w_sum, 2)]
    # 保守融合误差：随有效独立帧数按 1/sqrt(n_eff) 收缩，设合理下限防过度自信
    min_u = min(float(s["uncertainty_units"]) for s in kept)
    fused_u = max(min_u * 0.55, 1.0 / math.sqrt(w_sum))
    return fused_pos, round(fused_u, 2)


def _update_evidence(record, projection, fields, now, *, anchor_position=None):
    # 图标、位姿、几何与采集时间必须来自同一次同来源观测，不拼接两个来源。
    if now >= record.get("last_seen", -math.inf):
        record.update(fields)
    record["last_seen"] = max(now, record.get("last_seen", now))
    record["observations"] = record.get("observations", 0) + 1
    counter = "coordinate_observations" if projection.coordinate_eligible else "sensed_observations"
    record[counter] = record.get(counter, 0) + 1
    if projection.edge_clamped:
        record["edge_observations"] = record.get("edge_observations", 0) + 1
    record.setdefault("coordinate_anchor", None)
    old_anchor = _trusted_anchor(record)
    if projection.coordinate_eligible:
        target_pos = list(anchor_position) if anchor_position is not None else list(projection.position)
        samples = record.setdefault("interior_samples", [])
        samples.append({
            "t": now,
            "position": target_pos,
            "uncertainty_units": float(projection.uncertainty_units),
        })
        if len(samples) > 12:
            samples[:] = samples[-12:]
        fused_pos, fused_u = _fuse_interior_samples(samples)
        if old_anchor is None or projection.uncertainty_units < old_anchor["uncertainty_units"]:
            # Deep copies are essential: top-level icon/pose/scale belong to the
            # latest frame, not necessarily to the frame that supplied this anchor.
            anchor = deepcopy(fields)
            anchor.update(timestamp=now, position=fused_pos,
                uncertainty_units=fused_u, fused_samples=len(samples),
                creature_confirmed=False, source="minimap")
            record["coordinate_anchor"] = anchor
            record["best_interior_estimate"] = deepcopy(anchor)
        elif old_anchor is not None and len(samples) >= 2:
            # 保留最佳捕获元数据，仅用多帧融合平滑更新坐标与不确定度
            old_anchor["position"] = fused_pos
            old_anchor["uncertainty_units"] = fused_u
            old_anchor["fused_samples"] = len(samples)
            record["best_interior_estimate"] = deepcopy(old_anchor)


def _minimap_evidence(center, pixel_offset, *, width, height, radius_m, units,
                      pose, pose_error, pose_verified, detector_edge=False, raw_icon=None):
    _, pixel_radius = minimap_icon_geometry(width, height)
    edge = bool(detector_edge or minimap_icon_edge_clamped(pixel_offset, scale=height / 1080))
    projection = project_minimap_icon(pixel_offset, pixel_radius=pixel_radius,
        radius_m=radius_m, units_per_meter=units, pose=pose, pose_error=pose_error,
        pose_verified=pose_verified, edge_clamped=edge)
    icon = dict(raw_icon or {})
    icon.update(center=tuple(map(float, center)), pixel_offset=tuple(map(float, pixel_offset)),
        bearing_deg=math.degrees(math.atan2(pixel_offset[0], -pixel_offset[1])) % 360,
        edge_clamped=edge)
    assumption = {"radius_m": float(radius_m), "effective_radius_px": pixel_radius,
                  "north_up": True, "calibrated": False}
    return projection, _projection_fields(projection, icon,
        scale_assumption=assumption, pose_verified=pose_verified)


def _egg_sources_mixed(record):
    return record.get("source", "minimap") == "minimap" and (
        bool(record.get("world_confirmed")) or record.get("world_marker_seen_at") is not None
        or record.get("projection_reason") == "world_marker_no_range"
        or record.get("coordinate_status") == "screen_marker_only")


def project_egg_record(record):
    """只读修复旧版跨来源混写；原始字典/历史文件始终不变。

    旧 writer 的 world_confirmed 只证明同时看到世界浮标，不证明是这个蛋。
    独立保存的 anchor / bearing_track 可另行核验；混杂的顶层坐标不可恢复。
    """
    if not _egg_sources_mixed(record):
        return record
    projected = deepcopy(record)
    projected.update(icon={}, screen_xy=None, player_pose=None, player_pose_verified=False,
        player_pose_usable=False, scale_assumption=None, coordinate_eligible=False,
        world_estimate=None, world_estimate_uncertainty_units=None, world_confirmed=False,
        world_marker_seen_at=None, coordinate_status="sensed_only",
        projection_reason="legacy_mixed_sources",
        source_projection={"reason": "legacy_mixed_sources", "raw_record_preserved": True,
                           "note": "旧世界浮标与小地图来源混杂，仅核验独立锚点或原始方位线。"})
    return projected


def qualified_egg_triangulation(record, units):
    """交会必须能从原始、时间递增的小地图方位线重放，不能只信结果字段。"""
    tri = record.get("triangulated_position")
    history = record.get("bearing_track")
    if (record.get("source", "minimap") != "minimap" or not isinstance(tri, dict)
            or tri.get("status") != "fixed" or not isinstance(history, list)
            or not 2 <= len(history) <= 48):
        return None
    previous = -math.inf
    for entry in history:
        stamp = entry.get("t") if isinstance(entry, dict) else None
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp) or stamp <= previous
                or entry.get("source", "minimap") != "minimap"):
            return None
        previous = stamp
    position, error = tri.get("position"), tri.get("uncertainty_units")
    if (not isinstance(position, (list, tuple)) or len(position) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for v in (*position, error)) or not 0 <= error <= 25.0 * units):
        return None
    from src.map.bearing_fix import estimate_egg_triangulation
    replay = estimate_egg_triangulation(history, units)
    if (replay.get("status") != "fixed" or replay.get("position") is None
            or math.dist(position, replay["position"]) > .05):
        return None
    return {**replay, "timestamp": history[-1]["t"], "source": "minimap",
            "validation": "replayed_bearing_track"}


def _egg_context_matches(record, run_id, route_id, map_id):
    return all(value is None or record.get(key) in (None, value)
               for key, value in (("run_id", run_id), ("route_id", route_id), ("map_id", map_id)))


def _shared_egg_identity(detection, center, captured_at, *, label='egg'):
    """只接受当前图像支持的有界双源轨迹；旧检测/模型不经此快捷关联。"""
    if type(captured_at) not in (int, float) or not math.isfinite(captured_at):
        return None
    evidence = getattr(detection, 'tracking_evidence', None)
    if not isinstance(evidence, dict) or evidence.get('label') != label or evidence.get('class_confirmed') is not True:
        return None
    history = evidence.get('source_history')
    if (type(evidence.get('track_id')) is not int or evidence['track_id'] <= 0
            or evidence.get('captured_at') != captured_at or evidence.get('center') != list(center)
            or evidence.get('image_supported') is not True
            or evidence.get('support', {}).get('kind') not in ('strict', 'lk', 'patch', 'neutral_glare')
            or not isinstance(history, list) or not 2 <= len(history) <= 16):
        return None
    support = evidence.get('support', {})
    if support.get('kind') == 'neutral_glare' and (
            evidence.get('neutral_supported') is not True
            or support.get('association') != 'unique_current_glare'
            or support.get('class_witness_renewed') is not False
            or support.get('frame_id') != evidence.get('frame_id')
            or support.get('captured_at') != captured_at
            or not isinstance(evidence.get('tracking_context'), (list, tuple))
            or not evidence.get('tracking_context')
            or support.get('context') != evidence.get('tracking_context')):
        return None
    seen, previous = set(), -math.inf
    for row in history:
        identity, stamp = row.get('frame_id'), row.get('captured_at')
        if (not isinstance(identity, str) or not identity or identity in seen
                or type(stamp) not in (int, float) or not math.isfinite(stamp)
                or not previous < stamp <= captured_at or row.get('kind') not in ('strict', 'lk', 'patch', 'neutral_glare')):
            return None
        if row.get('kind') == 'neutral_glare' and (
                row.get('class_witness_renewed') is not False
                or row.get('context') != evidence.get('tracking_context')):
            return None
        seen.add(identity)
        previous = stamp
    witness_stamp = evidence.get('witness_captured_at')
    if (previous != captured_at or history[-1]['frame_id'] != evidence.get('frame_id')
            or history[-1].get('center') != list(center)
            or history[-1].get('kind') != evidence['support']['kind']
            or type(witness_stamp) not in (int, float) or not math.isfinite(witness_stamp)
            or not 0 <= captured_at - witness_stamp <= 3.
            or not any(row['frame_id'] == evidence.get('witness_frame_id')
                       and row['captured_at'] == witness_stamp and row['kind'] == 'strict'
                       for row in history)):
        return None
    return deepcopy(evidence)


def shared_egg_temporal_confirmed(record):
    """复验已存双源类别证据；记录写入次数不替代跟踪器的独立源帧数。"""
    if record.get('source', 'minimap') != 'minimap':
        return False
    center = record.get('screen_xy')
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        return False
    try:
        evidence = _shared_egg_identity(SimpleNamespace(
            tracking_evidence=record.get('shared_icon_tracking')), center,
            record.get('capture_timestamp'))
    except (TypeError, ValueError, KeyError, AttributeError):
        return False
    identity = [record.get('run_id'), record.get('route_id'), record.get('map_id'),
                evidence['track_id']] if evidence is not None else None
    return evidence is not None and record.get('shared_track_identity') == identity


def egg_category_confirmed(record):
    """共用类别资格；绑定和旧 unconfirmed 缓存均不能独立确认蛋。

    保留历史世界/模型确认、多次观测与当前策略 anchor 的资格；双源轨迹
    继续完整复验。坐标是否可显示仍由各坐标消费者独立核验。
    """
    return bool(record.get('world_confirmed') or record.get('model_temporal_confirmed')
                or shared_egg_temporal_confirmed(record)
                or record.get('observations', 0) >= 2 or _trusted_anchor(record))


def observe_egg_sightings(records, detections, frame, *, units_per_meter,
                         radius_m=DEFAULT_MINIMAP_RADIUS_M, pose=None, pose_error=0.,
                         pose_verified=False, timestamp=None, world=False, observed=None,
                         capture_timestamp=None, run_id=None, route_id=None, map_id=None):
    """Update the existing eggs list with shared safe projection; perform NO IO.

    Return newly created record dictionaries so the task can queue their first
    screenshot (``record['image']``) and notifications. Legacy eggs.json schema,
    IDs and evidence paths remain usable. ``world_estimate`` is CURRENT-frame
    only; use ``coordinate_anchor`` for a retained near-centre coordinate. Screen
    world markers prove kind/presence, never position, even with a measured pose.
    ``observed`` 可选列表仅追加本次真正更新的记录；默认返回值仍只含新记录。
    ``capture_timestamp`` 保留原始 perf_counter 时刻，不用消费时间覆盖。
    """
    if frame is None or not detections:
        return []
    units = float(units_per_meter)
    now = time.time() if timestamp is None else float(timestamp)
    if not math.isfinite(now):
        raise ValueError("观测时间戳无效")
    height, width = frame.shape[:2]
    scale = height / 1080
    map_center, pixel_radius = minimap_icon_geometry(width, height)
    source = "world_marker" if world else "minimap"
    if capture_timestamp is not None and (isinstance(capture_timestamp, bool)
            or not isinstance(capture_timestamp, (int, float)) or not math.isfinite(capture_timestamp)):
        raise ValueError("源帧时间戳无效")
    previous = [r for r in records if r.get("source", "minimap") == source
                and _egg_context_matches(r, run_id, route_id, map_id)]
    if any(now <= r.get("last_seen", -math.inf) or (
            capture_timestamp is not None and r.get("capture_timestamp") is not None
            and capture_timestamp <= r["capture_timestamp"]) for r in previous):
        return []
    claimed, new = set(), []
    for detection in detections:
        center = detection[0] if isinstance(detection, (tuple, list)) else getattr(detection, "center", None)
        if center is None or len(center) != 2 or not all(math.isfinite(float(v)) for v in center):
            continue
        center = tuple(map(float, center))
        if world:
            # Invalid offset is intentional: sanitise pose without ever projecting
            # a 3D screen marker through a minimap transform.
            projection = project_minimap_icon((math.nan, math.nan), pixel_radius=pixel_radius,
                radius_m=radius_m, units_per_meter=units, pose=pose, pose_error=pose_error,
                pose_verified=pose_verified)
            projection = replace(projection, coordinate_status="screen_marker_only", reason="world_marker_no_range")
            icon = {"center": center, "pixel_offset": None, "bearing_deg": None, "edge_clamped": False}
            fields = _projection_fields(projection, icon, scale_assumption=None, pose_verified=pose_verified)
        else:
            offset = (center[0] - map_center[0], center[1] - map_center[1])
            projection, fields = _minimap_evidence(center, offset, width=width, height=height,
                radius_m=radius_m, units=units, pose=pose, pose_error=pose_error,
                pose_verified=pose_verified, detector_edge=getattr(detection, "edge_clamped", False))
        fields.update(source=source, timestamp=now, capture_timestamp=capture_timestamp,
                      run_id=run_id, route_id=route_id, frame_size=[width, height], evidence_version=3)
        model_evidence = getattr(detection, 'model_evidence', None)
        if not world and isinstance(model_evidence, dict):
            from src.inference.contracts import json_value
            evidence = json_value(model_evidence)
            evidence_source = evidence.get('source') or {}
            temporal = evidence.get('temporal') or {}
            history = temporal.get('history') or []
            ids = {str(hit.get('frame_id')) for hit in history if isinstance(hit, dict)
                   and hit.get('frame_id') is not None}
            stamps = [hit.get('captured_at') for hit in history if isinstance(hit, dict)]
            expected_pose = list(pose) if pose is not None else None
            last_hit = history[-1] if history and isinstance(history[-1], dict) else {}
            valid_stamps = (len(stamps) == len(history) and len(stamps) >= 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in stamps)
                and len(set(stamps)) == len(stamps) and all(a < b for a, b in zip(stamps, stamps[1:])))
            if (evidence_source.get('captured_at') != capture_timestamp
                    or evidence_source.get('observation_time') != timestamp
                    or str(evidence_source.get('run_id')) != str(run_id)
                    or str(evidence_source.get('route_id')) != str(route_id)
                    or str(evidence_source.get('map_id')) != str(map_id)
                    or evidence_source.get('pose') != expected_pose
                    or evidence_source.get('pose_error') != pose_error
                    or evidence_source.get('pose_verified') is not bool(pose_verified)
                    or len(ids) < 2 or temporal.get('unique_frames', 0) < 2
                    or not valid_stamps or stamps[-1] != capture_timestamp
                    or stamps[-1]-stamps[0] > 3.
                    or last_hit.get('frame_id') != evidence_source.get('frame_id')
                    or last_hit.get('center') != list(center)):
                continue
            if evidence.get('method_version') == 'egg-trial-processor-v2':
                from src.perception.egg_structure import has_recent_model_shell
                if not has_recent_model_shell(evidence):
                    continue
            fields['recognition'] = evidence
            fields['model_temporal_confirmed'] = True
        if map_id is not None:
            fields["map_id"] = map_id
        compatible = [r for r in records if not _egg_sources_mixed(r)
                      and _egg_context_matches(r, run_id, route_id, map_id)]
        tracking = None if world else _shared_egg_identity(detection, center, capture_timestamp)
        if tracking is not None:
            identity = (run_id, route_id, map_id, tracking['track_id'])
            matched = next((record for record in compatible if record['id'] not in claimed
                and record.get('source') == source
                and tuple(record.get('shared_track_identity') or ()) == identity), None)
            fields['shared_icon_tracking'] = tracking
            fields['shared_track_identity'] = list(identity)
        else:
            matched = _match_sighting(compatible, source=source, icon=fields["icon"], projection=projection,
                now=now, units=units, scale=scale, claimed=claimed)
        if matched is not None and (now <= matched.get("last_seen", -math.inf)
                or (capture_timestamp is not None and matched.get("capture_timestamp") is not None
                    and capture_timestamp <= matched["capture_timestamp"])):
            # 相同源帧重试不能变成多帧确认，也不能倒退最近观测时间。
            claimed.add(matched["id"])
            continue
        if matched is None:
            identity = f"egg_{len(records) + 1:04d}"
            matched = {"id": identity, "classification": "egg", "detector_version": 2,
                "source": source, "first_seen": now, "observations": 0,
                "image": f"egg_evidence/{identity}.jpg", "first_screen_xy": list(center),
                "first_icon": deepcopy(fields["icon"]), "image_timestamp": now,
                "first_observation": deepcopy(fields)}
            records.append(matched)
            new.append(matched)
        _update_evidence(matched, projection, fields, now)
        matched.update(screen_key=[round(center[0] / 8.), round(center[1] / 8.), source],
            screen_xy=list(center), pose_error=projection.pose_error,
            world_estimate=projection.position,
            world_estimate_uncertainty_units=projection.uncertainty_units,
            detection_persistence_limit_m=ICON_PERSISTENCE_M)

        # 维护小地图奇波蛋的方位射线历史并执行多方位几何交会解算
        if not world and fields["icon"].get("bearing_deg") is not None:
            track = matched.setdefault("bearing_track", [])
            track.append({
                "t": now, "source": source, "capture_timestamp": capture_timestamp,
                "run_id": run_id, "route_id": route_id,
                "bearing_deg": fields["icon"]["bearing_deg"],
                "player_pose": projection.player_pose,
                "player_pose_verified": bool(projection.player_pose is not None and pose_verified),
                "player_pose_uncertainty_units": projection.pose_error,
                "apparent_m": projection.apparent_distance_m or 50.0,
                "edge_clamped": projection.edge_clamped,
            })
            if len(track) > 48:
                matched["bearing_track"] = track[:24] + track[-24:]

            # 首要原则：45m 内绝对权威 coordinate_anchor
            # 次要原则：未进 45m 的贴边蛋，通过多方位射线交会解算推测坐标
            if not matched.get("coordinate_anchor"):
                from src.map.bearing_fix import estimate_egg_triangulation
                fix = estimate_egg_triangulation(matched["bearing_track"], units)
                if fix.get("status") == "fixed" and fix.get("position"):
                    matched["triangulated_position"] = {**fix, "timestamp": now, "source": source}
                    matched["coordinate_status"] = "bearing_triangulated"
                else:
                    matched.pop("triangulated_position", None)
        elif world:
            matched["world_confirmed"] = True
            matched["world_marker_seen_at"] = max(now, matched.get("world_marker_seen_at", now))
        matched["unconfirmed"] = not egg_category_confirmed(matched)
        if observed is not None:
            observed.append(matched)
        claimed.add(matched["id"])
    return new


def _prepare_minimap_evidence(frame, center, *, width, height, scale):
    """生成 1080p 等效 220×220 纯净小地图、32×32 无损训练切片与局部几何元数据。"""
    (cx, cy), _ = minimap_icon_geometry(width, height)
    radius = 110.0 * scale
    x0 = max(0, int(round(cx - radius)))
    y0 = max(0, int(round(cy - radius)))
    x1 = min(int(width), int(round(cx + radius)))
    y1 = min(int(height), int(round(cy + radius)))
    raw_roi = frame[y0:y1, x0:x1, :3]
    raw_h, raw_w = raw_roi.shape[:2]
    target_size = 220
    if raw_h > 0 and raw_w > 0 and (raw_h != target_size or raw_w != target_size):
        interp = cv2.INTER_AREA if (raw_w > target_size or raw_h > target_size) else cv2.INTER_LINEAR
        minimap = cv2.resize(raw_roi, (target_size, target_size), interpolation=interp)
    else:
        minimap = raw_roi.copy()
    saved_h, saved_w = minimap.shape[:2]
    local_x = (float(center[0]) - x0) * (saved_w / max(1, raw_w))
    local_y = (float(center[1]) - y0) * (saved_h / max(1, raw_h))

    # 与 icon_cnn4.crop_icon_patch 完全一致的 32×32 裁切与缩放，直接用于离线复现和训练
    half = max(6.0, 16.0 * scale)
    px0 = int(round(float(center[0]) - half))
    py0 = int(round(float(center[1]) - half))
    px1 = int(round(float(center[0]) + half))
    py1 = int(round(float(center[1]) + half))
    pad_l, pad_t = max(0, -px0), max(0, -py0)
    pad_r, pad_b = max(0, px1 - int(width)), max(0, py1 - int(height))
    crop = frame[max(0, py0):min(int(height), py1), max(0, px0):min(int(width), px1), :3]
    patch32 = None
    if crop.size > 0:
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        patch32 = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)

    geometry = {
        "frame_size": [int(width), int(height)],
        "scale_to_1080": round(float(scale), 4),
        "crop_origin_xy": [int(x0), int(y0)],
        "crop_raw_size": [int(raw_w), int(raw_h)],
        "saved_size": [int(saved_w), int(saved_h)],
        "icon_local_xy": [round(local_x, 2), round(local_y, 2)],
        "icon_box_local": [round(local_x - 16.0, 2), round(local_y - 16.0, 2), 32.0, 32.0],
    }
    return minimap, patch32, geometry


class SpecialKiboSightings:
    def __init__(self, directory, *, map_id, units_per_meter=3.2768, candidates=(),
                 radius_m=DEFAULT_MINIMAP_RADIUS_M):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "sightings.json"
        if self.path.exists():
            raise FileExistsError("请使用新的会话目录；已有发现记录是原始证据，不能覆盖")
        self.map_id = map_id
        self.units = float(units_per_meter)
        self.radius_m = float(radius_m)
        if not all(math.isfinite(v) and v > 0 for v in (self.units, self.radius_m)):
            raise ValueError("每米世界单位或小地图半径无效")
        self.candidates = [(str(p.point_id), tuple(p.position)) for p in candidates]
        self.records = []
        self.last_seen = {}
        self.write_error = None
        self._pending_evidence = {}
        self.flush()

    def flush(self):
        """Persist first-identity screenshots and JSON after owned keys release.

        One frame per new identity is kept in memory, never one per observation.
        A later/better coordinate anchor does not overwrite the first raw image.
        """
        for identity, (patch32, minimap) in list(self._pending_evidence.items()):
            try:
                if not write_image(self.directory / f"{identity}_minimap.jpg", minimap):
                    raise OSError("特殊图标证据截图写入失败")
                if patch32 is not None:
                    write_image(self.directory / f"{identity}_patch32.png", patch32)
            except (OSError, cv2.error) as exc:
                self.write_error = str(exc)
                return False
            del self._pending_evidence[identity]
        data = {"schema": 1, "map_id": self.map_id, "verified_creatures": False,
                "note": "Only <=45m unclamped icons with a usable measured pose have coordinates. "
                        "Edge/sensed observations have no range; retained anchors own their capture metadata.",
                "units_per_meter": self.units, "sightings": self.records,
                "coordinate_policy_version": ICON_COORDINATE_POLICY_VERSION,
                "trusted_radius_m": ICON_TRUSTED_RADIUS_M, "minimap_radius_m": self.radius_m,
                "display_hysteresis_m": {"appear_approx": ICON_DISCOVER_M, "disappear_approx": ICON_PERSISTENCE_M}}
        temporary = self.path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        except OSError as exc:
            self.write_error = str(exc)
            return False  # self.records still owns the complete pending JSON
        # Windows readers can briefly hold the target without delete sharing.
        # Keep records/.tmp and retry next flush rather than killing a patrol.
        for attempt in range(6):
            try:
                temporary.replace(self.path)
                self.write_error = None
                return True
            except PermissionError:
                if attempt == 5:
                    self.write_error = f"replace held by another reader: {self.path.name}"
                    return False
                time.sleep(.05 * (2 ** attempt))
            except OSError as exc:
                self.write_error = str(exc)
                return False

    def observe(self, detections, frame, *, pose=None, pose_error=0., pose_verified=False,
                timestamp=None, world_visible=False, confirmed=False, persist=True):
        if not world_visible or not detections or frame is None:
            return []
        now = time.time() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            raise ValueError("观测时间戳无效")
        height, width = frame.shape[:2]
        scale = height / 1080
        claimed, new = set(), []
        for detection in detections:
            projection, fields = _minimap_evidence(detection.center, detection.pixel_offset,
                width=width, height=height, radius_m=self.radius_m, units=self.units,
                pose=pose, pose_error=pose_error, pose_verified=pose_verified,
                detector_edge=detection.edge_clamped, raw_icon=asdict(detection))
            candidate_ids = []
            if projection.coordinate_eligible:
                for point_id, position in self.candidates:
                    d = math.dist(position, projection.position)
                    if d <= max(projection.uncertainty_units, 12.0 * self.units):
                        candidate_ids.append({"point_id": point_id, "position": list(position), "distance_units": round(d, 2)})
                candidate_ids.sort(key=lambda c: c.get("distance_units", 0.0))
            elif projection.pose_usable and fields["icon"].get("bearing_deg") is not None:
                origin = projection.player_pose
                bearing = fields["icon"]["bearing_deg"]
                for point_id, position in self.candidates:
                    dx = position[0] - origin[0]
                    dy = position[1] - origin[1]
                    dist_units = math.hypot(dx, dy)
                    dist_m = dist_units / self.units
                    # 距离落在探测滞回区间 [15m, 195m]，且与视线方位角夹角在 22 度以内
                    if 15.0 <= dist_m <= (ICON_PERSISTENCE_M + 15.0):
                        azimuth = math.degrees(math.atan2(dx, dy)) % 360
                        diff_angle = abs((azimuth - bearing + 180) % 360 - 180)
                        if diff_angle <= 22.0:
                            candidate_ids.append({
                                "point_id": point_id,
                                "position": list(position),
                                "bearing_error_deg": round(diff_angle, 1),
                                "distance_m": round(dist_m, 1),
                            })
                candidate_ids.sort(key=lambda c: (c.get("bearing_error_deg", 999.0), c.get("distance_m", 999.0)))

            # 只有可用位姿才能用刷新点目录作排除证据；缺位置不等于目录里没有目标。
            if self.candidates and projection.pose_usable and not candidate_ids:
                continue

            tracking_data = getattr(detection, 'tracking_evidence', {})
            capture = tracking_data.get('captured_at') if isinstance(tracking_data, dict) else None
            tracking = _shared_egg_identity(detection, detection.center, capture, label='special')
            context = tracking.get('tracking_context') if tracking is not None else None
            if (tracking is not None and isinstance(context, list) and len(context) >= 4
                    and context[1] == str(self.map_id)):
                identity = [context[:4], tracking['track_id']]
                matched = next((record for record in self.records if record['id'] not in claimed
                    and record.get('shared_track_identity') == identity), None)
                if matched is None:
                    # 共享像素跟踪器在贴边旋转断链换 ID 时，必须回落到世界方位线/坐标聚类，绝不重复新建第二只奇波。
                    matched = _match_sighting(self.records, source="minimap", icon=fields["icon"],
                        projection=projection, now=now, units=self.units, scale=scale, claimed=claimed)
                fields.update(shared_icon_tracking=tracking, shared_track_identity=identity)
            else:
                matched = _match_sighting(self.records, source="minimap", icon=fields["icon"],
                    projection=projection, now=now, units=self.units, scale=scale, claimed=claimed)
            if matched is None:
                identity = f"icon_{len(self.records) + 1:04d}"
                minimap_img, patch32_img, minimap_geo = _prepare_minimap_evidence(
                    frame, detection.center, width=width, height=height, scale=scale)
                self._pending_evidence[identity] = (patch32_img, minimap_img)
                images_map = {"minimap": f"{identity}_minimap.jpg"}
                if patch32_img is not None:
                    images_map["patch32"] = f"{identity}_patch32.png"
                matched = {"id": identity, "first_seen": now, "observations": 0,
                    "classification": "special_kibo_candidate", "detector_version": 2,
                    "source": "minimap", "first_icon": deepcopy(fields["icon"]), "image_timestamp": now,
                    "suspected": not bool(confirmed),
                    "minimap_geometry": minimap_geo,
                    "images": images_map}
                self.records.append(matched)
                new.append(identity)
            anchor_pos = candidate_ids[0]["position"] if (projection.coordinate_eligible and candidate_ids) else None
            _update_evidence(matched, projection, fields, now, anchor_position=anchor_pos)
            cand_status = "near_center_unverified" if (projection.coordinate_eligible and candidate_ids) else ("bearing_matched" if candidate_ids else "sensed_only")
            matched.update(estimated_world=projection.position,
                estimated_world_uncertainty_units=projection.uncertainty_units,
                candidate_spawns=candidate_ids, candidate_status=cand_status,
                angular_uncertainty_deg=22, detection_persistence_limit_m=ICON_PERSISTENCE_M,
                creature_confirmed=False)
            if confirmed:
                # A world marker confirms kind/presence only, never coordinates.
                matched["suspected"] = False
                matched["world_marker_confirmed_at"] = now
            elif (matched.get("classification") == "special_kibo_candidate"
                  and matched.get("observations", 0) >= 2
                  and float((matched.get("icon") or {}).get("confidence") or 0.0) >= 0.90):
                # 高置信度 CNN 连续多次明确命中时，直接转为已确认（单帧/低分边缘候选仍保留疑似）
                matched["suspected"] = False
            self.last_seen[matched["id"]] = now
            claimed.add(matched["id"])
        if persist:
            self.flush()
        return new
