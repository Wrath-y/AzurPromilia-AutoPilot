"""小地图方位线 → 交会估位 + 吸附到固定奇波刷新点。

贴边图标只给方位、不给距离；同一只特殊奇波在多帧、不同玩家位置下的方位线会交于
它的真实位置。特殊奇波只刷在固定的奇波刷新点上，所以最终答案是“哪个刷新点”，
交会坐标只是中间量。这里的结果是**估计**，不进入 45m 坐标锚门禁、不冒充
``coordinate_anchor``：调用方只把它作为附加证据写进记录。

固定 boss 点位（``src/map/boss_sites.py``）不是特殊奇波候选，但作为**竞争者**参与匹配：
boss 图标若漏过了识别阶段的屏蔽，结果是 ``boss`` 或 ``ambiguous``，不会被吸到 boss
旁边的普通刷新点上。

约定与 sightings 一致：方位 0° = 北（世界 +y），90° = 东（世界 +x），
方向向量 (sin b, cos b)。位姿与刷新点坐标为世界单位；内部统一换算成米。
"""
from __future__ import annotations

import math

import numpy as np

from src.map.boss_sites import BOSS_MAX_RANGE_M, site_points, spawns_without_bosses
from src.map.tracker import ICON_MAX_POSE_ERROR_M, ICON_PERSISTENCE_M

#: 单帧方位噪声（图标量化、贴边抖动、呼吸光晕）。
BEARING_SIGMA_DEG = 2.5
#: 位姿误差下限：已验证位姿也不是零误差。
POSE_SIGMA_FLOOR_M = 3.
#: 刷新点坐标与奇波实际站位的偏差（会小范围走动）。
SPAWN_WANDER_M = 6.
#: 图上半径不超过该值且未贴边：图上距离可当测距用（距 45m 门禁留 5m 余量）。
RANGE_TRUSTED_M = 40.
#: 贴边/超出可信半径时，真实距离至少这么远（贴边阈值约 47.3m，留余量）。
EDGE_MIN_RANGE_M = 40.
#: 小地图显示滞回约 180m 消失：更远的刷新点不可能是它。
MAX_RANGE_M = ICON_PERSISTENCE_M + 15.
#: 交会需要的最小方位张角与最大估计误差。
MIN_SPREAD_DEG = 8.
FIX_MAX_UNCERTAINTY_M = 25.
#: 吸附：每条线 χ² 封顶（单条坏位姿不一票否决），平均 χ² 上限，唯一性差距。
LINE_CHI2_CAP = 16.
SNAP_MEAN_CHI2 = 4.
SNAP_UNIQUE_MARGIN = 6.
#: 相邻帧位姿相差不到该值就合并成一条线：同一位姿的误差是相关的，不能重复计权。
MERGE_ORIGIN_M = 3.



def _finite(*values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in values)


def _angle(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def _circular_mean(bearings):
    r = np.radians(bearings)
    return float(math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean())) % 360.)


def bearing_lines(history, units_per_meter):
    """``bearing_track`` → 米制方位线。只用已验证、误差 <=10m 的位姿；
    同一位置连续几帧合并成一条（它们共享同一个位姿误差）。"""
    units = float(units_per_meter)
    groups = []
    for entry in history or []:
        if not isinstance(entry, dict) or entry.get("player_pose_verified") is not True:
            continue
        pose, bearing = entry.get("player_pose"), entry.get("bearing_deg")
        error = entry.get("player_pose_uncertainty_units")
        if not (isinstance(pose, (list, tuple)) and len(pose) == 2 and _finite(*pose, bearing, error)):
            continue
        if error < 0 or error / units > ICON_MAX_POSE_ERROR_M:
            continue
        apparent = entry.get("apparent_m")
        trusted = (entry.get("edge_clamped") is False and _finite(apparent)
                   and 0 <= apparent <= RANGE_TRUSTED_M)
        line = {"origin": (pose[0] / units, pose[1] / units), "bearing": float(bearing) % 360.,
                "pose_m": max(POSE_SIGMA_FLOOR_M, error / units),
                "range_m": float(apparent) if trusted else None, "t": entry.get("t")}
        last = groups[-1][-1] if groups else None
        if (last is not None and math.dist(last["origin"], line["origin"]) <= MERGE_ORIGIN_M
                and (last["range_m"] is None) == (line["range_m"] is None)
                and _angle(last["bearing"], line["bearing"]) <= 3 * BEARING_SIGMA_DEG):
            groups[-1].append(line)
        else:
            groups.append([line])
    lines = []
    for group in groups:
        ranges = [g["range_m"] for g in group if g["range_m"] is not None]
        lines.append({"origin": tuple(np.mean([g["origin"] for g in group], 0).tolist()),
                      "bearing": _circular_mean([g["bearing"] for g in group]),
                      "pose_m": float(np.mean([g["pose_m"] for g in group])),
                      "range_m": float(np.mean(ranges)) if ranges else None,
                      "frames": len(group), "t": group[0]["t"]})
    return lines


def _geometry(lines):
    b = np.radians([line["bearing"] for line in lines])
    direction = np.stack([np.sin(b), np.cos(b)], 1)
    normal = np.stack([np.cos(b), -np.sin(b)], 1)
    origin = np.array([line["origin"] for line in lines], float)
    pose = np.array([line["pose_m"] for line in lines], float)
    return direction, normal, origin, pose


def _spread(lines):
    # 直线夹角按 180° 取：两侧对看同一条线（方位差 180°）也是退化几何。
    bearings = [line["bearing"] for line in lines]
    return max((min(d, 180. - d) for i, x in enumerate(bearings) for y in bearings[i + 1:]
                for d in (_angle(x, y),)), default=0.)


def _baseline(lines):
    origins = [line["origin"] for line in lines]
    return max((math.dist(a, b) for i, a in enumerate(origins) for b in origins[i + 1:]), default=0.)


def _line_sigma(along, pose):
    return np.sqrt((np.maximum(along, 1.) * math.radians(BEARING_SIGMA_DEG)) ** 2 + pose ** 2)


def triangulate(lines):
    """加权最小二乘交会（只用方位）。返回 dict：status / position_m / uncertainty_m / chi2。"""
    if len(lines) < 2:
        return {"status": "single_bearing"}
    spread = _spread(lines)
    if spread < MIN_SPREAD_DEG:
        return {"status": "insufficient_spread", "spread_deg": round(spread, 1)}
    direction, normal, origin, pose = _geometry(lines)
    along = np.full(len(lines), 60.)
    for _ in range(3):  # 误差随距离变大：用上一轮的距离重算权重
        w = 1. / _line_sigma(along, pose) ** 2
        a = np.einsum("i,ij,ik->jk", w, normal, normal)
        rhs = np.einsum("i,ij,i->j", w, normal, np.einsum("ij,ij->i", normal, origin))
        if np.linalg.cond(a) > 1e6:
            return {"status": "insufficient_spread", "spread_deg": round(spread, 1)}
        point = np.linalg.solve(a, rhs)
        along = np.einsum("ij,ij->i", point - origin, direction)
    residual = np.einsum("ij,ij->i", point - origin, normal)
    w = 1. / _line_sigma(along, pose) ** 2
    chi2 = float((w * residual ** 2).sum())
    covariance = np.linalg.inv(np.einsum("i,ij,ik->jk", w, normal, normal))
    uncertainty = float(2. * math.sqrt(max(np.linalg.eigvalsh(covariance).max(), 0.)))
    result = {"position_m": [round(float(point[0]), 2), round(float(point[1]), 2)],
              "uncertainty_m": round(uncertainty, 1), "chi2": round(chi2, 2),
              "spread_deg": round(spread, 1)}
    if (along <= 0).any():
        status = "behind_observer"
    elif (along > MAX_RANGE_M).any():
        status = "beyond_display_range"
    elif chi2 > LINE_CHI2_CAP + 3. * (len(lines) - 2):
        status = "inconsistent_bearings"
    elif uncertainty > FIX_MAX_UNCERTAINTY_M:
        status = "insufficient_geometry"
    else:
        status = "fixed"
    result["status"] = status
    return result


def _candidates(spawns, bosses, units):
    """刷新点按位置合并（同一坐标常挂多个物种）+ 每个 boss 的本体与宝箱两个点。"""
    merged = {}
    for point_id, position in spawns or []:
        if not (isinstance(position, (list, tuple)) and len(position) == 2 and _finite(*position)):
            continue
        key = (round(float(position[0]), 1), round(float(position[1]), 1))
        merged.setdefault(key, []).append(str(point_id))
    items = [{"kind": "spawn", "point_ids": ids, "position": list(key), "max_range": MAX_RANGE_M}
             for key, ids in merged.items()]
    for site, boss, chest in site_points(bosses or (), units):
        for part, position in (("boss", boss), ("chest", chest)):
            items.append({"kind": "boss", "name": site["name"], "boss_kind": site["kind"], "part": part,
                          "site": [site["x"], site["y"]], "position": [round(position[0], 1), round(position[1], 1)],
                          "max_range": BOSS_MAX_RANGE_M})
    points = np.array([item["position"] for item in items], float).reshape(-1, 2) / float(units)
    return items, points


def match_spawns(lines, spawns, units_per_meter, *, bosses=()):
    """给每个刷新点（和 boss 竞争者）算所有方位线的 χ²（方位 + 可信测距 + 距离上下限）。按总 χ² 升序。"""
    items, points = _candidates(spawns, bosses, units_per_meter)
    if not lines or not len(points):
        return []
    direction, normal, origin, pose = _geometry(lines)
    rel = points[:, None, :] - origin[None, :, :]                       # spawn × line × 2
    along = np.einsum("slk,lk->sl", rel, direction)
    perp = np.einsum("slk,lk->sl", rel, normal)
    sigma2 = _line_sigma(along, pose[None, :]) ** 2 + SPAWN_WANDER_M ** 2
    chi2 = perp ** 2 / sigma2
    ranges = np.array([line["range_m"] if line["range_m"] is not None else np.nan for line in lines])
    trusted = np.isfinite(ranges)
    distance = np.hypot(rel[..., 0], rel[..., 1])
    range_sigma2 = pose[None, :] ** 2 + SPAWN_WANDER_M ** 2 + (.1 * np.nan_to_num(ranges))[None, :] ** 2
    chi2 = chi2 + np.where(trusted[None, :],
                           (distance - np.nan_to_num(ranges)[None, :]) ** 2 / range_sigma2, 0.)
    short = np.where(trusted[None, :], 0., np.maximum(EDGE_MIN_RANGE_M - distance, 0.))
    chi2 = chi2 + short ** 2 / (pose[None, :] ** 2 + SPAWN_WANDER_M ** 2)
    max_range = np.array([item["max_range"] for item in items], float)[:, None]
    chi2 = np.where((along <= 0) | (distance > max_range), LINE_CHI2_CAP, np.minimum(chi2, LINE_CHI2_CAP))
    total = chi2.sum(1)
    order = np.argsort(total, kind="stable")
    out = []
    for i in order:
        item = {k: v for k, v in items[i].items() if k != "max_range"}
        item.update(chi2=round(float(total[i]), 2), mean_chi2=round(float(total[i] / len(lines)), 2),
                    max_line_chi2=round(float(chi2[i].max()), 2),
                    distance_m=[round(float(distance[i].min()), 1), round(float(distance[i].max()), 1)])
        out.append(item)
    return out


def estimate_bearing_fix(history, spawns, units_per_meter, *, bosses=()):
    """多帧方位线 → {fix, snap}；可直接 JSON 落盘（无 NaN）。

    ``bosses``：``boss_sites()`` 的结果。与 boss 同坐标的刷新点条目先去掉（那是 boss 本身）；
    boss 本体和它正北的奖励宝箱点作为竞争者参与匹配。

    snap.status：``unique``（最优是普通刷新点，总 χ² 比第二名低 >= 6，且平均 χ² <= 4）、
    ``boss``（最优是 boss 点位；``near_spawns`` 记下差距内的普通刷新点）、
    ``ambiguous``（分不开；``near_boss`` 记下差距内的 boss）、
    ``none``（没有可行点）、``no_lines``。
    单条方位线也能 ``unique``：只要射线 40..195m 段上只有一个刷新点、且没有 boss 与它竞争。
    """
    units = float(units_per_meter)
    lines = bearing_lines(history, units)
    out = {"version": 2, "lines": len(lines), "frames": sum(line["frames"] for line in lines),
           "spread_deg": round(_spread(lines), 1), "baseline_m": round(_baseline(lines), 1),
           "note": "Bearing-line estimate snapped to fixed spawn sites; not a 45m coordinate anchor."}
    if not lines:
        out["fix"] = {"status": "no_lines"}
        out["snap"] = {"status": "no_lines"}
        return out
    fix = triangulate(lines)
    if "position_m" in fix:
        fix["position"] = [round(fix["position_m"][0] * units, 2), round(fix["position_m"][1] * units, 2)]
        fix["uncertainty_units"] = round(fix["uncertainty_m"] * units, 2)
    out["fix"] = fix
    ranked = match_spawns(lines, spawns_without_bosses(spawns, bosses, units), units, bosses=bosses)
    feasible = [c for c in ranked if c["mean_chi2"] <= SNAP_MEAN_CHI2]
    if not feasible:
        snap = {"status": "none"}
    elif feasible[0]["kind"] == "boss":
        snap = {"status": "boss", "best": feasible[0]}
        # boss 旁边的普通刷新点同样说得通（总 χ² 差 < 6）：分不清，调用方按“疑似”处理。
        near = [c for c in feasible[1:] if c["kind"] == "spawn"
                and c["chi2"] - feasible[0]["chi2"] < SNAP_UNIQUE_MARGIN]
        if near:
            snap["near_spawns"] = near[:3]
    else:
        rivals = [c for c in feasible[1:] if c["chi2"] - feasible[0]["chi2"] < SNAP_UNIQUE_MARGIN]
        snap = {"status": "ambiguous" if rivals else "unique", "best": feasible[0]}
        near_boss = next((c for c in rivals if c["kind"] == "boss"), None)
        if near_boss is not None:
            snap["near_boss"] = near_boss
    snap["alternatives"] = feasible[1:4]
    out["snap"] = snap
    return out


def estimate_egg_triangulation(history, units_per_meter: float = 3.2768) -> dict:
    """专为奇波蛋设计的纯几何多方位射线交会（无已知刷新点约束）。"""
    units = float(units_per_meter)
    lines = bearing_lines(history, units)
    out = {
        "lines": len(lines),
        "frames": sum(line["frames"] for line in lines) if lines else 0,
        "spread_deg": round(_spread(lines), 1) if lines else 0.0,
        "baseline_m": round(_baseline(lines), 1) if lines else 0.0,
        "status": "insufficient_lines",
        "position": None,
        "uncertainty_units": None,
        "uncertainty_m": None,
        "chi2": None,
    }
    if len(lines) < 2:
        return out

    fix = triangulate(lines)
    out["status"] = fix.get("status", "failed")
    if fix.get("status") == "fixed" and "position_m" in fix:
        pos_m = fix["position_m"]
        out["position"] = [round(pos_m[0] * units, 2), round(pos_m[1] * units, 2)]
        out["uncertainty_m"] = fix.get("uncertainty_m")
        out["uncertainty_units"] = round(fix["uncertainty_m"] * units, 2) if fix.get("uncertainty_m") else None
        out["chi2"] = fix.get("chi2")
    return out
