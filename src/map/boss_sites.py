"""固定 boss 点位黑名单：这些坐标上的小地图图标一律不当特殊奇波。

来源：
- 小 boss（黄龙框，不可 TP）：用户 2026-11-01 提供的坐标；名字取刷新点目录同坐标的条目。
- 可 TP 的 boss（红/蓝龙框）：地图 JSON 的 ``bosses``（felis 4 个、sprout_valley 5 个）。

boss 图标上方可能还挂着击杀奖励宝箱（小地图上约 34px，≈24m，正北），所以屏蔽区是
boss 点到它正北 26m 的一段“胶囊”，不是一个圆。屏蔽在识别阶段做（按当帧位姿把图标
投到世界坐标/方位线上比对）；吸附阶段 boss 点作为竞争者参与匹配，防止一个被屏蔽的
boss 图标被吸到它旁边的普通刷新点上。

boss 旁边若有普通刷新点也落在屏蔽区里（如夜猫鸮 13.7m 外的点），分不清是 boss 还是
真特殊奇波：这类不丢弃，记为 ``boss_suspect``（疑似），在地图上标“疑似”，不弹通知。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

STATIC_ICON_KINDS = ("collection", "kiboPuzzle", "exploreChallenge")
_STATIC_SITE_CACHE: dict[str, list[dict]] = {}


def _load_static_icon_sites(map_id: str, world_map=None) -> list[dict]:
    mid = str(map_id)
    candidates = []
    wdir = getattr(world_map, "directory", None)
    if wdir:
        candidates.append(Path(wdir) / "official_tables" / "exploration_points.json")
    candidates.append(Path(__file__).resolve().parents[3] / "data" / "assets" / "map" / "official_tables" / "exploration_points.json")
    for p in candidates:
        if not p.is_file():
            continue
        cache_key = f"{p}:{mid}"
        if cache_key in _STATIC_SITE_CACHE:
            return _STATIC_SITE_CACHE[cache_key]
        try:
            doc = json.loads(p.read_text(encoding="utf-8")).get("maps", {}).get(mid, {})
            out = []
            for kind in STATIC_ICON_KINDS:
                for it in doc.get(kind, ()):
                    mx, my = it.get("map_x"), it.get("map_y")
                    if mx is None or my is None:
                        continue
                    out.append({"name": str(it.get("name") or it.get("label") or kind), "x": float(mx), "y": float(my), "kind": kind})
            _STATIC_SITE_CACHE[cache_key] = out
            return out
        except Exception:
            return []
    return []

#: 公测（CN-PC-3217420）普通小 boss 坐标（黄点，不可 TP）；大/中可 TP boss 在地图 JSON 的 bosses 中。
MINOR_BOSSES = {
    "felis": (
        ("蓝羽西格尼", -1901.8, -954.3), ("蓝晶刺", -299.7, -2444.8), ("羊面悍狼", 193.8, 873.4),
        ("猎燃狂鲨", -971.9, 2868.9), ("利牙虎", 956.6, 2133.5), ("森境鹿", -2991.6, -2622.3),
        ("暗夜守望者", -2420.0, 2336.8), ("环影猴", -3141.1, -395.1),
    ),
    "sprout_valley": (
        ("菜鸡", -1030.5, -2722.8), ("黄羽阿尔比", -2545.4, -870.6), ("音霸蛙", 1617.5, -1668.7),
        ("晶晶萤", 751.4, -2223.9), ("雷雷云", -1988.6, 776.1), ("菇噜噜", -1219.1, 2450.1),
        ("炎晶甲", 2368.7, -380.5), ("钻山蜥", 1155.9, -373.2), ("星鳐", -393.9, 3370.0),
        ("火岩卫", 1613.9, 1474.7),
    ),
}

#: 奖励宝箱相对 boss 的偏移：小地图上正上方约 34px（≈24m），取 26m。
CHEST_NORTH_M = 26.
#: 识别阶段屏蔽半径：BLOCK_BASE_M + 位姿误差 + 图上距离的 10%（比例尺误差）。
BLOCK_BASE_M = 12.
#: 位姿误差超过该值不做识别阶段屏蔽（投影太不准，屏蔽会误伤）。
BLOCK_MAX_POSE_ERROR_M = 15.
#: 贴边图标：真实距离至少这么远；boss 图标可能比特殊奇波显示得更远，上限放宽。
EDGE_MIN_RANGE_M = 40.
BOSS_MAX_RANGE_M = 400.
#: 刷新点目录里与 boss 同坐标（3m 内）的条目就是 boss 本身，不作特殊奇波候选。
SAME_SITE_M = 3.
#: 奇波在刷新点附近游走的幅度（与 bearing_fix.SPAWN_WANDER_M 一致）。
SPAWN_WANDER_M = 6.
#: 贴边图标对应普通刷新点的最远距离（与 bearing_fix.MAX_RANGE_M 一致：图标持续显示 180m + 15m）。
SPAWN_MAX_RANGE_M = 195.


def boss_sites(map_id, world_map=None):
    """[{name, x, y, kind}]；kind = minor（不可 TP）/ teleport（可 TP）及静态地图图标（collection/kiboPuzzle/exploreChallenge）。"""
    sites = [{"name": name, "x": float(x), "y": float(y), "kind": "minor"}
             for name, x, y in MINOR_BOSSES.get(str(map_id), ())]
    for boss in getattr(world_map, "bosses", None) or ():
        x, y = float(boss["x"]), float(boss["y"])
        if not any(math.dist((x, y), (s["x"], s["y"])) < 1. for s in sites):
            sites.append({"name": str(boss.get("name", "")), "x": x, "y": y, "kind": "teleport"})
    for st in _load_static_icon_sites(map_id, world_map):
        if not any(math.dist((st["x"], st["y"]), (s["x"], s["y"])) < 1. for s in sites):
            sites.append(st)
    return sites


def site_points(sites, units_per_meter):
    """每个 boss 的屏蔽胶囊端点：boss 本身 + 正北宝箱位置；静态探索图标不加正北宝箱偏移。"""
    north = CHEST_NORTH_M * float(units_per_meter)
    return [
        (s, (s["x"], s["y"]), (s["x"], s["y"] + (0.0 if s.get("kind") in STATIC_ICON_KINDS else north)))
        for s in sites
    ]


def spawns_without_bosses(spawns, sites, units_per_meter):
    """去掉与 boss 同坐标的刷新点条目（boss 本身），其余原样保留。"""
    limit = SAME_SITE_M * float(units_per_meter)
    real_bosses = [s for s in (sites or ()) if s.get("kind") not in STATIC_ICON_KINDS]
    return [(pid, pos) for pid, pos in spawns or ()
            if not any(math.dist(pos, (s["x"], s["y"])) <= limit for s in real_bosses)]


def _segment_distance(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    length2 = ax * ax + ay * ay
    t = 0. if length2 == 0 else max(0., min(1., ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / length2))
    return math.dist(p, (a[0] + t * ax, a[1] + t * ay))


def _angle(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def _spawn_hits(spawns, units, *, point=None, limit_m=0., origin=None, bearing=None, error_m=0.):
    """屏蔽区里同样说得通的普通刷新点：[{point_ids, position}]（同坐标合并）。

    未贴边：刷新点离投影点 <= ``limit_m`` + 游走幅度。
    贴边：刷新点在 40..195m、方位夹角在与 boss 相同算法的误差锥内。
    """
    merged = {}
    for point_id, position in spawns or ():
        try:
            pos = (float(position[0]), float(position[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if not all(math.isfinite(v) for v in pos):
            continue
        if point is not None:
            ok = math.dist(pos, point) / units <= limit_m + SPAWN_WANDER_M
        else:
            dx, dy = pos[0] - origin[0], pos[1] - origin[1]
            range_m = math.hypot(dx, dy) / units
            gate = max(6., math.degrees(math.atan2(BLOCK_BASE_M + error_m + SPAWN_WANDER_M, max(range_m, 1.))))
            ok = (EDGE_MIN_RANGE_M <= range_m <= SPAWN_MAX_RANGE_M
                  and _angle(bearing, math.degrees(math.atan2(dx, dy)) % 360.) <= gate)
        if ok:
            merged.setdefault((round(pos[0], 1), round(pos[1], 1)), []).append(str(point_id))
    return [{"point_ids": ids, "position": list(key)} for key, ids in merged.items()]


def boss_rejection(pixel_offset, *, edge_clamped, pixel_radius, radius_m, units_per_meter,
                   pose, pose_error, sites, spawns=None):
    """当帧图标是否落在已知 boss 点位上。返回 {name, kind, site, how, ...} 或 None。

    ``pose`` 可以是未验证的估计，但误差（世界单位）必须有限且 <=15m，否则不屏蔽。
    未贴边：按图上偏移投到世界坐标，离 boss→宝箱胶囊 <= 12m+位姿误差+10%图上距离 即屏蔽。
    贴边：只有方位，方位线指向 40..400m 内某个 boss/宝箱点、夹角在误差锥内即屏蔽。

    ``spawns``（已去掉 boss 本身的普通刷新点 ``[(id, pos)]``）给出时，结果多一个
    ``spawns`` 字段：屏蔽区里同样说得通的普通刷新点。非空表示“可能是 boss 旁边的真奇波”，
    调用方应当作疑似保留，而不是直接丢掉。
    """
    units = float(units_per_meter)
    if not sites or pose is None or pose_error is None:
        return None
    try:
        origin = (float(pose[0]), float(pose[1]))
        error_m = float(pose_error) / units
        ox, oy = float(pixel_offset[0]), float(pixel_offset[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in (*origin, error_m, ox, oy)):
        return None
    if error_m < 0 or error_m > BLOCK_MAX_POSE_ERROR_M:
        return None
    meters_per_px = float(radius_m) / float(pixel_radius)
    apparent_m = math.hypot(ox, oy) * meters_per_px
    bearing = math.degrees(math.atan2(ox, -oy)) % 360.
    for site, boss, chest in site_points(sites, units):
        if not edge_clamped:
            point = (origin[0] + ox * meters_per_px * units, origin[1] - oy * meters_per_px * units)
            distance_m = _segment_distance(point, boss, chest) / units
            limit_m = BLOCK_BASE_M + error_m + .1 * apparent_m
            if distance_m <= limit_m:
                hit = {"name": site["name"], "kind": site["kind"], "site": [site["x"], site["y"]],
                       "how": "projected", "distance_m": round(distance_m, 1),
                       "limit_m": round(limit_m, 1)}
                if spawns is not None:
                    hit["spawns"] = _spawn_hits(spawns, units, point=point, limit_m=limit_m)
                return hit
            continue
        for target in (boss, ((boss[0] + chest[0]) / 2, (boss[1] + chest[1]) / 2), chest):
            dx, dy = target[0] - origin[0], target[1] - origin[1]
            range_m = math.hypot(dx, dy) / units
            if not EDGE_MIN_RANGE_M <= range_m <= BOSS_MAX_RANGE_M:
                continue
            gate = max(6., math.degrees(math.atan2(BLOCK_BASE_M + error_m, range_m)))
            error_deg = _angle(bearing, math.degrees(math.atan2(dx, dy)) % 360.)
            if error_deg <= gate:
                hit = {"name": site["name"], "kind": site["kind"], "site": [site["x"], site["y"]],
                       "how": "edge_bearing", "range_m": round(range_m, 1),
                       "bearing_error_deg": round(error_deg, 1), "gate_deg": round(gate, 1)}
                if spawns is not None:
                    hit["spawns"] = _spawn_hits(spawns, units, origin=origin, bearing=bearing,
                                                error_m=error_m)
                return hit
    return None


def egg_boss_verdict(pixel_offset, *, edge_clamped, pixel_radius, radius_m, units_per_meter,
                     pose, pose_error, pose_verified, sites, shell_evidence=False):
    """蛋没有完整点表；仅可靠近中心投影贴合Boss/宝箱点且无蛋壳反证时排除。

    未验证位姿、贴边方位和胶囊内的宽泛邻近只记疑似；不能把普通奇波刷新点当蛋白名单。
    """
    hit = boss_rejection(pixel_offset, edge_clamped=edge_clamped, pixel_radius=pixel_radius,
        radius_m=radius_m, units_per_meter=units_per_meter, pose=pose, pose_error=pose_error,
        sites=sites)
    if hit is None:
        return None
    from src.map.tracker import project_minimap_icon
    projection = project_minimap_icon(pixel_offset, pixel_radius=pixel_radius, radius_m=radius_m,
        units_per_meter=units_per_meter, pose=pose, pose_error=pose_error,
        pose_verified=pose_verified, edge_clamped=edge_clamped)
    verdict = {**hit, 'policy': 'egg-fixed-boss-v1', 'status': 'suspect',
               'reason': 'position_unverified_or_bearing_only'}
    if not projection.coordinate_eligible:
        return verdict
    units = float(units_per_meter)
    boss = tuple(hit['site'])
    chest = (boss[0], boss[1] + CHEST_NORTH_M*units)
    distance = min(math.dist(projection.position, boss), math.dist(projection.position, chest))/units
    gate = SAME_SITE_M + float(projection.pose_error)/units
    verdict.update(point_distance_m=round(distance, 3), point_gate_m=round(gate, 3))
    if shell_evidence:
        verdict['reason'] = 'egg_shell_conflicts_with_boss_site'
    elif distance <= gate:
        verdict.update(status='excluded', reason='verified_known_boss_point')
    else:
        verdict['reason'] = 'near_boss_but_not_same_point'
    return verdict


def near_boss_site(position, sites, units_per_meter, *, uncertainty_units=0., spawns=None):
    """世界坐标（如 45m 坐标锚）是否落在某个 boss→宝箱胶囊内；返回 site dict 或 None。

    ``spawns`` 给出时同 ``boss_rejection``：多一个 ``spawns`` 字段列出同样说得通的普通刷新点。
    """
    units = float(units_per_meter)
    try:
        point = (float(position[0]), float(position[1]))
        extra = min(max(float(uncertainty_units or 0.) / units, 0.), BLOCK_MAX_POSE_ERROR_M)
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in (*point, extra)):
        return None
    for site, boss, chest in site_points(sites, units):
        distance_m = _segment_distance(point, boss, chest) / units
        if distance_m <= BLOCK_BASE_M + extra:
            hit = {"name": site["name"], "kind": site["kind"], "site": [site["x"], site["y"]],
                   "how": "coordinate_anchor", "distance_m": round(distance_m, 1)}
            if spawns is not None:
                hit["spawns"] = _spawn_hits(spawns, units, point=point, limit_m=BLOCK_BASE_M + extra)
            return hit
    return None
