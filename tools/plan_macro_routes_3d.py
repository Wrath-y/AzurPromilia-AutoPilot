"""3D highland-clustered, non-overlapping & tail-absorbed macro route planner for v74-3."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(r"D:\Code\Project-SPECIALkibo\APAP-Release-exe-release-i1jegz56\out\gemini-recorded-follow-v74-3\ready")
CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data"
OUT_DIR = Path(r"D:\Code\Project-SPECIALkibo\APAP-Release-exe-release-i1jegz56\out")
sys.path.insert(0, str(CODE_DIR))

from src.map.elevation import load_elevation_field, sample_elevation  # noqa: E402

SWEEP_RADIUS_M = 42.0
SWEEP_VERT_M = 24.0
TARGET_BUDGET_M = 420.0
HIGHLAND_BUDGET_M = 480.0
ABSORB_MAX_M = 520.0
MERGE_MAX_M = 490.0
MAX_WAYPOINTS = 12
CRUISE_MPS = 9.5
CLIMB_MPS = 7.69
DROP_MPS = 24.0


def z_at(field: dict | None, x: float, y: float, fallback: float = 150.0) -> float:
    v = sample_elevation(field, x, y)
    return float(v) if v is not None else fallback


def profile_segment(
    x1: float, y1: float, z1: float,
    x2: float, y2: float, z2: float,
    field: dict | None, px_per_m: float,
) -> tuple[float, float, float, float, float]:
    """Return (d_xy_m, cum_climb_m, cum_drop_m, ridge_m, eff_cost_m)."""
    d_xy = math.hypot(x2 - x1, y2 - y1) / px_per_m
    if d_xy < 1e-3:
        dz = z2 - z1
        climb = max(0.0, dz)
        drop = max(0.0, -dz)
        return 0.0, climb, drop, 0.0, climb * 2.2 + drop * 0.2
    steps = max(2, int(d_xy / 18.0) + 1)
    zs = []
    for i in range(steps + 1):
        t = i / steps
        if i == 0:
            zs.append(z1)
        elif i == steps:
            zs.append(z2)
        else:
            zs.append(z_at(field, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, z1 + (z2 - z1) * t))
    cum_climb = 0.0
    cum_drop = 0.0
    for i in range(len(zs) - 1):
        dz = zs[i + 1] - zs[i]
        if dz > 0:
            cum_climb += dz
        else:
            cum_drop += -dz
    ridge = max(0.0, max(zs) - max(z1, z2))
    eff_cost = d_xy + cum_climb * 2.2 + ridge * 2.8 + cum_drop * 0.2
    return d_xy, cum_climb, cum_drop, ridge, eff_cost


def point_seg_dist_3d(
    px: float, py: float, pz: float,
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    px_per_m: float,
) -> tuple[float, float]:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    seg_len2 = vx * vx + vy * vy
    t = 0.0 if seg_len2 < 1e-9 else max(0.0, min(1.0, (wx * vx + wy * wy) / seg_len2))
    cx, cy = ax + t * vx, ay + t * vy
    cz = az + t * (bz - az)
    return math.hypot(px - cx, py - cy) / px_per_m, abs(pz - cz)


def path_dist_m(start: tuple[float, float, float], wps: list[tuple[float, float, float]], px_per_m: float) -> float:
    total = 0.0
    px, py = start[0], start[1]
    for wx, wy, _ in wps:
        total += math.hypot(wx - px, wy - py) / px_per_m
        px, py = wx, wy
    return total


def two_opt_open(start: tuple[float, float, float], wps: list[tuple[float, float, float]], px_per_m: float) -> list[tuple[float, float, float]]:
    """Open-path 2-opt anchored at start (TP landing)."""
    if len(wps) <= 2:
        return list(wps)
    pts = [start, *wps]
    improved = True
    while improved:
        improved = False
        n = len(pts)
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = pts[i - 1], pts[i]
                c = pts[j]
                d = pts[j + 1] if j + 1 < n else None
                old_d = math.hypot(b[0] - a[0], b[1] - a[1]) + (math.hypot(d[0] - c[0], d[1] - c[1]) if d else 0.0)
                new_d = math.hypot(c[0] - a[0], c[1] - a[1]) + (math.hypot(d[0] - b[0], d[1] - b[1]) if d else 0.0)
                if new_d + 1e-3 < old_d:
                    pts[i : j + 1] = reversed(pts[i : j + 1])
                    improved = True
    return pts[1:]


def covered_by_path(
    start: tuple[float, float, float],
    wps: list[tuple[float, float, float]],
    target_indices: list[int],
    targets: list[dict],
    px_per_m: float,
) -> set[int]:
    cov = set()
    pts = [start, *wps]
    for idx in target_indices:
        tg = targets[idx]
        for k in range(len(pts) - 1):
            hd, vd = point_seg_dist_3d(
                tg["x"], tg["y"], tg["z"],
                pts[k][0], pts[k][1], pts[k][2],
                pts[k + 1][0], pts[k + 1][1], pts[k + 1][2],
                px_per_m,
            )
            if hd <= SWEEP_RADIUS_M and vd <= SWEEP_VERT_M:
                cov.add(idx)
                break
    return cov


def prune_waypoints(
    start: tuple[float, float, float],
    wps: list[tuple[float, float, float]],
    required_targets: list[int],
    targets: list[dict],
    px_per_m: float,
) -> list[tuple[float, float, float]]:
    """Remove redundant waypoints that don't lose any required target coverage."""
    cur = list(wps)
    req = set(required_targets)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        for i in range(len(cur)):
            cand = cur[:i] + cur[i + 1 :]
            if req.issubset(covered_by_path(start, cand, required_targets, targets, px_per_m)):
                cur = cand
                changed = True
                break
    return cur


def route_overlap_ratio(
    start: tuple[float, float, float],
    wps_a: list[tuple[float, float, float]],
    wps_b: list[tuple[float, float, float]],
    px_per_m: float,
    corridor_m: float = 65.0,
) -> float:
    """Fraction of wps_a waypoints that lie within corridor_m of path B."""
    if not wps_a or not wps_b:
        return 0.0
    pts_b = [start, *wps_b]
    near = 0
    for ax, ay, az in wps_a:
        best = 1e9
        for k in range(len(pts_b) - 1):
            hd, _ = point_seg_dist_3d(ax, ay, az, pts_b[k][0], pts_b[k][1], pts_b[k][2], pts_b[k + 1][0], pts_b[k + 1][1], pts_b[k + 1][2], px_per_m)
            if hd < best:
                best = hd
        if best <= corridor_m:
            near += 1
    return near / len(wps_a)


def plan_map(mid: str, tp_doc: dict, egg_doc: dict) -> dict:
    m_tp = tp_doc["maps"][mid]
    px_per_m = float(m_tp["px_per_meter_x"])
    field = load_elevation_field(DATA_DIR, mid)

    tps = []
    for t in m_tp["teleports"]:
        if t.get("cross_map"):
            continue
        lx, ly = float(t["landing_map_x"]), float(t["landing_map_y"])
        lz = z_at(field, lx, ly, float(t.get("landing_world_y_alt") or 150.0))
        tps.append({
            "name": t["name"],
            "icon_xy": [round(float(t["icon_map_x"]), 2), round(float(t["icon_map_y"]), 2)],
            "landing_xy": [round(lx, 2), round(ly, 2)],
            "landing_z": round(lz, 1),
            "heading_deg": round((90.0 - float(t["landing_rot_raw"][1]) / 100.0) % 360.0, 1) if t.get("landing_rot_raw") else 0.0,
        })
    # Also include teleport-able Bosses with their exact official landing coordinates from map_scale_and_tp.json
    for b in m_tp.get("boss_teleports", []):
        lx, ly = float(b["landing_map_x"]), float(b["landing_map_y"])
        lz = z_at(field, lx, ly, float(b.get("landing_world_y_alt") or 150.0))
        tps.append({
            "name": f"Boss·{b['name']}",
            "icon_xy": [round(float(b["icon_map_x"]), 2), round(float(b["icon_map_y"]), 2)],
            "landing_xy": [round(lx, 2), round(ly, 2)],
            "landing_z": round(lz, 1),
            "heading_deg": round((90.0 - float(b["landing_rot_raw"][1]) / 100.0) % 360.0, 1) if b.get("landing_rot_raw") else 0.0,
        })

    targets = []
    kibo_path = DATA_DIR / "assets" / "map" / f"patrol_points_{mid}.json"
    kibo_data = json.loads(kibo_path.read_text(encoding="utf-8"))
    for p in kibo_data.get("points", []):
        x, y = float(p["x"]), float(p["y"])
        targets.append({"x": x, "y": y, "z": z_at(field, x, y), "kind": "kibo", "name": p.get("title", "")})

    e_map = egg_doc["maps"][mid]
    for item in e_map.get("fixed_kibo_eggs", []):
        x, y = float(item["map_x"]), float(item["map_y"])
        targets.append({"x": x, "y": y, "z": z_at(field, x, y, float(item.get("world_y_alt") or 150.0)), "kind": "egg", "name": item.get("name", "固定奇波蛋")})
    for item in e_map.get("wild_egg_nests", []):
        x, y = float(item["map_x"]), float(item["map_y"])
        targets.append({"x": x, "y": y, "z": z_at(field, x, y, float(item.get("world_y_alt") or 150.0)), "kind": "egg", "name": "野外奇波蛋巢"})

    total_kibos = sum(1 for t in targets if t["kind"] == "kibo")
    total_eggs = sum(1 for t in targets if t["kind"] == "egg")

    # Strict nearest-TP assignment (only allow higher TP within 1.25x 2D dist if 3D cost is >=15% lower)
    tp_buckets: dict[int, list[int]] = {i: [] for i in range(len(tps))}
    alt_tp_switches = 0
    for idx, tg in enumerate(targets):
        d2_list = [math.hypot(tg["x"] - tp["landing_xy"][0], tg["y"] - tp["landing_xy"][1]) / px_per_m for tp in tps]
        best_2d = min(range(len(tps)), key=lambda i: d2_list[i])
        _, _, _, _, cost_2d = profile_segment(
            tps[best_2d]["landing_xy"][0], tps[best_2d]["landing_xy"][1], tps[best_2d]["landing_z"],
            tg["x"], tg["y"], tg["z"], field, px_per_m,
        )
        chosen = best_2d
        best_cost = cost_2d
        for i, tp in enumerate(tps):
            if i == best_2d or d2_list[i] > d2_list[best_2d] * 1.25:
                continue
            _, _, _, _, c3 = profile_segment(
                tp["landing_xy"][0], tp["landing_xy"][1], tp["landing_z"],
                tg["x"], tg["y"], tg["z"], field, px_per_m,
            )
            if c3 < best_cost and c3 < cost_2d * 0.85:
                best_cost = c3
                chosen = i
        if chosen != best_2d:
            alt_tp_switches += 1
        tp_buckets[chosen].append(idx)

    prefix = "sp" if mid == "sprout_valley" else "fe"
    all_raw_routes: list[dict] = []  # {tp_idx, is_highland, wps, start}
    global_covered = [False] * len(targets)

    # Phase 1: Angular-corridor sweep per TP (highlands first, then lowland wedges)
    for tp_idx, tp in enumerate(tps):
        bucket = tp_buckets[tp_idx]
        if not bucket:
            continue
        lx, ly, lz = tp["landing_xy"][0], tp["landing_xy"][1], tp["landing_z"]
        start = (lx, ly, lz)
        highland_threshold = lz + 18.0
        tp_routes: list[dict] = []

        while True:
            uncovered = [i for i in bucket if not global_covered[i]]
            if not uncovered:
                break
            uncovered_high = [i for i in uncovered if targets[i]["z"] >= highland_threshold]
            is_highland_trip = len(uncovered_high) > 0

            if is_highland_trip:
                # Pick highest-density highland cluster entry
                def high_seed(ti: int) -> float:
                    tg = targets[ti]
                    d_xy = math.hypot(tg["x"] - lx, tg["y"] - ly) / px_per_m
                    nbrs = sum(
                        1 for uj in uncovered_high
                        if math.hypot(targets[uj]["x"] - tg["x"], targets[uj]["y"] - tg["y"]) / px_per_m <= 120.0
                        and abs(targets[uj]["z"] - tg["z"]) <= 18.0
                    )
                    return d_xy / (1.0 + 0.25 * min(nbrs, 14))
                seed = min(uncovered_high, key=high_seed)
                budget_m = HIGHLAND_BUDGET_M
            else:
                # Pick angularly extreme/outer cluster seed to sweep wedges cleanly without leaving scraps
                def wedge_seed(ti: int) -> float:
                    tg = targets[ti]
                    d_xy, _, _, _, eff = profile_segment(lx, ly, lz, tg["x"], tg["y"], tg["z"], field, px_per_m)
                    nbrs = sum(
                        1 for uj in uncovered
                        if math.hypot(targets[uj]["x"] - tg["x"], targets[uj]["y"] - tg["y"]) / px_per_m <= 85.0
                        and abs(targets[uj]["z"] - tg["z"]) <= 22.0
                    )
                    return eff / (1.0 + 0.28 * min(nbrs, 12))
                seed = min(uncovered, key=wedge_seed)
                budget_m = TARGET_BUDGET_M

            seed_angle = math.atan2(targets[seed]["y"] - ly, targets[seed]["x"] - lx)
            cur_x, cur_y, cur_z = lx, ly, lz
            raw_wps: list[tuple[float, float, float]] = []
            seg_dist_m = 0.0

            def add_hop(nx: float, ny: float, nz: float):
                nonlocal cur_x, cur_y, cur_z, seg_dist_m
                seg_dist_m += math.hypot(nx - cur_x, ny - cur_y) / px_per_m
                for idx_t, tg in enumerate(targets):
                    if global_covered[idx_t]:
                        continue
                    hd, vd = point_seg_dist_3d(tg["x"], tg["y"], tg["z"], cur_x, cur_y, cur_z, nx, ny, nz, px_per_m)
                    if hd <= SWEEP_RADIUS_M and vd <= SWEEP_VERT_M:
                        global_covered[idx_t] = True
                raw_wps.append((nx, ny, nz))
                cur_x, cur_y, cur_z = nx, ny, nz

            add_hop(targets[seed]["x"], targets[seed]["y"], targets[seed]["z"])
            if seg_dist_m > 280.0:
                budget_m = max(budget_m, seg_dist_m + 200.0)

            while len(raw_wps) < MAX_WAYPOINTS:
                rem = [i for i in bucket if not global_covered[i]]
                if not rem:
                    break
                rem_same_high = [
                    i for i in rem
                    if is_highland_trip and targets[i]["z"] >= highland_threshold and abs(targets[i]["z"] - cur_z) <= 22.0
                ]
                cand_pool = rem_same_high if rem_same_high else rem
                best_cand = None
                best_score = 1e9
                for ti in cand_pool:
                    tg = targets[ti]
                    if not is_highland_trip and tg["z"] >= highland_threshold:
                        continue
                    d_xy, climb, _, _, eff = profile_segment(cur_x, cur_y, cur_z, tg["x"], tg["y"], tg["z"], field, px_per_m)
                    if seg_dist_m + d_xy > budget_m or d_xy > 220.0:
                        continue
                    # Strongly prefer staying in the same angular wedge from TP (avoids crossing other corridors)
                    ang = math.atan2(tg["y"] - ly, tg["x"] - lx)
                    da = abs((ang - seed_angle + math.pi) % (2 * math.pi) - math.pi)
                    wedge_pen = max(0.0, math.degrees(da) - 38.0) * 1.4
                    dz = tg["z"] - cur_z
                    alt_pen = max(0.0, dz - 10.0) * 2.8 + (22.0 if abs(dz) > 22.0 else 0.0)
                    gain = 0
                    for uj in rem:
                        hd, vd = point_seg_dist_3d(targets[uj]["x"], targets[uj]["y"], targets[uj]["z"], cur_x, cur_y, cur_z, tg["x"], tg["y"], tg["z"], px_per_m)
                        if hd <= SWEEP_RADIUS_M and vd <= SWEEP_VERT_M:
                            gain += 1
                    score = (eff + wedge_pen + alt_pen) / (1.0 + 0.42 * max(0, gain - 1))
                    if score < best_score:
                        best_score = score
                        best_cand = ti
                if best_cand is None and rem_same_high:
                    for ti in rem:
                        if ti in rem_same_high:
                            continue
                        tg = targets[ti]
                        if tg["z"] > cur_z + 6.0:
                            continue
                        d_xy, _, _, _, eff = profile_segment(cur_x, cur_y, cur_z, tg["x"], tg["y"], tg["z"], field, px_per_m)
                        if seg_dist_m + d_xy > budget_m or d_xy > 170.0:
                            continue
                        gain = sum(
                            1 for uj in rem
                            if point_seg_dist_3d(targets[uj]["x"], targets[uj]["y"], targets[uj]["z"], cur_x, cur_y, cur_z, tg["x"], tg["y"], tg["z"], px_per_m)[0] <= SWEEP_RADIUS_M
                            and point_seg_dist_3d(targets[uj]["x"], targets[uj]["y"], targets[uj]["z"], cur_x, cur_y, cur_z, tg["x"], tg["y"], tg["z"], px_per_m)[1] <= SWEEP_VERT_M
                        )
                        score = eff / (1.0 + 0.42 * max(0, gain - 1))
                        if score < best_score:
                            best_score = score
                            best_cand = ti
                if best_cand is None:
                    break
                add_hop(targets[best_cand]["x"], targets[best_cand]["y"], targets[best_cand]["z"])

            raw_wps = two_opt_open(start, raw_wps, px_per_m)
            tp_routes.append({"tp_idx": tp_idx, "is_highland": is_highland_trip, "start": start, "wps": raw_wps})

        # Phase 2: Same-TP Pair Merging (eliminate overlapping corridors & distant-island duplicates)
        merged_any = True
        while merged_any and len(tp_routes) > 1:
            merged_any = False
            best_pair = None
            best_saving = 0.0
            best_wps = None
            for i in range(len(tp_routes)):
                for j in range(i + 1, len(tp_routes)):
                    ra, rb = tp_routes[i], tp_routes[j]
                    # Don't force a lowland route to merge with a highland route unless both are highland or very close in z
                    if ra["is_highland"] != rb["is_highland"]:
                        za = max(w[2] for w in ra["wps"])
                        zb = max(w[2] for w in rb["wps"])
                        if abs(za - zb) > 18.0:
                            continue
                    da = path_dist_m(start, ra["wps"], px_per_m)
                    db = path_dist_m(start, rb["wps"], px_per_m)
                    ov = max(route_overlap_ratio(start, ra["wps"], rb["wps"], px_per_m, 75.0),
                             route_overlap_ratio(start, rb["wps"], ra["wps"], px_per_m, 75.0))
                    cand_wps = two_opt_open(start, ra["wps"] + rb["wps"], px_per_m)
                    dm = path_dist_m(start, cand_wps, px_per_m)
                    saving = (da + db) - dm
                    # Allow merging if:
                    # 1) Combined route fits cleanly <= MERGE_MAX_M and saves >= 60m (or has corridor overlap >= 0.25)
                    # 2) OR distant outer routes (da+db > 900m) where merging saves >= 25% total distance and stays <= max(da,db)+240m
                    ok_short = dm <= MERGE_MAX_M and (saving >= 55.0 or (ov >= 0.25 and saving >= 20.0))
                    ok_far = (da + db) > 850.0 and dm <= max(da, db) + 260.0 and dm <= (da + db) * 0.78
                    if (ok_short or ok_far) and saving > best_saving:
                        best_saving = saving
                        best_pair = (i, j)
                        best_wps = cand_wps
            if best_pair is not None and best_wps is not None:
                i, j = best_pair
                tp_routes[i]["wps"] = best_wps
                tp_routes[i]["is_highland"] = tp_routes[i]["is_highland"] or tp_routes[j]["is_highland"]
                tp_routes.pop(j)
                merged_any = True

        # Phase 3: Crumbs / Tail-Route Absorption (absorb tiny/redundant routes into existing routes)
        # Recompute unique coverage per route inside this TP bucket
        absorbed = True
        while absorbed and len(tp_routes) > 1:
            absorbed = False
            # Compute coverage sets
            cov_sets = [covered_by_path(start, r["wps"], bucket, targets, px_per_m) for r in tp_routes]
            # Order candidate routes to eliminate by fewest unique targets
            order = []
            for idx_r in range(len(tp_routes)):
                others_cov = set().union(*(cov_sets[k] for k in range(len(tp_routes)) if k != idx_r))
                unique_pts = cov_sets[idx_r] - others_cov
                order.append((len(unique_pts), idx_r, unique_pts))
            order.sort(key=lambda x: x[0])

            for n_uniq, idx_r, unique_pts in order:
                if n_uniq == 0:
                    # 100% redundant route! Delete immediately.
                    tp_routes.pop(idx_r)
                    absorbed = True
                    break
                if n_uniq > 5:
                    continue
                r_dist = path_dist_m(start, tp_routes[idx_r]["wps"], px_per_m)
                # Try absorbing all unique_pts into other routes of this TP
                plan_adds: dict[int, list[tuple[float, float, float]]] = {}
                total_detour = 0.0
                ok = True
                for ti in unique_pts:
                    tg = targets[ti]
                    best_k = None
                    best_detour = 1e9
                    for k, rk in enumerate(tp_routes):
                        if k == idx_r:
                            continue
                        if not rk["is_highland"] and tg["z"] >= highland_threshold:
                            continue
                        cur_wps = rk["wps"] + plan_adds.get(k, [])
                        base_d = path_dist_m(start, cur_wps, px_per_m)
                        new_wps = two_opt_open(start, cur_wps + [(tg["x"], tg["y"], tg["z"])], px_per_m)
                        new_d = path_dist_m(start, new_wps, px_per_m)
                        detour = new_d - base_d
                        cap = max(ABSORB_MAX_M, base_d + 160.0) if base_d > 420.0 else ABSORB_MAX_M
                        if new_d <= cap and detour < best_detour:
                            best_detour = detour
                            best_k = k
                    if best_k is None:
                        ok = False
                        break
                    plan_adds.setdefault(best_k, []).append((tg["x"], tg["y"], tg["z"]))
                    total_detour += best_detour
                if ok and total_detour < r_dist * 0.78:
                    for k, adds in plan_adds.items():
                        tp_routes[k]["wps"] = two_opt_open(start, tp_routes[k]["wps"] + adds, px_per_m)
                    tp_routes.pop(idx_r)
                    absorbed = True
                    break

        # Phase 4: Prune redundant waypoints per route while preserving 100% bucket coverage
        for idx_r, r in enumerate(tp_routes):
            others_cov = set().union(
                *(covered_by_path(start, tp_routes[k]["wps"], bucket, targets, px_per_m) for k in range(len(tp_routes)) if k != idx_r)
            ) if len(tp_routes) > 1 else set()
            must_cover = list(covered_by_path(start, r["wps"], bucket, targets, px_per_m) - others_cov)
            if must_cover:
                r["wps"] = prune_waypoints(start, r["wps"], must_cover, targets, px_per_m)
                r["wps"] = two_opt_open(start, r["wps"], px_per_m)

        all_raw_routes.extend(tp_routes)

    # Phase 5: 100%-coverage safety pass (splice any target uncovered after 2-opt/merge into cheapest route)
    all_indices = list(range(len(targets)))
    while True:
        cov_all = set()
        for r in all_raw_routes:
            cov_all |= covered_by_path(r["start"], r["wps"], all_indices, targets, px_per_m)
        missing = [i for i in all_indices if i not in cov_all]
        if not missing:
            break
        ti = missing[0]
        tg = targets[ti]
        pt = (tg["x"], tg["y"], tg["z"])
        best_r_idx = None
        best_pos = None
        best_delta = 1e9
        for r_idx, r in enumerate(all_raw_routes):
            start = r["start"]
            wps = r["wps"]
            base_d = path_dist_m(start, wps, px_per_m)
            for pos in range(len(wps) + 1):
                cand = wps[:pos] + [pt] + wps[pos:]
                delta = path_dist_m(start, cand, px_per_m) - base_d
                # Slight penalty if inserting into a very long route
                score = delta + (40.0 if base_d + delta > 560.0 else 0.0)
                if score < best_delta:
                    best_delta = score
                    best_r_idx = r_idx
                    best_pos = pos
        if best_r_idx is not None and best_pos is not None and best_delta < 180.0:
            r = all_raw_routes[best_r_idx]
            r["wps"] = r["wps"][:best_pos] + [pt] + r["wps"][best_pos:]
        else:
            # Genuinely isolated target: attach from nearest TP/Boss
            best_tp = min(range(len(tps)), key=lambda i: math.hypot(tg["x"] - tps[i]["landing_xy"][0], tg["y"] - tps[i]["landing_xy"][1]))
            tp = tps[best_tp]
            all_raw_routes.append({
                "tp_idx": best_tp,
                "is_highland": tg["z"] >= tp["landing_z"] + 18.0,
                "start": (tp["landing_xy"][0], tp["landing_xy"][1], tp["landing_z"]),
                "wps": [pt],
            })

    # Final pass: compute exact non-duplicated coverage counts & 3D stats
    final_covered = [False] * len(targets)
    routes = []
    tp_seg_counter: dict[int, int] = {}
    for r in all_raw_routes:
        tp = tps[r["tp_idx"]]
        start = r["start"]
        wps = r["wps"]
        pts = [start, *wps]
        seg_dist = 0.0
        seg_climb = 0.0
        seg_drop = 0.0
        for k in range(len(pts) - 1):
            d_xy, climb, drop, _, _ = profile_segment(
                pts[k][0], pts[k][1], pts[k][2],
                pts[k + 1][0], pts[k + 1][1], pts[k + 1][2],
                field, px_per_m,
            )
            seg_dist += d_xy
            seg_climb += climb
            seg_drop += drop
        cov_k = 0
        cov_e = 0
        for idx_t, tg in enumerate(targets):
            if final_covered[idx_t]:
                continue
            for k in range(len(pts) - 1):
                hd, vd = point_seg_dist_3d(
                    tg["x"], tg["y"], tg["z"],
                    pts[k][0], pts[k][1], pts[k][2],
                    pts[k + 1][0], pts[k + 1][1], pts[k + 1][2],
                    px_per_m,
                )
                if hd <= SWEEP_RADIUS_M and vd <= SWEEP_VERT_M:
                    final_covered[idx_t] = True
                    if tg["kind"] == "kibo":
                        cov_k += 1
                    else:
                        cov_e += 1
                    break
        if cov_k + cov_e == 0:
            # Skip any route that became 100% covered by earlier neighboring TP routes!
            continue
        tp_seg_counter[r["tp_idx"]] = tp_seg_counter.get(r["tp_idx"], 0) + 1
        seg_num = tp_seg_counter[r["tp_idx"]]
        all_zs = [start[2], *[w[2] for w in wps]]
        est_sec = round(seg_dist / CRUISE_MPS + seg_climb / CLIMB_MPS + seg_drop / DROP_MPS + 3.0, 1)
        routes.append({
            "id": f"{prefix}-m{len(routes)+1:02d}",
            "name": f"{tp['name']}-{'高地' if r['is_highland'] else '短段'}{seg_num}",
            "tp_name": tp["name"],
            "tp_icon_xy": tp["icon_xy"],
            "tp_landing_xy": tp["landing_xy"],
            "tp_alt_m": start[2],
            "tp_heading_deg": tp["heading_deg"],
            "is_highland": r["is_highland"],
            "distance_m": round(seg_dist, 1),
            "climb_m": round(seg_climb, 1),
            "drop_m": round(seg_drop, 1),
            "min_alt_m": round(min(all_zs), 1),
            "max_alt_m": round(max(all_zs), 1),
            "est_seconds": est_sec,
            "waypoints": [{"x": round(w[0], 1), "y": round(w[1], 1), "z": round(w[2], 1)} for w in wps],
            "kibos_covered": cov_k,
            "eggs_covered": cov_e,
            "total_covered": cov_k + cov_e,
        })

    # Verify 100% coverage; if any target missed after pruning/merging, print warning
    missed = [i for i, ok in enumerate(final_covered) if not ok]
    if missed:
        print(f"WARNING {mid}: {len(missed)} targets missed!")

    dists = sorted(r["distance_m"] for r in routes)
    avg_d = sum(dists) / max(1, len(dists))
    p90_d = dists[int(len(dists) * 0.9)] if dists else 0.0
    max_d = dists[-1] if dists else 0.0
    total_min = sum(r["est_seconds"] for r in routes) / 60.0
    covered_kibos = sum(r["kibos_covered"] for r in routes)
    covered_eggs = sum(r["eggs_covered"] for r in routes)
    highland_cnt = sum(1 for r in routes if r["is_highland"])
    return {
        "name": m_tp["name"],
        "total_kibos": total_kibos,
        "total_eggs": total_eggs,
        "covered_kibos": covered_kibos,
        "covered_eggs": covered_eggs,
        "alt_tp_switches": alt_tp_switches,
        "highland_routes": highland_cnt,
        "route_count": len(routes),
        "avg_dist_m": round(avg_d, 1),
        "p90_dist_m": round(p90_d, 1),
        "max_dist_m": round(max_d, 1),
        "total_est_min": round(total_min, 1),
        "routes": routes,
    }


def main():
    base = DATA_DIR / "assets" / "map" / "official_tables"
    tp_doc = json.loads((base / "map_scale_and_tp.json").read_text(encoding="utf-8"))
    egg_doc = json.loads((base / "kibo_eggs.json").read_text(encoding="utf-8"))

    plan = {
        "config": {
            "sweep_radius_m": SWEEP_RADIUS_M,
            "sweep_vert_m": SWEEP_VERT_M,
            "target_budget_m": TARGET_BUDGET_M,
            "highland_budget_m": HIGHLAND_BUDGET_M,
            "max_waypoints": MAX_WAYPOINTS,
            "elevation_aware": True,
            "highland_clustered": True,
            "strict_tp_assignment": True,
            "corridor_dedup_merged": True,
        },
        "maps": {},
    }
    for mid in ("sprout_valley", "felis"):
        plan["maps"][mid] = plan_map(mid, tp_doc, egg_doc)

    out_json = json.dumps(plan, ensure_ascii=False, indent=2)
    (base / "macro_plan_kibo_eggs.json").write_text(out_json, encoding="utf-8")
    (OUT_DIR / "v74-3_奇波与蛋短段录制规划.json").write_text(out_json, encoding="utf-8")

    lines = [
        "# AzurPromilia-AutoPilot (v74-3) 奇波与奇波蛋 3D 短段录制任务表（去重合并优化版）",
        "",
        "规划标准：**严格就近最优 TP 归属 + 高地打包一趟清完 + 同走廊重叠合并 + 零散补漏吸收**（垂直扫掠容差 `±24 m`，水平扫掠半径 `42 m`，100% 覆盖全部奇波与奇波蛋）。",
        "",
    ]
    for mid in ("sprout_valley", "felis"):
        m = plan["maps"][mid]
        routes = m["routes"]
        by_val = sorted(routes, key=lambda r: r["total_covered"], reverse=True)
        core_ids = set()
        acc = 0
        target_80 = (m["total_kibos"] + m["total_eggs"]) * 0.8
        for r in by_val:
            if acc >= target_80:
                break
            core_ids.add(r["id"])
            acc += r["total_covered"]
        lines.extend([
            f"## {m['name']}（{mid}）",
            f"- 总目标：{m['covered_kibos']}/{m['total_kibos']} 奇波 + {m['covered_eggs']}/{m['total_eggs']} 奇波蛋（高地打包段：{m['highland_routes']} 段）",
            f"- 规划总段数：**{m['route_count']} 段**（优先录制核心 **{len(core_ids)} 段** 即可覆盖 80%+ 目标）",
            f"- 距离分布：均值 `{m['avg_dist_m']} m` · P90 `{m['p90_dist_m']} m` · 最长 `{m['max_dist_m']} m` · 全扫预计 `{m['total_est_min']} 分钟`",
            "",
            "| 编号 | 起点传送点 | 起点地平面高度 | 距离(m) | 爬升/下降(m) | 预计耗时 | 航点数 | 奇波/蛋 | 优先级 | 备注 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ])
        for r in routes:
            prio = "★核心(先录)" if r["id"] in core_ids else "补漏"
            if r["distance_m"] > 520:
                note = "⚠️长段"
            elif r["is_highland"]:
                note = "⛰高地打包一趟清"
            elif r["drop_m"] > r["climb_m"] + 15:
                note = "↓顺坡滑翔"
            else:
                note = "平飞适用"
            lines.append(
                f"| `{r['id']}` | {r['tp_name']} | {r['tp_alt_m']:.0f}m | {r['distance_m']:.1f} | +{r['climb_m']:.0f}/-{r['drop_m']:.0f} | ~{r['est_seconds']:.1f}s | {len(r['waypoints'])} | {r['kibos_covered']}/{r['eggs_covered']} | {prio} | {note} |"
            )
        lines.append("")

    (OUT_DIR / "v74-3_奇波与蛋短段录制任务表.md").write_text("\n".join(lines), encoding="utf-8")

    for mid in ("sprout_valley", "felis"):
        m = plan["maps"][mid]
        by_tp = {}
        for r in m["routes"]:
            by_tp.setdefault(r["tp_name"], []).append(r)
        print(
            f"{mid}: routes={m['route_count']} (highland={m['highland_routes']}) "
            f"cov={m['covered_kibos']}/{m['total_kibos']}k {m['covered_eggs']}/{m['total_eggs']}e "
            f"avg_d={m['avg_dist_m']}m p90={m['p90_dist_m']}m max={m['max_dist_m']}m total_min={m['total_est_min']}m"
        )
        for tp_name, rs in sorted(by_tp.items(), key=lambda kv: -len(kv[1]))[:4]:
            print(f"  {tp_name}: {len(rs)} routes -> {[(r['kibos_covered'], r['eggs_covered'], r['distance_m']) for r in rs]}")


if __name__ == "__main__":
    main()
