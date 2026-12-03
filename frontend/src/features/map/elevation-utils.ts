import type { ElevationField, Route, TerrainHeightmap, Waypoint } from '@/lib/types'
import { upgradeRouteActions } from '@/lib/route-departure'

// 2026-12-02 真机 380 帧 Unity 世界枢轴实测标定参数（与后端 terrain_altitude.py 完全统一）
export const TAKEOFF_BASE_AGL = 4.03
export const STOP_ASCEND_MPS = 8.74
export const STOP_ASCEND_DEADBAND_S = 0.34
export const STOP_DESCEND_MPS = 8.72
export const STOP_DESCEND_DEADBAND_S = 0.36
export const SMOOTH_ASCEND_MPS = 6.21
export const SMOOTH_ASCEND_DEADBAND_S = 0.28
export const SMOOTH_ASCEND_HORIZ_MPS = 7.64
export const SMOOTH_DESCEND_MPS = 6.06
export const SMOOTH_DESCEND_DEADBAND_S = 0.19
export const SMOOTH_DESCEND_HORIZ_MPS = 6.70

// 兼容旧引用常量
export const DEFAULT_CLIMB_SPEED_MPS = 0.5 * (STOP_ASCEND_MPS + STOP_DESCEND_MPS)
export const DEFAULT_CRUISE_SPEED_MPS = 29.72 / 3.2768
export const SMOOTH_DIAG_RATIO = 0.71
export const DEFAULT_UNITS_PER_METER = 3.2768

export function verticalDeltaM(signedSeconds: number, mode: 'smooth' | 'stop' = 'stop'): number {
  if (!Number.isFinite(signedSeconds) || Math.abs(signedSeconds) <= 1e-4) return 0
  const sign = signedSeconds > 0 ? 1 : -1
  const rate = mode === 'smooth'
    ? (sign > 0 ? SMOOTH_ASCEND_MPS : SMOOTH_DESCEND_MPS)
    : (sign > 0 ? STOP_ASCEND_MPS : STOP_DESCEND_MPS)
  const dead = mode === 'smooth'
    ? (sign > 0 ? SMOOTH_ASCEND_DEADBAND_S : SMOOTH_DESCEND_DEADBAND_S)
    : (sign > 0 ? STOP_ASCEND_DEADBAND_S : STOP_DESCEND_DEADBAND_S)
  return sign * Math.max(0, Math.abs(signedSeconds) - dead) * rate
}

export function verticalSecondsForDelta(deltaM: number, mode: 'smooth' | 'stop' = 'stop'): number {
  if (!Number.isFinite(deltaM) || Math.abs(deltaM) < 0.5) return 0
  const sign = deltaM > 0 ? 1 : -1
  const rate = mode === 'smooth'
    ? (sign > 0 ? SMOOTH_ASCEND_MPS : SMOOTH_DESCEND_MPS)
    : (sign > 0 ? STOP_ASCEND_MPS : STOP_DESCEND_MPS)
  const dead = mode === 'smooth'
    ? (sign > 0 ? SMOOTH_ASCEND_DEADBAND_S : SMOOTH_DESCEND_DEADBAND_S)
    : (sign > 0 ? STOP_ASCEND_DEADBAND_S : STOP_DESCEND_DEADBAND_S)
  return sign * (Math.abs(deltaM) / rate + dead)
}

export function smoothRampDistanceM(signedSeconds: number): number {
  const horiz = signedSeconds >= 0 ? SMOOTH_ASCEND_HORIZ_MPS : SMOOTH_DESCEND_HORIZ_MPS
  return Math.max(1, Math.abs(signedSeconds) * horiz)
}

export interface DecodedTerrain extends TerrainHeightmap {
  raw: Uint8Array
}

const decodedTerrainCache = new WeakMap<TerrainHeightmap, DecodedTerrain | null>()

export function decodeTerrainHeightmap(t?: TerrainHeightmap | null): DecodedTerrain | null {
  if (!t || !t.d || t.w < 2 || t.h < 2) return null
  if (decodedTerrainCache.has(t)) return decodedTerrainCache.get(t) ?? null
  try {
    const bin = atob(t.d)
    const raw = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i)
    const out = raw.length >= t.w * t.h ? { ...t, raw } : null
    decodedTerrainCache.set(t, out)
    return out
  } catch {
    decodedTerrainCache.set(t, null)
    return null
  }
}

export function sampleTerrainHeightmap(t: DecodedTerrain | null | undefined, mapX: number, mapY: number): number | null {
  if (!t) return null
  const sc = t.scale || 1
  const wx = mapX / sc + (t.ox || 0)
  const wz = mapY / sc + (t.oz || 0)
  const fx = Math.max(0, Math.min(t.w - 1, (wx - t.x0) / t.cell))
  const fz = Math.max(0, Math.min(t.h - 1, (wz - t.z0) / t.cell))
  const c0 = Math.min(t.w - 2, Math.floor(fx))
  const r0 = Math.min(t.h - 2, Math.floor(fz))
  const tx = fx - c0
  const tz = fz - r0
  const v00 = t.min + t.raw[c0 * t.h + r0] * t.step
  const v10 = t.min + t.raw[(c0 + 1) * t.h + r0] * t.step
  const v01 = t.min + t.raw[c0 * t.h + (r0 + 1)] * t.step
  const v11 = t.min + t.raw[(c0 + 1) * t.h + (r0 + 1)] * t.step
  const v = (v00 * (1 - tx) + v10 * tx) * (1 - tz) + (v01 * (1 - tx) + v11 * tx) * tz
  return Number.isFinite(v) ? v : null
}

export function sampleElevation(field: ElevationField | null | undefined, x: number, y: number): number | null {
  if (!field) return null
  const useGridFirst = Boolean(field.fused) || (field.cols >= 200 && field.rows >= 200)
  if (!useGridFirst && field.terrain) {
    const dt = decodeTerrainHeightmap(field.terrain)
    const tv = sampleTerrainHeightmap(dt, x, y)
    if (tv !== null) return tv
  }
  if (!field.grid?.length || field.cols < 2 || field.rows < 2) {
    if (field.terrain) {
      return sampleTerrainHeightmap(decodeTerrainHeightmap(field.terrain), x, y)
    }
    return null
  }
  const [xMin, yMin, xMax, yMax] = field.bounds
  if (!(xMax > xMin) || !(yMax > yMin)) return null
  const fx = Math.max(0, Math.min(field.cols - 1, ((x - xMin) / (xMax - xMin)) * (field.cols - 1)))
  const fy = Math.max(0, Math.min(field.rows - 1, ((yMax - y) / (yMax - yMin)) * (field.rows - 1)))
  const c0 = Math.floor(fx)
  const r0 = Math.floor(fy)
  const c1 = Math.min(field.cols - 1, c0 + 1)
  const r1 = Math.min(field.rows - 1, r0 + 1)
  const tx = fx - c0
  const ty = fy - r0
  const g = field.grid
  const v =
    (g[r0][c0] * (1 - tx) + g[r0][c1] * tx) * (1 - ty) +
    (g[r1][c0] * (1 - tx) + g[r1][c1] * tx) * ty
  return Number.isFinite(v) ? v : null
}

function contourColor(t: number): string {
  const c = Math.max(0, Math.min(1, t))
  if (c < 0.35) return '#2dd4bf' // 低海拔：青绿
  if (c < 0.7) return '#f59e0b'  // 中海拔：琥珀黄
  return '#f97316'               // 高海拔：亮橙
}

export interface ContourLevel {
  level: number
  major: boolean
  color: string
  polylines: [number, number][][]
}

/** Extract crisp vector contour polylines (marching squares + segment chaining) in world coordinates. */
export function buildElevationContours(field: ElevationField, stepM = 20): ContourLevel[] {
  const [xMin, yMin, xMax, yMax] = field.bounds
  const { cols, rows, grid } = field
  if (cols < 2 || rows < 2 || !grid?.length) return []
  const dx = (xMax - xMin) / (cols - 1)
  const dy = (yMax - yMin) / (rows - 1)
  const span = Math.max(1, field.alt_max - field.alt_min)
  const firstLv = Math.ceil(field.alt_min / stepM) * stepM
  const levels: ContourLevel[] = []

  const ptKey = (x: number, y: number) => `${Math.round(x * 10)}:${Math.round(y * 10)}`

  for (let lv = firstLv; lv < field.alt_max; lv += stepM) {
    const segs: [[number, number], [number, number]][] = []
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const v0 = grid[r][c]
        const v1 = grid[r][c + 1]
        const v2 = grid[r + 1][c + 1]
        const v3 = grid[r + 1][c]
        const pts: [number, number][] = []
        const edge = (va: number, vb: number, cx0: number, ry0: number, cx1: number, ry1: number) => {
          if ((va < lv && vb >= lv) || (vb < lv && va >= lv)) {
            const t = (lv - va) / (vb - va)
            const gx = cx0 + (cx1 - cx0) * t
            const gy = ry0 + (ry1 - ry0) * t
            pts.push([xMin + gx * dx, yMax - gy * dy])
          }
        }
        edge(v0, v1, c, r, c + 1, r)
        edge(v1, v2, c + 1, r, c + 1, r + 1)
        edge(v2, v3, c + 1, r + 1, c, r + 1)
        edge(v3, v0, c, r + 1, c, r)
        if (pts.length === 2) {
          segs.push([pts[0], pts[1]])
        }
      }
    }
    if (!segs.length) continue

    // Chain adjacent segments into continuous polylines for fast Leaflet vector rendering
    const adj = new Map<string, number[]>()
    const addAdj = (k: string, idx: number) => {
      const list = adj.get(k)
      if (list) list.push(idx)
      else adj.set(k, [idx])
    }
    segs.forEach(([a, b], idx) => {
      addAdj(ptKey(a[0], a[1]), idx)
      addAdj(ptKey(b[0], b[1]), idx)
    })

    const used = new Uint8Array(segs.length)
    const polylines: [number, number][][] = []
    for (let i = 0; i < segs.length; i++) {
      if (used[i]) continue
      used[i] = 1
      const chain: [number, number][] = [segs[i][0], segs[i][1]]
      // Extend forward
      while (true) {
        const tail = chain[chain.length - 1]
        const candidates = adj.get(ptKey(tail[0], tail[1]))
        let nextIdx = -1
        if (candidates) {
          for (const ci of candidates) {
            if (!used[ci]) { nextIdx = ci; break }
          }
        }
        if (nextIdx < 0) break
        used[nextIdx] = 1
        const [a, b] = segs[nextIdx]
        const tk = ptKey(tail[0], tail[1])
        chain.push(ptKey(a[0], a[1]) === tk ? b : a)
      }
      // Extend backward
      while (true) {
        const head = chain[0]
        const candidates = adj.get(ptKey(head[0], head[1]))
        let prevIdx = -1
        if (candidates) {
          for (const ci of candidates) {
            if (!used[ci]) { prevIdx = ci; break }
          }
        }
        if (prevIdx < 0) break
        used[prevIdx] = 1
        const [a, b] = segs[prevIdx]
        const hk = ptKey(head[0], head[1])
        chain.unshift(ptKey(a[0], a[1]) === hk ? b : a)
      }
      if (chain.length >= 2) polylines.push(chain)
    }

    levels.push({
      level: lv,
      major: lv % (stepM * 2) === 0,
      color: contourColor((lv - field.alt_min) / span),
      polylines,
    })
  }
  return levels
}

export interface RouteProfilePoint {
  distM: number
  x: number
  y: number
  groundAlt: number
  flightAlt: number
  wpIndex: number | null
  hasVertical?: boolean
}

function waypointVerticalSpec(wp: Waypoint): { seconds: number; mode: 'smooth' | 'stop' } {
  if (wp.actions && wp.actions.length > 0) {
    let net = 0
    let hasStop = false
    let hasVertical = false
    for (const a of wp.actions) {
      if (a.kind === 'ascend') {
        const s = Number(a.seconds ?? 0)
        net += s
        hasVertical = true
        if ((a.mode ?? (s <= 3 ? 'smooth' : 'stop')) === 'stop') hasStop = true
      } else if (a.kind === 'descend') {
        const s = Number(a.seconds ?? 0)
        net -= s
        hasVertical = true
        if ((a.mode ?? (s <= 3 ? 'smooth' : 'stop')) === 'stop') hasStop = true
      }
    }
    return { seconds: net, mode: hasVertical && hasStop ? 'stop' : 'smooth' }
  }
  const sec = Number(wp.altitude_seconds ?? 0)
  const mode: 'smooth' | 'stop' = wp.altitude_mode ?? (Math.abs(sec) <= 3 ? 'smooth' : 'stop')
  return { seconds: sec, mode }
}

export function buildRouteElevationProfile(
  route: Route | null | undefined,
  field: ElevationField | null | undefined,
): {
  samples: RouteProfilePoint[]
  totalDistM: number
  minAlt: number
  maxGroundAlt: number
  maxFlightAlt: number
  dangerRatio: number
  climbSpeedMps: number
} | null {
  if (!route || !field || route.waypoints.length < 2) return null
  const upgraded = route.actions_version === 1 ? route : upgradeRouteActions(route)
  const wps = upgraded.waypoints
  const unitsPerMeter = field.units_per_meter || DEFAULT_UNITS_PER_METER
  const speed = DEFAULT_CLIMB_SPEED_MPS

  const ceilingZ = typeof field.ceiling_z === 'number' && Number.isFinite(field.ceiling_z) ? field.ceiling_z : Infinity
  const z0 = sampleElevation(field, wps[0].x, wps[0].y) ?? field.alt_min
  const spec0 = waypointVerticalSpec(wps[0])
  let curFlightAlt = z0 + TAKEOFF_BASE_AGL
  const samples: RouteProfilePoint[] = [
    { distM: 0, x: wps[0].x, y: wps[0].y, groundAlt: z0, flightAlt: curFlightAlt, wpIndex: 0, hasVertical: Math.abs(spec0.seconds) > 0.01 },
  ]
  let pendingSmoothDeltaAlt = 0
  let pendingSmoothRampM = 0

  if (Math.abs(spec0.seconds) > 0.01) {
    if (spec0.mode === 'stop') {
      curFlightAlt = Math.min(ceilingZ, curFlightAlt + verticalDeltaM(spec0.seconds, 'stop'))
      samples.push({ distM: 0, x: wps[0].x, y: wps[0].y, groundAlt: z0, flightAlt: curFlightAlt, wpIndex: null })
    } else {
      pendingSmoothDeltaAlt = verticalDeltaM(spec0.seconds, 'smooth')
      pendingSmoothRampM = smoothRampDistanceM(spec0.seconds)
    }
  }

  let distM = 0
  for (let i = 1; i < wps.length; i++) {
    const prev = wps[i - 1]
    const curr = wps[i]
    const segM = Math.hypot(curr.x - prev.x, curr.y - prev.y) / unitsPerMeter
    const steps = Math.max(4, Math.ceil(segM / 6))
    const isGroundLeg = Boolean(curr.ground_arrival)
    const startAlt = curFlightAlt
    const targetAlt = Math.min(ceilingZ, startAlt + pendingSmoothDeltaAlt)
    const rampDist = pendingSmoothRampM > 0 ? Math.min(segM, pendingSmoothRampM) : 0

    const currSpec = waypointVerticalSpec(curr)
    const currHasVertical = Math.abs(currSpec.seconds) > 0.01
    for (let s = 1; s <= steps; s++) {
      const t = s / steps
      const legD = segM * t
      const x = prev.x + (curr.x - prev.x) * t
      const y = prev.y + (curr.y - prev.y) * t
      const gAlt = sampleElevation(field, x, y) ?? z0
      let fAlt: number
      if (isGroundLeg) {
        fAlt = gAlt + TAKEOFF_BASE_AGL
      } else if (rampDist > 0 && Math.abs(pendingSmoothDeltaAlt) > 0.01) {
        const frac = Math.min(1, legD / rampDist)
        fAlt = Math.min(ceilingZ, startAlt + (targetAlt - startAlt) * frac)
      } else {
        fAlt = startAlt
      }
      samples.push({
        distM: distM + legD,
        x,
        y,
        groundAlt: gAlt,
        flightAlt: fAlt,
        wpIndex: s === steps ? i : null,
        hasVertical: s === steps ? currHasVertical : false,
      })
    }
    distM += segM
    curFlightAlt = isGroundLeg ? ((sampleElevation(field, curr.x, curr.y) ?? curFlightAlt) + TAKEOFF_BASE_AGL) : targetAlt
    pendingSmoothDeltaAlt = 0
    pendingSmoothRampM = 0

    if (currHasVertical) {
      if (currSpec.mode === 'stop') {
        curFlightAlt = Math.min(ceilingZ, curFlightAlt + verticalDeltaM(currSpec.seconds, 'stop'))
        const last = samples[samples.length - 1]
        samples.push({ ...last, flightAlt: curFlightAlt, wpIndex: null, hasVertical: false })
      } else {
        pendingSmoothDeltaAlt = verticalDeltaM(currSpec.seconds, 'smooth')
        pendingSmoothRampM = smoothRampDistanceM(currSpec.seconds)
      }
    }
  }

  let minAlt = Infinity
  let maxGroundAlt = -Infinity
  let maxFlightAlt = -Infinity
  let dangerCount = 0
  for (const s of samples) {
    if (s.groundAlt < minAlt) minAlt = s.groundAlt
    if (s.flightAlt < minAlt) minAlt = s.flightAlt
    if (s.groundAlt > maxGroundAlt) maxGroundAlt = s.groundAlt
    if (s.flightAlt > maxFlightAlt) maxFlightAlt = s.flightAlt
    if (s.flightAlt < s.groundAlt + 6) dangerCount++
  }
  return {
    samples,
    totalDistM: distM,
    minAlt,
    maxGroundAlt,
    maxFlightAlt,
    dangerRatio: samples.length ? dangerCount / samples.length : 0,
    climbSpeedMps: speed,
  }
}

export interface SuggestedAltitude {
  seconds: number
  mode: 'smooth' | 'stop'
}

/**
 * 统一实测标定物理模型 (380帧死区垂速) 的边飞边调优先 (smooth-first) 3D 高程规划器：
 * - 与后端 terrain_altitude.py 及快扫航线生成器使用完全一致的垂速/死区/起飞基准
 * - 逐 6m 校验边飞边调真实斜坡净空，避免下坡前期撞山肩或上坡半途擦地
 */
export function suggestRouteAltitudes(route: Route, field: ElevationField): SuggestedAltitude[] {
  const wps = route.waypoints
  const result: SuggestedAltitude[] = wps.map(() => ({ seconds: 0, mode: 'smooth' }))
  if (wps.length < 2) return result
  const unitsPerMeter = field.units_per_meter || DEFAULT_UNITS_PER_METER
  const ceilingZ = typeof field.ceiling_z === 'number' && Number.isFinite(field.ceiling_z) ? field.ceiling_z : Infinity

  const legProfile = (a: Waypoint, b: Waypoint) => {
    const distM = Math.hypot(b.x - a.x, b.y - a.y) / unitsPerMeter
    const steps = Math.max(4, Math.ceil(distM / 6))
    const pts: { d: number; g: number }[] = []
    let maxAlt = -Infinity
    for (let s = 0; s <= steps; s++) {
      const t = s / steps
      const g = sampleElevation(field, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t) ?? field.alt_min
      pts.push({ d: distM * t, g })
      if (g > maxAlt) maxAlt = g
    }
    return { distM, pts, maxAlt }
  }

  const smoothClearsLeg = (leg: ReturnType<typeof legProfile>, startAlt: number, signedSec: number, isTakeoff = false) => {
    const rampM = smoothRampDistanceM(signedSec)
    if (rampM > leg.distM * 0.92) return false
    const endAlt = Math.min(ceilingZ, startAlt + verticalDeltaM(signedSec, 'smooth'))
    for (const pt of leg.pts) {
      const frac = rampM > 0 ? Math.min(1, pt.d / rampM) : 1
      const fAlt = startAlt + (endAlt - startAlt) * frac
      const minReq = isTakeoff ? 3 + 11 * Math.min(1, pt.d / 25) : 14
      if (fAlt < pt.g + minReq) return false
    }
    return true
  }

  const z0 = sampleElevation(field, wps[0].x, wps[0].y) ?? field.alt_min
  let curAlt = z0 + TAKEOFF_BASE_AGL

  for (let i = 0; i < wps.length - 1; i++) {
    if (wps[i + 1].ground_arrival) {
      result[i] = { seconds: 0, mode: 'smooth' }
      curAlt = (sampleElevation(field, wps[i + 1].x, wps[i + 1].y) ?? field.alt_min) + TAKEOFF_BASE_AGL
      continue
    }
    const curLeg = legProfile(wps[i], wps[i + 1])
    const nxtG = sampleElevation(field, wps[i + 1].x, wps[i + 1].y) ?? field.alt_min
    const target = Math.min(ceilingZ, Math.max(nxtG + 32, curLeg.maxAlt + 16))
    const dz = target - curAlt

    if (i === 0) {
      if (dz > 2) {
        const secSmooth = Math.round(Math.min(15, verticalSecondsForDelta(dz, 'smooth')) * 10) / 10
        if (secSmooth <= 15 && smoothClearsLeg(curLeg, curAlt, secSmooth, true)) {
          result[0] = { seconds: secSmooth, mode: 'smooth' }
          curAlt = Math.min(ceilingZ, curAlt + verticalDeltaM(secSmooth, 'smooth'))
        } else {
          const secStop = Math.round(Math.min(15, verticalSecondsForDelta(dz, 'stop')) * 10) / 10
          result[0] = { seconds: secStop, mode: 'stop' }
          curAlt = Math.min(ceilingZ, curAlt + verticalDeltaM(secStop, 'stop'))
        }
      }
      continue
    }

    if (dz >= 4) {
      const secSmooth = Math.round(Math.min(15, verticalSecondsForDelta(dz, 'smooth')) * 10) / 10
      if (secSmooth <= 15 && smoothClearsLeg(curLeg, curAlt, secSmooth)) {
        result[i] = { seconds: secSmooth, mode: 'smooth' }
        curAlt = Math.min(ceilingZ, curAlt + verticalDeltaM(secSmooth, 'smooth'))
      } else {
        const secStop = Math.round(Math.min(15, verticalSecondsForDelta(dz, 'stop')) * 10) / 10
        result[i] = { seconds: secStop, mode: 'stop' }
        curAlt = Math.min(ceilingZ, curAlt + verticalDeltaM(secStop, 'stop'))
      }
    } else {
      // 防垂直抽搐前瞻：如果下一段立刻要爬回高处且当前离地 <= 60m（100m 球切圆仍有 80m+），跳过本次下探
      let nextClimbs = false
      if (i + 2 < wps.length && !wps[i + 2].ground_arrival) {
        const nextLeg = legProfile(wps[i + 1], wps[i + 2])
        const n2G = sampleElevation(field, wps[i + 2].x, wps[i + 2].y) ?? nxtG
        const nextTarget = Math.min(ceilingZ, Math.max(n2G + 32, nextLeg.maxAlt + 16))
        if (nextTarget > curAlt - 14 && (curAlt - nxtG) <= 60) {
          nextClimbs = true
        }
      }
      // 下坡时目标只看终点 32m AGL，然后用二分找沿真实斜坡 100% 不擦地的最大安全下降量
      const descTarget = Math.min(ceilingZ, nxtG + 32)
      const descDz = descTarget - curAlt
      if (!nextClimbs && descDz <= -8) {
        const maxSec = Math.min(15, Math.abs(verticalSecondsForDelta(descDz, 'smooth')))
        // 先试满额平滑下降，若前期撞山肩则二分缩减到最大安全下降时长
        let bestSafe = 0
        if (smoothClearsLeg(curLeg, curAlt, -maxSec)) {
          bestSafe = maxSec
        } else {
          let lo = 0, hi = maxSec
          for (let it = 0; it < 10; it++) {
            const mid = 0.5 * (lo + hi)
            if (smoothClearsLeg(curLeg, curAlt, -mid)) lo = mid
            else hi = mid
          }
          bestSafe = lo
        }
        const secSmooth = Math.round(bestSafe * 10) / 10
        if (secSmooth >= 0.5 && Math.abs(verticalDeltaM(-secSmooth, 'smooth')) >= 4) {
          result[i] = { seconds: -secSmooth, mode: 'smooth' }
          curAlt = Math.max(nxtG + 14, curAlt + verticalDeltaM(-secSmooth, 'smooth'))
        }
      }
    }
  }
  return result
}

export interface SmoothAltitudeEndPoint {
  waypointIndex: number
  waypointId: string
  direction: 'ascend' | 'descend'
  seconds: number
  deltaM: number
  distanceM: number
  x: number
  y: number
  path: { x: number; y: number }[]
  exceedsRoute: boolean
  delayedStart: boolean
}

/**
 * 计算航线上所有「边飞边调」动作的理论水平结束落点（沿飞行航段折线投影）：
 * - 水平推进速度采用 380 帧真机标定值（边飞边升 7.64 m/s，边飞边降 6.70 m/s）
 * - 起点起飞或急弯（转角 > 35°）计入约 0.6s 起步稳态段（约 4.5m）
 */
export function computeSmoothAltitudeEndPoints(
  route: Pick<Route, 'waypoints' | 'actions_version'>,
  unitsPerMeter = DEFAULT_UNITS_PER_METER,
): SmoothAltitudeEndPoint[] {
  const wps = route.waypoints ?? []
  if (wps.length < 2) return []
  const upm = Number.isFinite(unitsPerMeter) && unitsPerMeter > 0 ? unitsPerMeter : DEFAULT_UNITS_PER_METER
  const out: SmoothAltitudeEndPoint[] = []

  for (let i = 0; i < wps.length - 1; i++) {
    const wp = wps[i]
    const next = wps[i + 1]
    if (!wp || !next || next.ground_arrival) continue
    if (typeof wp.x !== 'number' || typeof wp.y !== 'number') continue

    const smoothSignedSecs: number[] = []
    if (route.actions_version === 1) {
      for (const act of wp.actions ?? []) {
        if (act.kind !== 'ascend' && act.kind !== 'descend') continue
        const sec = act.seconds ?? 0
        if (!Number.isFinite(sec) || sec <= 0) continue
        const resolvedMode = act.mode ?? (sec <= 3 ? 'smooth' : 'stop')
        if (resolvedMode === 'smooth') {
          smoothSignedSecs.push(act.kind === 'ascend' ? sec : -sec)
        }
      }
    } else {
      const raw = wp.altitude_seconds
      if (typeof raw === 'number' && Number.isFinite(raw) && raw !== 0) {
        const dur = Math.abs(raw)
        const resolvedMode = wp.altitude_mode ?? (dur <= 3 ? 'smooth' : 'stop')
        if (resolvedMode === 'smooth') {
          smoothSignedSecs.push(raw)
        }
      }
    }
    if (!smoothSignedSecs.length) continue

    const isTakeoff = i === 0 || Boolean(wp.ground_arrival)
    let isSharpCorner = false
    if (i > 0) {
      const prev = wps[i - 1]
      const ax = wp.x - prev.x
      const ay = wp.y - prev.y
      const bx = next.x - wp.x
      const by = next.y - wp.y
      const la = Math.hypot(ax, ay)
      const lb = Math.hypot(bx, by)
      if (la > 1e-3 && lb > 1e-3) {
        const cos = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (la * lb)))
        const deg = (Math.acos(cos) * 180) / Math.PI
        if (deg > 35) isSharpCorner = true
      }
    }
    const delayedStart = isTakeoff || isSharpCorner
    const settleDistM = delayedStart ? 4.5 : 0

    for (const signedSec of smoothSignedSecs) {
      const rampM = smoothRampDistanceM(signedSec)
      const totalDistM = settleDistM + rampM
      let remaining = totalDistM * upm
      const path: { x: number; y: number }[] = [{ x: wp.x, y: wp.y }]
      let endX = wp.x
      let endY = wp.y
      let exceedsRoute = true

      for (let k = i; k < wps.length - 1; k++) {
        const a = wps[k]
        const b = wps[k + 1]
        if (!a || !b || b.ground_arrival) break
        const segLen = Math.hypot(b.x - a.x, b.y - a.y)
        if (segLen <= 1e-4) continue
        if (remaining <= segLen) {
          const t = remaining / segLen
          endX = a.x + (b.x - a.x) * t
          endY = a.y + (b.y - a.y) * t
          path.push({ x: endX, y: endY })
          exceedsRoute = false
          remaining = 0
          break
        }
        path.push({ x: b.x, y: b.y })
        endX = b.x
        endY = b.y
        remaining -= segLen
      }

      if (path.length >= 2) {
        out.push({
          waypointIndex: i,
          waypointId: wp.id,
          direction: signedSec > 0 ? 'ascend' : 'descend',
          seconds: Math.abs(signedSec),
          deltaM: verticalDeltaM(signedSec, 'smooth'),
          distanceM: totalDistM,
          x: endX,
          y: endY,
          path,
          exceedsRoute,
          delayedStart,
        })
      }
    }
  }
  return out
}
