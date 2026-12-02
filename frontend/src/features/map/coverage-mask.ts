import type { WorldPoint } from '@/lib/types'

export interface CoveragePulse {
  x: number
  y: number
  radius: number
}

export interface CoverageSpec {
  id: string
  layer: 'coverage' | 'estCoverage' | 'otherRoutes'
  paths: WorldPoint[][]
  radius: number
  /** 可选：拐角与端点收窄半径（如 78m 直线平滑过渡到 55m 拐角），与直线同画布求并集。 */
  cornerRadius?: number
  /** 可选：额外叠加的实测脉冲圆（如 1/2/3 切人瞬间大圆），与轨迹窄带同画布求并集。 */
  pulses?: CoveragePulse[]
  color: string
}
export interface CoverageBoundary {
  boundary: [number, number][]
  holes: [number, number][][]
}

/** 只移除严格共线、同向的中间点；断段/折返/拐点都保留，不改变世界覆盖几何。 */
export function compactCoveragePath(path: WorldPoint[]) {
  const result: WorldPoint[] = []
  for (const point of path) {
    while (result.length >= 2 && [point.x, point.y].every(Number.isFinite)) {
      const a = result[result.length - 2],
        b = result[result.length - 1]
      if (![a.x, a.y, b.x, b.y].every(Number.isFinite)) break
      const dx = b.x - a.x,
        dy = b.y - a.y,
        nx = point.x - b.x,
        ny = point.y - b.y
      if (dx * ny !== dy * nx || dx * nx + dy * ny < 0) break
      result.pop()
    }
    result.push(point)
  }
  return result
}

/** 同组用不透明圆头粗线/孤点遮罩求并集再统一着色；交叠区不累积透明度。 */
export function paintCoverage(
  output: HTMLCanvasElement,
  mask: HTMLCanvasElement,
  tint: HTMLCanvasElement,
  specs: CoverageSpec[],
  geometry: CoverageBoundary,
  project: (point: WorldPoint) => WorldPoint,
  scale: number,
  ratio = 1,
  visible: Record<string, boolean> = {},
) {
  const width = output.width,
    height = output.height
  for (const canvas of [mask, tint]) {
    if (canvas.width !== width) canvas.width = width
    if (canvas.height !== height) canvas.height = height
  }
  const target = output.getContext('2d'),
    context = mask.getContext('2d'),
    color = tint.getContext('2d')
  if (!target || !context || !color) return
  target.setTransform(1, 0, 0, 1, 0, 0)
  target.clearRect(0, 0, width, height)
  const clip = (ctx: CanvasRenderingContext2D) => {
    const ringPath = (ring: [number, number][]) => {
      ring.forEach(([x, y], index) => {
        const point = project({ x, y })
        if (index) ctx.lineTo(point.x, point.y)
        else ctx.moveTo(point.x, point.y)
      })
      ctx.closePath()
    }
    if (geometry.boundary.length >= 3) {
      ctx.beginPath()
      ringPath(geometry.boundary)
      ctx.clip()
    }
    // 逐洞求补集再相交，重叠/越界禁区也不能因奇偶抵消而重新填满。
    for (const hole of geometry.holes) {
      if (hole.length < 3) continue
      ctx.beginPath()
      ctx.rect(0, 0, width / ratio, height / ratio)
      ringPath(hole)
      ctx.clip('evenodd')
    }
  }
  for (const spec of specs) {
    if (
      (visible[spec.layer] ?? spec.layer !== 'otherRoutes') === false ||
      !Number.isFinite(spec.radius) ||
      spec.radius <= 0
    )
      continue
    const radius = spec.radius * scale
    if (!Number.isFinite(radius) || radius <= 0) continue
    context.setTransform(1, 0, 0, 1, 0, 0)
    context.clearRect(0, 0, width, height)
    context.save()
    context.scale(ratio, ratio)
    clip(context)
    // 不透明白色遮罩求并集再统一着色；支持拐角/端点平滑收窄（78m → 55m）与切人脉冲大圆并集。
    const cornerR =
      typeof spec.cornerRadius === 'number' && Number.isFinite(spec.cornerRadius) && spec.cornerRadius > 0 && spec.cornerRadius < spec.radius
        ? spec.cornerRadius * scale
        : 0
    context.fillStyle = '#fff'
    context.strokeStyle = '#fff'
    context.lineCap = 'round'
    context.lineJoin = 'round'

    if (cornerR > 0) {
      // 平滑收窄模式：所有航点/拐角/端点按 cornerR（55m）画圆，直线段两端平滑过渡到 radius（78m）
      const taperPx = Math.max(radius * 0.75, (radius - cornerR) * 2.2)
      const T_STEPS = 8
      for (const path of spec.paths) {
        const pts: WorldPoint[] = []
        for (const raw of path) {
          const p = project(raw)
          if (Number.isFinite(p.x) && Number.isFinite(p.y)) pts.push(p)
        }
        if (!pts.length) continue
        // 1) 每个航点画 cornerR 圆盘（确保拐角/端点不超过 55m）
        context.beginPath()
        for (const p of pts) {
          context.moveTo(p.x + cornerR, p.y)
          context.arc(p.x, p.y, cornerR, 0, 2 * Math.PI)
        }
        context.fill('nonzero')
        // 2) 每条航段平滑渐变宽度：cornerR → radius → cornerR
        for (let i = 0; i < pts.length - 1; i++) {
          const a = pts[i], b = pts[i + 1]
          const dx = b.x - a.x, dy = b.y - a.y
          const segLen = Math.hypot(dx, dy)
          if (segLen < 0.5) continue
          const tLen = Math.min(taperPx, segLen * 0.5)
          const peakR = cornerR + (radius - cornerR) * (tLen / taperPx)
          // 中段等宽直线（若航段长于 2 * taperPx）
          if (segLen > 2 * tLen + 0.5) {
            const f0 = tLen / segLen, f1 = 1 - f0
            context.beginPath()
            context.lineWidth = radius * 2
            context.moveTo(a.x + dx * f0, a.y + dy * f0)
            context.lineTo(a.x + dx * f1, a.y + dy * f1)
            context.stroke()
          }
          // 两端余弦平滑过渡带（零折角）
          context.beginPath()
          for (let s = 1; s <= T_STEPS; s++) {
            const u = s / T_STEPS
            const ease = 0.5 * (1 - Math.cos(Math.PI * u))
            const rCur = cornerR + (peakR - cornerR) * ease
            const dFromEnd = tLen * u
            const pA = { x: a.x + (dx * dFromEnd) / segLen, y: a.y + (dy * dFromEnd) / segLen }
            const pB = { x: b.x - (dx * dFromEnd) / segLen, y: b.y - (dy * dFromEnd) / segLen }
            context.moveTo(pA.x + rCur, pA.y)
            context.arc(pA.x, pA.y, rCur, 0, 2 * Math.PI)
            context.moveTo(pB.x + rCur, pB.y)
            context.arc(pB.x, pB.y, rCur, 0, 2 * Math.PI)
          }
          context.fill('nonzero')
        }
      }
    } else {
      context.beginPath()
      context.lineWidth = radius * 2
      const isolated: WorldPoint[] = []
      for (const path of spec.paths) {
        let first: WorldPoint | null = null
        let moved = false
        const finish = () => {
          if (first && !moved) isolated.push(first)
          first = null
          moved = false
        }
        for (const raw of path) {
          const point = project(raw)
          if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) {
            finish()
            continue
          }
          if (!first) {
            first = point
            context.moveTo(point.x, point.y)
          } else {
            moved ||= point.x !== first.x || point.y !== first.y
            context.lineTo(point.x, point.y)
          }
        }
        finish()
      }
      context.stroke()
      context.beginPath()
      for (const point of isolated) {
        context.moveTo(point.x + radius, point.y)
        context.arc(point.x, point.y, radius, 0, 2 * Math.PI)
        context.closePath()
      }
      context.fill('nonzero')
    }

    // 额外叠加实测切人脉冲圆（与当前遮罩无缝求并集）
    if (spec.pulses?.length) {
      context.beginPath()
      for (const pulse of spec.pulses) {
        const pr = pulse.radius * scale
        if (!Number.isFinite(pr) || pr <= 0) continue
        const p = project({ x: pulse.x, y: pulse.y })
        if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue
        context.moveTo(p.x + pr, p.y)
        context.arc(p.x, p.y, pr, 0, 2 * Math.PI)
      }
      context.fill('nonzero')
    }
    context.restore()
    color.setTransform(1, 0, 0, 1, 0, 0)
    color.globalCompositeOperation = 'source-over'
    color.clearRect(0, 0, width, height)
    color.drawImage(mask, 0, 0)
    color.globalCompositeOperation = 'source-in'
    color.fillStyle = spec.color
    color.fillRect(0, 0, width, height)
    target.globalAlpha = 0.25
    target.drawImage(tint, 0, 0)
    // 从并集遮罩求一像素外缘；不会重新描出每段或自交内部边。
    color.globalCompositeOperation = 'source-over'
    color.clearRect(0, 0, width, height)
    for (const [x, y] of [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ])
      color.drawImage(mask, x, y)
    color.globalCompositeOperation = 'destination-out'
    color.drawImage(mask, 0, 0)
    color.globalCompositeOperation = 'source-in'
    color.fillStyle = spec.color
    color.fillRect(0, 0, width, height)
    target.save()
    target.scale(ratio, ratio)
    clip(target)
    target.setTransform(1, 0, 0, 1, 0, 0)
    target.globalAlpha = 0.65
    target.drawImage(tint, 0, 0)
    target.restore()
  }
  target.globalAlpha = 1
}
