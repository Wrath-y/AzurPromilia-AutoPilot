import type { WorldPoint } from '@/lib/types'

export interface CoverageSpec {
  id: string
  layer: 'coverage' | 'estCoverage' | 'otherRoutes'
  paths: WorldPoint[][]
  radius: number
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
    // 不透明白色圆头粗线与顶点圆盘等价于原圆/航段矩形的并集；同组只着色一次。
    // 浏览器原生stroke避免为每个采样点构造圆与四边形，高密度轨迹尤其明显。
    context.beginPath()
    context.lineWidth = radius * 2
    context.lineCap = 'round'
    context.lineJoin = 'round'
    context.strokeStyle = '#fff'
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
    context.fillStyle = '#fff'
    context.fill('nonzero')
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
