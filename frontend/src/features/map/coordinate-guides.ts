/** 坐标辅助纯逻辑：世界单位，不换算米；视口与网格数均有界。 */
export interface GuideBounds {
  minX: number
  maxX: number
  minY: number
  maxY: number
}
export interface GuidePlan {
  bounds: GuideBounds | null
  step: number
  xs: number[]
  ys: number[]
  origin: boolean
}
export interface GuidePalette {
  grid: string
  origin: string
  outline: string
}
const MAX_LINES = 64
const empty = (): GuidePlan => ({ bounds: null, step: 0, xs: [], ys: [], origin: false })

export function niceGridStep(raw: number) {
  if (!Number.isFinite(raw) || raw <= 0) return 0
  const power = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].find((value) => value * power >= raw) ?? 10
  return Number.isFinite(step * power) && step * power > 0 ? step * power : 0
}

export function guidePlan(world: [number, number], view: GuideBounds, scale: [number, number]): GuidePlan {
  if (
    ![...world, ...Object.values(view), ...scale].every(Number.isFinite) ||
    world.some((n) => n <= 0) ||
    scale.some((n) => n <= 0)
  )
    return empty()
  const bounds = {
    minX: Math.max(-world[0] / 2, view.minX),
    maxX: Math.min(world[0] / 2, view.maxX),
    minY: Math.max(-world[1] / 2, view.minY),
    maxY: Math.min(world[1] / 2, view.maxY),
  }
  if (bounds.minX > bounds.maxX || bounds.minY > bounds.maxY) return empty()
  const raw = Math.max(
    96 / Math.min(...scale),
    (bounds.maxX - bounds.minX) / (MAX_LINES - 1),
    (bounds.maxY - bounds.minY) / (MAX_LINES - 1),
  )
  const step = niceGridStep(raw)
  if (!step) return empty()
  const values = (min: number, max: number) => {
    const first = Math.ceil(min / step - 1e-10)
    if (!Number.isSafeInteger(first)) return []
    const result: number[] = []
    for (let n = 0; n < MAX_LINES; n++) {
      const value = (first + n) * step
      if (value > max + step * 1e-10) break
      if (value >= min - step * 1e-10) result.push(value === 0 ? 0 : value)
    }
    return result
  }
  return {
    bounds,
    step,
    xs: values(bounds.minX, bounds.maxX),
    ys: values(bounds.minY, bounds.maxY),
    origin: bounds.minX <= 0 && bounds.maxX >= 0 && bounds.minY <= 0 && bounds.maxY >= 0,
  }
}

export function coordinateLabel(value: number) {
  if (!Number.isFinite(value)) return '—'
  if (value === 0) return '0'
  return Number(value.toPrecision(10)).toString()
}

export function guidePixelRatio(width: number, height: number, requested: number) {
  if (![width, height, requested].every(Number.isFinite) || width <= 0 || height <= 0 || requested <= 0) return 1
  return Math.min(requested, 2, Math.sqrt(8_000_000 / width / height), 16384 / width, 16384 / height)
}

export function paintCoordinateGuides(
  canvas: HTMLCanvasElement,
  plan: GuidePlan,
  project: (x: number, y: number) => { x: number; y: number },
  width: number,
  height: number,
  options: { grid: boolean; origin: boolean; ratio: number; palette: GuidePalette },
) {
  const ratio = guidePixelRatio(width, height, options.ratio)
  const w = Math.max(1, Math.floor(width * ratio)),
    h = Math.max(1, Math.floor(height * ratio))
  if (canvas.width !== w) canvas.width = w
  if (canvas.height !== h) canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  ctx.clearRect(0, 0, width, height)
  if (!plan.bounds || (!options.grid && !options.origin)) return
  const a = project(plan.bounds.minX, plan.bounds.maxY),
    b = project(plan.bounds.maxX, plan.bounds.minY)
  ctx.save()
  ctx.beginPath()
  ctx.rect(a.x, a.y, b.x - a.x, b.y - a.y)
  ctx.clip()
  if (options.grid) {
    ctx.strokeStyle = options.palette.grid
    ctx.globalAlpha = 0.28
    ctx.lineWidth = 1
    ctx.beginPath()
    for (const x of plan.xs) {
      const p = project(x, 0)
      ctx.moveTo(p.x, a.y)
      ctx.lineTo(p.x, b.y)
    }
    for (const y of plan.ys) {
      const p = project(0, y)
      ctx.moveTo(a.x, p.y)
      ctx.lineTo(b.x, p.y)
    }
    ctx.stroke()
    ctx.globalAlpha = 1
    ctx.font = '11px Consolas, "Microsoft YaHei UI", monospace'
    ctx.lineJoin = 'round'
    ctx.fillStyle = options.palette.origin
    ctx.strokeStyle = options.palette.outline
    ctx.lineWidth = 3
    const label = (text: string, x: number, y: number) => {
      ctx.strokeText(text, x, y)
      ctx.fillText(text, x, y)
    }
    ctx.textBaseline = 'bottom'
    for (const x of plan.xs) {
      const p = project(x, 0)
      if (p.x > Math.max(12, a.x + 24) && p.x < Math.min(width - 80, b.x - 24))
        label(coordinateLabel(x), p.x + 4, Math.min(height - 48, b.y - 5))
    }
    ctx.textBaseline = 'middle'
    for (const y of plan.ys) {
      const p = project(0, y)
      if (p.y > Math.max(76, a.y + 10) && p.y < Math.min(height - 56, b.y - 24))
        label(coordinateLabel(y), Math.max(8, a.x + 5), p.y)
    }
  }
  if (options.origin && plan.origin) {
    const p = project(0, 0)
    ctx.beginPath()
    ctx.moveTo(p.x - 14, p.y)
    ctx.lineTo(p.x + 14, p.y)
    ctx.moveTo(p.x, p.y - 14)
    ctx.lineTo(p.x, p.y + 14)
    ctx.strokeStyle = options.palette.outline
    ctx.lineWidth = 3.5
    ctx.stroke()
    ctx.strokeStyle = options.palette.origin
    ctx.lineWidth = 1.5
    ctx.stroke()
    ctx.font = '11px Consolas, "Microsoft YaHei UI", monospace'
    ctx.textBaseline = 'top'
    const text = '0,0 · 原点',
      x = Math.min(p.x + 16, width - 85),
      y = Math.min(p.y + 14, height - 25)
    ctx.lineWidth = 3
    ctx.strokeStyle = options.palette.outline
    ctx.strokeText(text, x, y)
    ctx.fillStyle = options.palette.origin
    ctx.fillText(text, x, y)
  }
  ctx.restore()
}
