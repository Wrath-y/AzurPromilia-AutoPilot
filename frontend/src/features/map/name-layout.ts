/** 纯屏幕坐标的名称排布；不改变世界点位、不把省略名称当作省略业务数据。 */
export interface NameBox {
  left: number
  top: number
  width: number
  height: number
}
export interface NameCandidate {
  id: string
  x: number
  y: number
  width: number
}
export type NameSide = 'right' | 'left' | 'above' | 'below'
export interface NamePlacement extends NameBox {
  id: string
  side: NameSide
}
export const NAME_HEIGHT = 18
export const NAME_MAX_WIDTH = 192
export const NAME_MAX_COUNT = 160
const CELL = 64
const GAP = 2
const padded = (box: NameBox): NameBox => ({
  left: box.left - GAP,
  top: box.top - GAP,
  width: box.width + GAP * 2,
  height: box.height + GAP * 2,
})
export const namesOverlap = (a: NameBox, b: NameBox) =>
  a.left < b.left + b.width && a.left + a.width > b.left && a.top < b.top + b.height && a.top + a.height > b.top

export function layoutNames(
  candidates: NameCandidate[],
  viewport: { width: number; height: number },
  options: {
    selectedId?: string | null
    previous?: NamePlacement[]
    obstacles?: NameBox[]
    maxLabels?: number
  } = {},
) {
  const { width, height } = viewport
  if (![width, height].every(Number.isFinite) || width <= 0 || height <= 0) return []
  const requested = options.maxLabels ?? Math.max(1, Math.floor((width * height) / 6000))
  if (!Number.isFinite(requested) || requested <= 0) return []
  const budget = Math.min(NAME_MAX_COUNT, Math.floor(requested))
  const grid = new Map<string, NameBox[]>()
  const blocked: { box: NameBox; id?: string }[] = []
  const cells = (box: NameBox) => {
    const result: string[] = []
    for (let x = Math.floor(box.left / CELL); x <= Math.floor((box.left + box.width) / CELL); x++)
      for (let y = Math.floor(box.top / CELL); y <= Math.floor((box.top + box.height) / CELL); y++)
        result.push(`${x}:${y}`)
    return result
  }
  const occupy = (box: NameBox) => {
    for (const key of cells(box)) grid.set(key, [...(grid.get(key) ?? []), box])
  }
  for (const obstacle of options.obstacles ?? []) {
    if (
      ![obstacle.left, obstacle.top, obstacle.width, obstacle.height].every(Number.isFinite) ||
      obstacle.width <= 0 ||
      obstacle.height <= 0
    )
      continue
    const left = Math.max(0, obstacle.left),
      top = Math.max(0, obstacle.top)
    const right = Math.min(width, obstacle.left + obstacle.width),
      bottom = Math.min(height, obstacle.top + obstacle.height)
    if (right > left && bottom > top)
      blocked.push({ box: padded({ left, top, width: right - left, height: bottom - top }) })
  }
  // 先登记可见目录点的像素符号区域；候选名称只避让其它点的符号。
  const pointById = new Map<string, NameCandidate>()
  for (const point of candidates)
    if (
      point.id &&
      !pointById.has(point.id) &&
      [point.x, point.y, point.width].every(Number.isFinite) &&
      point.width > 0 &&
      point.x >= 0 &&
      point.x <= width &&
      point.y >= 0 &&
      point.y <= height
    )
      pointById.set(point.id, point)
  for (const point of pointById.values())
    blocked.push({ id: point.id, box: padded({ left: point.x - 5, top: point.y - 5, width: 10, height: 10 }) })
  const previous = new Map(
    (options.previous ?? []).map((placement, index) => [placement.id, { side: placement.side, index }]),
  )
  const ordered = candidates
    .filter(
      (point) =>
        point.id &&
        [point.x, point.y, point.width].every(Number.isFinite) &&
        point.width > 0 &&
        point.x >= 0 &&
        point.x <= width &&
        point.y >= 0 &&
        point.y <= height,
    )
    .sort(
      (a, b) =>
        Number(b.id === options.selectedId) - Number(a.id === options.selectedId) ||
        Number(previous.has(b.id)) - Number(previous.has(a.id)) ||
        (previous.get(a.id)?.index ?? 0) - (previous.get(b.id)?.index ?? 0) ||
        a.y - b.y ||
        a.x - b.x ||
        (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
    )
  const result: NamePlacement[] = []
  const seen = new Set<string>()
  for (const point of ordered) {
    if (result.length >= budget) break
    if (seen.has(point.id)) continue
    seen.add(point.id)
    const w = Math.min(NAME_MAX_WIDTH, Math.max(12, Math.ceil(point.width)))
    const choices: NamePlacement[] = [
      {
        id: point.id,
        side: 'right',
        left: point.x + 12,
        top: point.y - NAME_HEIGHT / 2,
        width: w,
        height: NAME_HEIGHT,
      },
      {
        id: point.id,
        side: 'left',
        left: point.x - w - 12,
        top: point.y - NAME_HEIGHT / 2,
        width: w,
        height: NAME_HEIGHT,
      },
      {
        id: point.id,
        side: 'above',
        left: point.x - w / 2,
        top: point.y - NAME_HEIGHT - 10,
        width: w,
        height: NAME_HEIGHT,
      },
      { id: point.id, side: 'below', left: point.x - w / 2, top: point.y + 10, width: w, height: NAME_HEIGHT },
    ]
    const preferred = previous.get(point.id)?.side
    choices.sort((a, b) => Number(b.side === preferred) - Number(a.side === preferred))
    for (const box of choices) {
      if (box.left < 4 || box.top < 4 || box.left + box.width > width - 4 || box.top + box.height > height - 4) continue
      const space = padded(box)
      if (
        blocked.some((other) => other.id !== point.id && namesOverlap(space, other.box)) ||
        cells(space).some((key) => (grid.get(key) ?? []).some((other) => namesOverlap(space, other)))
      )
        continue
      result.push(box)
      occupy(space)
      break
    }
  }
  return result
}
