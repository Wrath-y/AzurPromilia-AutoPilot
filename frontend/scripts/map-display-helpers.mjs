/* global document, window */
/** 测试专用：从原生瓦片world rect还原全图投影，不把单块512瓦片当整张底图。 */
export function readDisplayTileRect(mid) {
  const container = document.querySelector('.leaflet-container')
  if (!container) return null
  const map = container.getBoundingClientRect()
  const candidates = [...container.querySelectorAll('img.leaflet-tile-loaded, .leaflet-base-image-pane img.leaflet-image-layer')].flatMap((tile) => {
    const match = new URL(tile.currentSrc || tile.src, window.location.href).pathname.match(/\/maps\/([^/]+)\/tiles\/(\d+)\/(\d+)\/(\d+)$/)
    if (!match || (mid && decodeURIComponent(match[1]) !== mid) || !tile.complete || tile.naturalWidth !== 512 || tile.naturalHeight !== 512) return []
    const z = Number(match[2]), x = Number(match[3]), y = Number(match[4]), n = 2 ** z
    if (z > 4 || x >= n || y >= n) return []
    const rect = tile.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0 || rect.right <= map.left || rect.left >= map.right || rect.bottom <= map.top || rect.top >= map.bottom) return []
    const left = rect.left - x * rect.width, top = rect.top - y * rect.height
    return [{ x: left, y: top, left, top, width: rect.width * n, height: rect.height * n,
      right: left + rect.width*n, bottom: top + rect.height*n, mid: decodeURIComponent(match[1]), z,
      nativeRect: { x, y, n }, src: tile.currentSrc || tile.src }]
  })
  if (!candidates.length) return null
  // 常驻 z0 参与坐标交叉核对，但报告可见的最高原生层，不能把粗底当作 z4 证据。
  const reference = candidates.reduce((best, rect) => rect.z > best.z ? rect : best)
  if (candidates.some((rect) => rect.mid !== reference.mid ||
    Math.abs(rect.left-reference.left) > 2 || Math.abs(rect.top-reference.top) > 2 ||
    Math.abs(rect.width-reference.width) > 2 || Math.abs(rect.height-reference.height) > 2)) return null
  return { ...reference, loadedTiles: candidates.length }
}

export async function waitMapDisplay(page, mid) {
  for (let i = 0; i < 300; i++) {
    const rect = await page.evaluate(readDisplayTileRect, mid)
    if (rect) return rect
    await page.waitForTimeout(25)
  }
  throw new Error('有效512地图瓦片/原生世界矩形未就绪：' + (mid ?? '当前地图'))
}

export async function mapDisplayRect(page, mid) {
  return waitMapDisplay(page, mid)
}
