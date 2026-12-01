import L from 'leaflet'

/* 世界坐标 ↔ Leaflet。
 * 世界约定（与 skibo/ui/pages/reviewer/canvas.py、src/map/map_tiles.py 一致）：
 *   原点在底图中心，Y 轴向上，范围 [-W/2, W/2] × [-H/2, H/2]。
 * Leaflet CRS.Simple：latLng = [y, x]（lat 即世界 Y）。
 * 变换让 zoom=0 时整个世界恰好是 1 块 T 像素瓦片，于是 zoom=z 时是 2^z × 2^z 块，
 * 与 cache/map_tiles/<mid>/<z>/<tx>_<ty> 的金字塔编号一一对应（tx 向右、ty 向下）。
 */
export function makeWorldCrs(W: number, H: number, tile: number): L.CRS {
  return L.extend({}, L.CRS.Simple, {
    transformation: new L.Transformation(tile / W, tile / 2, -tile / H, tile / 2),
  }) as L.CRS
}

export const toLatLng = (x: number, y: number) => L.latLng(y, x)

export const worldBounds = (W: number, H: number) => L.latLngBounds(L.latLng(-H / 2, -W / 2), L.latLng(H / 2, W / 2))
