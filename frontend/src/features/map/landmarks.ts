export type LandmarkKind = 'teleport' | 'boss'
/** 与实际标记和图例共用；目录符号不是实测落点。 */
export const landmarkPalette = (kind: LandmarkKind, teleportColor = '#78c8ff') => ({
  rim: kind === 'boss' ? '#ff5964' : teleportColor,
  core: kind === 'boss' ? '#e05a5a' : '#3d8fe0',
  outline: '#0a1425',
  separator: '#ffffff',
})

export function landmarkSymbol(kind: LandmarkKind, teleportColor?: string) {
  const palette = landmarkPalette(kind, teleportColor)
  const symbol = document.createElement('span')
  symbol.className = 'map-landmark-symbol'
  symbol.setAttribute('aria-hidden', 'true')
  for (const [key, value] of Object.entries(palette)) symbol.style.setProperty('--landmark-' + key, value)
  const separator = document.createElement('span')
  separator.className = 'map-landmark-white'
  const core = document.createElement('span')
  core.className = 'map-landmark-core'
  separator.appendChild(core)
  symbol.appendChild(separator)
  return symbol
}

/** Leaflet的tab/role不等于自定义click处理；显式绑定Enter/空格并支持卸载。 */
export function bindLandmarkKeys(element: HTMLElement, activate: () => void) {
  const listener = (event: KeyboardEvent) => {
    if (event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    event.stopPropagation()
    if (!event.repeat) activate()
  }
  element.addEventListener('keydown', listener)
  return () => element.removeEventListener('keydown', listener)
}
