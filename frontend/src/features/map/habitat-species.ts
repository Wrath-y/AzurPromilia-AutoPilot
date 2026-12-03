import type { Habitat, HabitatSpecies, MapGeometry, Spawn } from '@/lib/types'

export const probabilityText = (value: number | null | undefined) =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 100 ? `${value}%` : '概率未知'

export function habitatForSpawn(point: Spawn, geometry: MapGeometry): Habitat | undefined {
  if (point.habitat) return point.habitat
  const matches = (geometry.habitat_catalog?.habitats ?? []).filter((site) =>
    Math.hypot(point.x - site.position[0], point.y - site.position[1]) <= 1)
  return matches.length === 1 ? matches[0] : undefined
}

export function selectedPortrait(site: Habitat | undefined, selected: string[]): HabitatSpecies | undefined {
  return site?.species.find((species) => selected.includes(species.species_id))
}

export function speciesForDiscovery(
  geometry: MapGeometry | undefined,
  siteId?: string | null,
  position?: [number, number] | null,
  fixedSiteLabel?: string | null,
): HabitatSpecies[] {
  const isInternalTag = (name?: string | null) => {
    const low = (name ?? '').trim().toLowerCase()
    return !low || low === 'special' || low === 'special_kibo' || low === 'egg'
  }
  const habitats = geometry?.habitat_catalog?.habitats ?? []
  const bySite = siteId ? habitats.find((site) => site.site_ids.includes(siteId)) : undefined
  if (bySite && bySite.species.length > 0) return bySite.species.filter((s) => !isInternalTag(s.name))

  const result: HabitatSpecies[] = []
  const seen = new Set<string>()
  const label = fixedSiteLabel?.trim()
  if (label && !isInternalTag(label)) {
    let matched: HabitatSpecies | undefined
    for (const h of habitats) {
      matched = h.species.find((s) => s.name === label)
      if (matched) break
    }
    seen.add(label)
    result.push(
      matched
        ? { ...matched, probability_percent: null, time_label: '关联目录站点' }
        : { species_id: `site:${label}`, name: label, portrait_key: '', probability_percent: null, time_label: '关联目录站点' },
    )
  }

  if (position && position.length === 2 && Number.isFinite(position[0]) && Number.isFinite(position[1])) {
    let best: Habitat | undefined
    let bestDist = 120
    for (const site of habitats) {
      const dist = Math.hypot(position[0] - site.position[0], position[1] - site.position[1])
      if (dist <= bestDist) {
        bestDist = dist
        best = site
      }
    }
    if (best) {
      for (const sp of best.species) {
        if (seen.has(sp.name)) continue
        seen.add(sp.name)
        result.push(sp)
      }
    }
  }
  return result
}

/** 同一栖息地多个物种共享一个显示点；保留旧point身份只用于导航/访问。 */
export function displaySpawns(geometry: MapGeometry): Spawn[] {
  const seen = new Set<string>()
  const points = geometry.spawns.filter((point) => {
    const site = habitatForSpawn(point, geometry)
    const key = site?.habitat_id ?? `${point.x}:${point.y}`
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
  for (const habitat of geometry.habitat_catalog?.habitats ?? []) {
    if (seen.has(habitat.habitat_id)) continue
    seen.add(habitat.habitat_id)
    points.push({ point_id: habitat.habitat_id, markType: 0, name: '奇波栖息地', category: '来源目录',
      x: habitat.position[0], y: habitat.position[1], habitat })
  }
  return points
}
