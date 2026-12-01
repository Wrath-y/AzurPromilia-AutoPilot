import type { FixedEggCatalog, FixedEggSite, MapPointDetails } from '@/lib/types'

export const FIXED_EGG_NOTE = '来源目录参考，非本轮发现或实测；不计入发现数量。此来源快照不保证覆盖全部巢穴。'

/** 与发现position门控分离；只接受完整、有限且无重复身份的参考目录。 */
export function fixedEggSites(catalog?: FixedEggCatalog): FixedEggSite[] {
  if (catalog?.status !== 'ready' || catalog.coverage !== 'source_snapshot_not_exhaustive' || !Array.isArray(catalog.egg_sites))
    return []
  const ids = new Set<string>()
  for (const site of catalog.egg_sites) {
    if (!site || typeof site.site_id !== 'string' || !site.site_id || ids.has(site.site_id) ||
      typeof site.name !== 'string' || !Array.isArray(site.position) || site.position.length !== 2 ||
      !site.position.every((value) => typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= 1e12) ||
      !(typeof site.source_id === 'string' || (typeof site.source_id === 'number' && Number.isFinite(site.source_id)))) return []
    ids.add(site.site_id)
  }
  return catalog.egg_sites
}

export function fixedEggPoint(mid: string, site: FixedEggSite, sourceUrl?: string): MapPointDetails {
  return {
    id: site.site_id, mapId: mid, kind: 'egg-site', name: site.name || site.site_id,
    x: site.position[0], y: site.position[1], category: '已知蛋巢穴 · 来源目录参考',
    source: sourceUrl || '来源目录（网址未提供）',
    details: { 记录性质: '目录参考，非本轮发现或实测', 来源条目: String(site.source_id), 覆盖范围: '来源快照，不保证完整' },
  }
}

/** 只解释服务端关联白名单；不使用catalog_position恢复正式发现坐标。 */
export function fixedSiteAssociationText(value: unknown): string | null {
  if (!value || typeof value !== 'object' || !('kind' in value) || value.kind !== 'catalog_association' ||
    !('status' in value) || typeof value.status !== 'string') return null
  switch (value.status) {
    case 'associated': return `服务端关联到来源目录站点${'fixed_site_id' in value && typeof value.fixed_site_id === 'string' ? ` ${value.fixed_site_id}` : 'site_id' in value && typeof value.site_id === 'string' ? ` ${value.site_id}` : ''}；目录关联推测，坐标来自固定站点目录，不是实测坐标。`
    case 'ambiguous': return '邻近多个来源目录巢穴，关联待复核；不据此设置发现坐标。'
    case 'bearing_candidates': return '仅有方向证据对应目录候选，尚未确定巢穴；不据此设置发现坐标。'
    case 'unlocated': return '位置证据不足，尚不能关联来源目录巢穴。'
    case 'unmatched': return '未匹配来源目录巢穴；来源快照不完整，不据此排除发现。'
    default: return null
  }
}
