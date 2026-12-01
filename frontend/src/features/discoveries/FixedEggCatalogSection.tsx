import { useState } from 'react'
import { Section } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { mapController } from '@/features/map/controller'
import { useUi } from '@/stores/ui'
import type { FixedEggCatalog } from '@/lib/types'
import { fixedEggPoint, fixedEggSites } from './fixed-egg-catalog'

/** 复用发现页已有eggs响应；目录不参与正式发现、隐藏或计数。 */
export function FixedEggCatalogSection({ mid, catalog, loading, failed }: {
  mid: string
  catalog?: FixedEggCatalog
  loading: boolean
  failed: boolean
}) {
  const [expanded, setExpanded] = useState(false)
  const sites = fixedEggSites(catalog)
  const ready = catalog?.status === 'ready' && sites === catalog.egg_sites
  return (
    <Section title="已知蛋巢穴">
      <details className="rounded-xl border border-border/60 bg-muted/15 px-3 py-2.5" onToggle={(event) => setExpanded(event.currentTarget.open)}>
        <summary className="cursor-pointer rounded-sm text-xs font-medium text-foreground/85 outline-none focus-visible:ring-[3px] focus-visible:ring-ring">
          {ready ? `查看参考点位（${sites.length} 个）` : '暂无参考点位'}
        </summary>
        {expanded && <div className="mt-2.5 space-y-2 border-t border-border/50 pt-2.5">
          {loading && <p className="text-xs text-muted-foreground">加载中…</p>}
          {failed && <p role="status" className="text-xs text-warning">参考点位读取失败。</p>}
          {!loading && !ready && <p className="text-xs text-muted-foreground">当前地图暂无已知蛋巢穴点位。</p>}
          {ready && <>
            {!sites.length && <p className="text-xs text-muted-foreground">当前地图暂无已知蛋巢穴点位。</p>}
            <div className="divide-y divide-border/50" role="list" aria-label="已知蛋巢穴参考点">
              {sites.map((site) => <div key={site.site_id} role="listitem" className="flex items-center gap-2 py-2">
                <div className="min-w-0 flex-1 text-xs">
                  <p className="truncate font-medium">{site.name || site.site_id}</p>
                  <p className="mt-0.5 font-mono text-[11px] text-muted-foreground tabular-nums">{site.position[0].toFixed(1)}, {site.position[1].toFixed(1)}</p>
                </div>
                <Button size="sm" variant="ghost" className="h-7 px-2 text-xs" aria-label={`查看巢穴参考点 ${site.name || site.site_id}`}
                  onClick={() => {
                    const ui = useUi.getState()
                    if (ui.mapId !== mid) return
                    ui.setFollowPlayer(false)
                    ui.selectMapPoint(fixedEggPoint(mid, site, catalog.source_url))
                    mapController.flyTo(...site.position)
                  }}>定位</Button>
              </div>)}
            </div>
          </>}
        </div>}
      </details>
    </Section>
  )
}
