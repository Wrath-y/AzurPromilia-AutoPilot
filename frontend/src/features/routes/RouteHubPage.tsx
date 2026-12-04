import { ExternalLink, Globe, RefreshCw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api'
import { PRODUCT_VERSION } from '@/lib/product'
import type { Route } from '@/lib/types'
import { useUi, type RouteHubIntent } from '@/stores/ui'

export const ROUTE_HUB_URL = 'https://ap.88480721.xyz/'
const ROUTE_HUB_ORIGIN = 'https://ap.88480721.xyz'
const CLIENT_APP_VERSION = PRODUCT_VERSION

async function collectAllLocalRoutes(extra?: { mapId: string; route: Route }) {
  const maps = await api.maps()
  const mapsPayload: Record<string, { routes: Route[] }> = {}
  for (const m of maps) {
    try {
      const res = await api.routes(m.id)
      mapsPayload[m.id] = { routes: [...(res.route_store?.routes ?? [])] }
    } catch {
      // ignore unready maps
    }
  }
  if (extra) {
    const bucket = mapsPayload[extra.mapId] ?? (mapsPayload[extra.mapId] = { routes: [] })
    const idx = bucket.routes.findIndex((r) => r.id === extra.route.id)
    if (idx >= 0) bucket.routes[idx] = extra.route
    else bucket.routes.unshift(extra.route)
  }
  return { schema_version: 2, maps: mapsPayload }
}

export function RouteHubPage() {
  const intent = useUi((s) => s.routeHubIntent)
  const setIntent = useUi((s) => s.setRouteHubIntent)
  const queryClient = useQueryClient()
  const iframeRef = useRef<HTMLIFrameElement>(null)
  const pendingIntentRef = useRef<RouteHubIntent>(intent)
  const hubReadyRef = useRef(false)
  const [reloadKey, setReloadKey] = useState(0)
  const [loaded, setLoaded] = useState(false)

  const sendPrefillIfReady = async () => {
    const pending = pendingIntentRef.current
    const win = iframeRef.current?.contentWindow
    if (!pending || !win || !hubReadyRef.current) return
    pendingIntentRef.current = null
    if (pending.action === 'upload_diag') {
      win.postMessage(
        {
          type: 'apap:prefill-diag-upload',
          filename: pending.filename,
          bytes: pending.bytes,
          title: pending.title,
          description: pending.description,
          category: pending.category,
          appVersion: CLIENT_APP_VERSION,
        },
        ROUTE_HUB_ORIGIN,
      )
      return
    }
    try {
      const bundleDoc = await collectAllLocalRoutes({ mapId: pending.mapId, route: pending.route })
      win.postMessage(
        {
          type: 'apap:prefill-upload',
          mapId: pending.mapId,
          focusMapId: pending.mapId,
          focusRouteId: pending.route.id,
          route: pending.route,
          document: pending.document,
          bundleDoc,
          filename: pending.filename,
          appVersion: CLIENT_APP_VERSION,
        },
        ROUTE_HUB_ORIGIN,
      )
    } catch {
      win.postMessage(
        {
          type: 'apap:prefill-upload',
          mapId: pending.mapId,
          route: pending.route,
          document: pending.document,
          filename: pending.filename,
          appVersion: CLIENT_APP_VERSION,
        },
        ROUTE_HUB_ORIGIN,
      )
    }
  }

  useEffect(() => {
    if (intent) {
      pendingIntentRef.current = intent
      setIntent(null)
      void sendPrefillIfReady()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intent, setIntent])

  useEffect(() => {
    const onMessage = async (event: MessageEvent) => {
      if (event.origin !== ROUTE_HUB_ORIGIN) return
      const targetWin = iframeRef.current?.contentWindow
      if (!targetWin || event.source !== targetWin) return
      const data = event.data
      if (!data || typeof data !== 'object' || typeof data.type !== 'string') return

      if (data.type === 'apap:hub-ready') {
        hubReadyRef.current = true
        await sendPrefillIfReady()
        return
      }

      if (data.type === 'apap:request-local-routes') {
        const requestId = data.requestId
        try {
          const bundleDoc = await collectAllLocalRoutes()
          targetWin.postMessage(
            {
              type: 'apap:local-routes',
              requestId,
              ok: true,
              appVersion: CLIENT_APP_VERSION,
              bundleDoc,
            },
            ROUTE_HUB_ORIGIN,
          )
        } catch (err) {
          targetWin.postMessage(
            {
              type: 'apap:local-routes',
              requestId,
              ok: false,
              error: err instanceof Error ? err.message : '读取本地线路失败',
            },
            ROUTE_HUB_ORIGIN,
          )
        }
        return
      }

      if (data.type === 'apap:import-routes') {
        const requestId = data.requestId
        const items = Array.isArray(data.routes) ? data.routes : []
        const conflictMode: 'ask' | 'overwrite' | 'copy' =
          data.conflictMode === 'overwrite' || data.conflictMode === 'copy' ? data.conflictMode : 'ask'

        try {
          // 1. 校验目标地图白名单，预检每条线路并加载对应地图的本地已有线路
          const allowedMaps = new Set((await api.maps()).map((m) => m.id))
          const prepared: { item: any; targetMap: string; route: Route }[] = []
          const existingByMap = new Map<string, Route[]>()

          for (const item of items) {
            const doc = item?.document
            if (!doc || typeof doc !== 'object') continue
            const targetMap = String(item.map_id || doc.map_id || 'sprout_valley').trim()
            if (!allowedMaps.has(targetMap)) {
              throw new Error(`不支持的目标地图：${targetMap || '(空)'}`)
            }
            const checked = await api.routeImport(targetMap, doc)
            prepared.push({ item, targetMap, route: { ...checked.route } })
            if (!existingByMap.has(targetMap)) {
              const store = await api.routes(targetMap)
              existingByMap.set(targetMap, store.route_store?.routes ?? [])
            }
          }

          // 2. 检测与本地非默认线路的冲突（同 ID、同 hub_<id> 或同名）
          const conflicts: { id: string; title: string; existingId: string; existingName: string }[] = []
          const matchMap = new Map<number, Route>()

          prepared.forEach((p, idx) => {
            const existingList = existingByMap.get(p.targetMap) ?? []
            const hubId = `hub_${String(p.item.id || '')}`
            const desiredName = (p.route.name || p.item.title || '').trim()
            const matched = existingList.find(
              (r) =>
                !r.is_default &&
                (r.id === p.route.id || r.id === hubId || (desiredName && (r.name || '').trim() === desiredName)),
            )
            if (matched) {
              matchMap.set(idx, matched)
              conflicts.push({
                id: String(p.item.id || ''),
                title: desiredName || matched.name,
                existingId: matched.id,
                existingName: matched.name,
              })
            }
          })

          if (conflictMode === 'ask' && conflicts.length > 0) {
            targetWin.postMessage(
              {
                type: 'apap:import-result',
                requestId,
                ok: true,
                needsResolution: true,
                conflicts,
              },
              ROUTE_HUB_ORIGIN,
            )
            return
          }

          // 3. 按用户选择执行覆盖或新建单独线路
          const affectedMaps = new Set<string>()
          const importedNames: string[] = []
          prepared.forEach((p, idx) => {
            const existingList = existingByMap.get(p.targetMap) ?? []
            const matched = matchMap.get(idx)
            const routeToSave: Route = { ...p.route }
            delete routeToSave.is_default

            if (matched && conflictMode === 'overwrite') {
              routeToSave.id = matched.id
            } else if (matched && conflictMode === 'copy') {
              routeToSave.id = `hub_${String(p.item.id || 'r')}_${Date.now().toString(36).slice(-4)}${idx}`
              const baseName = (routeToSave.name || p.item.title || '导入线路').trim()
              const usedNames = new Set(existingList.map((r) => (r.name || '').trim()))
              let candidate = `${baseName} (2)`
              let n = 2
              while (usedNames.has(candidate)) {
                n += 1
                candidate = `${baseName} (${n})`
              }
              routeToSave.name = candidate
            } else if (p.route.is_default || /^\d{3,6}$/.test(String(routeToSave.id || ''))) {
              routeToSave.id = `hub_${String(p.item.id || Date.now())}`
            }

            p.route = routeToSave
          })

          for (const p of prepared) {
            await api.routeSave(p.targetMap, p.route, false)
            affectedMaps.add(p.targetMap)
            importedNames.push(p.route.name || p.item.title || p.route.id)
          }

          for (const mid of affectedMaps) {
            await queryClient.invalidateQueries({ queryKey: ['routes', mid] })
          }
          targetWin.postMessage(
            {
              type: 'apap:import-result',
              requestId,
              ok: true,
              count: importedNames.length,
              names: importedNames,
            },
            ROUTE_HUB_ORIGIN,
          )
        } catch (err) {
          targetWin.postMessage(
            {
              type: 'apap:import-result',
              requestId,
              ok: false,
              error: err instanceof Error ? err.message : '导入本地线路失败',
            },
            ROUTE_HUB_ORIGIN,
          )
        }
      }
    }

    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queryClient])

  const isDark = typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
  const params = new URLSearchParams({ embed: 'apap', theme: isDark ? 'dark' : 'light', _r: String(reloadKey) })
  const iframeSrc = `${ROUTE_HUB_URL}?${params.toString()}`

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <div className="flex shrink-0 items-center justify-between gap-3 border-b bg-card px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <Globe className="size-4 shrink-0 text-primary" />
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold leading-tight text-foreground">APAP线路库</h1>
            <p className="truncate text-[11px] text-muted-foreground">
              已开启软件直连模式：支持一键无感导入（冲突可选覆盖/新建）、勾选本地多条上传与文件夹管理
            </p>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <Button
            size="sm"
            variant="outline"
            className="h-7 text-xs"
            onClick={() => {
              hubReadyRef.current = false
              setLoaded(false)
              setReloadKey((k) => k + 1)
            }}
          >
            <RefreshCw className="size-3.5" />
            刷新
          </Button>
          <Button size="sm" variant="outline" className="h-7 text-xs" asChild>
            <a href={ROUTE_HUB_URL} target="_blank" rel="noreferrer">
              <ExternalLink className="size-3.5" />
              浏览器打开
            </a>
          </Button>
        </div>
      </div>

      <div className="relative min-h-0 flex-1 bg-background">
        {!loaded && (
          <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center bg-background/80 text-xs text-muted-foreground">
            正在加载 APAP线路库…
          </div>
        )}
        <iframe
          ref={iframeRef}
          key={reloadKey}
          src={iframeSrc}
          title="APAP线路库"
          className="h-full w-full border-0"
          onLoad={() => setLoaded(true)}
          allow="clipboard-write"
        />
      </div>
    </div>
  )
}
