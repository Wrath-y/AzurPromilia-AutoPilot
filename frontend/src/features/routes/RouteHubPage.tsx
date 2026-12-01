import { ExternalLink, Globe, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { Button } from '@/components/ui/button'

export const ROUTE_HUB_URL = 'https://ap.88480721.xyz/'

export function RouteHubPage() {
  const [reloadKey, setReloadKey] = useState(0)
  const [loaded, setLoaded] = useState(false)
  const isDark = typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
  const iframeSrc = `${ROUTE_HUB_URL}?theme=${isDark ? 'dark' : 'light'}&_r=${reloadKey}`

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <div className="flex shrink-0 items-center justify-between gap-3 border-b bg-card px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <Globe className="size-4 shrink-0 text-primary" />
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold leading-tight text-foreground">APAP线路库</h1>
            <p className="truncate text-[11px] text-muted-foreground">
              在线浏览与下载玩家分享的 APAP 线路、上传线路或提交报错诊断包（ap.88480721.xyz）
            </p>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <Button
            size="sm"
            variant="outline"
            className="h-7 text-xs"
            onClick={() => {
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
