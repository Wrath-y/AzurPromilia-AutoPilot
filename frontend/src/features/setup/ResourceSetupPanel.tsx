import { useState } from 'react'
import { Download, ExternalLink, RefreshCw, PackageCheck } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { PRODUCT_OBT_MAP_RELEASE_URL } from '@/lib/product'
import { useAppRestart, useHealth, useResourceSetup, useResourceSetupStart, useResourceSetupCancel } from '@/lib/queries'

const sourceLink = (value: string) => {
  try { const url = new URL(value); return url.protocol === 'https:' && !url.username && !url.password ? url.href : null } catch { return null }
}
const sizeText = (bytes: number) => bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MiB` : `${Math.round(bytes / 1024)} KiB`
const phaseText = (phase?: string) => ({ downloading: '正在下载', archive: '正在下载资源包', downloading_archive: '正在下载资源包', resuming: '正在继续下载', cache_check: '正在检查已下载内容', retry_wait: '网络中断，正在重试', assembling: '正在生成地图', verifying: '正在校验', installing: '正在安装', completed: '已完成' })[phase ?? ''] ?? '正在准备地图'
const remainingText = (seconds?: number | null) => {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return ''
  return seconds < 60 ? `约 ${Math.max(1, Math.ceil(seconds))} 秒` : `约 ${Math.ceil(seconds / 60)} 分钟`
}

export function ResourceSetupPanel() {
  const query = useResourceSetup()
  const health = useHealth()
  const start = useResourceSetupStart()
  const cancel = useResourceSetupCancel()
  const restart = useAppRestart()
  const [selection, setSelection] = useState<string[] | null>(null)
  const [sourceChoice, setSourceChoice] = useState<string>('bwiki')
  const data = query.data
  const sources = data?.sources ?? [
    { id: 'bwiki', label: 'BWIKI（默认）', url: 'https://wiki.biligame.com/ap/', note: '从 BWIKI 官方瓦片 CDN 下载并本地拼图，国内网络推荐。' },
    { id: 'promilia_wiki', label: 'promilia.wiki', url: 'https://promilia.wiki/map', note: '通过 promilia.wiki 互动地图配方下载瓦片并本地拼图。' },
    { id: 'github', label: 'GitHub Release', url: PRODUCT_OBT_MAP_RELEASE_URL, note: '直接下载 GitHub 公测整图 PNG 并校验 SHA256，免拼图。' },
  ]
  const activeSource = sources.find((s) => s.id === sourceChoice) ?? sources[0]
  const packages = data?.packages.filter((item) => item.kind === 'map') ?? []
  const selected = selection ?? packages.filter((item) => item.available && !item.installed && !item.present).slice(0, 1).map((item) => item.id)
  const running = data?.status === 'running' || data?.status === 'cancelling'
  const locked = !data || data.readonly || data.busy || running || start.isPending
  const chosen = packages.filter((item) => selected.includes(item.id) && item.available && !item.installed)
  const error = query.error ?? start.error ?? cancel.error ?? restart.error
  // 冻结 EXE 才提供自动重启；源码模式只保留手动重启提示。
  const canRestart = data?.status === 'completed' && health.data?.build?.kind === 'frozen'
  return (
    <section aria-labelledby="resource-setup-heading" className="space-y-5">
      <header className="flex items-center justify-between gap-3">
        <h2 id="resource-setup-heading" className="text-xl font-semibold">下载地图</h2>
        <Button size="sm" variant="ghost" disabled={query.isFetching} onClick={() => void query.refetch()}><RefreshCw />重新检查</Button>
      </header>
      <p className="text-sm leading-relaxed text-muted-foreground">
        {health.data?.build?.kind === 'frozen' ? '运行环境已随程序提供，无需安装 Python 或 Node.js。' : '源码模式按锁文件安装环境；普通安装包会自带运行环境，无需手动配置。'}
        通用模板、图标、OCR 模型和地图坐标资料已随包提供，无需另行下载。
        首次使用只需下载至少一张地图；地图相互独立，可先选一张，完成后重启软件生效，不会自动开始巡航。
      </p>
      {error && <p role="alert" className="text-sm text-destructive">{error.message}</p>}
      {!data ? <p role="status" className="text-sm text-muted-foreground">正在检查资源…</p> : <>
        <div className="divide-y rounded-xl border px-4">
          {data.checks.filter((item) => item.key === 'maps').map((item) => <div key={item.key} className="flex items-start justify-between gap-4 py-3 text-sm">
            <div><p className="font-medium">{item.label}</p><p className="mt-1 text-xs text-muted-foreground">{item.detail}</p></div>
            <span className={item.available ? 'shrink-0 text-primary' : 'shrink-0 text-warning'}>{item.available ? '文件已找到' : '待准备'}</span>
          </div>)}
        </div>
        <p role="status" className="text-sm text-muted-foreground">{data.catalog_status === 'ready' ? '两张地图可分别准备，只需所选地图有有效底图即可使用；已保存的任务地图缺失时，请下载该图后重启，不会自动替换选择。' : data.hint}</p>
        {data.checks.some((item) => item.key !== 'maps' && !item.available) && <p role="alert" className="text-sm text-warning">随包文件缺失。通用模板、图标和 OCR 不通过此处下载，请重新解压完整安装包。</p>}
        {data.busy && <p className="text-sm text-warning">请先停止巡航，再安装资源。</p>}
        {data.readonly && <p className="text-sm text-warning">当前会话只读，不能安装资源。</p>}
        <div className="space-y-2 rounded-xl border p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-medium">下载源</p>
            <div className="flex flex-wrap gap-1.5" role="radiogroup" aria-label="地图下载源">
              {sources.map((src) => {
                const isSelected = src.id === activeSource.id
                return (
                  <button
                    key={src.id}
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    disabled={locked}
                    onClick={() => setSourceChoice(src.id)}
                    className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-50 ${
                      isSelected
                        ? 'border-primary bg-primary/10 text-primary'
                        : 'border-border bg-background text-muted-foreground hover:bg-accent hover:text-foreground'
                    }`}
                  >
                    {src.label}
                  </button>
                )
              })}
            </div>
          </div>
          <p className="text-xs text-muted-foreground">
            {activeSource.note}
            {sourceLink(activeSource.url) && (
              <a
                href={sourceLink(activeSource.url) ?? undefined}
                target="_blank"
                rel="noreferrer"
                className="ml-1.5 underline underline-offset-2"
              >
                {activeSource.url}
              </a>
            )}
          </p>
        </div>
        {packages.length > 0 && <div className="divide-y rounded-xl border px-4">
          {packages.map((item) => <label key={item.id} className="flex gap-3 py-4">
            <Checkbox aria-label={item.label} checked={selected.includes(item.id)} disabled={locked || !item.available || item.installed}
              onCheckedChange={(checked) => setSelection(checked ? [...selected.filter((id) => id !== item.id), item.id] : selected.filter((id) => id !== item.id))} />
            <div className="min-w-0 flex-1 space-y-1 text-sm">
              <p className="font-medium">{item.label}<span className="ml-2 text-xs text-muted-foreground">{item.version} · 安装后 {sizeText(item.size)}</span></p>
              {item.installed && <p className="text-xs text-primary">已安装并通过清单校验</p>}
              {!item.installed && item.present && <p className="text-xs text-primary">本地已有底图，可直接使用（无需重复下载；勾选后可重新校验完整性）</p>}
              <details className="text-xs text-muted-foreground" onClick={(event) => event.stopPropagation()}>
                <summary className="cursor-pointer">下载详情</summary>
                <p className="mt-2 break-all">资料来源：{sourceLink(item.source_url)
                  ? <a href={sourceLink(item.source_url) ?? undefined} target="_blank" rel="noreferrer" className="rounded-sm underline underline-offset-2 outline-none focus-visible:ring-[3px] focus-visible:ring-ring">{item.source_url}</a>
                  : item.source_url || '随程序提供'}</p>
                {data.progress.packages?.[item.id]?.source && <p>当前线路：{data.progress.packages[item.id].source}</p>}
                {data.progress.packages?.[item.id]?.archive_error && <p>资源包线路不可用，已尝试备用线路：{data.progress.packages[item.id].archive_error}</p>}
                {item.license_note && <p>{item.license_note}</p>}
              </details>
              {item.reason && <p className="text-xs text-warning">{item.reason}</p>}
              {data.progress.packages?.[item.id] && <div className="space-y-1 pt-2">
                <progress aria-label={`${item.label}下载进度`} className="h-2 w-full accent-primary" value={data.progress.packages[item.id].bytes} max={Math.max(1, data.progress.packages[item.id].total)} />
                <p className="text-xs text-muted-foreground">{sizeText(data.progress.packages[item.id].bytes)} / {sizeText(data.progress.packages[item.id].total)} · {data.progress.packages[item.id].status === 'waiting' ? '等待中' : data.progress.packages[item.id].status === 'verified' ? '校验完成' : phaseText(data.progress.packages[item.id].phase ?? data.progress.phase)}</p>
                {!!data.progress.packages[item.id].tiles_total && <p className="text-xs text-muted-foreground">已完成 {data.progress.packages[item.id].tiles_completed ?? 0} / {data.progress.packages[item.id].tiles_total} 块{data.progress.packages[item.id].tiles_cached ? ` · 复用 ${data.progress.packages[item.id].tiles_cached} 块` : ''}</p>}
              </div>}
            </div>
          </label>)}
        </div>}
        {running && <div role="status" className="space-y-2 rounded-xl border p-4">
          <p className="text-sm">{data.status === 'cancelling' ? '正在取消…' : phaseText(data.progress.phase)}</p>
          <progress className="h-2 w-full accent-primary" value={data.progress.bytes} max={Math.max(1, data.progress.total)} />
          <p className="text-xs text-muted-foreground">{sizeText(data.progress.bytes)} / {sizeText(data.progress.total)}{data.progress.tiles_total ? ` · 已完成 ${data.progress.tiles_completed ?? 0} / ${data.progress.tiles_total} 块` : ''}</p>
          <p className="text-xs text-muted-foreground">{data.progress.speed_bps != null && data.progress.speed_bps > 0 ? `${sizeText(data.progress.speed_bps)}/s` : '正在测量速度'}{remainingText(data.progress.eta_seconds) ? ` · 剩余${remainingText(data.progress.eta_seconds)}` : ''}{data.progress.tiles_cached ? ` · 复用 ${data.progress.tiles_cached} 块` : ''}</p>
        </div>}
        {data.error && <p role="alert" className="text-sm text-warning">{data.error}</p>}
        {data.status === 'completed' && <div role="status" className="space-y-2 text-sm text-primary">
          <p className="flex items-center gap-2"><PackageCheck className="size-4" />所选地图已准备完成。请退出并重新打开软件后使用，不会自动开始巡航。</p>
          {canRestart && <div className="flex flex-wrap items-center gap-3">
            <Button size="sm" variant="destructive" disabled={restart.isPending} onClick={() => restart.mutate()}>
              <RefreshCw />{restart.isPending ? '正在重启…' : '重启软件'}
            </Button>
            <p className="text-xs text-muted-foreground">点击后将自动启动新实例并关闭当前窗口；如未自动退出，请手动关闭。</p>
          </div>}
        </div>}
        <div className="flex flex-wrap items-center gap-3">
          <Button disabled={locked || !chosen.length || data.catalog_status !== 'ready'} onClick={() => start.mutate({ packageIds: chosen.map((item) => item.id), source: activeSource.id })}><Download />{data.status !== 'completed' && (data.progress.tiles_completed ?? 0) > 0 ? '继续下载' : (chosen.length > 0 && chosen.every((item) => item.present) ? '校验所选地图' : '下载所选地图')}</Button>
          <a
            href={PRODUCT_OBT_MAP_RELEASE_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex h-9 items-center gap-1.5 rounded-md border px-3 text-sm font-medium text-foreground transition-colors hover:bg-accent"
          >
            <ExternalLink className="size-4" />
            前往 GitHub 下载大地图包
          </a>
          {running && <Button variant="outline" disabled={cancel.isPending || data.status === 'cancelling'} onClick={() => cancel.mutate()}>取消</Button>}
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground">下载后会校验文件完整性，再拼接与安装地图；不会覆盖你已有的不同版本资源，也不改动你的配置和记录。也可从 GitHub 下载整张底图后直接放入程序目录下的 <code className="font-mono">assets\map\</code> 文件夹，或在地图页的"地图管理"里导入。</p>
      </>}
    </section>
  )
}
