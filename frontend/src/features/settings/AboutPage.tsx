import { useEffect, useRef, useState } from 'react'
import { Copy, Download, ExternalLink, FolderSearch, RefreshCw, X } from 'lucide-react'
import { BrandMark } from '@/components/shell/BrandMark'
import { BrandWordmark } from '@/components/shell/BrandWordmark'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { confirmAction } from '@/lib/dialogs'
import { api, ApiError } from '@/lib/api'
import { useEnvironment } from '@/lib/queries'
import type { GithubUpdateCheckResponse, GithubUpdateDownloadStatus } from '@/lib/types'
import {
  PRODUCT_NAME,
  PRODUCT_OBT_MAP_RELEASE_URL,
  PRODUCT_QQ_GROUP,
  PRODUCT_QQ_URL,
  PRODUCT_RELEASES_URL,
  PRODUCT_REPOSITORY,
  PRODUCT_SHORT_NAME,
  PRODUCT_VERSION,
} from '@/lib/product'
import { useUi } from '@/stores/ui'

const statusLabel = { present: '文件存在', missing: '缺失', empty: '空文件', unreadable: '不可读取' }

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
}

/** 只读环境身份独立于任务schema；默认摘要脱敏，路径由用户显式展开。 */
export function AboutPage() {
  const query = useEnvironment()
  const data = query.data
  const [paths, setPaths] = useState(false)
  const [message, setMessage] = useState('')
  const [experimentMessage, setExperimentMessage] = useState('')
  const [updateChecking, setUpdateChecking] = useState(false)
  const [updateApplying, setUpdateApplying] = useState(false)
  const [updateApplyMessage, setUpdateApplyMessage] = useState('')
  const [updateError, setUpdateError] = useState('')
  const [updateInfo, setUpdateInfo] = useState<GithubUpdateCheckResponse | null>(null)
  const [downloadStatus, setDownloadStatus] = useState<GithubUpdateDownloadStatus | null>(null)
  const experimentalUnlocked = useUi((state) => state.experimentalUnlocked)
  const versionClicks = useRef({ count: 0, last: 0 })

  useEffect(() => {
    if (downloadStatus?.status !== 'downloading') return
    const timer = window.setInterval(() => {
      void api
        .updatesDownloadStatus()
        .then((next) => setDownloadStatus(next))
        .catch(() => {})
    }, 600)
    return () => window.clearInterval(timer)
  }, [downloadStatus?.status])

  const checkUpdates = async () => {
    setUpdateChecking(true)
    setUpdateError('')
    try {
      const result = await api.updatesCheck()
      setUpdateInfo(result)
    } catch (err) {
      setUpdateError(err instanceof Error ? err.message : '检查更新失败，请稍后重试。')
    } finally {
      setUpdateChecking(false)
    }
  }

  const startDownload = async (url: string, name: string) => {
    setUpdateError('')
    try {
      const next = await api.updatesDownloadStart(url, name)
      setDownloadStatus(next)
    } catch (err) {
      setUpdateError(err instanceof Error ? err.message : '启动下载失败。')
    }
  }

  const cancelDownload = async () => {
    try {
      const next = await api.updatesDownloadCancel()
      setDownloadStatus(next)
    } catch {
      // ignore cancel errors
    }
  }

  const applyUpdate = async () => {
    if (
      !(await confirmAction(
        '即将关闭当前程序、自动覆盖新版本程序文件并重新启动。已有大地图底图、个人配置和巡航记录会被保留。确认立即更新？',
        {
          title: '安装更新并重启',
          confirmText: '立即更新并重启',
        },
      ))
    )
      return
    setUpdateApplying(true)
    setUpdateError('')
    setUpdateApplyMessage('')
    try {
      const res = await api.updatesApply()
      setUpdateApplyMessage(res.message || '正在应用更新并重启程序…')
    } catch (err) {
      setUpdateError(err instanceof Error ? err.message : '应用更新失败，可手动解压下载包。')
      setUpdateApplying(false)
    }
  }

  const activateVersion = () => {
    if (useUi.getState().experimentalUnlocked) return
    const now = performance.now()
    const previous = versionClicks.current
    const count = previous.count > 0 && now - previous.last <= 2000 ? previous.count + 1 : 1
    versionClicks.current = { count, last: now }
    if (count === 7) {
      versionClicks.current = { count: 0, last: 0 }
      useUi.getState().setExperimentalUnlocked(true)
      setExperimentMessage('已解锁实验性选项，仅本次运行有效。')
    }
  }
  const closeExperimental = () => {
    versionClicks.current = { count: 0, last: 0 }
    useUi.getState().setExperimentalUnlocked(false)
    setExperimentMessage('已关闭实验入口。')
  }
  const [exportingDiag, setExportingDiag] = useState(false)
  const exportDiag = async () => {
    if (exportingDiag) return
    setExportingDiag(true)
    setMessage('')
    try {
      const res = await api.exportDiagnostics({ run_id: null, open_folder: true })
      const sizeMb = (res.size_bytes / (1024 * 1024)).toFixed(2)
      if (!res.opened_folder) {
        const blob = await api.downloadExportBlob(res.filename)
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = res.filename
        a.click()
        setTimeout(() => URL.revokeObjectURL(url), 1000)
      }
      setMessage(
        `已导出诊断包 ${res.filename}（${sizeMb} MiB，共 ${res.file_count} 个文件${res.truncated ? '，超出体积上限部分已跳过' : ''}）${res.opened_folder ? '，已在文件夹中选中。' : '。'}`,
      )
    } catch (err) {
      setMessage(err instanceof Error ? err.message : '导出诊断包失败。')
    } finally {
      setExportingDiag(false)
    }
  }
  const copy = async (full = false) => {
    if (!data || stale) return
    if (
      full &&
      !(await confirmAction('完整信息包含本机绝对路径，分享或截图前请注意隐私。确认复制？', {
        title: '复制本机路径',
        confirmText: '复制完整信息',
      }))
    )
      return
    try {
      const text = full
        ? data.redacted_summary + '\n本机路径（用户显式复制）\n' + JSON.stringify(data.paths, null, 2)
        : data.redacted_summary
      await navigator.clipboard.writeText(text)
      setMessage(full ? '已复制完整信息（含本机路径），分享前注意隐私。' : '已复制脱敏摘要。')
    } catch {
      setMessage('复制失败，可以手动选择文本复制。')
    }
  }
  const kind = data?.build.kind === 'frozen' ? '冻结目录包' : '开发源码'
  const stale = !!query.error && !!data
  const primaryZipAsset = updateInfo?.assets.find((a) => a.name.toLowerCase().endsWith('.zip'))
  const downloadPercent =
    downloadStatus && downloadStatus.total_bytes > 0
      ? Math.min(100, Math.round((downloadStatus.downloaded_bytes / downloadStatus.total_bytes) * 100))
      : 0

  return (
    <section aria-labelledby="environment-heading" data-environment-page>
      <h2 id="environment-heading" className="text-xl font-semibold tracking-tight">
        关于与诊断
      </h2>
      <div className="mt-6 flex items-center gap-4">
        <BrandMark size={80} className="shrink-0" />
        <div className="min-w-0">
          <BrandWordmark large className="max-w-full" />
          <p className="mt-2 break-words text-xs text-muted-foreground">
            {PRODUCT_NAME} ({PRODUCT_SHORT_NAME}) · 蓝色星原：旅谣自动巡航与特殊奇波发现工作台
          </p>
        </div>
      </div>

      <dl className="mt-6 grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-5 gap-y-3 text-sm">
        <dt className="text-muted-foreground">当前版本</dt>
        <dd className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={activateVersion}
            aria-label={`版本 ${PRODUCT_VERSION}`}
            className="rounded-md px-2 py-1 font-mono text-sm tabular-nums outline-none transition-colors hover:bg-accent focus-visible:ring-[3px] focus-visible:ring-ring"
          >
            {PRODUCT_VERSION}
          </button>
          <Badge tone="neutral">AGPL-3.0</Badge>
        </dd>
        <dt className="text-muted-foreground">GitHub 仓库</dt>
        <dd data-product-repository={PRODUCT_REPOSITORY}>
          <a
            href={PRODUCT_REPOSITORY}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 rounded-sm text-foreground underline underline-offset-4 outline-none hover:text-primary focus-visible:ring-[3px] focus-visible:ring-ring"
          >
            xeKapw/AzurPromilia-AutoPilot
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </dd>
        <dt className="text-muted-foreground">交流 QQ 群</dt>
        <dd>
          <a
            href={PRODUCT_QQ_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 rounded-sm font-mono text-foreground underline underline-offset-4 outline-none hover:text-primary focus-visible:ring-[3px] focus-visible:ring-ring"
          >
            {PRODUCT_QQ_GROUP}
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
          <span className="ml-2 text-xs text-muted-foreground">点击直接加群反馈与交流</span>
        </dd>
      </dl>

      {experimentalUnlocked && (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button type="button" variant="outline" size="sm" onClick={closeExperimental}>
            关闭实验入口
          </Button>
          <span className="text-xs text-muted-foreground">仅本次运行有效。</span>
        </div>
      )}
      <p role="status" aria-live="polite" className="mt-2 text-xs text-muted-foreground">
        {experimentMessage}
      </p>

      <div className="mt-6 rounded-xl border p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-medium">版本更新与资源（GitHub 源）</h3>
            <p className="mt-0.5 text-xs text-muted-foreground">
              直接检查官方 GitHub Releases 最新版本，并可一键下载更新包到本地目录。
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" variant="outline" size="sm" disabled={updateChecking} onClick={() => void checkUpdates()}>
              <RefreshCw className={updateChecking ? 'animate-spin' : ''} />
              {updateChecking ? '检查中…' : '检查更新'}
            </Button>
            <a
              href={PRODUCT_RELEASES_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex h-8 items-center gap-1 rounded-md border px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-accent"
            >
              Releases 页面
              <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href={PRODUCT_OBT_MAP_RELEASE_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex h-8 items-center gap-1 rounded-md border px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-accent"
            >
              公测大地图包 (OBT)
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>

        {updateError && (
          <p role="alert" className="mt-3 text-xs text-destructive">
            {updateError}
          </p>
        )}

        {updateInfo && (
          <div className="mt-3 space-y-2 rounded-lg border bg-card/50 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Badge tone={updateInfo.has_update ? 'warning' : 'neutral'}>
                  {updateInfo.has_update ? `发现新版本 ${updateInfo.latest_version}` : `已是最新版本 (${updateInfo.current_version})`}
                </Badge>
                {updateInfo.published_at && (
                  <span className="text-muted-foreground">
                    发布于 {new Date(updateInfo.published_at).toLocaleString('zh-CN', { hour12: false })}
                  </span>
                )}
              </div>
              {primaryZipAsset && (
                <Button
                  type="button"
                  size="sm"
                  variant={updateInfo.has_update ? 'default' : 'outline'}
                  disabled={downloadStatus?.status === 'downloading'}
                  onClick={() => void startDownload(primaryZipAsset.download_url, primaryZipAsset.name)}
                >
                  <Download />
                  下载 {primaryZipAsset.name} ({formatBytes(primaryZipAsset.size)})
                </Button>
              )}
            </div>
            {updateInfo.notes && (
              <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap rounded-md bg-muted/40 p-2 font-sans text-xs leading-relaxed text-muted-foreground">
                {updateInfo.notes}
              </pre>
            )}
          </div>
        )}

        {downloadStatus && downloadStatus.status !== 'idle' && (
          <div className="mt-3 space-y-2 rounded-lg border p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-medium">
                {downloadStatus.status === 'downloading'
                  ? `正在下载 ${downloadStatus.file_name}…`
                  : downloadStatus.status === 'done'
                    ? `下载完成：${downloadStatus.file_name}`
                    : downloadStatus.status === 'cancelled'
                      ? '已取消下载'
                      : downloadStatus.error || '下载失败'}
              </span>
              <div className="flex items-center gap-2">
                <span className="font-mono text-muted-foreground">
                  {formatBytes(downloadStatus.downloaded_bytes)}
                  {downloadStatus.total_bytes > 0 ? ` / ${formatBytes(downloadStatus.total_bytes)} (${downloadPercent}%)` : ''}
                </span>
                {downloadStatus.status === 'downloading' && (
                  <Button type="button" size="sm" variant="ghost" onClick={() => void cancelDownload()}>
                    <X className="h-3.5 w-3.5" />
                    取消
                  </Button>
                )}
              </div>
            </div>
            {downloadStatus.status === 'downloading' && (
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                <div className="h-full bg-primary transition-all" style={{ width: `${downloadPercent}%` }} />
              </div>
            )}
            {downloadStatus.status === 'done' && downloadStatus.saved_path && (
              <div className="space-y-2">
                <p className="break-all text-muted-foreground">
                  已保存至：<span className="font-mono text-foreground">{downloadStatus.saved_path}</span>
                </p>
                <div className="flex flex-wrap items-center gap-2">
                  <Button type="button" size="sm" disabled={updateApplying} onClick={() => void applyUpdate()}>
                    <RefreshCw className={updateApplying ? 'animate-spin' : ''} />
                    {updateApplying ? '正在安装并重启…' : '立即安装更新并重启'}
                  </Button>
                  <span className="text-muted-foreground">自动保留已有大地图与个人配置</span>
                </div>
                {updateApplyMessage && (
                  <p role="status" className="text-xs font-medium text-primary">
                    {updateApplyMessage}
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="mt-6 space-y-3 border-t pt-5 text-sm">
        <h3 className="font-medium">开源许可与版权声明</h3>
        <p className="leading-relaxed text-muted-foreground">
          本项目源代码依据 GNU AGPL v3 协议开源，第三方开源组件保留各自原许可；本项目为非官方、免费开源辅助工具，不附带任何形式担保。
          <a
            href="https://www.gnu.org/licenses/agpl-3.0.html"
            target="_blank"
            rel="noreferrer"
            className="ml-1 rounded-sm text-foreground underline underline-offset-4 outline-none focus-visible:ring-[3px] focus-visible:ring-ring"
          >
            查看 AGPL-3.0 全文
          </a>
        </p>
        <p className="rounded-lg border bg-muted/30 px-3 py-2 text-xs leading-relaxed text-foreground">
          所使用的游戏图片、动画、音频及原文文本，其版权均属于上海蛮啾网络科技有限公司。
        </p>
        <p className="text-xs leading-relaxed text-muted-foreground">
          第三方地图与资料来源：
          <a
            href="https://wiki.biligame.com/ap/"
            target="_blank"
            rel="noreferrer"
            className="ml-1 rounded-sm underline underline-offset-4 outline-none focus-visible:ring-[3px] focus-visible:ring-ring"
          >
            BWIKI（哔哩哔哩游戏 Wiki）
          </a>
          、
          <a
            href="https://promilia.wiki"
            target="_blank"
            rel="noreferrer"
            className="rounded-sm underline underline-offset-4 outline-none focus-visible:ring-[3px] focus-visible:ring-ring"
          >
            promilia.wiki
          </a>
          （亦支持从本仓库 GitHub Release 下载大地图底图包）。
        </p>
        <details className="rounded-lg border p-3">
          <summary className="cursor-pointer rounded-sm text-sm outline-none focus-visible:ring-[3px] focus-visible:ring-ring">
            第三方组件许可一览
          </summary>
          <div className="mt-3 space-y-2 text-xs leading-relaxed text-muted-foreground">
            <p>
              前端：React、Zustand、TanStack Query、Radix UI（MIT）；Leaflet（BSD-2-Clause）；Lucide（ISC）。
            </p>
            <p>
              后端与运行库：FastAPI（MIT）、pywebview（BSD-3-Clause）、OpenCV（Apache-2.0）、OpenVINO（Apache-2.0）、pynput（LGPL-3.0）；各组件以随附许可文本为准。
            </p>
          </div>
        </details>
      </div>

      <details className="mt-6 rounded-xl border p-4" data-environment-diagnostics>
        <summary className="cursor-pointer rounded-sm text-sm font-medium outline-none focus-visible:ring-[3px] focus-visible:ring-ring">
          诊断信息
        </summary>
        <div className="mt-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-sm font-medium">运行环境与资源核对</h3>
            <Button variant="outline" size="sm" disabled={query.isFetching} onClick={() => void query.refetch()}>
              <RefreshCw />
              重新核对
            </Button>
          </div>
          <p className="mb-5 text-sm text-muted-foreground">
            这里只核对文件和版本信息，不会连接游戏或发送任何输入。
          </p>
          {query.error && (
            <div role="alert" className="mb-4 text-sm text-destructive">
              {query.error instanceof ApiError && query.error.status === 404
                ? '当前程序版本较旧，没有环境信息接口；请使用新的完整目录包。'
                : `环境信息读取失败：${query.error.message}`}
            </div>
          )}
          {!data ? (
            <p className="text-sm text-muted-foreground">
              {query.isPending ? '正在读取环境信息…' : '暂时读不到环境信息。'}
            </p>
          ) : (
            <>
              {stale && (
                <p role="alert" className="mb-4 text-sm text-warning">
                  以下是上次核对的结果（本次刷新失败）；重试成功前无法复制。
                </p>
              )}
              <div className="mb-5 flex flex-wrap gap-2">
                <Badge>{kind}</Badge>
                <Badge tone={data.runtime.mode === 'real' ? 'warning' : 'neutral'}>
                  {data.runtime.mode === 'demo'
                    ? '模拟引擎 · 未连接游戏'
                    : data.runtime.mode === 'real'
                      ? '真实引擎模式'
                      : '运行模式未知'}
                </Badge>
                <Badge tone={data.runtime.readonly ? 'warning' : 'neutral'}>
                  {data.runtime.readonly ? '业务数据只读' : '允许写入业务数据'}
                </Badge>
              </div>
              <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-5 gap-y-3 text-sm">
                <dt className="text-muted-foreground">核对时间</dt>
                <dd>{new Date(data.checked_at).toLocaleString('zh-CN', { hour12: false })}</dd>
                <dt className="text-muted-foreground">应用版本</dt>
                <dd>{data.build.app_version ?? PRODUCT_VERSION}</dd>
                <dt className="text-muted-foreground">构建标识</dt>
                <dd className="break-all font-mono text-xs">
                  {data.build.build_id ?? (data.build.kind === 'source' ? '源码运行 · 没有EXE构建号' : '未提供或无效')}
                </dd>
                <dt className="text-muted-foreground">构建时间</dt>
                <dd>
                  {data.build.built_at
                    ? new Date(data.build.built_at).toLocaleString('zh-CN', { hour12: false })
                    : '未记录'}
                  {data.build.built_at && <span className="ml-2 text-xs text-muted-foreground">本地时区</span>}
                </dd>
                <dt className="text-muted-foreground">宿主</dt>
                <dd>{data.runtime.native_window ? '原生WebView2窗口' : '浏览器 / 无原生窗口会话'}</dd>
                <dt className="text-muted-foreground">运行环境</dt>
                <dd>
                  {data.system.system} {data.system.release} · {data.system.machine} · {data.system.bits}位 · Python{' '}
                  {data.system.python}
                </dd>
                <dt className="text-muted-foreground">前端文件</dt>
                <dd className={data.frontend_matches_build === false ? 'text-destructive' : ''}>
                  {data.frontend_matches_build === true
                    ? '与本包构建摘要一致'
                    : data.frontend_matches_build === false
                      ? '与本包构建摘要不一致，请使用完整目录包'
                      : '源码或外部前端，未核对冻结摘要'}
                </dd>
                <dt className="text-muted-foreground">OCR目录来源</dt>
                <dd>{data.model_source === 'environment' ? '显式模型目录配置' : '运行依赖的默认模型目录'}</dd>
              </dl>
              {data.build.kind === 'frozen' && data.build.metadata_status !== 'available' && (
                <p role="alert" className="mt-4 text-sm text-warning">
                  缺少构建信息文件，无法确认版本；请使用完整目录包。
                </p>
              )}
              <div className="mt-6 border-t pt-4">
                <h3 className="text-sm font-medium">资源文件核对</h3>
                <p className="mt-1 text-xs text-muted-foreground">
                  只检查文件是否存在；实际识别效果以真实巡航为准。
                </p>
                <div className="mt-3 divide-y">
                  {data.resources.map((row) => (
                    <div
                      key={row.key}
                      data-environment-resource={row.key}
                      data-status={row.status}
                      className="flex items-center justify-between gap-3 py-2 text-xs"
                    >
                      <span>{row.label}</span>
                      <span className={row.status === 'present' ? 'text-muted-foreground' : 'text-warning'}>
                        {row.kind === 'directory' && row.status === 'present' ? '目录存在' : statusLabel[row.status]}
                        {row.size !== null && ` · ${row.size.toLocaleString()} B`}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="mt-5 flex flex-wrap gap-2 border-t pt-4">
                <Button size="sm" variant="outline" disabled={stale} onClick={() => void copy()}>
                  <Copy />
                  复制脱敏摘要
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  disabled={exportingDiag}
                  onClick={() => void exportDiag()}
                >
                  <Download />
                  {exportingDiag ? '正在打包诊断包…' : '导出诊断包（日志+记录+截图）'}
                </Button>
                <Button size="sm" variant="ghost" aria-expanded={paths} onClick={() => setPaths(!paths)}>
                  <FolderSearch />
                  {paths ? '隐藏本机路径' : '显示本机路径'}
                </Button>
              </div>
              {paths && (
                <div data-environment-paths className="mt-4 text-xs">
                  <p className="mb-2 text-warning">
                    以下包含本机路径，分享或截图前请注意隐私。
                  </p>
                  <dl className="space-y-2 rounded-md border bg-card p-3 select-text">
                    {(
                      [
                        ['executable', '当前解释器 / EXE'],
                        ['data_root', '当前数据目录'],
                        ['resources', '程序资源目录'],
                        ['frontend', '静态前端目录'],
                        ['models', 'OCR模型目录'],
                      ] as const
                    ).map(([key, label]) => (
                      <div key={key}>
                        <dt className="text-muted-foreground">{label}</dt>
                        <dd className="mt-0.5 break-all font-mono">{data.paths[key] ?? '未配置 / 未找到'}</dd>
                      </div>
                    ))}
                  </dl>
                  <Button size="sm" variant="outline" className="mt-3" disabled={stale} onClick={() => void copy(true)}>
                    复制含路径信息…
                  </Button>
                </div>
              )}
              {message && (
                <p role="status" className="mt-3 text-xs text-primary">
                  {message}
                </p>
              )}
              <p className="mt-5 text-[11px] text-muted-foreground">
                摘要不含本机路径、令牌和日志，仅用于反馈时定位版本。
              </p>
            </>
          )}
        </div>
      </details>
    </section>
  )
}
