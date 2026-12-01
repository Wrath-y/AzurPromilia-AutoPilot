import { hasDialog } from '@/lib/dialogs'
import { useCallback, useEffect, useState } from 'react'
import { ScrollText, Square, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useEngineCommand, useHealth, useLogs, useOpenOutput } from '@/lib/queries'
import { displayRuntimeInfo, isTaskActive, runtimePresentation } from '@/lib/patrol-state'
import { formatElapsed } from '@/lib/utils'
import { useEngine } from '@/stores/engine'
import { useUi } from '@/stores/ui'

/** 全局操作与非模态诊断抽屉；不会因为切页或停止任务丢失最近运行快照。 */
export function RuntimeTools() {
  const [open, setOpen] = useState(false)
  const [message, setMessage] = useState('')
  const { snapshot, lastRun, connected, bootError } = useEngine()
  const simulate = useHealth().data?.simulate
  const mode = runtimePresentation(simulate)
  const active = isTaskActive(snapshot)
  const command = useEngineCommand()
  const mutate = command.mutate
  const logs = useLogs(open)
  const output = useOpenOutput()
  const info = displayRuntimeInfo((active ? snapshot : lastRun)?.info ?? snapshot.info, simulate)
  const stop = useCallback(() => mutate('stop', { onError: () => setOpen(true) }), [mutate])
  useEffect(() => {
    const handle = (event: KeyboardEvent) => {
      if (event.defaultPrevented || hasDialog()) return
      if (event.repeat || event.isComposing) return
      if (event.key === 'Escape' && (active || !connected)) {
        event.preventDefault()
        stop()
      }
      if (event.ctrlKey && /^[1-6]$/.test(event.key)) {
        event.preventDefault()
        useUi
          .getState()
          .setPage(
            (['patrol', 'discoveries', 'routes', 'history', 'settings', 'appearance'] as const)[Number(event.key) - 1],
          )
      }
    }
    window.addEventListener('keydown', handle)
    return () => window.removeEventListener('keydown', handle)
  }, [active, connected, stop])
  return (
    <>
      {(active || !connected) && (
        <Tip content="停止任务（Esc），通过受保护的后端命令执行" side="right">
          <Button
            size="icon-sm"
            variant="ghost"
            aria-label="全局停止"
            className="text-destructive"
            disabled={command.isPending}
            onClick={stop}
          >
            <Square />
          </Button>
        </Tip>
      )}
      <Tip content="运行日志与诊断" side="right">
        <Button size="icon-sm" variant="ghost" aria-label="运行日志与诊断" onClick={() => setOpen(!open)}>
          <ScrollText />
        </Button>
      </Tip>
      {open && (
        <section
          role="dialog"
          aria-modal="false"
          aria-label="运行日志与诊断"
          className="fixed right-2 bottom-2 left-[var(--nav-w,72px)] z-[800] max-h-[50vh] overflow-y-auto rounded-2xl border bg-card p-4 shadow-2xl"
        >
          <header className="flex items-center gap-3">
            <h2 className="flex-1 text-sm font-semibold">运行日志与诊断</h2>
            <span className="text-xs text-muted-foreground">{connected ? snapshot.phase : '状态连接已断开'}</span>
            <Button size="sm" variant="outline" disabled={command.isPending} onClick={stop}>
              停止任务
            </Button>
            <Button size="icon-sm" variant="ghost" aria-label="收起运行诊断" onClick={() => setOpen(false)}>
              <X />
            </Button>
          </header>
          {(command.error || bootError || snapshot.boot_error) && (
            <p role="alert" className="mt-2 text-xs text-destructive">
              {command.error?.message || snapshot.boot_error || bootError}
            </p>
          )}
          <div className="mt-3 grid grid-cols-2 gap-5">
            <div className="text-xs">
              <p className="font-medium">
                {mode.kind === 'real' ? (active ? '当前运行信息' : '最近活动快照（停止后保留）') : mode.title} ·{' '}
                {formatElapsed((active ? snapshot : lastRun)?.elapsed ?? 0)}
              </p>
              {!Object.keys(info).length && <p className="mt-2 text-muted-foreground">尚无运行快照。</p>}
              <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
                {Object.entries(info).map(([key, value]) => (
                  <div key={key} className="contents">
                    <dt className="text-muted-foreground">{key}</dt>
                    <dd className="break-all font-mono">{String(value ?? '—')}</dd>
                  </div>
                ))}
              </dl>
              <Button
                size="sm"
                variant="outline"
                className="mt-3"
                disabled={output.isPending}
                onClick={async () => {
                  try {
                    const result = await output.mutateAsync()
                    setMessage(result.readonly ? '演示模式：未打开本机目录。' : '已打开输出目录。')
                  } catch {
                    /* mutation错误在抽屉显示。 */
                  }
                }}
              >
                打开输出目录
              </Button>
              {(output.error || message) && (
                <p role={output.error ? 'alert' : 'status'} className="mt-2 text-xs text-muted-foreground">
                  {output.error?.message ?? message}
                </p>
              )}
              <Button
                size="sm"
                variant="ghost"
                className="mt-2"
                onClick={async () => {
                  await useUi.getState().setPage('settings')
                  if (useUi.getState().page === 'settings') {
                    useUi.getState().setSettingsSection('about')
                    setOpen(false)
                  }
                }}
              >
                关于与诊断
              </Button>
              <p className="mt-3 text-[11px] text-muted-foreground">
                Ctrl+1～5切换页面；Esc停止。真实引擎需要发行包的管理员入口，本页面不会自动提权。
              </p>
            </div>
            <div className="text-xs">
              <div className="flex items-center justify-between">
                <h3 className="font-medium">最新日志（每2秒刷新）</h3>
                <Button size="sm" variant="ghost" disabled={logs.isFetching} onClick={() => void logs.refetch()}>
                  刷新日志
                </Button>
              </div>
              {logs.error && (
                <p role="alert" className="mt-2 text-destructive">
                  读取日志失败：{logs.error.message}
                </p>
              )}
              <pre className="mt-2 max-h-64 overflow-auto rounded-md bg-muted p-3 font-mono whitespace-pre-wrap select-text">
                {logs.data?.text || logs.data?.note || (logs.isPending ? '读取日志…' : '暂无日志')}
              </pre>
              {logs.data?.truncated && (
                <p className="mt-1 text-muted-foreground">仅显示文件尾部，完整记录请查看日志目录。</p>
              )}
            </div>
          </div>
        </section>
      )}
    </>
  )
}
