import { ArrowRight, Download } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useResourceSetup } from '@/lib/queries'
import { useUi } from '@/stores/ui'

export function MissingResourcesNotice() {
  const query = useResourceSetup()
  const missing = query.data?.checks.filter((item) => !item.available) ?? []
  if (!query.error && !missing.length) return null
  const missingMaps = missing.some((item) => item.key === 'maps')
  const missingBundle = missing.some((item) => item.key !== 'maps')
  return (
    <div role="alert" className="mb-5 rounded-2xl border border-primary/30 bg-gradient-to-b from-primary/[0.08] to-card p-4 shadow-xs">
      <div className="flex items-start gap-3">
        <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-primary/15 text-primary">
          <Download className="size-4" />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-foreground">{query.error ? '无法检查运行资源' : missingMaps ? '还没有安装地图底图' : '运行资源尚未就绪'}</p>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
            {query.error ? '请前往资源页重新检查，确认完成后再开始巡航。' : <>
              {missingMaps && '首次使用请先下载至少一张地图底图，完成后重启软件即可开始。'}
              {missingBundle && ' 随包文件缺失，请重新解压完整安装包。'}
            </>}
          </p>
        </div>
      </div>
      <Button
        size="sm"
        className="mt-3 w-full justify-center gap-1.5"
        onClick={async () => {
          await useUi.getState().setPage('settings')
          if (useUi.getState().page === 'settings') useUi.getState().setSettingsSection('resources')
        }}
      >
        <Download className="size-3.5" />
        <span>前往下载地图</span>
        <ArrowRight className="size-3.5" />
      </Button>
    </div>
  )
}
