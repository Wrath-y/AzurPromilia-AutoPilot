import { confirmAction } from '@/lib/dialogs'
import { useState } from 'react'
import { FolderInput } from 'lucide-react'
import { pill } from './overlay-style'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useConfigPending, useMapManagement, useMapWrite } from '@/lib/queries'
import type { MapImportResponse } from '@/lib/types'
import { isTaskActive } from '@/lib/patrol-state'
import { useEngine } from '@/stores/engine'
import { confirmAllRouteLeave, useRouteDraft } from '@/stores/routeDraft'

/** 地图在本机校验后才发布；不下载素材，不把替换文件伪装为普通读取。 */
export function MapManager() {
  const [open, setOpen] = useState(false)
  const [files, setFiles] = useState<File[]>([])
  const [preview, setPreview] = useState<MapImportResponse | null>(null)
  const [replace, setReplace] = useState(false)
  const [message, setMessage] = useState('')
  const info = useMapManagement(open)
  const write = useMapWrite()
  const active = useEngine(state => isTaskActive(state.snapshot) || state.snapshot.recording_active === true)
  const configPending = useConfigPending()
  const routeSaving = useRouteDraft((state) => state.saving)
  const busy = write.isPending || configPending || active || routeSaving
  const run = async (action: 'preview' | 'import' | 'reload') => {
    if (action !== 'preview' && !(await confirmAllRouteLeave(false))) return
    if (
      action === 'import' &&
      !(await confirmAction(
        `确认发布这些地图文件？${replace ? '同名文件将被替换。' : ''}当前草稿将清除。`,
      ))
    )
      return
    setMessage('')
    try {
      const result = await write.mutateAsync(
        action === 'reload'
          ? { action: 'reload' }
          : { action: 'import', files, preview: action === 'preview', replace, revision: preview?.plan_revision },
      )
      if (action === 'preview') {
        setPreview(result)
        setReplace(false)
        setMessage('整批校验通过，请核对文件与地图，再确认导入。')
      } else {
        setPreview(null)
        setMessage(
          result.readonly && action === 'import'
            ? '只读会话：未导入任何文件。'
            : action === 'reload'
              ? '地图已重新扫描，图像与选项缓存已更新。'
              : '地图已导入；可在地图菜单选择并设为执行地图。',
        )
      }
    } catch {
      /* 保留文件选择与原地图，错误由mutation展示。 */
    }
  }
  const error = write.error ?? info.error
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button aria-label="地图管理" variant="ghost" size="sm" className={`h-10 px-4 ${pill}`}>
          <FolderInput />
          地图
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="max-h-[80vh] w-[400px] overflow-y-auto">
        <h2 className="text-sm font-semibold">地图导入与重扫</h2>
        <p className="mt-2 text-xs text-muted-foreground">
          从你有权使用的来源自行获取地图。本程序不下载素材，不确认或授予第三方素材的使用权限。
        </p>
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer">来源与文件要求</summary>
          <ul className="mt-2 space-y-1">
            {info.data?.sources.map((source) => (
              <li key={source.url}>
                <a className="text-primary underline" href={source.url} target="_blank" rel="noreferrer">
                  {source.name}
                </a>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-muted-foreground">
            地图定义JSON需有名称、world_size和边界；同时选择引用底图（PNG/JPEG/WebP/BMP）。底图可等比缩放，宽高比须一致；不从图片猜世界坐标。只导入图片时需已有对应定义。
          </p>
          <p className="mt-2 text-muted-foreground">
            导入到当前数据目录的
            assets/map；只接受地图定义JSON和引用的底图，单文件64MiB、每批96MiB以内。
          </p>
        </details>
        {info.data?.readonly && <p className="mt-3 text-xs text-warning">只读会话：允许校验与重扫，不允许导入落盘。</p>}
        {active && <p className="mt-3 text-xs text-warning">任务已启用，请停止后更新地图。</p>}
        <fieldset disabled={busy} className="mt-3 space-y-3">
          <input
            aria-label="选择地图文件"
            type="file"
            multiple
            accept=".json,.png,.jpg,.jpeg,.webp,.bmp"
            className="block w-full text-xs file:mr-2 file:rounded-md file:border file:border-border file:bg-muted file:px-2 file:py-1.5"
            onChange={(event) => {
              setFiles(Array.from(event.target.files ?? []))
              setPreview(null)
              setReplace(false)
              setMessage('')
              write.reset()
            }}
          />
          <p className="text-xs text-muted-foreground">已选择{files.length}个文件</p>
          <div className="flex gap-2">
            <Button size="sm" variant="outline" disabled={!files.length} onClick={() => void run('preview')}>
              校验文件
            </Button>
            <Button size="sm" variant="ghost" onClick={() => void run('reload')}>
              重新扫描
            </Button>
          </div>
          {preview && (
            <div className="border-t pt-3 text-xs">
              <h3 className="font-medium">发布预览</h3>
              <ul className="mt-2 space-y-1">
                {preview.files?.map((file) => (
                  <li key={file.name} className="break-all">
                    {file.action} · {file.name} · {(file.size / 1024).toFixed(1)}KiB
                  </li>
                ))}
              </ul>
              {preview.planned_maps?.map((map) => (
                <p key={map.id} className="mt-2">
                  {map.name} · 世界{map.world_size.join(' × ')}
                  {map.image_size ? ` · 图片${map.image_size.join(' × ')}像素` : ''}
                </p>
              ))}
              {preview.notes?.map((note) => (
                <p key={note} className="mt-2 text-warning">
                  {note}
                </p>
              ))}
              {!!preview.conflicts?.length && (
                <label className="mt-3 flex items-center gap-2 text-warning">
                  <Checkbox checked={replace} onCheckedChange={(value) => setReplace(value === true)} />
                  允许替换上列同名文件
                </label>
              )}
              <Button
                size="sm"
                className="mt-3 w-full"
                disabled={
                  (info.data?.readonly ?? preview.readonly) ||
                  !preview.plan_revision ||
                  Boolean(preview.conflicts?.length && !replace)
                }
                onClick={() => void run('import')}
              >
                确认导入
              </Button>
            </div>
          )}
        </fieldset>
        {error && (
          <p role="alert" className="mt-3 text-xs text-destructive">
            {error.message}
          </p>
        )}
        {message && (
          <p role="status" className="mt-3 text-xs text-primary">
            {message}
          </p>
        )}
        {!!info.data?.issues.length && (
          <details className="mt-3 text-xs text-warning">
            <summary>未加载的地图定义（{info.data.issues.length}）</summary>
            {info.data.issues.map((issue) => (
              <p key={issue.file} className="mt-2 break-all">
                {issue.file}：{issue.error}
              </p>
            ))}
          </details>
        )}
      </PopoverContent>
    </Popover>
  )
}
