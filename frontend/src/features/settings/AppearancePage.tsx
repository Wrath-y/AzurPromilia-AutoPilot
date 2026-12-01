import { Segmented } from '@/components/ui/segmented'
import { Switch } from '@/components/ui/switch'
import type { AppearanceSettings } from '@/lib/types'
import { useAppearance, useAppearanceSet } from '@/lib/queries'

/** 外观由后端持久化；控件等待响应后再更新缓存，不伪装保存成功。 */
export function AppearancePage() {
  const query = useAppearance()
  const save = useAppearanceSet()
  const settings = query.data?.settings
  const error = query.error ?? save.error
  const change = (patch: Partial<AppearanceSettings>) => save.mutate(patch)
  return (
    <main className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl px-10 py-8">
        <h1 className="mb-2 text-xl font-semibold tracking-tight">外观</h1>
        <p className="mb-7 text-sm text-muted-foreground">
          主题、强调色与动画偏好。与任务参数分开，不改变游戏运行配置。
        </p>
        {error && (
          <p role="alert" className="mb-4 text-sm text-destructive">
            {error.message}
          </p>
        )}
        {query.data?.readonly && (
          <p className="mb-4 text-xs text-warning">演示模式 · 外观仅在当前后端会话中生效，不写盘</p>
        )}
        {!settings ? (
          <p className="text-sm text-muted-foreground">读取后端外观设置…</p>
        ) : (
          <fieldset disabled={save.isPending} className="flex flex-col gap-7">
            <div className="text-sm font-medium">
              主题
              <Segmented
                className="mt-3"
                aria-label="主题"
                value={settings.theme}
                onValueChange={(theme) => change({ theme: theme as AppearanceSettings['theme'] })}
                options={[
                  { value: 'light', label: '浅色' },
                  { value: 'dark', label: '深色' },
                  { value: 'auto', label: '跟随系统' },
                ]}
              />
            </div>
            <div className="text-sm font-medium">
              强调色
              <Segmented
                className="mt-3"
                aria-label="强调色"
                value={settings.palette}
                onValueChange={(palette) => change({ palette: palette as AppearanceSettings['palette'] })}
                options={[
                  { value: 'sprout', label: '新芽绿' },
                  { value: 'neutral', label: '中性蓝' },
                ]}
              />
            </div>
            <label className="flex items-center justify-between gap-4 text-sm">
              <span>
                减少动画<span className="mt-1 block text-xs text-muted-foreground">系统减少动态效果设置也会生效</span>
              </span>
              <Switch
                aria-label="减少动画"
                checked={settings.reduced_motion}
                onCheckedChange={(value) => change({ reduced_motion: value })}
              />
            </label>
            {save.isSuccess && (
              <p role="status" className="text-xs text-primary">
                {save.data.readonly ? '已应用，本次会话有效。' : '外观设置已保存。'}
              </p>
            )}
          </fieldset>
        )}
      </div>
    </main>
  )
}
