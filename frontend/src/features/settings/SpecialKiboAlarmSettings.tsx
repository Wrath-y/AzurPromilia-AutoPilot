import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { api } from '@/lib/api'
import { useSpecialKiboAlarm, useSpecialKiboAlarmSet } from '@/lib/queries'

export function SpecialKiboAlarmSettings({ locked }: { locked: boolean }) {
  const query = useSpecialKiboAlarm()
  const save = useSpecialKiboAlarmSet()
  const [testing, setTesting] = useState(false)
  const [testError, setTestError] = useState<string | null>(null)
  const settings = query.data
  const disabled = locked || !settings || settings.readonly || save.isPending
  const error = save.error ?? query.error

  const handleTest = async () => {
    setTesting(true)
    setTestError(null)
    try {
      await api.testSpecialKiboAlarmSound()
    } catch (err) {
      setTestError(err instanceof Error ? err.message : '试听失败')
    } finally {
      setTesting(false)
    }
  }

  return (
    <section aria-labelledby="special-kibo-alarm" className="mt-5 space-y-3 border-t border-border/60 py-4">
      <div className="flex items-center justify-between gap-4">
        <div className="space-y-1">
          <h3 id="special-kibo-alarm" className="text-sm font-medium">特殊奇波提示音</h3>
          <p className="text-xs text-muted-foreground">仅在发现已确认的特殊奇波时播放。</p>
        </div>
        <Switch aria-labelledby="special-kibo-alarm" checked={settings?.enabled ?? false}
          disabled={disabled} onCheckedChange={(enabled) => save.mutate(enabled)} />
      </div>
      <div className="space-y-1.5">
        <label htmlFor="special-kibo-alarm-sound" className="text-xs font-medium">自选 MP3</label>
        <div className="flex items-center gap-2">
          <input id="special-kibo-alarm-sound" type="file" accept=".mp3,audio/mpeg" disabled={disabled}
            className="min-w-0 flex-1 rounded-md border border-border text-sm text-muted-foreground file:mr-3 file:border-0 file:bg-muted file:px-3 file:py-2 file:text-foreground disabled:opacity-50"
            onChange={(event) => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) save.mutate(file)
            }} />
          <Button type="button" size="sm" variant="outline" disabled={!settings || testing}
            onClick={() => void handleTest()}>{testing ? '播放中…' : '试听'}</Button>
          <Button type="button" size="sm" variant="outline" disabled={disabled || !settings?.filename}
            onClick={() => save.mutate('default')}>恢复默认</Button>
        </div>
        {settings && <p className="break-all text-xs text-muted-foreground">{settings.filename || `默认 · ${settings.default_name}`}</p>}
      </div>
      {(error || testError) && <p role="alert" className="text-xs text-destructive">{error?.message ?? testError}</p>}
    </section>
  )
}
