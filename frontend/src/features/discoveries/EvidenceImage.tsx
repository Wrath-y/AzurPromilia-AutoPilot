import { useEffect, useState } from 'react'
import { useConfigSchema, useDiscoveryImage } from '@/lib/queries'
import type { Discovery, DiscoveryImage } from '@/lib/types'

export interface EvidenceOverlay {
  box: [number, number, number, number]
  savedSize: [number, number]
  label: string
  tone: 'red' | 'orange' | 'yellow'
}

/** 从记录的 minimap_geometry（或兼容旧记录的 1080p 首帧坐标）提取纯视觉叠加框，不修改原图。 */
export function extractOverlayFromRecord(
  record: Discovery | null | undefined,
  kind: 'trial' | 'egg' | 'special' | 'sightings' | 'eggs',
): EvidenceOverlay | null {
  if (!record) return null
  const raw = (record.raw_record ?? {}) as Record<string, unknown>
  const geo = (raw.minimap_geometry ?? null) as Record<string, unknown> | null
  let box: [number, number, number, number] | null = null
  let savedSize: [number, number] = [220, 220]
  if (geo && Array.isArray(geo.icon_box_local) && geo.icon_box_local.length === 4) {
    const nums = geo.icon_box_local.map(Number)
    if (nums.every(Number.isFinite)) box = nums as [number, number, number, number]
    if (Array.isArray(geo.saved_size) && geo.saved_size.length === 2) {
      const sz = geo.saved_size.map(Number)
      if (sz.every((v) => Number.isFinite(v) && v > 0)) savedSize = sz as [number, number]
    }
  } else {
    const iconObj = (raw.first_icon ?? raw.icon ?? null) as Record<string, unknown> | null
    const center = iconObj && Array.isArray(iconObj.center) && iconObj.center.length === 2 ? iconObj.center.map(Number) : null
    if (center && center.every(Number.isFinite)) {
      const lx = center[0] - 34
      const ly = center[1] - 13
      if (lx >= -16 && lx <= 236 && ly >= -16 && ly <= 236) {
        box = [lx - 16, ly - 16, 32, 32]
      }
    }
  }
  if (!box) return null
  const iconObj = (raw.first_icon ?? raw.icon ?? null) as Record<string, unknown> | null
  const conf = iconObj && typeof iconObj.confidence === 'number' && Number.isFinite(iconObj.confidence)
    ? iconObj.confidence
    : null
  const isEgg = kind === 'egg' || kind === 'eggs'
  const isSuspected = Boolean(raw.suspected || record.discovery_state === 'pending')
  const baseLabel = isEgg ? '奇波蛋' : isSuspected ? '疑似奇波' : '特殊奇波'
  const label = conf !== null ? `${baseLabel} ${conf.toFixed(2)}` : baseLabel
  const tone: 'red' | 'orange' | 'yellow' = isEgg ? 'yellow' : isSuspected ? 'orange' : 'red'
  return { box, savedSize, label, tone }
}

const toneBorder: Record<'red' | 'orange' | 'yellow', string> = {
  red: 'border-red-500',
  orange: 'border-amber-500',
  yellow: 'border-yellow-400',
}

/** img不能发送会话头；只渲染受保护读取返回的blob，换帧/卸载时释放。 */
export function EvidenceImage({ mid, runId, kind, image, caption, compact = false, overlay = null }: {
  mid: string
  runId: string
  kind: 'trial' | 'egg' | 'special'
  image?: DiscoveryImage
  caption?: string
  compact?: boolean
  overlay?: EvidenceOverlay | null
}) {
  const sourceId = image?.status === 'available' ? image.id : null
  const query = useDiscoveryImage(mid, runId, kind, sourceId)
  const schema = useConfigSchema()
  const overlayEnabled = Boolean(
    schema.data?.categories
      ?.flatMap((c) => c.items)
      .find((it) => it.key === '识别框叠加显示')?.value,
  )
  const identity = JSON.stringify([mid, runId, kind, sourceId])
  const [loaded, setLoaded] = useState<{ identity: string; blob: Blob; url: string } | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  useEffect(() => {
    if (!sourceId || !query.data) return
    const url = URL.createObjectURL(query.data)
    setLoaded({ identity, blob: query.data, url })
    return () => URL.revokeObjectURL(url)
  }, [identity, sourceId, query.data])
  const url = loaded?.identity === identity && loaded.blob === query.data ? loaded.url : null
  if (!sourceId) return compact ? null : <p className="text-xs text-muted-foreground">此来源未保存图片或图片不可用。</p>
  if (query.error || (failed !== null && failed === url)) return <p role="status" className="text-xs text-warning">图片缺失、已变化或无法读取。</p>
  if (!url) return <p className="text-xs text-muted-foreground">加载证据图片…</p>
  const showOverlay = overlayEnabled && overlay !== null
  const [bx, by, bw, bh] = overlay?.box ?? [0, 0, 0, 0]
  const [sw, sh] = overlay?.savedSize ?? [220, 220]
  return (
    <figure>
      <div className="relative inline-block max-w-full overflow-hidden rounded-md border">
        <img
          src={url}
          alt={caption ?? '小地图证据截图'}
          onError={() => setFailed(url)}
          className={compact ? 'block max-h-44 max-w-full object-contain' : 'block max-h-64 max-w-full object-contain'}
        />
        {showOverlay && overlay && (
          <div
            aria-hidden="true"
            className={`pointer-events-none absolute border-2 ${toneBorder[overlay.tone]}`}
            style={{
              left: `${(bx / sw) * 100}%`,
              top: `${(by / sh) * 100}%`,
              width: `${(bw / sw) * 100}%`,
              height: `${(bh / sh) * 100}%`,
            }}
          >
            <span className="absolute left-0 top-full mt-px whitespace-nowrap rounded-[2px] bg-black/80 px-1 py-0.5 text-[10px] font-medium leading-none text-white">
              {overlay.label}
            </span>
          </div>
        )}
      </div>
      {caption && <figcaption className="mt-1 text-[11px] text-muted-foreground">{caption}</figcaption>}
    </figure>
  )
}
