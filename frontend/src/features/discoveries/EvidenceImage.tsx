import { useEffect, useState } from 'react'
import { useDiscoveryImage } from '@/lib/queries'
import type { DiscoveryImage } from '@/lib/types'

/** img不能发送会话头；只渲染受保护读取返回的blob，换帧/卸载时释放。 */
export function EvidenceImage({ mid, runId, kind, image, caption, compact = false }: {
  mid: string
  runId: string
  kind: 'trial' | 'egg' | 'special'
  image?: DiscoveryImage
  caption?: string
  compact?: boolean
}) {
  const sourceId = image?.status === 'available' ? image.id : null
  const query = useDiscoveryImage(mid, runId, kind, sourceId)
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
  return (
    <figure>
      <img
        src={url}
        alt={caption ?? '小地图证据截图'}
        onError={() => setFailed(url)}
        className={compact ? 'max-h-44 max-w-full rounded-md border object-contain' : 'max-h-64 max-w-full rounded-md border object-contain'}
      />
      {caption && <figcaption className="mt-1 text-[11px] text-muted-foreground">{caption}</figcaption>}
    </figure>
  )
}
