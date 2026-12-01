import { useEffect, useState } from 'react'
import { api } from '@/lib/api'

const cache = new Map<string, Promise<string | null>>()
let active = 0
const waiting: (() => void)[] = []

/** 本地鉴权图片，最多四并发、缓存256份；不把令牌放进img URL。 */
export function portraitSource(key: string): Promise<string | null> {
  if (!/^(?:tex_icon_pet_\d+_\d+|col_[a-z0-9_]+|egg|special)$/.test(key)) return Promise.resolve(null)
  const existing = cache.get(key)
  if (existing) return existing
  const promise = (async () => {
    if (active >= 4) await new Promise<void>((resolve) => waiting.push(resolve))
    active += 1
    try {
      const blob = await api.mapIcon(key)
      if (blob.size > 1024 * 1024) return null
      return await new Promise<string | null>((resolve) => {
        const reader = new FileReader()
        reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : null)
        reader.onerror = () => resolve(null)
        reader.readAsDataURL(blob)
      })
    } catch {
      return null
    } finally {
      active -= 1
      waiting.shift()?.()
    }
  })()
  cache.set(key, promise)
  while (cache.size > 256) cache.delete(cache.keys().next().value!)
  return promise
}

export function SpeciesPortrait({ icon, name, className = 'size-8' }: {
  icon: string; name: string; className?: string
}) {
  const [loaded, setLoaded] = useState<{ key: string; url: string } | null>(null)
  useEffect(() => {
    let cancelled = false
    void portraitSource(icon).then((url) => { if (!cancelled && url) setLoaded({ key: icon, url }) })
    return () => { cancelled = true }
  }, [icon])
  const source = loaded?.key === icon ? loaded.url : null
  return source
    ? <img src={source} alt={name} className={`${className} shrink-0 object-contain`} />
    : <span aria-label={`${name}头像暂不可用`} className={`${className} grid shrink-0 place-items-center rounded bg-muted text-xs text-muted-foreground`}>{name.slice(0, 1)}</span>
}
