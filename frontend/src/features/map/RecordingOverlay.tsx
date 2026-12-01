import { useEffect, useMemo, useState, type RefObject } from 'react'
import L from 'leaflet'
import { useHealth, useRecording, useRecordingDraft } from '@/lib/queries'
import { gapJoins, previewPaths, recordingAllowed, recordingPaths } from '@/lib/recording'
import type { WorldPoint } from '@/lib/types'
import { useUi } from '@/stores/ui'
import { toLatLng } from './crs'
import { headingRotation } from './data'

/** 一个实测多折线、一个缺口多折线；不为数千个采样位置逐个建标记。 */
export function RecordingOverlay({ mapRef, mid }: { mapRef: RefObject<L.Map | null>; mid: string }) {
  const health = useHealth()
  const recording = useRecording(false).data
  const trace = recordingAllowed(health.data) && recording?.map_id === mid && recording.status !== 'idle' ? recording : undefined
  const { result, raw } = useRecordingDraft(trace, mid)
  const live = trace?.status === 'recording'
  const rawPaths = useMemo(() => recordingPaths(trace?.points ?? []), [trace?.points])
  const paths = useMemo(() => live ? rawPaths : result ? previewPaths(result) : [], [live, rawPaths, result])
  const [now, setNow] = useState(Date.now)
  const current = trace?.current
  useEffect(() => {
    if (!current) return
    const timer = window.setTimeout(() => setNow(Date.now()), Math.max(0, current.expires_at_ms - Date.now()) + 1)
    return () => window.clearTimeout(timer)
  }, [current])
  // 当前标记只取后端带TTL的current；历史points只画线，不冒充现在的位置。
  const last = live && current && current.expires_at_ms > Math.max(now, Date.now()) ? current : undefined
  const heading = last?.heading
  const follow = useUi(s => s.followPlayer)
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    const group = L.layerGroup().addTo(map)
    const positions = (lines: WorldPoint[][]) => lines.map(line => line.map(p => toLatLng(p.x, p.y)))
    if (!live && raw && rawPaths.length) L.polyline(positions(rawPaths), { color: '#78828c', opacity: 0.55, weight: 2, interactive: false }).addTo(group)
    if (paths.length) {
      L.polyline(positions(paths), { color: '#008d83', weight: 4, smoothFactor: 0, interactive: false }).addTo(group)
      const gaps = gapJoins(paths)
      if (gaps.length) L.polyline(positions(gaps), { color: '#bb702b', weight: 4, dashArray: '1 7', lineCap: 'round' })
        .bindTooltip('缺口连接 · 此处没有采样', { sticky: true }).addTo(group)
      const start = paths[0][0]
      L.circleMarker(toLatLng(start.x, start.y), { color: '#008d83', radius: 4, fillOpacity: 1 }).bindTooltip(live ? '录制起点' : '草稿起点').addTo(group)
    }
    return () => { group.remove() }
  }, [live, mapRef, paths, raw, rawPaths])
  useEffect(() => {
    const map = mapRef.current
    if (!last || !map) return
    const arrow = document.createElement('span')
    const known = typeof heading === 'number' && Number.isFinite(heading)
    arrow.className = 'grid size-7 place-items-center rounded-full border-2 border-background bg-primary text-lg text-primary-foreground shadow'
    arrow.textContent = known ? '↑' : '•'
    if (known) arrow.style.transform = `rotate(${headingRotation(heading)}deg)`
    const marker = L.marker(toLatLng(last.x, last.y), { title: known ? '录制实测位置与朝向' : '最后实测位置，朝向未确认',
      icon: L.divIcon({ html: arrow, className: 'recording-position', iconSize: [28, 28], iconAnchor: [14, 14] }), zIndexOffset: 900 }).addTo(map)
    return () => { marker.remove() }
  }, [last, heading, mapRef])
  useEffect(() => {
    if (follow && last) mapRef.current?.panTo(toLatLng(last.x, last.y), { animate: false })
  }, [mapRef, last, follow])
  return null
}
