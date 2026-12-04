import { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, ChevronUp, Eraser, Mountain, Wand2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { mapController } from '@/features/map/controller'
import { buildRouteElevationProfile, suggestRouteAltitudes } from '@/features/map/elevation-utils'
import type { ElevationField, Route } from '@/lib/types'
import { useRouteDraft } from '@/stores/routeDraft'
import { useUi } from '@/stores/ui'

export function RouteElevationProfile({
  route,
  elevation,
  editable,
  disabled,
  selectedWpIndex = null,
}: {
  route: Route | null
  elevation?: ElevationField | null
  editable: boolean
  disabled?: boolean
  selectedWpIndex?: number | null
}) {
  const [open, setOpen] = useState(false)
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const theme = useUi((s) => s.theme)

  const profile = useMemo(() => buildRouteElevationProfile(route, elevation), [route, elevation])
  const selectedSampleIdx = useMemo(() => {
    if (selectedWpIndex === null || !profile) return null
    const idx = profile.samples.findIndex((s) => s.wpIndex === selectedWpIndex)
    return idx >= 0 ? idx : null
  }, [selectedWpIndex, profile])

  useEffect(() => {
    if (!open || !profile || !canvasRef.current) return
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const W = Math.max(100, canvas.clientWidth)
    const H = Math.max(80, canvas.clientHeight)
    canvas.width = Math.floor(W * dpr)
    canvas.height = Math.floor(H * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const isDark = theme === 'dark' || document.documentElement.classList.contains('dark')
    const bg = isDark ? '#181e29' : '#f8fafc'
    const gridCol = isDark ? 'rgba(148,163,184,0.16)' : 'rgba(100,116,139,0.16)'
    const axisCol = isDark ? '#94a3b8' : '#64748b'
    const textCol = isDark ? '#e2e8f0' : '#334155'
    const flightCol = isDark ? '#38bdf8' : '#0284c7'
    const groundStroke = isDark ? '#f59e0b' : '#d97706'

    ctx.fillStyle = bg
    ctx.fillRect(0, 0, W, H)

    const padL = 38
    const padR = 40
    const padT = 16
    const padB = 20
    const plotW = Math.max(10, W - padL - padR)
    const plotH = Math.max(10, H - padT - padB)
    const upm = elevation?.units_per_meter || 3.2768
    const minY = Math.floor(profile.minAlt / 20) * 20 - 10
    const maxY = Math.ceil(Math.max(profile.maxGroundAlt, profile.maxFlightAlt) / 20) * 20 + 15
    const toX = (d: number) => padL + (d / Math.max(1, profile.totalDistM)) * plotW
    const toY = (alt: number) => padT + (1 - (alt - minY) / Math.max(1, maxY - minY)) * plotH

    // Horizontal grid + left ground height (m) + right Z coordinate (world units)
    ctx.strokeStyle = gridCol
    ctx.fillStyle = axisCol
    ctx.font = '9px monospace'
    const yStep = maxY - minY > 180 ? 60 : 40
    ctx.fillText('高度m', 2, 11)
    ctx.fillText('Z坐标', W - padR + 4, 11)
    for (let yv = Math.ceil(minY / yStep) * yStep; yv <= maxY; yv += yStep) {
      const py = toY(yv)
      ctx.beginPath()
      ctx.moveTo(padL, py)
      ctx.lineTo(W - padR, py)
      ctx.stroke()
      ctx.fillText(`${yv}m`, 2, py + 3)
      ctx.fillText(`${Math.round(yv * upm)}`, W - padR + 4, py + 3)
    }

    const samples = profile.samples
    if (samples.length > 1) {
      // Soft topographic terrain fill
      ctx.beginPath()
      ctx.moveTo(toX(samples[0].distM), padT + plotH)
      for (const s of samples) ctx.lineTo(toX(s.distM), toY(s.groundAlt))
      ctx.lineTo(toX(samples[samples.length - 1].distM), padT + plotH)
      ctx.closePath()
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH)
      grad.addColorStop(0, isDark ? 'rgba(245, 158, 11, 0.34)' : 'rgba(245, 158, 11, 0.24)')
      grad.addColorStop(1, isDark ? 'rgba(16, 185, 129, 0.14)' : 'rgba(16, 185, 129, 0.12)')
      ctx.fillStyle = grad
      ctx.fill()

      // Low clearance warning fill
      ctx.fillStyle = isDark ? 'rgba(239, 68, 68, 0.36)' : 'rgba(239, 68, 68, 0.24)'
      for (let i = 0; i < samples.length - 1; i++) {
        const a = samples[i]
        const b = samples[i + 1]
        if (a.flightAlt < a.groundAlt + 6 || b.flightAlt < b.groundAlt + 6) {
          ctx.beginPath()
          ctx.moveTo(toX(a.distM), toY(a.flightAlt))
          ctx.lineTo(toX(a.distM), toY(a.groundAlt))
          ctx.lineTo(toX(b.distM), toY(b.groundAlt))
          ctx.lineTo(toX(b.distM), toY(b.flightAlt))
          ctx.closePath()
          ctx.fill()
        }
      }

      // Ground contour line
      ctx.strokeStyle = groundStroke
      ctx.lineWidth = 1.6
      ctx.beginPath()
      samples.forEach((s, i) => (i === 0 ? ctx.moveTo(toX(s.distM), toY(s.groundAlt)) : ctx.lineTo(toX(s.distM), toY(s.groundAlt))))
      ctx.stroke()

      // 成对筛选需要展示的航点竖线与居中编号：仅保留 TP(0)、有升降动作的点、以及终点，避免无升降过渡点画满杂乱竖线与错位编号
      const lastWpIdx = samples.reduce((acc, s) => (s.wpIndex !== null ? s.wpIndex : acc), 0)
      const markers: { px: number; label: string }[] = []
      let lastTickX = -100
      for (const s of samples) {
        if (s.wpIndex === null) continue
        const isKey = s.wpIndex === 0 || s.wpIndex === lastWpIdx || Boolean(s.hasVertical)
        if (!isKey) continue
        const px = toX(s.distM)
        if (s.wpIndex !== lastWpIdx && px - lastTickX < 16) continue
        if (s.wpIndex === lastWpIdx && markers.length > 0 && px - lastTickX < 16) {
          markers.pop()
        }
        lastTickX = px
        markers.push({ px, label: s.wpIndex === 0 ? 'TP' : String(s.wpIndex) })
      }

      // Subtle vertical guide lines strictly paired 1-to-1 with bottom labels
      ctx.strokeStyle = isDark ? 'rgba(148,163,184,0.28)' : 'rgba(100,116,139,0.26)'
      ctx.lineWidth = 1
      ctx.setLineDash([2, 3])
      for (const m of markers) {
        const lineX = Math.round(m.px) + 0.5
        ctx.beginPath()
        ctx.moveTo(lineX, padT)
        ctx.lineTo(lineX, padT + plotH)
        ctx.stroke()
      }
      ctx.setLineDash([])

      // Simulated flight path
      ctx.strokeStyle = flightCol
      ctx.lineWidth = 1.8
      ctx.setLineDash([5, 3])
      ctx.beginPath()
      samples.forEach((s, i) => (i === 0 ? ctx.moveTo(toX(s.distM), toY(s.flightAlt)) : ctx.lineTo(toX(s.distM), toY(s.flightAlt))))
      ctx.stroke()
      ctx.setLineDash([])

      // Waypoint ticks centered directly under each vertical guide line
      ctx.fillStyle = axisCol
      ctx.textAlign = 'center'
      for (const m of markers) {
        ctx.fillText(m.label, m.px, H - 6)
      }
      ctx.textAlign = 'left'

      // Hover or selected-waypoint crosshair readout
      const activeIdx = hoverIdx !== null ? hoverIdx : selectedSampleIdx
      const isSelectedPin = hoverIdx === null && selectedSampleIdx !== null
      if (activeIdx !== null && samples[activeIdx]) {
        const s = samples[activeIdx]
        const px = toX(s.distM)
        ctx.strokeStyle = isSelectedPin
          ? (isDark ? 'rgba(56,189,248,0.88)' : 'rgba(2,132,199,0.82)')
          : (isDark ? 'rgba(226,232,240,0.55)' : 'rgba(51,65,85,0.45)')
        ctx.lineWidth = isSelectedPin ? 1.5 : 1
        ctx.beginPath()
        ctx.moveTo(px, padT)
        ctx.lineTo(px, padT + plotH)
        ctx.stroke()
        if (isSelectedPin) {
          ctx.fillStyle = flightCol
          ctx.beginPath()
          ctx.arc(px, toY(s.flightAlt), 3, 0, Math.PI * 2)
          ctx.fill()
          ctx.fillStyle = groundStroke
          ctx.beginPath()
          ctx.arc(px, toY(s.groundAlt), 2.5, 0, Math.PI * 2)
          ctx.fill()
        }
        const clr = s.flightAlt - s.groundAlt
        const wpPrefix = isSelectedPin && selectedWpIndex !== null
          ? (selectedWpIndex === 0 ? '[TP] ' : `[#${selectedWpIndex + 1}] `)
          : ''
        ctx.fillStyle = textCol
        ctx.font = '10px monospace'
        ctx.fillText(
          `${wpPrefix}${s.distM.toFixed(0)}m · 地面${s.groundAlt.toFixed(0)}m · 飞行${s.flightAlt.toFixed(0)}m · 净空${clr >= 0 ? '+' : ''}${clr.toFixed(0)}m`,
          padL + 2,
          12,
        )
      } else {
        ctx.fillStyle = axisCol
        ctx.font = '9px sans-serif'
        ctx.fillText(`黄线=地形 · 蓝虚线=预计飞高(${profile.climbSpeedMps.toFixed(2)}m/s) · 点击定位`, padL + 2, 11)
      }
    }
  }, [open, profile, hoverIdx, selectedSampleIdx, selectedWpIndex, theme])

  if (!route || !elevation || !profile) return null

  const dangerPct = Math.round(profile.dangerRatio * 100)

  const applySuggested = () => {
    if (!route || !elevation || !editable || disabled) return
    const specs = suggestRouteAltitudes(route, elevation)
    useRouteDraft.getState().edit((draft) => {
      draft.waypoints.forEach((wp, i) => {
        const spec = specs[i] ?? { seconds: 0, mode: 'smooth' as const }
        if (draft.actions_version === 1) {
          wp.altitude_seconds = 0
          delete wp.altitude_mode
          const filtered = (wp.actions ?? []).filter((a) => a.kind !== 'ascend' && a.kind !== 'descend')
          if (spec.seconds > 0.01) {
            filtered.push({ id: `elev-${i}`, kind: 'ascend', seconds: spec.seconds, mode: spec.mode })
          } else if (spec.seconds < -0.01) {
            filtered.push({ id: `elev-${i}`, kind: 'descend', seconds: Math.abs(spec.seconds), mode: spec.mode })
          }
          wp.actions = filtered
        } else {
          wp.altitude_seconds = spec.seconds
          if (Math.abs(spec.seconds) > 0.01) {
            wp.altitude_mode = spec.mode
          } else {
            delete wp.altitude_mode
          }
        }
      })
    })
  }

  const clearAltitudes = () => {
    if (!route || !editable || disabled) return
    useRouteDraft.getState().edit((draft) => {
      draft.waypoints.forEach((wp) => {
        wp.altitude_seconds = 0
        delete wp.altitude_mode
        if (draft.actions_version === 1 && wp.actions) {
          wp.actions = wp.actions.filter((a) => a.kind !== 'ascend' && a.kind !== 'descend')
        }
      })
    })
  }

  const findIndex = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return null
    const rect = canvas.getBoundingClientRect()
    const padL = 38
    const padR = 40
    const t = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / Math.max(10, rect.width - padL - padR)))
    const target = t * profile.totalDistM
    let best = 0
    let bestDiff = Infinity
    for (let i = 0; i < profile.samples.length; i++) {
      const d = Math.abs(profile.samples[i].distM - target)
      if (d < bestDiff) {
        bestDiff = d
        best = i
      }
    }
    return best
  }

  return (
    <div className="relative shrink-0 border-b bg-muted/10 px-3 py-1">
      {open && (
        <div className="absolute inset-x-2 bottom-full z-30 mb-1 overflow-hidden rounded-lg border border-border bg-card/95 p-1.5 shadow-xl backdrop-blur-sm">
          <div className="overflow-hidden rounded-md border border-border/70">
            <canvas
              ref={canvasRef}
              className="block h-[136px] w-full cursor-crosshair"
              onMouseMove={(e) => setHoverIdx(findIndex(e))}
              onMouseLeave={() => setHoverIdx(null)}
              onClick={(e) => {
                const idx = findIndex(e)
                if (idx !== null && profile.samples[idx]) {
                  mapController.flyTo(profile.samples[idx].x, profile.samples[idx].y)
                }
              }}
            />
          </div>
        </div>
      )}
      <div className="flex items-center justify-between gap-1.5">
        <button
          type="button"
          className="flex min-w-0 flex-1 items-center gap-1.5 text-left text-xs font-medium text-foreground hover:text-primary"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
        >
          {open ? <ChevronDown className="size-3.5 shrink-0" /> : <ChevronUp className="size-3.5 shrink-0" />}
          <Mountain className="size-3.5 shrink-0 text-amber-500" />
          <span>地平剖面</span>
          <span className={`ml-0.5 truncate font-mono text-[10px] ${dangerPct > 0 ? 'text-destructive' : 'text-emerald-600'}`}>
            最高{profile.maxGroundAlt.toFixed(0)}m · {dangerPct > 0 ? `预警${dangerPct}%` : '安全'}
          </span>
        </button>
        {open && editable && (
          <div className="flex items-center gap-1">
            <Button
              size="sm"
              variant="outline"
              className="h-6 gap-1 px-1.5 text-[10px]"
              disabled={disabled}
              title="按 7.69 m/s 自动计算各航点建议抬升/下降秒数（可撤销）"
              onClick={applySuggested}
            >
              <Wand2 className="size-3" />
              自动算升降
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-6 gap-1 px-1.5 text-[10px] text-muted-foreground hover:text-destructive"
              disabled={disabled}
              title="一键清空本条线路所有航点的抬升/下降高度（可撤销）"
              onClick={clearAltitudes}
            >
              <Eraser className="size-3" />
              清零高度
            </Button>
          </div>
        )}
      </div>
    </div>
  )
}
