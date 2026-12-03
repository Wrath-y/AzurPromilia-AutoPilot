import type { CSSProperties, ReactNode } from 'react'
import { useGeometry } from '@/lib/queries'
import { useUi } from '@/stores/ui'
import { coordinateLabel } from './coordinate-guides'
import { landmarkPalette, type LandmarkKind } from './landmarks'

function LandmarkSample({ kind, color }: { kind: LandmarkKind; color?: string }) {
  const palette = landmarkPalette(kind, color)
  const style = Object.fromEntries(
    Object.entries(palette).map(([key, value]) => ['--landmark-' + key, value]),
  ) as CSSProperties
  return (
    <span aria-hidden="true" className="map-landmark-symbol" style={style}>
      <span className="map-landmark-white">
        <span className="map-landmark-core" />
      </span>
    </span>
  )
}

function LegendRow({ sample, title, children }: { sample: ReactNode; title: string; children: ReactNode }) {
  return (
    <div className="flex gap-3 py-2">
      <span className="mt-0.5 grid h-6 w-8 shrink-0 place-items-center" aria-hidden="true">
        {sample}
      </span>
      <div className="min-w-0">
        <h4 className="text-xs font-medium">{title}</h4>
        <p className="mt-0.5 text-[11px] leading-relaxed text-muted-foreground">{children}</p>
      </div>
    </div>
  )
}

export function MapLegend({ colors, rainbow }: { colors: Record<string, string>; rainbow: string[] }) {
  const mid = useUi((state) => state.mapId)
  const geometry = useGeometry(mid)
  const size = geometry.data?.world_size
  const line = (color: string, dashed = false) => (
    <span
      className="block w-7 border-t-2"
      style={{ borderColor: color, borderTopStyle: dashed ? 'dashed' : 'solid' }}
    />
  )
  const dot = (color: string) => (
    <span className="size-2.5 rounded-full border border-[#0b0f14]" style={{ background: color }} />
  )
  return (
    <div className="px-2.5 pb-2">
      <h3 className="mt-3 text-xs font-semibold">坐标</h3>
      <p className="mt-1.5 text-[11px] leading-relaxed text-muted-foreground">
        原点 (0, 0) 在底图中心，X 向右、Y 向上；悬停显示的 Z 与 X/Y 同世界单位，点击点位可看地平面高度（m）。
      </p>
      {size && (
        <p className="mt-1.5 font-mono text-[11px] tabular-nums text-foreground/90">
          X：{coordinateLabel(-size[0] / 2)} ～ {coordinateLabel(size[0] / 2)}
          <br />
          Y：{coordinateLabel(-size[1] / 2)} ～ {coordinateLabel(size[1] / 2)}
        </p>
      )}
      <div className="mt-2.5 divide-y border-t">
        <LegendRow
          title="传送点 / Boss"
          sample={
            <span className="flex items-center gap-1">
              <LandmarkSample kind="teleport" color={colors.tp} />
              <LandmarkSample kind="boss" />
            </span>
          }
        >
          蓝圈为传送点，红圈为可传送 Boss，黄点为不可传送小 Boss。
        </LegendRow>
        <LegendRow
          title="奇波与奇波蛋点位"
          sample={
            <span className="grid grid-cols-2 gap-1">
              {dot(colors.spawns ?? '#00edff')}
              {dot(colors.visited ?? '#22c55e')}
              {dot(colors.officialEggs ?? '#fbbf24')}
              {dot(colors.visitedEggs ?? '#a3e635')}
            </span>
          }
        >
          青点待访问奇波、绿点今日已访问奇波（04:00 刷新）；琥珀黄待访问蛋、黄绿今日已访问蛋（与 3D 地形配色完全一致）。
        </LegendRow>
        <LegendRow
          title="采集材料"
          sample={
            <span className="flex items-center gap-1">
              {dot(colors.colFlower ?? '#f472b6')}
              {dot(colors.colOre ?? '#a78bfa')}
              {dot(colors.colHerb ?? '#2dd4bf')}
            </span>
          }
        >
          按大类与具体材料（花、矿等）两级折叠筛选；默认圆点，可按单品或整类切换图标。
        </LegendRow>
        <LegendRow
          title="巡航航线与航线覆盖"
          sample={
            <span className="grid gap-1.5">
              {line(colors.planned ?? '#63b6ff')}
              {line(colors.planned ?? '#63b6ff', true)}
            </span>
          }
        >
          蓝实线为飞行段、虚线为陆行段；青色半透明带为航线覆盖范围，彩色虚线为录制参考线。
        </LegendRow>
        <LegendRow
          title="实际航线与实际覆盖"
          sample={
            <span className="grid gap-1.5">
              {line(colors.estimated ?? '#ff5964')}
              <span className="mx-auto size-1.5 rounded-full" style={{ background: '#4bd2ac' }} />
            </span>
          }
        >
          红线为实际运行航线，红带为实际覆盖范围，绿点为定位实测点。
        </LegendRow>
        <LegendRow
          title="发现证据"
          sample={
            <span
              className="map-discovery"
              style={{
                borderColor: colors.sightings,
                boxShadow: rainbow
                  .slice(0, 3)
                  .map((c, i) => `0 0 0 ${i + 1}px ${c}`)
                  .join(','),
              }}
            >
              !
            </span>
          }
        >
          实时识别并定位到的特殊奇波与奇波蛋图标，点击可查看详情。
        </LegendRow>
      </div>
      <p className="mt-2.5 border-t pt-2 text-[11px] text-muted-foreground">
        滚轮缩放、拖动平移；悬停看名称与 Z，点击看详情。
      </p>
    </div>
  )
}
