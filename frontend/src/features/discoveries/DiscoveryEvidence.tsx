import { useState, type ReactNode } from 'react'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { located } from '@/features/map/data'
import { mapController } from '@/features/map/controller'
import { probabilityText, speciesForDiscovery } from '@/features/map/habitat-species'
import { SpeciesPortrait } from '@/features/map/portraits'
import { useGeometry } from '@/lib/queries'
import type { Discovery, DiscoveryGate, DiscoverySourceStorage, RunSummary } from '@/lib/types'
import { EvidenceImage, extractOverlayFromRecord } from './EvidenceImage'
import { fixedSiteAssociationText } from './fixed-egg-catalog'
import {
  canVisitEvidence,
  classificationLabel,
  classificationFields,
  coordinateSource,
  discoveryStateLabel,
  discoveryLocationReasons,
  evidenceMembers,
  evidenceStamp,
  evidenceValue,
  gateReason,
  isCatalogAssociated,
  positionText,
  sourceLocation,
  type EvidenceTarget,
} from './evidence'

const summaryClass =
  'cursor-pointer rounded-sm font-medium text-muted-foreground focus-visible:ring-[3px] focus-visible:ring-ring'
const liveSourceLabel = '实时快照（未落盘）'

function isUnpersisted(source?: DiscoverySourceStorage | null) {
  return source?.persisted === false || (source?.storage === 'live' && source.persisted !== true)
}

function Fields({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[88px_minmax(0,1fr)] gap-x-3 gap-y-2 text-xs">
      {rows.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="min-w-0 break-all tabular-nums select-text">{value}</dd>
        </div>
      ))}
    </dl>
  )
}
function Subsection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="mt-4 border-t pt-4">
      <h3 className="mb-3 text-xs font-semibold">{title}</h3>
      {children}
    </div>
  )
}
function Gate({ gate }: { gate?: DiscoveryGate | null }) {
  if (!gate) return <p className="text-xs text-muted-foreground">未提供此门控结果，不推断为通过。</p>
  return (
    <Fields
      rows={[
        ['服务端结论', gate.eligible === true ? '通过' : gate.eligible === false ? '未通过' : '未提供'],
        ['原因', gateReason(gate.reason)],
        ['可信半径(m)', evidenceValue(gate.trusted_radius_m)],
        ['像素推算距离(m)', evidenceValue(gate.apparent_distance_m)],
        ['像素偏移', evidenceValue(gate.pixel_offset)],
        ['几何来源', evidenceValue(gate.geometry_source)],
      ]}
    />
  )
}
export function DiscoveryEvidence({
  target,
  records,
  runs,
  onVisit,
  onCopy,
  onHide,
  pending,
}: {
  target: EvidenceTarget
  records: Discovery[]
  runs: RunSummary[]
  onVisit: (runId: string) => void
  onCopy: (value: string) => Promise<void>
  onHide: () => void
  pending: boolean
}) {
  const members = evidenceMembers(target.item, records)
  const [focusRef, setFocusRef] = useState(target.item.representative_ref ?? target.item.ref)
  const member = members.find((entry) => entry.ref === focusRef) ?? members[0]
  const record = member?.record ?? null
  const source = record?.source_provenance
  const liveSource = isUnpersisted(source)
  const origin = liveSource ? null : sourceLocation(source?.file, source?.json_pointer)
  const classification = record?.classification_provenance
  // 修正文件有独立的落盘状态；原记录分类则跟随原始来源。
  const liveClassification = classification != null
    && (isUnpersisted(classification) || (liveSource && classification.kind !== 'sidecar'))
  const classOrigin = liveClassification ? null : sourceLocation(classification?.file, classification?.json_pointer)
  const correction = record?.coordinate_correction
  const bossCheck = record?.raw_record?.boss_coordinate_check
  const siteAssociation = fixedSiteAssociationText(record?.raw_record?.fixed_site_association)
  const catalogAssociated = record !== null && isCatalogAssociated(record)
  const visitable = canVisitEvidence(record, target.item.map_id, runs)
  const positioned = record !== null && record.discovery_state !== 'pending' && located(record)
  const geometry = useGeometry(target.item.map_id)
  const candidateSpecies = target.kind === 'sightings'
    ? speciesForDiscovery(
      geometry.data,
      record?.fixed_site_id ?? target.item.fixed_site_id,
      (positioned ? record.position : null) ?? target.item.position,
      record?.fixed_site_label ?? target.item.fixed_site_label,
    )
    : []
  return (
    <div role="region" aria-label="结构化发现证据" data-evidence-ref={member?.ref}>
      {candidateSpecies.length > 0 && (
        <div className="mb-3 rounded-xl border border-border/60 bg-muted/25 p-2.5 text-xs">
          <h3 className="font-semibold">该点位可能出现的奇波</h3>
          <ul className="mt-2 space-y-1.5">
            {candidateSpecies.map((species, index) => (
              <li key={`${species.species_id}:${species.source_id ?? index}`} className="flex items-center gap-2 rounded-lg bg-background/70 px-2 py-1.5">
                <SpeciesPortrait icon={species.portrait_key} name={species.name} className="size-7" />
                <div className="min-w-0 flex-1">
                  <p className="font-medium leading-tight">{species.name}</p>
                  <p className="mt-0.5 text-[11px] text-muted-foreground">
                    {species.probability_percent != null ? `${probabilityText(species.probability_percent)} · ` : ''}
                    {species.time_label ?? '时段未知'}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="mb-3 text-xs leading-relaxed text-muted-foreground">
        {target.excluded
          ? '此记录因分类从当前档案排除，原始证据保留。'
          : `${members.length}条成员记录 · ${target.item.observations}次观测；这是发现组/感知批次，不等同于独立个体。`}
      </p>
      <Select
        aria-label="观测成员"
        value={member?.ref}
        onValueChange={setFocusRef}
        options={members.map((entry, index) => ({
          value: entry.ref,
          label: `${index + 1}/${members.length} · ${entry.record?.id ?? entry.summary.id ?? '未编号'}${entry.representative ? '（代表）' : ''} · ${entry.record ? discoveryStateLabel(entry.record) : '未提供状态'}`,
        }))}
      />
      {!record ? (
        <p role="status" className="mt-3 text-xs text-warning">
          成员原始记录未返回或来源重复，无法核对；不以组代表证据补全。原始成员引用：{member?.ref ?? '未提供'}
        </p>
      ) : (
        <>
          {target.kind === 'eggs' && bossCheck !== null && typeof bossCheck === 'object'
            && 'status' in bossCheck && bossCheck.status === 'suspect' && (
              <p className="mt-2.5 text-xs text-warning">
                Boss邻近待复核：此来源靠近已知Boss点位，仍有位置或图像歧义，未按蛋通知。
              </p>
            )}
          {/* 核心摘要：仅展示最关键信息，保证选完成员无需滚动即可直接看下方小地图截图 */}
          <div className="mt-2.5 space-y-2 rounded-lg border border-border/50 bg-muted/20 p-2.5">
            <Fields
              rows={[
                [
                  '世界坐标',
                  <span className="font-mono tabular-nums">
                    {positioned ? positionText(record.position) : '仅感知 · 未定位'}
                  </span>,
                ],
                [
                  '定位来源',
                  positioned
                    ? `${catalogAssociated ? '目录关联推测' : record.position_source === 'user_confirmed_sidecar' ? '人工确认' : '自动门控通过'} · ${coordinateSource(record.position_source)}`
                    : `未定位 · ${discoveryLocationReasons(record)[0] ?? coordinateSource(record.position_source)}`,
                ],
                ...(catalogAssociated ? [[
                  '关联站点',
                  `${evidenceValue(record.fixed_site_label)}${record.fixed_site_id ? ` (${record.fixed_site_id})` : ''}`,
                ] satisfies [string, ReactNode]] : []),
                ['最近观测', evidenceStamp(record.last_seen)],
              ]}
            />
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              <Button
                size="sm"
                variant="outline"
                className="h-6 px-2 text-[11px]"
                disabled={!positioned}
                onClick={() => {
                  if (record && located(record)) mapController.flyTo(...record.position)
                }}
              >
                定位此成员
              </Button>
              <Button
                size="sm"
                variant="outline"
                className="h-6 px-2 text-[11px]"
                disabled={!positioned}
                onClick={() => void onCopy(positionText(record.position))}
              >
                复制坐标
              </Button>
              <Button size="sm" variant="ghost" className="h-6 px-2 text-[11px]" onClick={() => void onCopy(JSON.stringify(record, null, 2))}>
                复制成员证据
              </Button>
            </div>
          </div>

          {(target.kind === 'eggs' || target.kind === 'sightings') && (
            <div className="mt-2.5">
              <EvidenceImage
                mid={record.map_id}
                runId={record.run_id}
                kind={record.evidence_image_kind ?? (target.kind === 'eggs' ? 'egg' : 'special')}
                image={record.evidence_image}
                overlay={extractOverlayFromRecord(record, target.kind)}
                caption="此成员保存的小地图首帧截图 · 叠加框仅用于界面预览"
              />
            </div>
          )}

          <details className="mt-3 text-xs">
            <summary className={summaryClass}>成员详细字段与识别定位依据</summary>
            <div className="mt-2.5 space-y-3">
              {siteAssociation && !catalogAssociated && (
                <p className="text-[11px] text-muted-foreground">{siteAssociation}</p>
              )}
              <Fields
                rows={[
                  ['发现状态', discoveryStateLabel(record)],
                  ['记录ID', evidenceValue(record.id)],
                  ...(catalogAssociated ? [['目录指纹', evidenceValue(record.catalog_fingerprint)] satisfies [string, ReactNode]] : []),
                  ['定位置信度', evidenceValue(record.position_provenance?.confidence)],
                  ['不确定度', evidenceValue(record.uncertainty_units)],
                  ['坐标时间', evidenceStamp(record.position_timestamp)],
                  ['首次观测', evidenceStamp(record.first_seen)],
                  ['拒绝原因', record.projection_reason ? gateReason(record.projection_reason) : '无'],
                ]}
              />
            </div>
          <Subsection title="分类依据">
            <Fields
              rows={[
                ['当前分类', classificationLabel(record.classification)],
                [
                  '原记录标签',
                  evidenceValue(classification?.declared_classification ?? record.raw_record?.classification),
                ],
                [
                  '采用来源',
                  classification?.kind === 'sidecar'
                    ? '分类修正文件'
                    : classification?.kind === 'record'
                      ? liveClassification
                        ? liveSourceLabel
                        : '原始记录'
                      : '未提供可识别分类来源',
                ],
                [
                  '修正是否采用',
                  classification?.sidecar
                    ? classification.sidecar.applied
                      ? '已采用'
                      : '未采用：unknown不覆盖原记录'
                    : '无已返回的有效分类修正',
                ],
              ]}
            />
            <p className="mt-3 text-[11px] leading-relaxed text-muted-foreground">
              定位置信度不是分类分数；定位半径不是分类门槛。未记录的分类阈值不推断。
            </p>
            <details className="mt-3 text-xs">
              <summary className={summaryClass}>分类来源文件与位置</summary>
              <div className="mt-3">
                <Fields
                  rows={[
                    ['分类来源位置', liveClassification ? liveSourceLabel : classOrigin ?? '未提供'],
                    ['分类修正文件', classification?.sidecar?.file ?? '未提供'],
                    ['修正记录位置', classification?.sidecar?.json_pointer ?? '未提供'],
                  ]}
                />
              </div>
              <Button
                size="sm"
                variant="ghost"
                className="mt-3"
                disabled={!classOrigin}
                onClick={() => {
                  if (classOrigin) void onCopy(classOrigin)
                }}
              >
                复制分类来源位置
              </Button>
            </details>
            {record.classification_evidence && Object.keys(record.classification_evidence).length > 0 && (
              <details className="mt-3 text-xs">
                <summary className={summaryClass}>记录的分类修正依据</summary>
                <div className="mt-3">
                  <Fields rows={classificationFields(record.classification_evidence)} />
                </div>
              </details>
            )}
          </Subsection>
          <Subsection title="坐标门控与来源快照">
            <p className="mb-3 text-[11px] leading-relaxed text-muted-foreground">
              服务端结论原样展示，不根据距离重新判定。最新观测失败不一定推翻更早的有效锚点。
            </p>
            <details className="text-xs">
              <summary className={summaryClass}>最新观测门控</summary>
              <div className="mt-3">
                <Gate gate={record.latest_observation_gate} />
              </div>
            </details>
            <details className="mt-3 text-xs">
              <summary className={summaryClass}>采用坐标的自动门控</summary>
              <div className="mt-3">
                <Gate gate={record.position_gate} />
                {record.position_source === 'user_confirmed_sidecar' && (
                  <p className="mt-2 text-warning">当前坐标来自人工确认，没有伪造自动门控通过。</p>
                )}
              </div>
            </details>
            <details className="mt-3 text-xs">
              <summary className={summaryClass}>各候选来源判定（{record.coordinate_decisions?.length ?? 0}项）</summary>
              {!record.coordinate_decisions?.length ? (
                <p className="mt-3 text-muted-foreground">未提供来源判定。</p>
              ) : (
                <div className="mt-3 divide-y">
                  {record.coordinate_decisions.map((decision, index) => (
                    <div key={index} className="py-3 first:pt-0">
                      <h4 className="mb-2 font-medium">{coordinateSource(decision.source)}</h4>
                      <p className="mb-2 text-muted-foreground">坐标时间：{evidenceStamp(decision.timestamp)}</p>
                      <Gate gate={decision.gate} />
                    </div>
                  ))}
                </div>
              )}
            </details>
          </Subsection>
          {correction && (
            <Subsection title="人工修正与记录绑定">
              <Fields
                rows={[
                  [
                    '处理结果',
                    correction.action === 'user_confirmed_anchor'
                      ? '采用人工确认锚点'
                      : correction.action === 'unlocated'
                        ? '按会话复核保留未定位'
                        : evidenceValue(correction.action),
                  ],
                  [
                    '身份/指纹校验',
                    correction.record_fingerprint_matched === true
                      ? '记录绑定通过'
                      : correction.record_fingerprint_matched === false
                        ? '未通过或未提供合格确认，不采用锚点'
                        : '未提供',
                  ],
                  ['修正会话', evidenceValue(correction.run_id)],
                  ['修正文件', evidenceValue(correction.sidecar)],
                  ['修正理由', evidenceValue(correction.reason)],
                  [
                    '原自动候选',
                    `${positionText(correction.automatic_position_before_review)}（仅诊断，不替代当前坐标）`,
                  ],
                ]}
              />
            </Subsection>
          )}
          </details>
          <details className="mt-3 text-xs">
            <summary className={summaryClass}>来源与运行记录</summary>
          <Subsection title="原始来源与跳转">
            <Fields
              rows={[
                ['记录引用', record.ref],
                ['会话ID', record.run_id],
                ...(liveSource
                  ? [['原始来源', liveSourceLabel]]
                  : [['原文件', source?.file ?? '未提供'], ['JSON位置', source?.json_pointer ?? '未提供']]
                ) satisfies [string, ReactNode][],
              ]}
            />
            <div className="mt-3 flex flex-wrap gap-2">
              <Button
                size="sm"
                variant="outline"
                disabled={!origin}
                onClick={() => {
                  if (origin) void onCopy(origin)
                }}
              >
                复制来源位置
              </Button>
              <Button size="sm" variant="ghost" disabled={!visitable} onClick={() => onVisit(record.run_id)}>
                查看会话记录
              </Button>
            </div>
            {!visitable && (
              <p className="mt-2 text-[11px] text-muted-foreground">
                当前地图没有可核对的该会话报告，不跳到其他地图或冒用最新记录。
              </p>
            )}
          </Subsection>
          </details>
        </>
      )}
      <details className="mt-4 text-xs">
        <summary className={summaryClass}>全部成员与来源（{members.length}条）</summary>
        <pre className="mt-2 max-h-64 overflow-auto rounded-md bg-muted p-3 select-text">
          {JSON.stringify(
            members.map((entry) => entry.record ?? { ref: entry.ref, evidence_missing: true }),
            null,
            2,
          )}
        </pre>
      </details>
      <details className="mt-3 text-xs">
        <summary className={summaryClass}>原始 JSON / 观测依据</summary>
        <pre className="mt-2 max-h-64 overflow-auto rounded-md bg-muted p-3 select-text">
          {JSON.stringify(record?.raw_record ?? member?.summary ?? target.item, null, 2)}
        </pre>
      </details>
      <div className="mt-4 flex flex-wrap gap-2">
        <Button
          size="sm"
          variant="ghost"
          onClick={() =>
            void onCopy(
              JSON.stringify(
                {
                  group: target.item,
                  members: members.map((entry) => entry.record ?? { ref: entry.ref, evidence_missing: true }),
                },
                null,
                2,
              ),
            )
          }
        >
          复制详情
        </Button>
        {!target.excluded && (
          <Button variant="outline" size="sm" disabled={pending} onClick={onHide}>
            标记误报 / 隐藏
          </Button>
        )}
      </div>
    </div>
  )
}
