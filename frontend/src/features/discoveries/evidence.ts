import type { Discovery, DiscoveryData, RunSummary } from '@/lib/types'

export type DiscoveryKind = 'sightings' | 'eggs'
export interface EvidenceTarget {
  item: Discovery
  kind: DiscoveryKind
  excluded: boolean
}
export const discoveryStateLabel = (item: Pick<Discovery, 'discovery_state' | 'position_allowed'>) =>
  item.discovery_state === 'pending' ? '待确认'
    : item.discovery_state === 'located' ? '已定位'
      : item.discovery_state === 'unlocated' ? '未定位' : item.position_allowed ? '已定位' : '未定位'

export const discoveryKey = (kind: DiscoveryKind, item: Discovery, excluded = false) =>
  `${excluded ? 'excluded:' : ''}${kind}:${excluded ? item.ref : (item.group_id ?? item.ref)}`

/** 来源按种类和地图隔离；重分类蛋不能误取发现接口中的同ref副本。 */
export function evidenceRecords(data: DiscoveryData | undefined, kind: DiscoveryKind, mapId: string) {
  return (kind === 'eggs' ? (data?.records ?? []) : (data?.sightings ?? [])).filter((row) => row.map_id === mapId)
}
export function excludedEvidence(sightings?: DiscoveryData, eggs?: DiscoveryData): EvidenceTarget[] {
  return [
    ...(sightings?.excluded ?? [])
      .filter((item) => item.classification !== 'egg')
      .map((item) => ({ item, kind: 'sightings' as const, excluded: true })),
    ...(eggs?.excluded ?? []).filter((item) => item.classification_excluded !== false)
      .map((item) => ({ item, kind: 'eggs' as const, excluded: true })),
  ]
}
export function evidenceMembers(item: Discovery, records: Discovery[]) {
  const members = item.members?.length ? item.members : [{ ref: item.representative_ref ?? item.ref }]
  const byRef = new Map<string, Discovery | null>()
  for (const record of records) {
    if (record.map_id === item.map_id) byRef.set(record.ref, byRef.has(record.ref) ? null : record)
  }
  return [...new Map(members.map((member) => [member.ref, member])).values()].map((member) => {
    // 缺失/重复来源不能用组代表记录填补，否则会把别人的坐标和依据借给此成员。
    const record = byRef.get(member.ref) ?? null
    return {
      ref: member.ref,
      summary: member,
      record,
      representative: member.ref === (item.representative_ref ?? item.ref),
    }
  })
}
export function canVisitEvidence(record: Pick<Discovery, 'map_id' | 'run_id'> | null, mapId: string, runs: RunSummary[]) {
  return Boolean(record && record.map_id === mapId && runs.some((run) => run.id === record.run_id))
}
const classifications: Record<string, string> = {
  special: '特殊奇波',
  egg: '奇波蛋',
  puzzle: '谜题',
  background: '背景',
  unknown: '未确定',
}
export const classificationLabel = (value: unknown) =>
  typeof value === 'string'
    ? Object.hasOwn(classifications, value)
      ? classifications[value]
      : `未识别标签（${value}）`
    : '未提供'
const sources: Record<string, string> = {
  coordinate_anchor: '近中心锚点快照',
  best_interior_estimate: '历史内部估计快照',
  estimated_world: '发现记录世界估计',
  world_estimate: '蛋记录世界估计',
  user_confirmed_sidecar: '人工确认修正',
  fixed_site_catalog: '目录关联推测，坐标来自固定站点目录',
}
export const coordinateSource = (value: string | null | undefined) =>
  value ? (Object.hasOwn(sources, value) ? sources[value] : `未识别来源（${value}）`) : '未提供'
export const isCatalogAssociated = (record: Pick<Discovery, 'position_source' | 'coordinate_status'>) =>
  record.position_source === 'fixed_site_catalog' || record.coordinate_status === 'catalog_associated'

const reasons: Record<string, string> = {
  within_trusted_radius: '通过来源门控',
  screen_marker_only: '仅屏幕标记，不能定位',
  edge_bearing_only: '边缘压缩，仅保留方向',
  missing_minimap_pixel_geometry: '缺少小地图像素几何',
  outside_trusted_radius: '超出可信半径',
  coordinate_ineligible: '来源明确禁止定位',
  invalid_coordinate_policy: '坐标策略证据无效',
  pose_unverified: '玩家位姿未经验证',
  pose_uncertain: '玩家位姿误差超限或缺失',
  inconsistent_pixel_distance: '像素与记录距离不一致',
  no_recorded_coordinate: '未记录坐标',
  missing_coordinate_timestamp: '缺少坐标时间',
  cross_refresh_coordinate: '坐标跨刷新周期',
  missing_source_player_pose: '缺少来源位姿',
  coordinate_observation_mismatch: '坐标与来源投影不一致',
  run_review_unconfirmed: '会话复核未确认此记录',
  awaiting_same_frame_fix: '等待同一原帧的定位结果',
  missing_or_stale_source: '原帧来源缺失或已过期',
  bearing_only: '只有方向，缺少可靠距离',
  world_marker_no_range: '仅世界浮标，缺少可靠距离',
  multiple_catalog_candidates: '存在多个目录候选，无法唯一关联',
  multiple_tracks: '存在多个目标候选，无法唯一关联',
  needs_two_source_frames: '等待另一独立原帧确认',
  conflicting_source_frames: '不同原帧的候选冲突',
  candidate_pool_overflow: '候选过多，无法可靠关联',
  no_catalog_candidate: '没有匹配的目录候选',
  query_mask_too_small: '遮罩后有效图像不足，无法定位',
  structural_mask_rejected: '结构遮罩不足以支持定位',
  mask_rejected: '定位遮罩未通过检查',
  query_mask_invalid: '定位遮罩无效',
  query_mask_shape_mismatch: '定位遮罩尺寸不匹配',
  mask_invalid: '定位遮罩无效',
  empty_base_mask: '定位遮罩没有有效区域',
  invalid_pose: '玩家位姿缺失或无效',
  pose_frame_mismatch: '玩家位姿与观测不属于同一原帧',
  unsupported_pose_source: '玩家位姿来源不受信任',
  invalid_pose_verification: '玩家位姿验证证据无效',
  discontinuous_pose: '玩家位姿不连续，无法可靠关联',
  absolute_position_uncalibrated: '玩家绝对位置尚未标定',
  edge_clamped: '图标贴近小地图边缘，只有方向',
  legacy_mixed_sources: '旧版混合来源不能用于精确定位',
  two_unique_near_center_frames: '两原帧唯一候选通过目录关联；非目标实测',
  unique_same_frame_bearing_catalog: '方位目录推测：已知目录中唯一匹配；非实测',
  multiple_bearing_catalog_candidates: '方位对应多个已知站点，暂不选择其中一个',
}
export const gateReason = (value: string | null | undefined) =>
  value ? (Object.hasOwn(reasons, value) ? reasons[value] : `未识别原因（${value}）`) : '未提供'
/** 只读取成员自身的明确证据；不以观测数、目录候选或导航位姿补出精确点。 */
export function discoveryLocationReasons(record: Discovery): string[] {
  if (isCatalogAssociated(record)) return [record.position_provenance?.method === 'same_frame_bearing_catalog'
    ? '方位目录推测：已知目录中唯一匹配；非实测，也不代表物种确认'
    : '目录关联推测，坐标来自固定站点目录；非实测']
  if (record.discovery_state !== 'pending' && record.position_allowed === true
    && Array.isArray(record.position) && record.position.length === 2 && record.position.every(Number.isFinite)) return []
  const labels = new Set<string>()
  const add = (value: unknown) => {
    if (typeof value === 'string' && value !== 'within_trusted_radius'
      && value !== 'two_unique_near_center_frames' && Object.hasOwn(reasons, value)) labels.add(reasons[value])
  }
  const object = (value: unknown): Record<string, unknown> =>
    value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
  const gate = (value: unknown) => {
    const evidence = object(value)
    if (evidence.eligible !== true) add(evidence.reason)
  }
  const binding = (value: unknown) => {
    const evidence = object(value)
    // 只看到原始关联成功不等于服务端采用，不能在这里声称已定位。
    if (evidence.status === 'catalog_associated' || evidence.status === 'associated') return
    add(evidence.reason)
    add(evidence.status)
    const diagnostic = object(evidence.diagnostics)
    add(diagnostic.reason)
    add(diagnostic.status)
    if (evidence.status === 'bearing_candidates') add('bearing_only')
  }
  add(record.projection_reason)
  gate(record.position_gate)
  gate(record.latest_observation_gate)
  const raw = object(record.raw_record)
  const currentDiagnostic = (value: unknown, source: Record<string, unknown>) => {
    const diagnostic = object(value)
    return typeof source.frame_id === 'string' && source.frame_id.length > 0
      && typeof source.capture_timestamp === 'number' && Number.isFinite(source.capture_timestamp)
      && diagnostic.frame_id === source.frame_id && diagnostic.captured_at === source.capture_timestamp
      ? diagnostic : null
  }
  const diagnostic = currentDiagnostic(raw.fixed_site_binding_diagnostics, raw)
    ?? currentDiagnostic(record.fixed_site_binding_diagnostics, record)
  if (diagnostic) binding(diagnostic)
  else {
    binding(record.fixed_site_binding)
    binding(raw.fixed_site_binding)
  }
  add(raw.projection_reason)
  add(raw.coordinate_status)
  gate(raw.position_gate)
  gate(raw.latest_observation_gate)
  binding(raw.fixed_site_association)
  if (raw.source === 'world_marker') add('world_marker_no_range')
  if (raw.player_pose_verified === false) add('pose_unverified')
  if (record.discovery_state === 'pending') labels.add('类别尚待确认；观测记录不等于已确认目标')
  return labels.size ? [...labels] : ['未提供可核对的定位原因（旧版或缺少字段）；不推断为已定位']
}

/** 批次仅按ref/map核对到的成员聚合；同一成员同类原因去重，不借代表记录补缺。 */
export function discoveryLocationSummary(item: Discovery, records: Discovery[]) {
  if (isCatalogAssociated(item)) return '目录关联推测，坐标来自固定站点目录；非实测'
  if (item.discovery_state !== 'pending' && item.position_allowed === true
    && Array.isArray(item.position) && item.position.length === 2 && item.position.every(Number.isFinite)) return null
  if (!item.members?.length) return discoveryLocationReasons(item).join('；')
  const counts = new Map<string, number>()
  for (const member of evidenceMembers(item, records)) {
    const labels = member.record ? discoveryLocationReasons(member.record) : ['成员证据缺失或重复，无法核对定位原因']
    for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1)
  }
  return [...counts].map(([label, count]) => `${label}（${count}条来源）`).join('；')
}

export const evidenceStamp = (value: number | null | undefined) =>
  typeof value === 'number' && Number.isFinite(value) && !Number.isNaN(new Date(value * 1000).getTime())
    ? new Date(value * 1000).toLocaleString('zh-CN', { hour12: false })
    : '未提供'
export function evidenceValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return '未提供'
  if (typeof value === 'boolean') return value ? '是' : '否'
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '无效数值'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}
export function positionText(value: unknown) {
  return Array.isArray(value) && value.length === 2 && value.every((n) => typeof n === 'number' && Number.isFinite(n))
    ? value.map((n: number) => n.toFixed(1)).join(', ')
    : '未提供'
}
export function sourceLocation(file?: string | null, pointer?: string | null) {
  return file ? `${file}${pointer ? '#' + pointer : ''}` : null
}

/** 仅翻译确有含义的原字段；未知字段保留键名，原始JSON仍可核对。 */
export function classificationFields(evidence: Record<string, unknown>): [string, string][] {
  const labels: Record<string, string> = {
    classification: '记录分类',
    reason: '记录说明',
    threshold: '记录阈值',
    score: '记录分数',
    confidence: '记录置信度',
    source: '依据来源',
    method: '记录方法',
    note: '补充说明',
  }
  return Object.entries(evidence).map(([key, value]) => [
    Object.hasOwn(labels, key) ? labels[key] : `原字段：${key}`,
    key === 'classification' ? classificationLabel(value) : evidenceValue(value),
  ])
}
