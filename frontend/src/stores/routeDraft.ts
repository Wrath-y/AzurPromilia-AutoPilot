import { baseline900ToLocalSmooth, localSmoothToBaseline900 } from '@/lib/altitude-speed'
import { actionField, numericKey, numericValue, parsePointNumeric, writeNumeric, type NumericEdit, type NumericField } from '@/lib/numeric-edit'
import { confirmAction, showMessage } from '@/lib/dialogs'
import { isRecordedRoute, upgradeRouteActions } from '@/lib/route-departure'
import { isTaskActive } from '@/lib/patrol-state'
import { useEngine } from './engine'
import { create } from 'zustand'
import type { DepartureRef, NamedPoint, Route, RouteValidation, SprintKey, WaypointAction, WorldPoint } from '@/lib/types'

export const sprintKeys: readonly SprintKey[] = ['W', 'A', 'S', 'D', 'Space', 'Ctrl']
export const sprintLimit = 4096

export type MapTool = 'browse' | 'edit'
export type RouteWorkbench = 'edit' | 'record'

interface DraftSlot {
  route: Route | null
  baseline: string
  dirty: boolean
  selected: string | null
  selectionRevision: number
  validation: RouteValidation | null
  numericEdits: Record<string, NumericEdit>
  mapEditing: boolean
  newLegGround: boolean
  sourceDigest: string | null
  history: Route[]
  selectionHistory: (string | null)[]
  future: Route[]
  futureSelection: (string | null)[]
  activeEdit: { key: string; token: string } | null
  historyGroup: string | null
}
const emptySlot = (): DraftSlot => ({
  route: null, baseline: '', dirty: false, selected: null, selectionRevision: 0, validation: null,
  numericEdits: {}, mapEditing: false, newLegGround: false, sourceDigest: null,
  history: [], selectionHistory: [], future: [], futureSelection: [], activeEdit: null, historyGroup: null,
})
const slotOf = (state: DraftSlot): DraftSlot => Object.fromEntries(
  Object.keys(emptySlot()).map(key => [key, state[key as keyof DraftSlot]]),
) as unknown as DraftSlot
const taskLocked = () => isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active === true

interface RouteDraftState extends DraftSlot {
  workspace: RouteWorkbench
  workspaces: Partial<Record<RouteWorkbench, DraftSlot>>
  switchWorkspace: (workspace: RouteWorkbench) => boolean
  anyDirty: () => boolean
  clearAll: () => void
  setNewLegMode: (ground: boolean) => void
  setSourceDigest: (route: Route, digest: string) => boolean
  movePoint: (id: string, point: WorldPoint) => boolean
  removePoints: (ids: readonly string[]) => boolean
  applyRecordedRoute: (source: Route, canonical: Route) => boolean
  applyRecordedVertical: (source: Route, canonical: Route) => boolean
  editActions: (pointId: string, change: (actions: WaypointAction[]) => void, groupKey?: string) => void
  route: Route | null
  baseline: string
  dirty: boolean
  selected: string | null
  selectionRevision: number
  validation: RouteValidation | null
  setValidation: (validation: RouteValidation) => boolean
  clearValidation: () => void
  numericEdits: Record<string, NumericEdit>
  stageNumeric: (pointId: string, field: NumericField, text: string, panelSpeed?: number) => void
  commitNumeric: (key?: string) => boolean
  cancelNumeric: (key?: string) => void
  adding: boolean
  mapEditing: boolean
  inserting: boolean
  setInserting: (on: boolean) => void
  saving: boolean
  future: Route[]
  futureSelection: (string | null)[]
  activeEdit: { key: string; token: string } | null
  historyGroup: string | null
  beginEdit: (key: string) => void
  endEdit: (key: string) => void
  history: Route[]
  selectionHistory: (string | null)[]
  setMapTool: (tool: MapTool) => void
  install: (route: Route, dirty?: boolean) => void
  edit: (change: (route: Route) => void, groupKey?: string) => void
  select: (id: string | null) => void
  setAdding: (on: boolean) => void
  setMapEditing: (on: boolean) => void
  insertPoint: (
    point: { x: number; y: number; name?: string },
    afterSelected?: boolean,
    beforeIndex?: number,
  ) => boolean
  insertBetween: (beforeIndex: number) => boolean
  setLegMode: (id: string, ground: boolean) => void
  setAllLegs: (ground: boolean) => void
  setStart: (point: NamedPoint & { departure_ref: DepartureRef }) => void
  addSprint: (id: string) => boolean
  removeSprint: (id: string, index: number) => boolean
  toggleSprintKey: (id: string, index: number, key: SprintKey) => void
  clearPoints: () => void
  setSaving: (on: boolean) => void
  undo: () => void
  redo: () => void
  removeSelected: () => void
  clear: () => void
}
const modelDirty = (route: Route | null, baseline: string) => !!route && JSON.stringify(route) !== baseline
export function numericProblems(edits: Record<string, NumericEdit>, route?: Route | null) {
  const projected = route && upgradeRouteActions(route)
  return Object.entries(edits).flatMap(([key, edit]) => {
    const result = parsePointNumeric(edit.text, edit.field, projected?.waypoints.find(p => p.id === edit.pointId))
    return result.ok ? [] : [{ key, ...edit, message: result.message }]
  })
}
export const newId = (prefix: string) => `${prefix}-${crypto.randomUUID()}`
export const copyRoute = (route: Route): Route => ({
  id: isRecordedRoute(route) ? `r-${crypto.randomUUID().replaceAll('-', '').slice(0, 8)}` : newId('custom'), name: route.name, waypoints: structuredClone(route.waypoints),
  // 航点 ID 仅在航线内唯一；副本保留录像样本身份与目录引用。
  ...(isRecordedRoute(route) ? { follow_mode: 'recorded_path' as const } : {}),
  ...(route.input_track ? { input_track: structuredClone(route.input_track) } : {}),
  ...(route.actions_version ? { actions_version: route.actions_version } : {}),
  ...(route.recorded_edit ? { recorded_edit: structuredClone(route.recorded_edit) } : {}),
  ...(route.recorded_vertical ? { recorded_vertical: structuredClone(route.recorded_vertical) } : {}),
})
export const useRouteDraft = create<RouteDraftState>((set, get) => ({
  ...emptySlot(),
  workspace: 'edit',
  workspaces: {},
  switchWorkspace: workspace => {
    const state = get()
    if (state.saving || taskLocked()) return false
    if (workspace === state.workspace) return true
    const stored = slotOf(state)
    stored.activeEdit = null
    stored.historyGroup = null
    set({ ...emptySlot(), ...state.workspaces[workspace], workspace,
      workspaces: { ...state.workspaces, [state.workspace]: stored }, adding: false, inserting: false })
    return true
  },
  anyDirty: () => {
    const state = get()
    return state.dirty || Object.entries(state.workspaces).some(([name, slot]) => name !== state.workspace && slot?.dirty)
  },
  clearAll: () => set({ ...emptySlot(), workspaces: {}, adding: false, inserting: false }),
  setNewLegMode: newLegGround => { if (!get().saving && !taskLocked()) set({ newLegGround }) },
  setSourceDigest: (route, sourceDigest) => {
    const current = get().route
    if (!sourceDigest || !current?.input_track || current.id !== route.id || JSON.stringify(current.input_track) !== JSON.stringify(route.input_track)) return false
    set({ sourceDigest })
    return true
  },
  movePoint: (id, position) => {
    const state = get()
    if (!state.route || state.route.input_track || state.saving || taskLocked() || ![position.x, position.y].every(Number.isFinite)) return false
    state.edit(route => { const point = route.waypoints.find(p => p.id === id); if (point) Object.assign(point, position) })
    return true
  },
  removePoints: ids => {
    const state = get()
    if (!state.route || state.route.input_track || state.saving || taskLocked()) return false
    state.edit(route => { route.waypoints = route.waypoints.filter(p => !ids.includes(p.id)) })
    return true
  },
  applyRecordedRoute: (source, canonical) => {
    const state = get()
    if (state.route !== source || !source.input_track || state.saving || taskLocked() ||
        !canonical.recorded_edit?.source_digest || canonical.id !== source.id ||
        JSON.stringify(canonical.input_track) !== JSON.stringify(source.input_track)) return false
    const route = structuredClone(canonical)
    // 仅服务端回执能发布派生模型；原始输入对象保持不变。
    route.input_track = source.input_track
    // 几何派生与跟飞升降计时彼此独立。
    if (source.recorded_vertical) route.recorded_vertical = source.recorded_vertical
    else delete route.recorded_vertical
    set({ route, sourceDigest: canonical.recorded_edit.source_digest, validation: null,
      history: [...state.history, source].slice(-50), selectionHistory: [...state.selectionHistory, state.selected].slice(-50),
      future: [], futureSelection: [], activeEdit: null, historyGroup: null,
      numericEdits: {}, dirty: JSON.stringify(route) !== state.baseline,
      selected: route.waypoints.some(p => p.id === state.selected) ? state.selected : route.waypoints[0]?.id ?? null,
      selectionRevision: state.selectionRevision + 1 })
    return true
  },
  applyRecordedVertical: (source, canonical) => {
    const state = get()
    if (state.route !== source || !source.input_track || state.saving || taskLocked() ||
        Object.keys(state.numericEdits).length || canonical?.id !== source.id ||
        JSON.stringify(canonical.input_track) !== JSON.stringify(source.input_track)) return false
    // 只采用服务端确认的计时；不以规范化回执覆盖航点、出发设置或原输入。
    state.edit(route => {
      if (canonical.recorded_vertical) route.recorded_vertical = structuredClone(canonical.recorded_vertical)
      else delete route.recorded_vertical
    })
    return true
  },
  editActions: (pointId, change, groupKey) => {
    if (get().route?.input_track || !get().commitNumeric()) return
    get().edit(route => {
      Object.assign(route, upgradeRouteActions(route))
      const point = route.waypoints.find(p => p.id === pointId)
      if (point) change(point.actions ??= [])
    }, groupKey)
  },
  route: null,
  baseline: '',
  dirty: false,
  selected: null,
  selectionRevision: 0,
  numericEdits: {},
  validation: null,
  adding: false,
  mapEditing: false,
  inserting: false,
  saving: false,
  history: [],
  future: [],
  futureSelection: [],
  activeEdit: null,
  historyGroup: null,
  selectionHistory: [],
  install: (route, dirty = false) => {
    if (taskLocked()) return
    set({
      route: structuredClone(route),
      sourceDigest: route.recorded_edit?.source_digest ?? null,
      newLegGround: route.waypoints.length > 1 && route.waypoints.slice(1).every(p => p.ground_arrival),
      ...(isRecordedRoute(route) ? { adding:false, inserting:false, mapEditing:false } : {}),
      baseline: dirty ? '' : JSON.stringify(route),
      dirty,
      selected: route.waypoints[0]?.id ?? null,
      selectionRevision: get().selectionRevision + 1,
      adding: false,
      mapEditing: false,
      inserting: false,
      history: [],
      future: [],
      futureSelection: [],
      activeEdit: null,
      historyGroup: null,
      selectionHistory: [],
      numericEdits: {},
      validation: null,
    })
  },
  clearValidation: () => set({ validation: null }),
  setValidation: (validation) => {
    if (JSON.stringify(get().route) !== validation.fingerprint) return false
    set({ validation })
    return true
  },
  beginEdit: (key) => {
    if (!get().saving && !taskLocked()) set({ activeEdit: { key, token: newId('edit') } })
  },
  endEdit: (key) => {
    const state = get()
    if (taskLocked() || state.activeEdit?.key !== key) return
    const noChange =
      state.historyGroup === state.activeEdit.token &&
      JSON.stringify(state.route) === JSON.stringify(state.history.at(-1))
    set({
      activeEdit: null,
      historyGroup: null,
      ...(noChange
        ? { history: state.history.slice(0, -1), selectionHistory: state.selectionHistory.slice(0, -1) }
        : {}),
    })
  },
  edit: (change, groupKey) => {
    const state = get()
    if (!state.route || state.saving || taskLocked()) return
    const route = structuredClone(state.route)
    change(route)
    // 原始录制是不可变来源；所有点位改动必须带服务端摘要派生跨度。
    if (state.route.input_track) {
      route.input_track = state.route.input_track
      const previous = state.route.waypoints.filter(p => p.track_t !== undefined).map(p => [p.id, p.x, p.y, p.track_t])
      const next = route.waypoints.filter(p => p.track_t !== undefined).map(p => [p.id, p.x, p.y, p.track_t])
      if (JSON.stringify(previous) !== JSON.stringify(next)) return
      route.recorded_edit = state.route.recorded_edit
    }
    // 移动、重排或改为必达即解绑目录，不让陈旧引用跳过普通航点。
    for (const [index, p] of route.waypoints.entries()) {
      if (p.departure_ref && (index !== 0 || p.must_reach || p.x !== p.departure_ref.x || p.y !== p.departure_ref.y)) delete p.departure_ref
    }
    if (state.route.departure_input && route.departure_input && (state.route.id !== route.id ||
        JSON.stringify(state.route.waypoints[0]?.departure_ref) !== JSON.stringify(route.waypoints[0]?.departure_ref) ||
        JSON.stringify(state.route.input_track) !== JSON.stringify(route.input_track))) {
      delete route.departure_input
      delete route.departure_input_digest
    }
    const next = JSON.stringify(route)
    if (next === JSON.stringify(state.route)) return
    const numericEdits = Object.fromEntries(
      Object.entries(state.numericEdits).filter(([, edit]) =>
        route.waypoints.some((point) => point.id === edit.pointId),
      ),
    )
    const group = groupKey && state.activeEdit?.key === groupKey ? state.activeEdit.token : null
    const coalesce = !!group && state.historyGroup === group
    set({
      route,
      validation: null,
      numericEdits,
      history: coalesce ? state.history : [...state.history, state.route].slice(-50),
      selectionHistory: coalesce ? state.selectionHistory : [...state.selectionHistory, state.selected].slice(-50),
      historyGroup: group,
      future: [],
      futureSelection: [],
      dirty: next !== state.baseline || Object.keys(numericEdits).length > 0,
    })
  },
  stageNumeric: (pointId, field, text, panelSpeed) => {
    const state = get(),
      point = state.route?.waypoints.find((item) => item.id === pointId)
    if (!point || state.saving || taskLocked()) return
    const key = numericKey(pointId, field),
      numericEdits = { ...state.numericEdits }
    const valuePoint = actionField(field) && state.route ? upgradeRouteActions(state.route).waypoints.find(p => p.id === pointId) ?? point : point
    const rawVal = numericValue(valuePoint, field)
    const displayVal = panelSpeed !== undefined ? baseline900ToLocalSmooth(rawVal, panelSpeed) : rawVal
    if (text === String(displayVal)) delete numericEdits[key]
    else numericEdits[key] = panelSpeed !== undefined ? { pointId, field, text, panelSpeed } : { pointId, field, text }
    set({ numericEdits, dirty: modelDirty(state.route, state.baseline) || Object.keys(numericEdits).length > 0 })
  },
  commitNumeric: (key) => {
    const state = get()
    if (state.saving || taskLocked()) return false
    const entries = Object.entries(state.numericEdits).filter(([id]) => key === undefined || key === id)
    const projected = state.route && upgradeRouteActions(state.route)
    if (entries.some(([, edit]) => !parsePointNumeric(edit.text, edit.field, projected?.waypoints.find(p => p.id === edit.pointId), edit.panelSpeed).ok)) return false
    if (!entries.length) return true
    state.edit(
      (route) => {
        if (entries.some(([, item]) => actionField(item.field))) Object.assign(route, upgradeRouteActions(route))
        for (const [, edit] of entries) {
          const point = route.waypoints.find((item) => item.id === edit.pointId),
            parsed = parsePointNumeric(edit.text, edit.field, point, edit.panelSpeed)
          if (point && parsed.ok) {
            const toStore = edit.panelSpeed !== undefined ? localSmoothToBaseline900(parsed.value, edit.panelSpeed) : parsed.value
            writeNumeric(point, edit.field, toStore)
          }
        }
      },
      entries.length === 1 ? entries[0][0] : undefined,
    )
    const numericEdits = { ...get().numericEdits }
    for (const [id] of entries) delete numericEdits[id]
    set({ numericEdits, dirty: modelDirty(get().route, get().baseline) || Object.keys(numericEdits).length > 0 })
    return true
  },
  cancelNumeric: (key) => {
    const state = get()
    if (state.saving || taskLocked()) return
    const numericEdits = { ...state.numericEdits }
    if (key === undefined) Object.keys(numericEdits).forEach((id) => delete numericEdits[id])
    else delete numericEdits[key]
    set({ numericEdits, dirty: modelDirty(state.route, state.baseline) || Object.keys(numericEdits).length > 0 })
  },
  select: (selected) => {
    if (!get().saving) set({ selected, selectionRevision: get().selectionRevision + 1 })
  },
  setMapTool: tool => {
    if (get().saving || taskLocked() || !get().route) return
    set({ mapEditing: tool === 'edit', adding: false, inserting: false })
  },
  // 兼容精确坐标入口；地图统一由 browse/edit 两态决定命中行为。
  setAdding: on => get().setMapTool(on ? 'edit' : 'browse'),
  setMapEditing: on => get().setMapTool(on ? 'edit' : 'browse'),
  setInserting: on => get().setMapTool(on ? 'edit' : 'browse'),
  insertPoint: (point, afterSelected = false, beforeIndex) => {
    const state = get()
    if (
      !state.route ||
      !!state.route.input_track ||
      state.saving || taskLocked() ||
      !Number.isFinite(point.x) ||
      !Number.isFinite(point.y) ||
      Math.abs(point.x) > 1e12 ||
      Math.abs(point.y) > 1e12 ||
      (beforeIndex !== undefined &&
        (!Number.isInteger(beforeIndex) || beforeIndex < 1 || beforeIndex >= state.route.waypoints.length))
    )
      return false
    const id = newId('wp')
    state.edit((route) => {
      const index = afterSelected ? route.waypoints.findIndex((waypoint) => waypoint.id === state.selected) : -1
      const at = beforeIndex ?? (index < 0 ? route.waypoints.length : index + 1)
      const ground = beforeIndex !== undefined ? route.waypoints[beforeIndex].ground_arrival : state.newLegGround
      route.waypoints.splice(at, 0, {
        id,
        x: point.x,
        y: point.y,
        name: point.name ?? '',
        must_reach: false,
        altitude_seconds: 0,
        ground_arrival: ground,
        landing_seconds: 0,
        ...(route.actions_version === 1 ? { actions: at === 0 && !ground ? [{ id: newId('action'), kind: 'takeoff' as const }] : [] } : {}),
      })
    })
    set({ selected: id })
    return true
  },
  insertBetween: (beforeIndex) => {
    const state = get()
    if (
      !state.route ||
      !!state.route.input_track ||
      state.saving || taskLocked() ||
      !Number.isInteger(beforeIndex) ||
      beforeIndex < 1 ||
      beforeIndex >= state.route.waypoints.length
    )
      return false
    const a = state.route.waypoints[beforeIndex - 1],
      b = state.route.waypoints[beforeIndex]
    return state.insertPoint({ x: a.x + (b.x - a.x) / 2, y: a.y + (b.y - a.y) / 2 }, false, beforeIndex)
  },
  setLegMode: (id, ground) => {
    get().edit((route) => {
      const index = route.waypoints.findIndex((point) => point.id === id)
      if (index > 0) route.waypoints[index].ground_arrival = ground
    })
  },
  setAllLegs: (ground) => {
    get().edit((route) => {
      for (const point of route.waypoints.slice(1)) point.ground_arrival = ground
    })
  },
  setStart: (point) => {
    const state = get()
    if (!state.route || state.saving || taskLocked() || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return
    let id = state.route.waypoints[0]?.id ?? newId('wp')
    state.edit((route) => {
      const first = route.waypoints[0]
      const reusesPoint = first && first.track_t===undefined && !first.must_reach && !first.ground_arrival && !first.recording_gap_before &&
        first.x === point.x && first.y === point.y && first.id !== 'w1'
      if (first?.departure_ref || reusesPoint) {
        first.x = point.x
        first.y = point.y
        first.name = point.name
        first.departure_ref = point.departure_ref
      } else {
        id = newId('wp')
        route.waypoints.unshift({
          ...point,
          id,
          must_reach: false,
          altitude_seconds: 0,
          ground_arrival: false,
          landing_seconds: 0,
          ...(route.actions_version === 1 ? { actions: !state.newLegGround && route.waypoints.length === 0 ? [{ id: newId('action'), kind: 'takeoff' as const }] : [] } : {}),
        })
      }
    })
    set({ selected: id, selectionRevision: get().selectionRevision + 1 })
  },
  addSprint: (id) => {
    const state = get(), points = state.route?.waypoints
    if (state.saving || !points?.some(p => p.id === id) || points.reduce((n, p) => n + (p.sprint_intervals?.length ?? 0), 0) >= sprintLimit || !state.commitNumeric()) return false
    state.edit(route => {
      const point = route.waypoints.find(p => p.id === id)!
      const intervals = point.sprint_intervals ??= []
      const last = intervals.at(-1)
      intervals.push({ offset_seconds: last ? Math.min(1800, last.offset_seconds + last.duration_seconds) : 0, duration_seconds: 1, keys: [] })
    })
    return true
  },
  removeSprint: (id, index) => {
    const state = get()
    if (!state.route?.waypoints.find(p => p.id === id)?.sprint_intervals?.[index] || !state.commitNumeric()) return false
    state.edit(route => {
      const point = route.waypoints.find(p => p.id === id)!
      point.sprint_intervals!.splice(index, 1)
      if (!point.sprint_intervals!.length) delete point.sprint_intervals
    })
    return true
  },
  toggleSprintKey: (id, index, key) => get().edit(route => {
    const interval = route.waypoints.find(p => p.id === id)?.sprint_intervals?.[index]
    if (interval) interval.keys = sprintKeys.filter(k => k === key ? !interval.keys.includes(key) : interval.keys.includes(k))
  }),
  clearPoints: () => {
    const state = get()
    if (state.saving || taskLocked()) return
    state.edit((route) => {
      route.waypoints = []
    })
    set({ selected: null, adding: false, inserting: false })
  },
  setSaving: (saving) => set({ saving, ...(saving ? { activeEdit: null, historyGroup: null } : {}) }),
  undo: () => {
    const state = get()
    if (state.saving || taskLocked()) return
    if (Object.keys(state.numericEdits).length) {
      state.cancelNumeric()
      set({ activeEdit: null, historyGroup: null })
      return
    }
    const route = state.history.at(-1)
    if (!route || !state.route) return
    const selected = state.selectionHistory.at(-1)
    set({
      route,
      validation: null,
      history: state.history.slice(0, -1),
      selectionHistory: state.selectionHistory.slice(0, -1),
      future: [...state.future, state.route].slice(-50),
      futureSelection: [...state.futureSelection, state.selected].slice(-50),
      activeEdit: null,
      historyGroup: null,
      inserting: state.inserting && route.waypoints.length >= 2,
      dirty: modelDirty(route, state.baseline),
      selectionRevision: state.selectionRevision + 1,
      selected: route.waypoints.some((point) => point.id === selected)
        ? (selected ?? null)
        : (route.waypoints[0]?.id ?? null),
    })
  },
  redo: () => {
    const state = get(),
      route = state.future.at(-1)
    if (state.saving || taskLocked() || !route || !state.route || Object.keys(state.numericEdits).length) return
    const selected = state.futureSelection.at(-1)
    set({
      route,
      validation: null,
      future: state.future.slice(0, -1),
      futureSelection: state.futureSelection.slice(0, -1),
      history: [...state.history, state.route].slice(-50),
      selectionHistory: [...state.selectionHistory, state.selected].slice(-50),
      activeEdit: null,
      historyGroup: null,
      inserting: state.inserting && route.waypoints.length >= 2,
      dirty: modelDirty(route, state.baseline),
      selectionRevision: state.selectionRevision + 1,
      selected: route.waypoints.some((point) => point.id === selected)
        ? (selected ?? null)
        : (route.waypoints[0]?.id ?? null),
    })
  },
  removeSelected: () => {
    const state = get()
    const index = state.route?.waypoints.findIndex((point) => point.id === state.selected) ?? -1
    if (state.saving || taskLocked() || index < 0) return
    if (!state.removePoints([state.selected!])) return
    const points = get().route?.waypoints ?? []
    set({
      selected: points[Math.min(index, points.length - 1)]?.id ?? null,
      inserting: state.inserting && points.length >= 2,
    })
  },
  clear: () => set({ ...emptySlot(), adding: false, inserting: false }),
}))

export async function confirmAllRouteLeave(discard = true) {
  const state = useRouteDraft.getState()
  if (state.saving) { await showMessage('正在保存航线，请等待完成。'); return false }
  if (state.anyDirty() && !(await confirmAction('普通线路或手动录制有未保存修改，确认丢弃两份草稿？', { confirmText: '丢弃草稿' }))) return false
  const current = useRouteDraft.getState()
  if (current.saving || current.route !== state.route || current.workspaces !== state.workspaces || current.numericEdits !== state.numericEdits) return false
  if (discard) state.clearAll()
  return true
}

/** 切换同一工作台的航线时确认丢弃；两个工作台之间切换只保留内存草稿。 */
export async function confirmRouteLeave(discard = true) {
  const state = useRouteDraft.getState()
  if (state.saving) {
    await showMessage('正在保存航线，请等待完成。')
    return false
  }
  if (state.dirty && !(await confirmAction('当前航线有未保存修改，确认丢弃？', { confirmText: '丢弃修改' })))
    return false
  // 等待期间若状态已被其他提交替换，不能丢弃另一份草稿。
  if (
    useRouteDraft.getState().saving ||
    useRouteDraft.getState().route !== state.route ||
    useRouteDraft.getState().numericEdits !== state.numericEdits
  )
    return false
  if (discard) state.clear()
  return true
}
