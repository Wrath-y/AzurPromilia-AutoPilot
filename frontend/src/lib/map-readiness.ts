import type { MapSummary } from './types'

export type MapReadinessStatus = 'loading' | 'error' | 'empty' | 'unavailable' | 'ready'
export interface MapReadiness {
  status: MapReadinessStatus
  ready: boolean
  map?: MapSummary
}
/** 目录失败时不将残留缓存当确认；不在这里猜地图或改任务配置。 */
export function mapReadiness(
  mid: string,
  maps: MapSummary[] | undefined,
  pending: boolean,
  error: unknown,
): MapReadiness {
  if (error) return { status: 'error', ready: false }
  if (pending || !maps) return { status: 'loading', ready: false }
  if (!maps.length) return { status: 'empty', ready: false }
  const map = maps.find((item) => item.id === mid)
  return map ? { status: 'ready', ready: true, map } : { status: 'unavailable', ready: false }
}
export function mapReadinessText(status: MapReadinessStatus) {
  return {
    loading: '正在读取地图目录…',
    error: '地图目录读取失败，请重试。',
    empty: '还没有可用地图。请先下载至少一张地图，完成后重启软件；已有本地地图也可通过地图管理导入。',
    unavailable: '当前地图不可用。请下载所需地图后重启，或通过地图管理选择已安装的地图。',
    ready: '',
  }[status]
}
/** enabled之外保留本地校验，显式refetch也不能绕过目录门控发送无效请求。 */
export function readReadyMap<T>(state: MapReadiness, read: () => T): T {
  if (!state.ready) throw new Error(mapReadinessText(state.status))
  return read()
}
