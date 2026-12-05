/** 将后端原始巡航状态/报错整理为简短分列文案，避免长文本省略或溢出。 */

export interface FormattedPatrolError {
  title: string
  cause: string
  tip?: string
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return '耗时未知'
  }
  const s = Math.round(seconds)
  if (s < 60) return `${s}秒`
  const m = Math.floor(s / 60)
  const rem = s % 60
  if (m < 60) return `${m}分${String(rem).padStart(2, '0')}秒`
  const h = Math.floor(m / 60)
  const remM = m % 60
  return `${h}时${String(remM).padStart(2, '0')}分`
}

export function formatShortTime(finishedAt: string | number | null | undefined): string {
  if (!finishedAt) return ''
  const d = new Date(finishedAt)
  if (Number.isNaN(d.getTime())) return ''
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

export function formatRouteSummary(mapName: string, routeIds: string[]): string {
  const ids = routeIds.filter(Boolean)
  if (!ids.length) return mapName || '未记录'
  if (ids.length === 1) return `${mapName} · ${ids[0]}`
  if (ids.length === 2) return `${mapName} · ${ids[0]}、${ids[1]}`
  return `${mapName} · 共 ${ids.length} 条（${ids[0]} 等）`
}

function cleanRaw(raw: string): string {
  return raw
    .replace(/^(Short full patrol STOP:\s*)/i, '')
    .replace(/^(NavigationError|SmoothAltitudeInterrupted|TaskDisabledException|RuntimeError|ValueError):\s*/i, '')
    .replace(/;\s*[A-Za-z]:\\[^;\n]+/g, '')
    .replace(/;\s*game_hwnd=\d+[^\n]*/g, '')
    .replace(/^推荐导航\s*/g, '')
    .trim()
}

export function formatPatrolError(raw: string | null | undefined): FormattedPatrolError {
  const src = (raw ?? '').trim()
  if (!src) return { title: '状态未知', cause: '未记录详情' }
  const text = cleanRaw(src)

  // 1. 前台焦点 / 管理员权限 / 输入门控
  if (/game not foreground|未在前台|找不到游戏窗口|失去前台|输入门控拒绝|缺少管理员权限/i.test(src)) {
    const isMap = /大地图|TP/i.test(src)
    return {
      title: isMap ? '开图失败' : '巡航中断',
      cause: isMap ? '游戏未在前台或无管理员权限，按 M 未开图' : '游戏失去前台焦点或输入被系统拦截',
      tip: '请管理员身份启动并保持游戏窗口在前台',
    }
  }
  // 2. 手动停止 / 取消
  if (/已暂停\/停止|TaskDisabled|恢复请求已取消|任务已禁用|操作已取消/i.test(src)) {
    return {
      title: '已手动停止',
      cause: '任务已停止，重新开始可续跑未完成点位',
    }
  }
  // 3. 大地图打开/选点失败
  if (/大地图丢失|无法打开大地图|大地图意外关闭|大地图不可用|标点面板/i.test(src)) {
    return {
      title: '开图选点失败',
      cause: text || '按 M 后未检测到有效大地图界面',
      tip: '确认地图快捷键为 M 且无弹窗/对话遮挡',
    }
  }
  // 4. 飞行状态守卫异常
  if (/飞行状态异常|守卫拒绝|guard_negative|flight=ground/i.test(src)) {
    return {
      title: '飞行状态异常',
      cause: text || '连续判定非飞行状态，已安全松键停止',
      tip: '检查航点附近地形擦碰或确认已进入飞行',
    }
  }
  // 5. 传送落地校验失败
  if (/恢复传送|传送未证实|视觉落地|视觉落点|TP 后等待/i.test(src)) {
    return {
      title: '传送校验失败',
      cause: text || '传送后未确认有效落地位置',
      tip: '确认传送点已解锁且无弹窗打断后重试',
    }
  }
  // 6. 停车接回 / 重锚 / 卡墙
  if (/停车接回|大地图重锚|vertical_stuck|撞墙/i.test(src)) {
    return {
      title: '定位恢复失败',
      cause: text || '小地图定位与大地图重锚均未成功',
      tip: '检查是否卡墙并确认小地图已开启锁定方向',
    }
  }
  // 7. 平滑升降通用中断
  if (/平滑升降|升降|SmoothAltitude/i.test(src)) {
    return {
      title: '升降动作中止',
      cause: text || '航中升降未完成，已确认全松键',
      tip: '可直接重新开始继续跑后续线路',
    }
  }
  // 8. 正常完成
  if (/^(completed|success|已完成|巡航完成|全部完成)/i.test(text)) {
    return { title: '巡航已完成', cause: text }
  }
  return {
    title: '巡航结束',
    cause: text || src,
  }
}
