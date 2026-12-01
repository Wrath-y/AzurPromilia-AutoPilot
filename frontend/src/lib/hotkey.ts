/** 急停热键绑定：把一次按键事件转成后端 parse_hotkey 接受的写法（如 Ctrl+Shift+F12）。 */

export interface HotkeyEventLike {
  key: string
  code: string
  ctrlKey: boolean
  altKey: boolean
  shiftKey: boolean
  metaKey: boolean
}

const MODIFIER_KEYS = new Set(['Control', 'Alt', 'Shift', 'Meta', 'OS', 'AltGraph'])
const SPECIAL: Record<string, string> = {
  Pause: 'Pause',
  ScrollLock: 'ScrollLock',
  Insert: 'Insert',
  Delete: 'Delete',
  Home: 'Home',
  End: 'End',
  PageUp: 'PageUp',
  PageDown: 'PageDown',
}

export type HotkeyCapture =
  | { kind: 'pending' } // 只按了修饰键，继续等主键
  | { kind: 'cancel' }
  | { kind: 'bound'; value: string }
  | { kind: 'invalid'; reason: string }

export function captureHotkey(e: HotkeyEventLike): HotkeyCapture {
  if (MODIFIER_KEYS.has(e.key)) return { kind: 'pending' }
  const mods = [e.ctrlKey && 'Ctrl', e.altKey && 'Alt', e.shiftKey && 'Shift', e.metaKey && 'Win'].filter(
    Boolean,
  ) as string[]
  if (e.key === 'Escape' && mods.length === 0) return { kind: 'cancel' }
  let main: string | undefined
  // 按 code 取物理键：Shift+1 的 key 是 "!"，Ctrl+Pause 的 key 可能是 "Cancel"。
  if (/^F([1-9]|1\d|2[0-4])$/.test(e.code)) main = e.code
  else if (/^Key[A-Z]$/.test(e.code)) main = e.code.slice(3)
  else if (/^Digit\d$/.test(e.code)) main = e.code.slice(5)
  else if (e.code in SPECIAL) main = SPECIAL[e.code]
  if (!main) return { kind: 'invalid', reason: `不支持“${e.key}”，请用 F1–F24、Pause、Insert 等功能键` }
  if (main.length === 1 && !mods.some((m) => m !== 'Shift'))
    return { kind: 'invalid', reason: `字母/数字键必须配合 Ctrl、Alt 或 Win，否则会吞掉游戏按键` }
  return { kind: 'bound', value: [...mods, main].join('+') }
}
