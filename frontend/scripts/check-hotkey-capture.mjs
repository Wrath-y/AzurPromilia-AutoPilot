import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'

async function load(path) {
  const source = await readFile(new URL(path, import.meta.url), 'utf8')
  const output = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText
  return import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`)
}
const { captureHotkey } = await load('../src/lib/hotkey.ts')
const key = (k, code, mods = {}) => ({
  key: k,
  code,
  ctrlKey: false,
  altKey: false,
  shiftKey: false,
  metaKey: false,
  ...mods,
})

assert.deepEqual(captureHotkey(key('Control', 'ControlLeft', { ctrlKey: true })), { kind: 'pending' })
assert.deepEqual(captureHotkey(key('Escape', 'Escape')), { kind: 'cancel' })
assert.deepEqual(captureHotkey(key('Pause', 'Pause')), { kind: 'bound', value: 'Pause' })
assert.deepEqual(captureHotkey(key('F8', 'F8')), { kind: 'bound', value: 'F8' })
// 修饰键顺序固定为 Ctrl+Alt+Shift+Win，与后端规范写法一致。
assert.deepEqual(captureHotkey(key('F12', 'F12', { shiftKey: true, ctrlKey: true })), {
  kind: 'bound',
  value: 'Ctrl+Shift+F12',
})
// Ctrl+Pause 在浏览器里 key 常是 "Cancel"，按物理键 code 识别。
assert.deepEqual(captureHotkey(key('Cancel', 'Pause', { ctrlKey: true })), { kind: 'bound', value: 'Ctrl+Pause' })
assert.deepEqual(captureHotkey(key('!', 'Digit1', { ctrlKey: true, shiftKey: true })), {
  kind: 'bound',
  value: 'Ctrl+Shift+1',
})
assert.deepEqual(captureHotkey(key('k', 'KeyK', { altKey: true })), { kind: 'bound', value: 'Alt+K' })
// 裸字母/只带 Shift 的字母会吞掉游戏按键，拒绝。
assert.equal(captureHotkey(key('w', 'KeyW')).kind, 'invalid')
assert.equal(captureHotkey(key('W', 'KeyW', { shiftKey: true })).kind, 'invalid')
assert.equal(captureHotkey(key(' ', 'Space')).kind, 'invalid')
assert.equal(captureHotkey(key('Escape', 'Escape', { ctrlKey: true })).kind, 'invalid')
console.log('hotkey capture: ok')
