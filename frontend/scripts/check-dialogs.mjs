import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/lib/dialogs.ts', import.meta.url), 'utf8')
const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText
const { confirmAction, showMessage, getDialog, hasDialog, subscribeDialogs, finishDialog } = await import(
  `data:text/javascript;base64,${Buffer.from(js).toString('base64')}`
)
let notifications = 0
const unsubscribe = subscribeDialogs(() => {
  notifications++
})
assert.equal(hasDialog(), false)
const first = confirmAction('丢弃草稿？')
const id = getDialog().id
assert.equal(getDialog().kind, 'confirm')
const second = confirmAction('删除航线？', { confirmText: '删除' })
assert.equal(getDialog().id, id)
assert.equal(notifications, 1)
finishDialog(id + 999, true)
assert.equal(getDialog().id, id)
finishDialog(id, false)
assert.equal(await first, false)
assert.equal(getDialog().message, '删除航线？')
assert.equal(getDialog().confirmText, '删除')
finishDialog(id, true)
assert.equal(getDialog().message, '删除航线？')
finishDialog(getDialog().id, true)
assert.equal(await second, true)
const message = showMessage('保存未完成')
assert.equal(getDialog().kind, 'alert')
assert.equal(getDialog().confirmText, '知道了')
finishDialog(getDialog().id, true)
assert.equal(await message, true)
assert.equal(hasDialog(), false)
assert.equal(getDialog(), null)
unsubscribe()
const final = confirmAction('已注销监听')
assert.equal(notifications, 5)
finishDialog(getDialog().id, false)
assert.equal(await final, false)
console.log('主题弹窗：真实队列、取消/确认、陈旧按钮、提示与订阅回收通过')
