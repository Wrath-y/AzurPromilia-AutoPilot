import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/lib/desktop-close-state.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const { confirmDesktopClose, createDesktopCloseBridge, createClosePoller } = await import(
  `data:text/javascript;base64,${Buffer.from(output).toString('base64')}`
)
const state = { busy: false, dirty: false, active: false, connected: true }
let asked = [],
  alerts = []
const dialogs = (answers) => ({
  confirm: (message) => {
    asked.push(message)
    return answers.shift() ?? false
  },
  alert: (message) => alerts.push(message),
})
assert.equal(await confirmDesktopClose(state, dialogs([])), true)
assert.equal(asked.length, 0)
assert.equal(await confirmDesktopClose({ ...state, busy: true, dirty: true }, dialogs([true])), false)
assert.equal(alerts.length, 1)
assert.equal(await confirmDesktopClose({ ...state, dirty: true }, dialogs([false])), false)
assert.equal(await confirmDesktopClose({ ...state, dirty: true }, dialogs([true])), true)
assert.equal(await confirmDesktopClose({ ...state, active: true }, dialogs([false])), false)
assert.equal(await confirmDesktopClose({ ...state, active: true }, dialogs([true])), true)
assert.equal(await confirmDesktopClose({ ...state, dirty: true, active: true }, dialogs([true, false])), false)
assert.equal(await confirmDesktopClose({ ...state, dirty: true, active: true }, dialogs([true, true])), true)
assert.equal(await confirmDesktopClose({ ...state, connected: false }, dialogs([false])), false)
assert.equal(await confirmDesktopClose({ ...state, connected: false }, dialogs([true])), true)
for (const recording of ['recording', 'stopped']) {
  asked = []
  assert.equal(await confirmDesktopClose({ ...state, recording }, dialogs([false])), false)
  assert.equal(await confirmDesktopClose({ ...state, recording }, dialogs([true])), true)
  assert.equal(asked.length, 2)
  assert.match(asked[0], /手飞录制/)
  assert.doesNotMatch(asked[0], /暂停/)
}
// 桥接直接使用不可变草稿快照，保留选点、编辑模式与撤销历史。
function fixture(initial = state, inert = false) {
  let currentState = { ...initial }
  let draft = { route: { name: '待保存航线' }, history: ['旧版本'], selected: 'wp-1', dirty: true }
  const original = draft
  const page = { inert }
  const answers = []
  const prompts = []
  let cleared = 0
  const bridge = createDesktopCloseBridge({
    readState: () => currentState,
    getDraft: () => draft,
    clearDraft: () => {
      cleared++
      draft = null
    },
    restoreDraft: (backup) => (draft = backup),
    page,
    dialogs: {
      confirm: (message) => {
        prompts.push(message)
        return answers.shift() ?? false
      },
      alert: (message) => prompts.push(message),
    },
  })
  return {
    bridge,
    page,
    answers,
    prompts,
    original,
    draft: () => draft,
    cleared: () => cleared,
    busy: () => (currentState = { ...currentState, busy: true }),
  }
}
const cancelledDraft = fixture({ ...state, dirty: true, active: true })
assert.equal(cancelledDraft.bridge.commit(), false)
cancelledDraft.answers.push(false)
assert.equal(await cancelledDraft.bridge.check(), false)
assert.strictEqual(cancelledDraft.draft(), cancelledDraft.original)
assert.equal(cancelledDraft.page.inert, false)
cancelledDraft.answers.push(true, false)
assert.equal(await cancelledDraft.bridge.check(), false)
assert.strictEqual(cancelledDraft.draft(), cancelledDraft.original)
assert.equal(cancelledDraft.page.inert, false)
cancelledDraft.answers.push(true, true)
assert.equal(await cancelledDraft.bridge.check(), true)
assert.equal(await cancelledDraft.bridge.check(), true)
assert.equal(cancelledDraft.prompts.length, 5)
assert.equal(cancelledDraft.page.inert, true)
assert.strictEqual(cancelledDraft.draft(), cancelledDraft.original)
cancelledDraft.bridge.cancel()
assert.equal(cancelledDraft.page.inert, false)
assert.strictEqual(cancelledDraft.draft(), cancelledDraft.original)

const failedDestroy = fixture()
assert.equal(await failedDestroy.bridge.check(), true)
assert.equal(failedDestroy.bridge.commit(), true)
assert.equal(failedDestroy.bridge.commit(), true)
assert.equal(failedDestroy.cleared(), 1)
assert.equal(failedDestroy.draft(), null)
failedDestroy.bridge.cancel()
assert.strictEqual(failedDestroy.draft(), failedDestroy.original)
assert.equal(failedDestroy.page.inert, false)
failedDestroy.bridge.cancel()
assert.strictEqual(failedDestroy.draft(), failedDestroy.original)
assert.equal(failedDestroy.bridge.commit(), false)
assert.equal(await failedDestroy.bridge.check(), true)
failedDestroy.bridge.cancel()

const lateSave = fixture()
assert.equal(await lateSave.bridge.check(), true)
lateSave.busy()
assert.equal(lateSave.bridge.commit(), false)
lateSave.bridge.cancel()
assert.strictEqual(lateSave.draft(), lateSave.original)
assert.equal(lateSave.page.inert, false)
const alreadyInert = fixture(state, true)
alreadyInert.bridge.cancel()
assert.equal(alreadyInert.page.inert, true)
assert.equal(await alreadyInert.bridge.check(), true)
alreadyInert.bridge.cancel()
assert.equal(alreadyInert.page.inert, true)
console.log('原生关窗前端回归通过：提交中/草稿/运行/断连确认、重复握手、失败恢复与撤销历史保留')

// 异步弹窗不能被当作立即同意；取消后的迟到确认不能将页面永久inert。
let resolvePending
const pendingFixture = fixture({ ...state, dirty: true })
const pendingPage = { inert: false }
const pendingBridge = createDesktopCloseBridge({
  readState: () => ({ ...state, dirty: true }),
  getDraft: () => '保留',
  clearDraft() {},
  restoreDraft() {},
  page: pendingPage,
  dialogs: {
    confirm: () =>
      new Promise((resolve) => {
        resolvePending = resolve
      }),
    alert() {},
  },
})
const poller = createClosePoller(pendingBridge)
assert.equal(poller.check(), 'pending')
assert.equal(poller.check(), 'pending')
assert.equal(pendingPage.inert, false)
poller.cancel()
resolvePending(true)
await new Promise((resolve) => setTimeout(resolve, 0))
assert.equal(pendingPage.inert, false)
const acceptedPoller = createClosePoller(pendingFixture.bridge)
pendingFixture.answers.push(true)
assert.equal(acceptedPoller.check(), 'pending')
await new Promise((resolve) => setTimeout(resolve, 0))
assert.equal(acceptedPoller.check(), true)
acceptedPoller.cancel()
console.log('异步原生握手：pending不误放行、确认后放行、取消后迟到结果不锁页面通过')

let approveChanged
let changingState = { ...state, dirty: false }
let changingDraft = { id: 'first' }
const changingPage = { inert: false }
const changingBridge = createDesktopCloseBridge({
  readState: () => changingState,
  getDraft: () => changingDraft,
  clearDraft() {},
  restoreDraft() {},
  page: changingPage,
  dialogs: {
    confirm: () =>
      new Promise((resolve) => {
        approveChanged = resolve
      }),
    alert() {},
  },
})
changingState = { ...state, dirty: true }
const changingCheck = changingBridge.check()
changingDraft = { id: 'new draft' }
changingState = { ...changingState, active: true }
approveChanged(true)
assert.equal(await changingCheck, false)
assert.equal(changingPage.inert, false)
changingState = { ...state, dirty: true }
const recordingDuringClose = changingBridge.check()
changingState = { ...changingState, recording: 'recording' }
approveChanged(true)
assert.equal(await recordingDuringClose, false)
assert.equal(changingPage.inert, false)
console.log('异步关闭：等待期间草稿/巡航/手飞录制状态变化必须重试确认')
