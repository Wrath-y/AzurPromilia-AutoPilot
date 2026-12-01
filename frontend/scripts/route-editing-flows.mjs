/* global window, document */
/** G32–G34自然键盘/事务/错误定位；真实生产页面、合成数据和Mock，不接游戏。 */
export default async function routeEditing(page, options, { check, until, nav, api, answer }) {
  await nav('航线')
  const before = JSON.stringify((await api('/api/maps/island/routes')).route_store)
  const route = (await api('/api/maps/island/routes')).route_store.routes.find((item) => item.id === '201')
  const point = route.waypoints[1]
  await page
    .getByRole('list', { name: '航点时间线', exact: true })
    .getByRole('button', { name: '选择航点 2', exact: true })
    .click()
  const number = page.getByRole('spinbutton', { name: '升降秒数', exact: true })
  const save = page.getByRole('button', { name: '保存航线', exact: true })
  const settle = async () =>
    page.evaluate(
      () => new Promise((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(resolve))),
    )
  await number.fill('')
  check(
    (await number.inputValue()) === '' &&
      (await number.getAttribute('aria-invalid')) === 'true' &&
      (await save.isDisabled()),
    '清空数值保留中间态并禁止保存旧值',
  )
  const undo = page.getByRole('button', { name: '撤销', exact: true })
  check(await undo.isEnabled(), '只有未完成数值输入时也启用撤销')
  await undo.click()
  check((await number.inputValue()) === '0', '撤销未完成输入恢复有效值而不需要模型历史')
  await number.fill('-')
  await page
    .getByRole('list', { name: '航点时间线', exact: true })
    .getByRole('button', { name: '选择航点 1', exact: true })
    .click()
  check((await number.inputValue()) === '0' && (await save.isDisabled()), '换点保留另一航点的未完成输入且禁止保存旧值')
  await page.getByRole('button', { name: '查看航线问题', exact: true }).click()
  const pending = page.getByRole('dialog', { name: '航线问题', exact: true })
  await pending.getByRole('button', { name: '定位航点', exact: true }).click()
  await pending.waitFor({ state: 'hidden' })
  await until(
    async () =>
      (await number.inputValue()) === '-' && (await number.evaluate((element) => document.activeElement === element)),
    '跨点问题定位未保留文本或输入焦点',
  )
  check(true, '问题定位返回原航点并保留未完成文本与焦点')
  await number.press('Escape')

  await number.fill('1.')
  await number.press('Tab')
  check((await number.inputValue()) === '1.' && (await save.isDisabled()), '失焦保留尚未填完的小数')
  await number.fill('')
  await number.press('-')
  await number.press('ArrowDown')
  check((await number.inputValue()) === '-', '逐键负号不会被改写为零')
  await page.keyboard.type('1.5')
  await number.press('Enter')
  await settle()
  check(
    (await number.inputValue()) === '-1.5' && (await number.getAttribute('aria-invalid')) === 'false',
    '自然键盘输入负小数并显式提交保持符号',
  )
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  check((await number.inputValue()) === '0', '数值一次提交只占一次撤销')
  await page.keyboard.press('Control+Shift+z')
  check((await number.inputValue()) === '-1.5', 'Ctrl+Shift+Z真正重做而不是继续撤销')
  await page.keyboard.press('Control+z')
  await page.keyboard.press('Control+y')
  check((await number.inputValue()) === '-1.5', 'Ctrl+Y同样可重做')
  const mode = page.getByRole('switch', { name: '升降时不停', exact: true })
  const resetMode = page.getByRole('button', { name: '恢复按时长', exact: true })
  const isSmooth = async () => (await mode.getAttribute('aria-checked')) === 'true'
  const seconds = async (n) => { await number.fill(String(n)); await number.press('Enter') }
  await seconds('3.0')
  const shortAuto = await isSmooth()
  await number.press('ArrowUp')
  const longAuto = (await number.inputValue()) === '3.1' && !(await isSmooth())
  await mode.click()
  await seconds(3.1)
  const pinnedLong = await isSmooth()
  await resetMode.click()
  const reset = !(await isSmooth()) && !(await resetMode.count())
  await undo.click()
  const restored = await isSmooth()
  await page.getByRole('button', { name: '重做', exact: true }).click()
  check(shortAuto && longAuto && pinnedLong && reset && restored && !(await isSmooth()),
    '升降秒数自动跨阈值，手动选择可撤销重做或恢复自动')
  const selectPoint = async (n) => page.getByRole('button', { name: `选择航点 ${n}`, exact: true }).click()
  const row = page.locator(`[data-waypoint-id="${point.id}"]`)
  const badges = row.locator('[data-altitude-badges] > span')
  await selectPoint(1)
  const marker = page.locator(`[data-map-waypoint-id="${point.id}"]`)
  const longLabels = await badges.allTextContents()
  const mapLong = await marker.innerText()
  await selectPoint(2)
  await seconds(-3.0)
  await selectPoint(1)
  const shortLabels = await badges.allTextContents()
  await selectPoint(2)
  await seconds(0)
  await selectPoint(1)
  check(mapLong.includes('上升 3.1 秒') && mapLong.includes('停') && !(await marker.innerText()).includes('秒') &&
    longLabels.join('|') === '上升 3.1 秒|按时长：停车' && shortLabels.join('|') === '下降 3.0 秒|按时长：不停' &&
    (await badges.count()) === 0, '未选航点显示升降和停不停两个标签，零秒不显示')
  await selectPoint(2)
  await number.fill('0')
  await number.press('Enter')
  await number.fill('')
  await answer(false)
  await page.getByRole('navigation').getByRole('button', { name: '外观', exact: true }).click()
  await until(
    async () =>
      (await page.getByRole('alertdialog').count()) === 0 &&
      (await page.evaluate(() => window.__g11Answers.length === 0)),
    '未完成输入丢弃确认尚未取消',
  )
  check(
    (await page.getByRole('heading', { name: '航线', level: 1, exact: true }).isVisible()) &&
      (await number.inputValue()) === '',
    '只有未完成输入也受切页丢弃保护且取消保留文本',
  )
  await number.focus()
  await number.press('Escape')
  check((await number.inputValue()) === '0', 'Esc取消输入恢复上次有效值')
  await number.fill('16')
  check(
    (await number.getAttribute('aria-invalid')) === 'true' && (await save.isDisabled()),
    '升降越界不会静默截断或保存',
  )
  await number.press('Escape')
  await number.fill('-.5')
  await number.press('Enter')
  check((await number.inputValue()) === '-0.5', '省略零的负小数可正确提交')
  await number.fill('0')
  await number.press('Enter')
  await number.fill('-2.5')
  await answer(true)
  check(
    (await page.evaluate(() => window.__kiboDesktopCloseCheck())) === 'pending',
    '有字段焦点的原生关闭先进入异步确认',
  )
  await until(async () => await page.evaluate(() => document.body.inert), '字段失焦后原生关闭快照未批准')
  await page.evaluate(() => window.__kiboDesktopCloseCancel())
  check(
    (await number.inputValue()) === '-2.5' && (await page.evaluate(() => !document.body.inert)),
    '关闭握手取消恢复交互并保留字段提交与历史',
  )
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  check((await number.inputValue()) === '0', '关闭检查前提交的数值仍可撤销')
  await number.fill('-')
  await answer(true)
  await page.evaluate(() => window.__kiboDesktopCloseCheck())
  await until(async () => await page.evaluate(() => document.body.inert), '无效文本的关闭确认未批准')
  const rolledBack = await page.evaluate(() => {
    const accepted = window.__kiboDesktopCloseCommit()
    window.__kiboDesktopCloseCancel()
    return accepted && !document.body.inert
  })
  await settle()
  check(
    rolledBack &&
      (await number.inputValue()) === '-' &&
      (await page.getByRole('button', { name: '重做', exact: true }).isDisabled()),
    '关闭提交回滚恢复无效文本并保留暂时锁住的重做历史',
  )
  await number.focus()
  await number.press('Escape')
  await page.getByRole('button', { name: '重做', exact: true }).click()
  check((await number.inputValue()) === '-2.5', '取消未完成文本后仍能重做关闭前的数值事务')
  await page.getByRole('button', { name: '撤销', exact: true }).click()

  const name = page.getByRole('textbox', { name: '航点名称', exact: true })
  const originalName = await name.inputValue()
  await name.fill('')
  await page.keyboard.type('ABC')
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  check((await name.inputValue()) === originalName, '一次名称输入合并为一个撤销事务')
  await page.keyboard.press('Control+Shift+z')
  check((await name.inputValue()) === 'ABC', '名称重做恢复整个事务')
  await page.keyboard.press('Control+z')
  await name.fill('新分支')
  await page.getByRole('button', { name: '定位选中航点', exact: true }).click()
  check(await page.getByRole('button', { name: '重做', exact: true }).isDisabled(), '撤销后新编辑清空重做分支')
  await name.fill(originalName)
  await page.getByRole('button', { name: '定位选中航点', exact: true }).click()
  const x = page.getByRole('spinbutton', { name: '航点 X', exact: true })
  await x.fill('300')
  await x.press('Enter')
  await page.getByRole('button', { name: '检查航线', exact: true }).click()
  await page.getByRole('button', { name: '查看航线问题', exact: true }).waitFor()
  await until(
    async () => await page.getByRole('button', { name: '检查航线', exact: true }).isEnabled(),
    '航线检查未结束',
  )
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await settle()
  const flag = page.locator('[data-route-issue-code="segment_outside"]')
  await flag.waitFor()
  const red = await page.locator('.leaflet-container').evaluate(
    (element, ids) => {
      const a = element.querySelector(`[data-map-waypoint-id="${ids[0]}"]`).getBoundingClientRect()
      const b = element.querySelector(`[data-map-waypoint-id="${ids[1]}"]`).getBoundingClientRect()
      const canvas = element.querySelector('.leaflet-overlay-pane canvas'),
        rect = canvas.getBoundingClientRect(),
        ctx = canvas.getContext('2d')
      let red = 0,
        samples = 0
      for (let i = 10; i <= 40; i++) {
        const t = i / 100,
          cx = (a.left + a.width / 2) * (1 - t) + (b.left + b.width / 2) * t,
          cy = (a.top + a.height / 2) * (1 - t) + (b.top + b.height / 2) * t
        const x = Math.round(((cx - rect.left) * canvas.width) / rect.width),
          y = Math.round(((cy - rect.top) * canvas.height) / rect.height)
        if (x < 1 || y < 1 || x >= canvas.width - 1 || y >= canvas.height - 1) continue
        const pixels = ctx.getImageData(x - 1, y - 1, 3, 3).data
        samples++
        if (
          [...Array(9).keys()].some(
            (j) =>
              pixels[j * 4] > pixels[j * 4 + 1] * 1.15 &&
              pixels[j * 4] > pixels[j * 4 + 2] * 1.1 &&
              pixels[j * 4 + 3] > 60,
          )
        )
          red++
      }
      return { red, samples }
    },
    [route.waypoints[0].id, point.id],
  )
  check(red.red >= 5, '异常航段实际Canvas像素为红色而非只存在诊断节点')
  await page.screenshot({ path: options.media + '-route-error-highlight.png' })
  await page.getByRole('button', { name: '查看航线问题', exact: true }).click()
  const problems = page.getByRole('dialog', { name: '航线问题', exact: true })
  check(
    (await problems.innerText()).includes('第1段') && (await problems.innerText()).includes('航点1到2'),
    '航线错误指出具体航段和航点',
  )
  await problems.getByRole('button', { name: '定位问题航点', exact: true }).click()
  await problems.waitFor({ state: 'hidden' })
  await settle()
  check(
    (await page.locator('[data-selected-waypoint]').getAttribute('data-selected-waypoint')) === point.id &&
      (await x.inputValue()) === '300',
    '点击航段问题定位到对应的航点属性',
  )
  await x.fill(String(point.x))
  await x.press('Enter')
  await until(
    async () =>
      (await flag.count()) === 0 &&
      (await page.getByRole('button', { name: '查看航线问题', exact: true }).count()) === 0,
    '编辑后旧错误叠层没有清理',
  )
  check(true, '修正数据立即清理旧诊断与错误叠层')
  await page.getByRole('button', { name: '检查航线', exact: true }).click()
  await page.getByText('几何与动作校验通过；未验证实际通行，也未保存。', { exact: true }).waitFor()
  check(true, '检查通过明确不代表实际通行或自动保存')
  const stale = async (route) => {
    const response = await route.fetch(),
      body = await response.json()
    await route.fulfill({ response, json: { ...body, map_revision: 'stale-test-revision' } })
  }
  await page.route('**/api/maps/island/routes/validate', stale)
  await page.getByRole('button', { name: '检查航线', exact: true }).click()
  await page.getByRole('alert').filter({ hasText: '地图目录已变化' }).waitFor()
  check(
    (await flag.count()) === 0 &&
      (await page.getByText('几何与动作校验通过；未验证实际通行，也未保存。', { exact: true }).count()) === 0,
    '过期目录诊断被拒绝且不会残留通过状态',
  )
  await page.unroute('**/api/maps/island/routes/validate', stale)
  check(
    JSON.stringify((await api('/api/maps/island/routes')).route_store) === before,
    '自然输入撤销与诊断都没有自动写入航线库',
  )
  if (await page.getByText('草稿 · 未保存', { exact: true }).isVisible()) await answer(true)
  await nav('巡航')
  return {
    naturalKeyboard: true,
    redo: true,
    transactionCoalesced: true,
    geometryPixels: red,
    backendStoreUnchanged: true,
  }
}
