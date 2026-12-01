import { mapDisplayRect } from './map-display-helpers.mjs'
/* global window, document */
/** 30/100点真实DOM长列表回归；只有合成文档、临时后端与MockRuntime。 */
export default async function routeWorkbench(page, options, { check, until, nav, selectMap, api, answer }) {
  await nav('航线')
  await selectMap('验收甲地图')
  await page.setViewportSize({ width: 1100, height: 700 })
  const original = JSON.stringify((await api('/api/maps/island/routes')).route_store)
  const list = page.getByRole('list', { name: '航点时间线', exact: true })
  const dock = page.locator('[data-route-edit-dock]')
  const currentPoint = dock.getByRole('group', { name: '当前航点操作', exact: true })
  const management = page.getByRole('dialog', { name: '航线管理', exact: true })
  const openManagement = async () => {
    if (!(await management.isVisible())) await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await management.waitFor()
  }
  const settle = async () =>
    page.evaluate(
      () => new Promise((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(resolve))),
    )
  const snapshots = []
  const layout = async (count, label) => {
    const value = await page.locator('[data-route-workbench]').evaluate((root) => {
      const timeline = root.querySelector('ol[aria-label="航点时间线"]')
      const dock = root.querySelector('[data-route-edit-dock]')
      const selector = root.querySelector('[role="combobox"][aria-label="航线库"]')
      const rect = (element) => {
        const r = element.getBoundingClientRect()
        return { top: r.top, bottom: r.bottom, left: r.left, right: r.right, height: r.height }
      }
      const others = [...root.querySelectorAll('*')].filter(
        (element) =>
          element !== timeline &&
          ['auto', 'scroll'].includes(window.getComputedStyle(element).overflowY) &&
          element.clientHeight > 0 &&
          element.scrollHeight > element.clientHeight + 1,
      )
      return {
        list: rect(timeline),
        dock: rect(dock),
        selector: rect(selector),
        outerScrollers: others.length,
        top: timeline.scrollTop,
        total: timeline.scrollHeight,
        horizontal: timeline.scrollWidth > timeline.clientWidth + 1,
        viewport: window.innerHeight,
        bodyOverflow: document.documentElement.scrollWidth > window.innerWidth,
      }
    })
    check(
      value.outerScrollers === 0 &&
        !value.horizontal &&
        !value.bodyOverflow &&
        value.list.height >= 220 &&
        value.list.bottom <= value.dock.top + 1 &&
        value.dock.bottom <= value.viewport &&
        value.selector.bottom <= value.list.top &&
        (await page.getByRole('button', { name: '保存航线', exact: true }).isVisible()),
      `${count}点工作台仅列表滚动且工具保存常显：${label}`,
    )
    snapshots.push({ count, label, ...value })
    return value
  }
  for (const count of [30, 100]) {
    const document = {
      schema_version: 1,
      map_id: 'island',
      route: {
        id: `custom-workbench-${count}`,
        name: `合成${count}点长航线`,
        waypoints: Array.from({ length: count }, (_, i) => ({
          id: `bench-${count}-${i}`,
          name: `测试航点${i + 1}`,
          x: -135 + (i % 10) * 30,
          y: -120 + Math.floor(i / 10) * 24,
          must_reach: i === 0,
          altitude_seconds: 0,
          ground_arrival: i % 3 === 1,
        })),
      },
    }
    await openManagement()
    if (count === 100) await answer(true)
    await management.getByLabel('导入航线 JSON', { exact: true }).setInputFiles({
      name: `workbench-${count}.json`,
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(document)),
    })
    await management.waitFor({ state: 'hidden' })
    await until(async () => (await list.locator('[data-waypoint-id]').count()) === count, '长航线未载入')
    await settle()
    check(
      (await page.locator('[data-route-warning="departure_altitude"]').count()) === 1 &&
        (await page.getByRole('button', { name: /^定位航点 \d+ 的升降$/ }).count()) === 8 &&
        (await page.getByRole('button', { name: '定位航点 2 的升降', exact: true }).isVisible()),
      `${count}点多个起飞点升降提醒合并为一行且可定位`,
    )
    const start = await layout(count, '首部')
    await list.evaluate((element) => {
      element.scrollTop = element.scrollHeight / 2
    })
    await settle()
    const middle = await layout(count, '中部')
    await list.evaluate((element) => {
      element.scrollTop = element.scrollHeight
    })
    await settle()
    const end = await layout(count, '末部')
    check(
      Math.abs(start.dock.top - middle.dock.top) < 1 &&
        Math.abs(start.dock.top - end.dock.top) < 1 &&
        middle.top > 100 &&
        end.top > middle.top,
      `${count}点滚动首中末不移动底栏或航线选择`,
    )
    const number = count === 100 ? 80 : 24,
      id = `bench-${count}-${number - 1}`
    await list.getByRole('button', { name: `选择航点 ${number}`, exact: true }).click()
    const properties = list.locator(`[data-waypoint-properties="${id}"]`)
    await properties.waitFor()
    await settle()
    const nearby = await properties.evaluate((element) => {
      const list = element.closest('ol'),
        row = element.closest('[data-waypoint-id]')
      const view = list.getBoundingClientRect(),
        body = row.querySelector('[data-waypoint-body]').getBoundingClientRect()
      return {
        inside: body.top >= view.top - 1 && body.bottom <= view.bottom + 1,
        bodyTop: body.top,
        bodyBottom: body.bottom,
        viewTop: view.top,
        viewBottom: view.bottom,
        count: list.querySelectorAll('[data-waypoint-properties]').length,
      }
    })
    const dockId = await currentPoint.getAttribute('data-selected-waypoint')
    if (!nearby.inside || nearby.count !== 1 || dockId !== id)
      throw new Error('选点布局实际值：' + JSON.stringify({ nearby, dockId, id }))
    check(true, `${count}点选择后属性就地展开且底部操作对象一致`)
    const before = await list.evaluate((element) => element.scrollTop)
    const imageBefore = await mapDisplayRect(page, 'island')
    const altitude = properties.getByRole('spinbutton', { name: '升降秒数', exact: true })
    await altitude.fill('2.5')
    await settle()
    check(
      (await altitude.inputValue()) === '2.5' &&
        (await altitude.evaluate((element) => document.activeElement === element)) &&
        Math.abs((await list.evaluate((element) => element.scrollTop)) - before) < 1,
      `${count}点修改升降不丢焦点或跳列表`,
    )
    const imageAfter = await mapDisplayRect(page, 'island')
    check(
      Math.abs(imageBefore.x - imageAfter.x) < 1 &&
        Math.abs(imageBefore.y - imageAfter.y) < 1 &&
        Math.abs(imageBefore.width - imageAfter.width) < 1,
      `${count}点属性更改不重新聚焦地图`,
    )
    await altitude.fill('-1.5')
    await page.getByRole('button', { name: '删除选中航点', exact: true }).click()
    check(
      (await list.locator('[data-waypoint-id]').count()) === count - 1 &&
        (await currentPoint.getAttribute('data-selected-waypoint')) === `bench-${count}-${number}`,
      `${count}点删除后选相邻航点而非首点`,
    )
    await page.getByRole('button', { name: '撤销', exact: true }).click()
    check(
      (await list.locator('[data-waypoint-id]').count()) === count &&
        (await currentPoint.getAttribute('data-selected-waypoint')) === id &&
        (await altitude.inputValue()) === '-1.5',
      `${count}点撤销删除恢复原选点和属性`,
    )
    await list.getByRole('button', { name: `上移航点 ${number}`, exact: true }).click()
    check(
      (await currentPoint.getAttribute('data-selected-waypoint')) === id &&
        (await currentPoint.getAttribute('data-selected-index')) === String(number - 1),
      `${count}点排序按稳定ID保留选择`,
    )
    await page.getByRole('button', { name: '撤销', exact: true }).click()
    await list.getByRole('button', { name: `在航点 ${number} 和 ${number + 1} 之间插入航点`, exact: true }).click()
    check(
      (await list.locator('[data-waypoint-id]').count()) === count + 1 &&
        (await currentPoint.getAttribute('data-selected-index')) === String(number + 1) &&
        (await list.locator('[data-waypoint-properties]').count()) === 1,
      `${count}点插点自动选中新点并就地展开`,
    )
    await page.getByRole('button', { name: '撤销', exact: true }).click()
    check((await currentPoint.getAttribute('data-selected-waypoint')) === id, `${count}点撤销插点回到原上下文`)
    const tools = page.getByRole('radiogroup', { name: '地图工具', exact: true })
    for (const name of ['浏览', '拖点', '加点', '插点', '浏览']) {
      await tools.getByRole('radio', { name, exact: true }).click()
      await settle()
      const draggable = await page.locator('.leaflet-marker-draggable .map-waypoint[data-map-waypoint-id]').count()
      check(
        (await tools.getByRole('radio', { checked: true }).count()) === 1 &&
          draggable === (name === '拖点' ? count : 0),
        `${count}点地图工具互斥：${name}`,
      )
    }
    await page.getByRole('button', { name: '定位选中航点', exact: true }).focus()
    await page.keyboard.press('Delete')
    check((await list.locator('[data-waypoint-id]').count()) === count, `${count}点浏览模式Delete不误删`)
    await list.evaluate((element) => {
      element.scrollTop = 0
    })
    const marker = page.locator(`.map-waypoint[data-map-waypoint-id="${id}"]`).locator('..')
    await marker.focus()
    await marker.press('Enter')
    await settle()
    check(
      (await currentPoint.getAttribute('data-selected-waypoint')) === id &&
        (await properties.evaluate((element) => {
          const view = element.closest('ol').getBoundingClientRect(),
            body = element.closest('[data-waypoint-body]').getBoundingClientRect()
          return body.top >= view.top - 1 && body.bottom <= view.bottom + 1
        })),
      `${count}点地图键盘选点联动列表最小滚动`,
    )
    await page.screenshot({ path: options.media + `-workbench-${count}-minimum.png` })
    await layout(count, '地图选点后')
    if (count === 100) {
      await page.getByRole('button', { name: /^设置出发点：/ }).click()
      const precise = page.getByRole('dialog', { name: '起点与精确加点', exact: true })
      await precise.getByRole('spinbutton', { name: '新增航点X', exact: true }).fill('60')
      await precise.getByRole('spinbutton', { name: '新增航点Y', exact: true }).fill('70')
      await precise.getByRole('button', { name: '追加航点', exact: true }).click()
      await precise.waitFor({ state: 'hidden' })
      check(
        (await list.locator('[data-waypoint-id]').count()) === 101 &&
          (await currentPoint.getAttribute('data-selected-index')) === '101',
        '底部精确加点保留能力并选择末尾新点',
      )
      await page.getByRole('button', { name: '撤销', exact: true }).click()
      check((await currentPoint.getAttribute('data-selected-waypoint')) === id, '精确新增撤销恢复原选点')
      await tools.getByRole('radio', { name: '加点', exact: true }).click()
      const bounds = await page.locator('.leaflet-container').boundingBox()
      await page.mouse.click(bounds.x + bounds.width * 0.12, bounds.y + bounds.height * 0.72)
      await until(async () => (await list.locator('[data-waypoint-id]').count()) === 101, '地图加点未追加')
      check(
        (await currentPoint.getAttribute('data-selected-index')) === '101',
        '固定工具栏地图加点向末尾追加并选中新点',
      )
      await page.getByRole('button', { name: '撤销', exact: true }).click()
      await tools.getByRole('radio', { name: '浏览', exact: true }).click()
      await openManagement()
      for (const name of ['整条飞行', '整条陆行', '导入', '导出', '清空航点', '恢复出厂']) {
        check(await management.getByRole('button', { name, exact: true }).isVisible(), '低频航线操作仍可达：' + name)
      }
      await management.locator('summary').filter({ hasText: '生成底稿 / 从运行记录载入' }).click()
      check(
        (await management.getByRole('button', { name: '生成草稿候选', exact: true }).isVisible()) &&
          (await management.getByRole('combobox', { name: '来源运行记录', exact: true }).isVisible()),
        '生成与报告来源移入管理但未丢失',
      )
      await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
      await management.waitFor({ state: 'hidden' })
    }
  }
  check(
    JSON.stringify((await api('/api/maps/island/routes')).route_store) === original,
    '长航线工作台编辑从未自动写入航线库',
  )
  await page.setViewportSize({ width: 1440, height: 900 })
  await answer(true)
  await nav('巡航')
  return { counts: [30, 100], viewport: [1100, 700], snapshots, backendRouteStoreUnchanged: true }
}
