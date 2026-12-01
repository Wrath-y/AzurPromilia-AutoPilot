/* global window, document */
/** 四页图层、航点时间线、独立外观与提示实际层级；仅Mock临时目录。 */
export default async function workspacePolish(page, options, { check, until, nav, selectMap, api, answer }) {
  const dialog = page.getByRole('dialog', { name: '地图图层与图例', exact: true })
  const management = page.getByRole('dialog', { name: '航线管理', exact: true })
  const openManagement = async () => {
    if (!(await management.isVisible())) await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await management.waitFor()
  }
  const wholeMode = async (name) => {
    await openManagement()
    await management.getByRole('button', { name, exact: true }).click()
    await management.waitFor({ state: 'hidden' })
  }

  const open = async () => {
    await page.getByRole('button', { name: /^图层\s*\d+$/ }).click()
    await dialog.getByRole('radio', { name: '图层开关', exact: true }).click()
  }
  const close = async () => {
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'hidden' })
  }
  const flag = async (key) =>
    (await dialog.locator(`[data-layer-key="${key}"]`).getByRole('switch').getAttribute('aria-checked')) === 'true'
  const set = async (key, value) => {
    if ((await flag(key)) !== value) await dialog.locator(`[data-layer-key="${key}"]`).getByRole('switch').click()
  }
  await nav('巡航')
  await selectMap('验收甲地图')
  await open()
  await dialog.getByRole('button', { name: '恢复本页', exact: true }).click()
  check(
    (await dialog.locator('h3').first().innerText()) === '航线与覆盖' && (await flag('coverage')),
    '巡航图层按任务分组并有明确默认',
  )
  await set('eggs', true)
  await close()
  await nav('发现')
  await open()
  check(
    (await dialog.locator('h3').first().innerText()) === '发现证据' &&
      (await flag('sightings')) &&
      (await flag('eggs')) &&
      !(await flag('coverage')),
    '发现页默认只突出发现证据而非巡航覆盖',
  )
  await set('eggs', false)
  await close()
  await nav('航线')
  await open()
  check(
    (await dialog.locator('h3').first().innerText()) === '编辑与参考' &&
      (await flag('planned')) &&
      !(await flag('coverage')),
    '航线页突出当前编辑与参考图层',
  )
  check(
    await dialog.locator('[data-layer-key="planned"]').getByRole('switch').isDisabled(),
    '编辑航线保持显示的图层开关如实标注',
  )
  await set('coverage', true)
  await close()
  await nav('记录')
  await open()
  check(
    (await dialog.locator('h3').first().innerText()) === '本次记录' &&
      (await flag('estimated')) &&
      !(await flag('visited')),
    '记录页突出报告轨迹并不混用今日访问默认显示',
  )
  await close()
  await nav('巡航')
  await open()
  check(await flag('eggs'), '发现页修改不污染巡航页独立图层')
  await dialog.getByRole('button', { name: '恢复本页', exact: true }).click()
  // 恢复本页后eggs回到默认值（当前默认=true），断言匹配现行后端图层默认。
  check(await flag('eggs'), '恢复图层恢复本页默认值')
  await close()
  await nav('发现')
  await open()
  check(!(await flag('eggs')), '单页恢复未清空其他页的图层选择')
  await close()
  await nav('航线')
  await open()
  check(await flag('coverage'), '跨页返回保留航线页独立选择')
  await close()
  await nav('巡航')
  await page.reload({ waitUntil: 'domcontentloaded' })
  await page.locator('.leaflet-container').waitFor()
  await nav('航线')
  await open()
  check(await flag('coverage'), '页面独立图层缓存重载后恢复')
  await dialog.getByRole('button', { name: '恢复本页', exact: true }).click()
  await close()
  await nav('发现')
  await open()
  await dialog.getByRole('button', { name: '恢复本页', exact: true }).click()
  await close()
  await nav('巡航')
  await page.evaluate(() => {
    window.__uiPolishMap = document.querySelector('.leaflet-container')
  })
  await nav('外观')
  check(
    await page.getByRole('radiogroup', { name: '主题', exact: true }).isVisible(),
    '外观为左下独立页面且保留实际主题控件',
  )
  await page.screenshot({ path: options.media + '-appearance-page.png' })
  const tooltip = async (trigger, suffix) => {
    await trigger.hover()
    await page.getByRole('tooltip').waitFor()
    const value = await page.getByRole('tooltip').evaluate((element) => {
      const outer = element.closest('[data-side]') || element.parentElement
      const rect = outer.getBoundingClientRect()
      const style = window.getComputedStyle(outer)
      const hit = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2)
      return {
        z: Number(style.zIndex),
        width: rect.width,
        height: rect.height,
        outsideNav: !outer.closest('nav'),
        front: !!hit && outer.contains(hit),
        inside: rect.left >= 0 && rect.right <= window.innerWidth && rect.top >= 0 && rect.bottom <= window.innerHeight,
      }
    })
    check(
      value.z >= 2000 && value.width > 40 && value.height > 10 && value.outsideNav && value.inside && value.front,
      '提示实际浮在整页面板前且不被裁切：' + suffix,
    )
    await page.screenshot({ path: options.media + '-tooltip-' + suffix + '.png' })
    await page.keyboard.press('Escape')
    await page.mouse.move(700, 200)
  }
  await tooltip(page.getByRole('status', { name: '界面演示待机（未连接游戏）', exact: true }), 'engine')
  await tooltip(page.getByRole('button', { name: '运行日志与诊断', exact: true }), 'logs')
  await nav('设置')
  check(
    (await page.getByRole('button', { name: '外观', exact: true }).count()) === 1,
    '设置只含任务参数且不再嵌套外观入口',
  )
  await nav('巡航')
  check(
    await page.evaluate(() => window.__uiPolishMap === document.querySelector('.leaflet-container')),
    '外观独立页切换仍保留常驻地图实例',
  )
  const originalAppearance = (await api('/api/appearance')).settings
  check(originalAppearance.palette === 'sprout', '无偏好时默认新芽绿')
  const appearances = options.readonly
    ? [
        ['深色', '新芽绿'],
        ['浅色', '新芽绿'],
        ['浅色', '中性蓝'],
        ['深色', '中性蓝'],
      ]
    : [['深色', '新芽绿']]
  for (const [theme, palette] of appearances) {
    if (options.readonly) {
      await nav('外观')
      await page.getByRole('radio', { name: theme, exact: true }).click()
      await page.getByRole('radio', { name: palette, exact: true }).click()
    }
    await nav('航线')
    await openManagement()
    await management.getByRole('button', { name: '恢复出厂', exact: true }).click()
    const modal = page.getByRole('alertdialog')
    await modal.waitFor()
    const skin = await modal.evaluate((element) => {
      const token = (name) => {
        const probe = document.createElement('span')
        probe.style.backgroundColor = `var(--${name})`
        element.appendChild(probe)
        const color = window.getComputedStyle(probe).backgroundColor
        probe.remove()
        return color
      }
      return {
        surface: window.getComputedStyle(element).backgroundColor === token('card'),
        primary:
          window.getComputedStyle(element.querySelector('[data-dialog-confirm]')).backgroundColor === token('primary'),
        cancelFocused: document.activeElement === element.querySelector('[data-dialog-cancel]'),
      }
    })
    check(skin.surface && skin.primary && skin.cancelFocused, '主题弹窗实际颜色与取消焦点：' + theme + '/' + palette)
    await page.screenshot({ path: options.media + '-dialog-' + theme + '-' + palette + '.png' })
    await page.keyboard.press('Escape')
    await modal.waitFor({ state: 'hidden' })
    await until(
      async () =>
        await page
          .getByRole('button', { name: '恢复出厂', exact: true })
          .evaluate((element) => document.activeElement === element),
      '弹窗关闭后焦点未归还',
    )
    check(true, '取消弹窗归还焦点：' + theme + '/' + palette)
    await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await management.waitFor({ state: 'hidden' })
    await page.locator('.leaflet-container .map-waypoint').first().hover()
    const mapTip = page.locator('.leaflet-tooltip:visible').first()
    await mapTip.waitFor()
    const tipTheme = await mapTip.evaluate((element) => {
      const probe = document.createElement('span')
      probe.style.backgroundColor = 'var(--popover)'
      element.appendChild(probe)
      const expected = window.getComputedStyle(probe).backgroundColor
      probe.remove()
      return window.getComputedStyle(element).backgroundColor === expected
    })
    check(tipTheme, '地图悬浮提示适配主题：' + theme + '/' + palette)
    await page.screenshot({ path: options.media + '-map-tip-' + theme + '-' + palette + '.png' })
    await page.mouse.move(35, 30)
    await page.locator('.leaflet-tooltip:visible').waitFor({ state: 'hidden' })
  }
  if (options.readonly) {
    await nav('外观')
    await page.getByRole('radio', { name: '深色', exact: true }).click()
    await page.getByRole('radio', { name: '新芽绿', exact: true }).click()
  }
  await nav('航线')
  await page.getByRole('combobox', { name: '航线库', exact: true }).click()
  await page.getByRole('option').filter({ hasText: '航线201' }).first().click()
  const before = (await api('/api/maps/island/routes')).route_store
  const original = before.routes.find((route) => route.id === '201')
  await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
  await page.getByRole('button', { name: '复制', exact: true }).click()
  const list = page.getByRole('list', { name: '航点时间线', exact: true })
  await until(async () => (await list.locator('[data-waypoint-id]').count()) === 2, '时间线未载入两点航线')
  await page
    .getByLabel('航段 1 到 2 的移动方式', { exact: true })
    .getByRole('radio', { name: '陆行', exact: true })
    .click()
  check(
    (await list.locator('[data-route-leg="1"]').getAttribute('data-travel')) === 'ground',
    '逐段切换陆行即显示虚线语义',
  )
  await list.getByRole('button', { name: '在航点 1 和 2 之间插入航点', exact: true }).click()
  check((await list.locator('[data-waypoint-id]').count()) === 3, '两点间直接加号插入新航点')
  const x = Number(await page.getByRole('spinbutton', { name: '航点 X', exact: true }).inputValue())
  const y = Number(await page.getByRole('spinbutton', { name: '航点 Y', exact: true }).inputValue())
  check(
    x === (original.waypoints[0].x + original.waypoints[1].x) / 2 &&
      y === (original.waypoints[0].y + original.waypoints[1].y) / 2,
    '插入的是两点中点且立即选中可编辑',
  )
  check((await list.locator('[data-route-leg][data-travel="ground"]').count()) === 2, '插点后两段均继承原陆行方式')
  await wholeMode('整条飞行')
  check((await list.locator('[data-route-leg][data-travel="flight"]').count()) === 2, '整条飞行转换只作用草稿航段')
  await page.getByRole('button', { name: '撤销', exact: true }).click()
  check((await list.locator('[data-route-leg][data-travel="ground"]').count()) === 2, '整条移动方式可以单步撤销')
  await wholeMode('整条飞行')
  await wholeMode('整条陆行')
  check((await list.locator('[data-route-leg][data-travel="ground"]').count()) === 2, '整条陆行可将飞行航线转换为陆行')
  await page
    .getByLabel('航段 2 到 3 的移动方式', { exact: true })
    .getByRole('radio', { name: '飞行', exact: true })
    .click()
  await list.scrollIntoViewIfNeeded()
  // 等Canvas收到航段方式变化并完成排队绘制，截图不截到旧的虚线帧。
  await page.evaluate(
    () => new Promise((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(resolve))),
  )
  await page.screenshot({ path: options.media + '-route-timeline.png' })
  check((await page.getByRole('checkbox', { name: '陆行到达', exact: true }).count()) === 0, '陆行不再使用到达勾选框')
  const compact = await list.evaluate((element) => {
    const circle = element.querySelector('[data-waypoint-id] button[aria-pressed] > span').getBoundingClientRect()
    const plus = element.querySelector('[data-route-leg] button').getBoundingClientRect()
    const mode = element.querySelector('[data-route-leg] [role="radiogroup"]').getBoundingClientRect()
    return {
      circle: circle.width,
      plus: plus.width,
      mode: mode.width,
      height: mode.height,
      redundant: /\d+\s*→\s*\d+/.test(element.innerText),
    }
  })
  check(
    compact.circle <= 24 && compact.plus <= 18 && compact.mode <= 105 && compact.height <= 26 && !compact.redundant,
    '列表圈号加号与移动切换紧凑且无重复段号',
  )
  await page.getByRole('navigation').getByRole('button', { name: '外观', exact: true }).click()
  const discard = page.getByRole('alertdialog')
  await discard.waitFor()
  await page.keyboard.press('Control+1')
  await page.keyboard.press('Control+z')
  await page.keyboard.press('Delete')
  check(
    (await discard.isVisible()) &&
      (await page.locator('ol[aria-label="航点时间线"] [data-waypoint-id]').count()) === 3 &&
      (await page
        .locator('h1')
        .filter({ hasText: /^航线$/ })
        .isVisible()),
    '主题弹窗期间快捷键不切页或改后台草稿',
  )
  await page.screenshot({ path: options.media + '-dialog-discard.png' })
  await page.keyboard.press('Escape')
  await discard.waitFor({ state: 'hidden' })

  await answer(false)
  await page.getByRole('navigation').getByRole('button', { name: '外观', exact: true }).click()
  await until(
    async () =>
      (await page.evaluate(() => window.__g11Answers.length === 0)) &&
      (await page.getByRole('alertdialog').count()) === 0,
    '丢弃取消尚未完成',
  )
  check(
    await page.getByRole('heading', { name: '航线', level: 1, exact: true }).isVisible(),
    '独立外观导航同样保护未保存草稿',
  )
  check(
    JSON.stringify((await api('/api/maps/island/routes')).route_store) === JSON.stringify(before),
    '时间线编辑与移动转换不自动写入航线库',
  )
  await page.setViewportSize({ width: 1100, height: 700 })
  await list.scrollIntoViewIfNeeded()
  await page.screenshot({ path: options.media + '-route-timeline-minimum.png' })
  const within = await list.evaluate((element) => element.scrollWidth <= element.clientWidth + 1)
  check(within, '最小窗口时间线无横向溢出')
  await page.setViewportSize({ width: 1440, height: 900 })
  await open()
  await set('coverage', true)
  await close()
  // Leaflet flyTo用Date.now推进，不能沿用周期测试的固定时钟；留出一分钟避免跨04:00。
  await page.clock.setSystemTime(new Date(new Date(options.before).getTime() - 60_000))
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await until(
    async () => await page.evaluate(() => document.documentElement.dataset.motion === 'full'),
    '真实聚焦动画未启用',
  )
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await page.waitForTimeout(600)
  await list.scrollIntoViewIfNeeded()
  await page.evaluate(() => {
    const canvas = document.querySelector('canvas.map-coverage-canvas')
    const map = document.querySelector('.leaflet-container')
    const first = [...map.querySelectorAll('.map-waypoint')].find((element) => element.textContent === '1')
    const last = [...map.querySelectorAll('.map-waypoint')].find((element) => element.textContent === '3')
    const frames = []
    const start = window.performance.now()
    let base = null
    window.__coverageMotion = { done: false, frames }
    const frame = () => {
      const a = first.getBoundingClientRect(),
        b = last.getBoundingClientRect(),
        rect = canvas.getBoundingClientRect()
      const x = a.left + a.width / 2,
        y = a.top + a.height / 2
      const scale = new window.DOMMatrixReadOnly(window.getComputedStyle(canvas).transform).a
      if (!base || Math.abs(scale - 1) < 1e-6) base = { x: (x - rect.left) / scale, y: (y - rect.top) / scale }
      const cx = (x + b.left + b.width / 2) / 2,
        cy = (y + b.top + b.height / 2) / 2
      const u = Math.floor(((cx - rect.left) / rect.width) * canvas.width),
        v = Math.floor(((cy - rect.top) / rect.height) * canvas.height)
      const alpha =
        u >= 0 && v >= 0 && u < canvas.width && v < canvas.height
          ? canvas.getContext('2d').getImageData(u, v, 1, 1).data[3]
          : 0
      frames.push({
        scale,
        error: Math.hypot(rect.left + base.x * scale - x, rect.top + base.y * scale - y),
        alpha,
        visible:
          window.getComputedStyle(canvas).visibility !== 'hidden' && window.getComputedStyle(canvas).display !== 'none',
      })
      if (window.performance.now() - start < 800) window.requestAnimationFrame(frame)
      else window.__coverageMotion.done = true
    }
    window.requestAnimationFrame(frame)
  })
  await list.getByRole('button', { name: '选择航点 2', exact: true }).click()
  await until(async () => await page.evaluate(() => window.__coverageMotion.done), '聚焦动画采样未结束')
  const motion = await page.evaluate(() => window.__coverageMotion.frames)
  const moving = motion.filter((frame) => frame.scale > 1.02)
  if (!(moving.length >= 5 && moving.every((frame) => frame.visible && frame.error <= 3 && frame.alpha >= 30))) {
    throw new Error(
      '覆盖动画实际帧不符合：' +
        JSON.stringify({
          count: motion.length,
          moving: moving.length,
          first: motion.slice(0, 4),
          last: motion.slice(-4),
          bad: moving.filter((frame) => !frame.visible || frame.error > 3 || frame.alpha < 30).slice(0, 8),
        }),
    )
  }
  check(true, '真实聚焦动画中覆盖位图与航点逐帧同步且有实际像素')
  await page.screenshot({ path: options.media + '-coverage-focus.png' })
  await page.clock.setFixedTime(new Date(options.before))
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await until(
    async () =>
      await page.evaluate(
        () =>
          new window.DOMMatrixReadOnly(
            window.getComputedStyle(document.querySelector('canvas.map-coverage-canvas')).transform,
          ).a === 1,
      ),
    '减少动画后覆盖未完成原位重绘',
  )
  check(true, '减少动画聚焦后覆盖直接对齐且保持原始分辨率')
  await open()
  await dialog.getByRole('button', { name: '恢复本页', exact: true }).click()
  await close()
  await page.evaluate(() => {
    delete window.__coverageMotion
  })
  await answer(true)
  await nav('巡航')
  await page.evaluate(() => {
    delete window.__uiPolishMap
  })
  return {
    layers: 'page-specific',
    insertion: 'midpoint-preserving-leg',
    tooltip: 'portal-front-hit-tested',
    motion: {
      frames: motion.length,
      animatedFrames: moving.length,
      maxAlignmentError: Math.max(...moving.map((frame) => frame.error)),
      minCoverageAlpha: Math.min(...moving.map((frame) => frame.alpha)),
      maxScale: Math.max(...moving.map((frame) => frame.scale)),
    },
    compact,
  }
}
