import { waitMapDisplay, mapDisplayRect } from './map-display-helpers.mjs'
/* global window, document */
/** G16真实DOM矩形/键盘/交互；只用临时合成5000点，不引入生产调试全局。 */
export default async function nameLabels(page, options, { check, until, nav, selectMap, api }) {
  const names = page.locator('.map-spawn-name')
  const dialog = page.getByRole('dialog', { name: '地图图层与图例', exact: true })
  const samples = []
  const toggle = async (value) => {
    await page.getByRole('button', { name: /^图层\s*\d+$/ }).click()
    await dialog.getByRole('radio', { name: '图层开关', exact: true }).click()
    const control = dialog.getByRole('switch', { name: '刷新点名称', exact: true })
    if ((await control.getAttribute('aria-checked')) !== String(value)) await control.click()
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'hidden' })
  }
  const layout = async (label) => {
    await until(async () => (await names.count()) > 0, '名称未进入视口')
    await page.waitForTimeout(120)
    const value = await page.evaluate(() => {
      const map = document.querySelector('.leaflet-container').getBoundingClientRect()
      const rect = (element) => {
        const b = element.getBoundingClientRect()
        return { left: b.left, top: b.top, right: b.right, bottom: b.bottom, width: b.width, height: b.height }
      }
      const labels = [...document.querySelectorAll('.map-spawn-name')].map((element) => ({
        id: element.dataset.pointId,
        ...rect(element),
        text: element.textContent,
        clipped: element.scrollWidth > element.clientWidth,
        interactive: window.getComputedStyle(element).pointerEvents,
        tab: element.closest('.leaflet-marker-icon').tabIndex,
        role: element.closest('.leaflet-marker-icon').getAttribute('role'),
      }))
      const obstacles = [...document.querySelectorAll('[data-map-name-occluder]')].map(rect)
      const overlaps = (a, b) =>
        a.left < b.right - 0.5 && a.right > b.left + 0.5 && a.top < b.bottom - 0.5 && a.bottom > b.top + 0.5
      return {
        map: rect(document.querySelector('.leaflet-container')),
        labels,
        nonoverlap: labels.every((a, i) => labels.slice(i + 1).every((b) => !overlaps(a, b))),
        inside: labels.every(
          (a) => a.left >= map.left && a.right <= map.right && a.top >= map.top && a.bottom <= map.bottom,
        ),
        avoidsTools: labels.every((a) => obstacles.every((b) => !overlaps(a, b))),
        passive: labels.every((item) => item.interactive === 'none' && item.tab < 0 && item.role !== 'button'),
      }
    })
    check(value.nonoverlap && value.inside && value.avoidsTools, '名称真实矩形避让与视口裁剪：' + label)
    check(value.passive, '名称不抢点击或键盘焦点：' + label)
    check(
      value.labels.length <= 160 && value.labels.every((item) => item.width <= 192.5),
      '名称DOM与长文本宽度有界：' + label,
    )
    samples.push({
      label,
      count: value.labels.length,
      nonoverlap: value.nonoverlap,
      inside: value.inside,
      avoidsTools: value.avoidsTools,
    })
    return value
  }
  const zoomNames = async (mid = 'forest') => {
    await page.getByRole('button', { name: '适应全图', exact: true }).click()
    await page.waitForTimeout(650)
    // 从实际底图投影判断倍率，不能把固定点击次数当作相同视口。
    for (let i = 0; i < 8; i++) {
      const image = await mapDisplayRect(page, mid)
      if (image.width >= 512 * 8 - 1) break
      await page.getByRole('button', { name: '放大', exact: true }).click()
      await page.waitForTimeout(350)
    }
    await until(async () => (await names.count()) > 0, '高倍率名称未加载')
  }
  await nav('巡航')
  await selectMap('验收乙地图')
  await waitMapDisplay(page, 'forest')
  const before = (await api('/api/maps/forest/geometry')).map
  check(before.spawns.length === 5000, '高密度名称验收确有5000个目录点')
  await toggle(true)
  await zoomNames()
  const first = await layout('密集默认窗口')
  check(first.labels.length > 5 && first.labels.length < before.spawns.length, '密集名称按视口取舍而不是全量堆叠')
  await page.evaluate(() => {
    window.__g16Map = document.querySelector('.leaflet-container')
    window.__g16Names = new Map(
      [...document.querySelectorAll('.map-spawn-name')].map((element) => [element.dataset.pointId, element]),
    )
  })
  const imageRect = await mapDisplayRect(page, 'forest')
  const evidence = await page.evaluate(({ geometry, image }) => {
    const map = document.querySelector('.leaflet-container').getBoundingClientRect()
    const labels = [...document.querySelectorAll('.map-spawn-name')]
    const named = new Set(labels.map((element) => element.dataset.pointId))
    const blockers = [...document.querySelectorAll('[data-map-name-occluder]'), ...labels].map((element) =>
      element.getBoundingClientRect(),
    )
    const visible = geometry.spawns
      .map((point) => ({
        id: point.point_id,
        x: image.left + ((point.x + geometry.world_size[0] / 2) / geometry.world_size[0]) * image.width,
        y: image.top + ((geometry.world_size[1] / 2 - point.y) / geometry.world_size[1]) * image.height,
      }))
      .filter(
        (point) =>
          point.x > map.left + 8 && point.x < map.right - 8 && point.y > map.top + 8 && point.y < map.bottom - 8,
      )
    const points = visible
      .filter(
        (point) =>
          !named.has(point.id) &&
          blockers.every(
            (box) =>
              point.x < box.left - 8 || point.x > box.right + 8 || point.y < box.top - 8 || point.y > box.bottom + 8,
          ),
      )
      .slice(0, 5)
    return { points, visibleCount: visible.length, viewport: [window.innerWidth, window.innerHeight] }
  }, { geometry: before, image: imageRect })
  check(evidence.visibleCount >= 50 && evidence.points.length >= 3, '密集视口存在至少三个未显示名称的目录点')
  evidence.image = options.media + '-names-dense.png'
  await page.screenshot({ path: evidence.image })
  const mapBox = await page.locator('.leaflet-container').boundingBox()
  await page.mouse.move(mapBox.x + mapBox.width * 0.55, mapBox.y + mapBox.height * 0.65)
  await page.mouse.down()
  await page.mouse.move(mapBox.x + mapBox.width * 0.55 + 18, mapBox.y + mapBox.height * 0.65 + 12, { steps: 6 })
  await page.mouse.up()
  await layout('平移后')
  const reused = await page.evaluate(() => {
    const current = [...document.querySelectorAll('.map-spawn-name')]
    const common = current.filter((element) => window.__g16Names.has(element.dataset.pointId))
    return {
      common: common.length,
      same: common.every((element) => window.__g16Names.get(element.dataset.pointId) === element),
      map: window.__g16Map === document.querySelector('.leaflet-container'),
    }
  })
  check(reused.common >= 3 && reused.same && reused.map, '平移复用保留的名称节点且不重建地图')

  const choose = async (point) => {
    await page.getByRole('button', { name: '搜索地图', exact: true }).click()
    const search = page
      .getByRole('dialog')
      .filter({ has: page.getByRole('textbox', { name: '搜索地图点位', exact: true }) })
    await search.getByRole('textbox', { name: '搜索地图点位', exact: true }).fill(point.point_id)
    await search.getByRole('button').filter({ hasText: point.point_id }).click()
    await search.getByRole('heading', { name: point.name, level: 3, exact: true }).waitFor()
    await page.keyboard.press('Escape')
    await search.waitFor({ state: 'hidden' })
    await page.waitForTimeout(600)
    await until(
      async () => (await page.locator('.map-name-selected').getAttribute('data-point-id')) === point.point_id,
      '选中名称未优先展示',
    )
  }
  const long = before.spawns.find((point) => point.name.length > 60 && Math.abs(point.x) < 18 && Math.abs(point.y) < 18)
  await choose(long)
  const selected = await layout('选中长名称')
  check(
    selected.labels.some((item) => item.id === long.point_id && item.clipped),
    '长名称省略但搜索详情保留完整名称',
  )
  await page.screenshot({ path: options.media + '-names-selected.png' })
  const text = before.spawns.find(
    (point) => point.name.startsWith('<img') && Math.abs(point.x) < 18 && Math.abs(point.y) < 18,
  )
  await choose(text)
  check(
    (await page.locator('.map-name-selected').textContent()) === text.name &&
      (await names.locator('img').count()) === 0,
    '目录名称作为纯文本而不是HTML',
  )

  await page.setViewportSize({ width: 1100, height: 700 })
  await layout('最小窗口')
  await page.screenshot({ path: options.media + '-names-minimum.png' })
  await page.getByRole('button', { name: '收起面板', exact: true }).click()
  await page.waitForTimeout(350)
  await layout('面板收起')
  await page.getByRole('button', { name: '展开面板', exact: true }).click()
  await page.waitForTimeout(350)
  await layout('面板恢复')
  await page.setViewportSize({ width: 1440, height: 900 })
  await toggle(false)
  await until(async () => (await names.count()) === 0, '名称关闭后仍有残留')
  check(true, '关闭名称层只清理名称节点')
  await toggle(true)
  await layout('重新开启')
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await until(async () => (await names.count()) === 0, '低缩放仍有名称')
  check(true, '低缩放保留原名称显示门槛')
  await selectMap('验收甲地图')
  await zoomNames('island')
  await until(async () => (await names.count()) === 1, '稀疏地图的名称不应被隐藏')
  check(true, '稀疏地图有空间时显示全部名称')
  await selectMap('验收乙地图')
  await zoomNames()
  if (options.readonly) {
    await nav('外观')
    await page.getByRole('radio', { name: '浅色', exact: true }).click()
    await nav('巡航')
    await layout('浅色主题')
    await page.screenshot({ path: options.media + '-names-light.png' })
    await nav('外观')
    await page.getByRole('radio', { name: '深色', exact: true }).click()
    await nav('巡航')
  }
  const after = (await api('/api/maps/forest/geometry')).map
  check(JSON.stringify(before) === JSON.stringify(after), '名称取舍没有改变目录全集或坐标')
  await toggle(false)
  await selectMap('验收甲地图')
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await page.evaluate(() => {
    delete window.__g16Map
    delete window.__g16Names
  })
  return { ...evidence, samples }
}
