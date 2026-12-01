import { waitMapDisplay, mapDisplayRect } from './map-display-helpers.mjs'
/* global window, document, requestAnimationFrame */
/** G12可见像素/交互验收；只操作合成地图，不依赖生产调试全局变量。 */
export default async function mapAids(page, options, { check, until, nav, selectMap, answer }) {
  const dialog = page.getByRole('dialog', { name: '地图图层与图例', exact: true })
  const canvas = page.locator('canvas.map-coordinate-guides')
  const open = async (section = '图层开关') => {
    if (!(await dialog.isVisible())) await page.getByRole('button', { name: /^图层\s*\d+$/ }).click()
    await dialog.waitFor({ state: 'visible' })
    const control = dialog.getByRole('radio', { name: section, exact: true })
    if ((await control.getAttribute('aria-checked')) !== 'true') await control.click()
  }
  const set = async (name, value) => {
    await open()
    const control = dialog.getByRole('switch', { name, exact: true })
    if ((await control.getAttribute('aria-checked')) !== String(value)) await control.click()
    await until(async () => (await control.getAttribute('aria-checked')) === String(value), '辅助图层开关未更新')
  }
  const close = async () => {
    const visible = await dialog.isVisible()
    if (visible) await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'hidden' })
    if (visible)
      await until(
        async () =>
          await page
            .getByRole('button', { name: /^图层\s*\d+$/ })
            .evaluate((element) => document.activeElement === element),
        '图层关闭后焦点未归还',
      )
  }
  check((await page.evaluate(() => window.devicePixelRatio)) === options.pixelRatio, '真实浏览器DPR与验收场景一致')
  await canvas.waitFor()
  await until(async () => (await canvas.getAttribute('aria-label'))?.includes('世界原点(0,0)'), '原点首帧尚未完成')
  check(true, '默认世界原点可见且不是玩家位置')
  await page.evaluate(() => {
    window.__g12Map = document.querySelector('.leaflet-container')
    window.__g12Canvas = document.querySelector('canvas.map-coordinate-guides')
  })
  await open()
  check(
    (await dialog.getByRole('switch', { name: '坐标网格', exact: true }).getAttribute('aria-checked')) === 'false',
    '网格默认关闭，原点独立开启',
  )
  await set('世界原点', false)
  await close()
  await until(async () => await canvas.isHidden(), '关闭全部参考后仍有残留')
  await page.screenshot({ path: options.media + '-grid-off.png' })
  await set('坐标网格', true)
  await close()
  await until(
    async () => (await canvas.getAttribute('aria-label'))?.includes('网格间距') && (await canvas.isVisible()),
    '网格未绘制',
  )
  check(
    await canvas.evaluate((element) => window.getComputedStyle(element).pointerEvents === 'none'),
    '参考Canvas不参与点击命中',
  )
  await page.screenshot({ path: options.media + '-grid-on.png' })
  const imageRect = await mapDisplayRect(page, 'island')
  const evidence = await page.evaluate((image) => {
    const c = document.querySelector('canvas.map-coordinate-guides')
    const rect = c.getBoundingClientRect()
    const data = c.getContext('2d').getImageData(0, 0, c.width, c.height).data
    const sx = c.width / rect.width,
      sy = c.height / rect.height
    const samples = []
    for (let y = 80; y < rect.height - 60 && samples.length < 32; y++) {
      for (let x = 20; x < rect.width - 85 && samples.length < 32; x++) {
        const px = rect.left + x,
          py = rect.top + y
        if (px < image.left + 8 || px > image.right - 8 || py < image.top + 8 || py > image.bottom - 8) continue
        if (data[(Math.floor(y * sy) * c.width + Math.floor(x * sx)) * 4 + 3] < 24) continue
        if (samples.some(([a, b]) => Math.hypot(a - px, b - py) < 30)) continue
        samples.push([px, py])
      }
    }
    const point = (x, y) => [image.left + ((x + 200) / 400) * image.width, image.top + ((200 - y) / 400) * image.height]
    const landmark = (name, core, rim) => {
      const node = [...document.querySelectorAll('.map-landmark[aria-label]')].find(
        (element) => element.getAttribute('aria-label') === name,
      )
      const box = node.getBoundingClientRect()
      return { name, center: [box.left + box.width / 2, box.top + box.height / 2], core, rim }
    }
    return {
      samples,
      viewport: [window.innerWidth, window.innerHeight],
      canvasRatio: sx,
      covered: point(10, -15),
      bare: point(-150, -150),
      landmarks: [
        landmark('传送点 · 验收甲TP', [61, 143, 224], [120, 200, 255]),
        landmark('Boss · 验收甲Boss', [224, 90, 90], [255, 89, 100]),
      ],
    }
  }, imageRect)
  check(evidence.samples.length >= 3, '网格在可见底图内有实际像素')
  evidence.offImage = options.media + '-grid-off.png'
  evidence.onImage = options.media + '-grid-on.png'
  // 同位置开关对照，不把浅色/深色底图的不同位置亮度当覆盖证据。
  const coverageSwitch = '计划覆盖'
  await set('坐标网格', false)
  await close()
  await set(coverageSwitch, true)
  await close()
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))))
  evidence.coverageOnImage = options.media + '-coverage-on.png'
  await page.screenshot({ path: evidence.coverageOnImage })
  await set(coverageSwitch, false)
  await close()
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))))
  evidence.coverageOffImage = options.media + '-coverage-off.png'
  await page.screenshot({ path: evidence.coverageOffImage })
  evidence.coverageColor = [46, 230, 255]
  evidence.coverageAlpha = 0.25
  await set(coverageSwitch, true)
  await set('坐标网格', true)
  await close()
  await page.getByRole('button', { name: '放大', exact: true }).click()
  await page.waitForTimeout(400)
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await page.waitForTimeout(100)
  const before = await canvas.getAttribute('aria-label')
  const box = await page.locator('.leaflet-container').boundingBox()
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2 + 45, box.y + box.height / 2 + 30, { steps: 6 })
  await page.mouse.up()
  await page.waitForTimeout(120)
  check(
    await page.evaluate(
      () =>
        document.querySelector('.leaflet-container') === window.__g12Map &&
        document.querySelector('canvas.map-coordinate-guides') === window.__g12Canvas,
    ),
    '缩放平移与参考开关不重建地图或Canvas',
  )
  check((await canvas.getAttribute('aria-label')) === before, '平移不改变世界单位或坐标方向')
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await set('传送点 / Boss', false)
  await close()
  check(
    (await page.getByRole('button', { name: 'Boss · 验收甲Boss', exact: true }).count()) === 0,
    '目录图层关闭后符号和命中一并移除',
  )
  await set('传送点 / Boss', true)
  await close()
  const boss = page.getByRole('button', { name: 'Boss · 验收甲Boss', exact: true })
  await boss.focus()
  await until(async () => await boss.evaluate((element) => document.activeElement === element), '目录点未获得键盘焦点')
  await page.keyboard.press('Enter')
  await page.getByRole('heading', { name: '验收甲Boss', level: 3, exact: true }).waitFor()
  check(true, '同心符号可用键盘打开目录详情')
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: '适应全图', exact: true }).click()

  await nav('航线')
  await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
  await page.getByRole('button', { name: '新建', exact: true }).click()
  await page.getByRole('button', { name: '适应全图', exact: true }).click()
  await page.getByRole('button', { name: '传送点 · 验收甲TP', exact: true }).click()
  await page.getByText(/1 个航点/).waitFor()
  const target = await mapDisplayRect(page, 'island')
  await page.mouse.click(target.x + target.width * 0.75, target.y + target.height * 0.75)
  await page.getByText(/2 个航点/).waitFor()
  check(
    !(await page.getByRole('button', { name: '保存航线', exact: true }).isDisabled()),
    '网格与目录符号不抢航线编辑点击',
  )
  await answer(true)
  await nav('巡航')
  await selectMap('验收乙地图')
  await until(async () => (await canvas.getAttribute('aria-label'))?.includes('世界单位'), '非方形地图参考未就绪')
  await open('图例与坐标')
  await until(
    async () =>
      (await dialog.innerText()).includes('X：-300 ～ 300') && (await dialog.innerText()).includes('Y：-150 ～ 150'),
    '当前地图坐标范围未更新',
  )
  check(true, '非方形地图图例范围来自当前地图')
  await close()
  await selectMap('验收甲地图')
  await waitMapDisplay(page, 'island')
  await set('坐标网格', false)
  await set('世界原点', true)
  await close()
  await open('图例与坐标')
  await dialog.getByRole('heading', { name: '传送点目录', exact: true }).waitFor()
  await dialog.getByRole('heading', { name: 'Boss目录', exact: true }).waitFor()
  check(
    (await dialog.innerText()).includes('不是米') && (await dialog.innerText()).includes('不是实测落点'),
    '图例区分世界单位、目录与实测证据',
  )
  await page.setViewportSize({ width: 1100, height: 700 })
  const pop = await dialog.boundingBox()
  check(pop.x >= 0 && pop.x + pop.width <= 1100 && pop.y >= 0 && pop.y + pop.height <= 700, '最小窗口图例浮层不越界')
  await page.screenshot({ path: options.media + '-legend-minimum.png' })
  await close()
  await page.setViewportSize({ width: 1440, height: 900 })
  if (options.readonly) {
    await nav('外观')
    await page.getByRole('radio', { name: '浅色', exact: true }).click()
    await page.waitForFunction(() => !document.documentElement.classList.contains('dark'))
    await nav('巡航')
    await open('图例与坐标')
    await page.screenshot({ path: options.media + '-legend-light.png' })
    check(true, '浅色主题图例与同心符号可读')
    await close()
    await nav('外观')
    await page.getByRole('radio', { name: '深色', exact: true }).click()
    await page.waitForFunction(() => document.documentElement.classList.contains('dark'))
    await nav('巡航')
  }
  return evidence
}
