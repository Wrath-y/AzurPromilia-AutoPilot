import { waitMapDisplay } from './map-display-helpers.mjs'
/* global window, document, MutationObserver */
/** G14真实Edge持续负载；合成器跟踪不读取MockRuntime的伪造帧率。 */
export default async function mapPerformance(page, options) {
  const errors = []
  const checks = []
  const require = (value, message) => {
    if (!value) throw new Error(message)
    checks.push(message)
  }
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text())
  })
  const cdp = await page.context().newCDPSession(page)
  const host = await page.context().browser().newBrowserCDPSession()
  const memory = []
  const traces = []
  let operations = 0
  let step = '初始化'
  const delay = (ms) => page.waitForTimeout(ms)
  const nav = async (name) => {
    await page.getByRole('navigation').getByRole('button', { name, exact: true }).click()
    await page.getByRole('heading', { level: 1, name, exact: true }).waitFor()
  }
  const api = async (path) => (await page.request.get(options.base + path)).json()
  try {
    await cdp.send('Performance.enable')
    await page.setViewportSize({ width: 1440, height: 900 })
    await page.bringToFront()
    const version = await host.send('Browser.getVersion')
    const graphics = await host.send('SystemInfo.getInfo')
    await page.getByRole('button', { name: '运行界面演示', exact: true }).waitFor()
    const map = page.locator('.leaflet-container')
    await map.waitFor()
    await page.getByRole('combobox', { name: '地图', exact: true }).click()
    await page.getByRole('option', { name: '验收甲地图', exact: true }).click()
    await waitMapDisplay(page, 'island')
    const geometry = (await api('/api/maps/island/geometry')).map
    const discoveries = (await api('/api/maps/island/sightings')).data
    const eggs = (await api('/api/maps/island/eggs')).data
    const viewer = (await api('/api/maps/island/viewer')).state
    require(geometry.spawns.length === 5000 &&
      geometry.teleports.length + geometry.bosses.length === 80, '真实API目录规模符合5000/80')
    require(discoveries.groups.length + eggs.groups.length === 200, '真实API发现与蛋200组')
    require(viewer.trajectory.length === 4000 && viewer.route_store.routes.length === 12, '真实API4000轨迹与12航线')
    const denied = await page.request.post(options.base + '/api/config', { data: {} })
    const badHost = await page.request.get(options.base + '/api/health', { headers: { Host: 'invalid.example' } })
    require(denied.status() === 401 && badHost.status() === 403, '令牌与Host保护保留')
    await page.getByRole('button', { name: /^图层\s*\d+$/ }).click()
    const dialog = page.getByRole('dialog', { name: '地图图层与图例', exact: true })
    for (const toggle of await dialog.getByRole('switch').all()) {
      if ((await toggle.getAttribute('aria-checked')) !== 'true') await toggle.click()
    }
    await page.keyboard.press('Escape')
    await page.getByRole('button', { name: '运行界面演示', exact: true }).click()
    await page.getByRole('button', { name: '暂停', exact: true }).waitFor()
    // 固定视口以可见目录密度测量，等待启动刷新与地图绘制完成。
    await delay(2500)
    await page.evaluate(() => {
      window.__g14 = {
        map: document.querySelector('.leaflet-container'),
        landmarksAdded: 0,
        landmarksRemoved: 0,
        canvasAdded: 0,
        canvasRemoved: 0,
        mapsAdded: 0,
        longTasks: [],
        visibility: document.visibilityState,
      }
      const count = (node, selector) =>
        node.nodeType === 1 ? (node.matches(selector) ? 1 : 0) + node.querySelectorAll(selector).length : 0
      const observer = new MutationObserver((items) => {
        for (const item of items)
          for (const [list, suffix] of [
            [item.addedNodes, 'Added'],
            [item.removedNodes, 'Removed'],
          ]) {
            for (const node of list) {
              window.__g14['landmarks' + suffix] += count(node, '.map-landmark')
              window.__g14['canvas' + suffix] += count(node, 'canvas')
              if (suffix === 'Added') window.__g14.mapsAdded += count(node, '.leaflet-container')
            }
          }
      })
      observer.observe(document.querySelector('main') ?? document.body, { childList: true, subtree: true })
      window.__g14.observer = observer
      if (PerformanceObserver.supportedEntryTypes.includes('longtask')) {
        window.__g14.performanceObserver = new PerformanceObserver((list) => {
          for (const entry of list.getEntries())
            window.__g14.longTasks.push({ start: entry.startTime, duration: entry.duration })
        })
        window.__g14.performanceObserver.observe({ type: 'longtask' })
      }
    })
    const showNames = async () => {
      await page.getByRole('button', { name: '适应全图', exact: true }).click()
      await delay(700)
      for (let i = 0; i < 3; i++) {
        await page.getByRole('button', { name: '放大', exact: true }).click()
        await delay(250)
      }
      await delay(700)
      require((await page.locator('.map-spawn-name').count()) > 0, '高倍名称层实际进入视口')
    }
    const sample = async (label) => {
      // 同一全图视口下取可比样本，避免把名称可见范围变化误判成DOM泄漏。
      await page.getByRole('button', { name: '适应全图', exact: true }).click()
      await delay(700)
      // 只在采样点GC；持续交互与帧跟踪期间不强制GC。
      await cdp.send('HeapProfiler.collectGarbage')
      const metrics = Object.fromEntries(
        (await cdp.send('Performance.getMetrics')).metrics.map((item) => [item.name, item.value]),
      )
      const dom = await cdp.send('Memory.getDOMCounters')
      const scene = await page.evaluate(() => ({
        landmarks: document.querySelectorAll('.map-landmark').length,
        discoveries: document.querySelectorAll('.map-discovery').length,
        maps: document.querySelectorAll('.leaflet-container').length,
        canvases: [...document.querySelectorAll('.leaflet-container canvas')].map((canvas) => ({
          width: canvas.width,
          height: canvas.height,
          kind: canvas.className,
        })),
        sameMap: window.__g14.map === document.querySelector('.leaflet-container'),
        landmarksAdded: window.__g14.landmarksAdded,
        landmarksRemoved: window.__g14.landmarksRemoved,
        canvasAdded: window.__g14.canvasAdded,
        canvasRemoved: window.__g14.canvasRemoved,
        visibility: document.visibilityState,
        dpr: window.devicePixelRatio,
      }))
      const value = { label, metrics, dom, scene, wall: Date.now() }
      memory.push(value)
      return value
    }
    const timestamp = async () =>
      (await cdp.send('Performance.getMetrics')).metrics.find((metric) => metric.name === 'Timestamp').value * 1e6
    const gesture = async (seconds) => {
      const bounds = await map.boundingBox()
      const x = bounds.x + bounds.width * 0.52,
        y = bounds.y + bounds.height * 0.48
      await page.mouse.move(x, y)
      await page.mouse.down()
      const start = Date.now()
      while (Date.now() - start < seconds * 1000) {
        const angle = (Date.now() - start) / 650
        await page.mouse.move(x + 100 * Math.sin(angle), y + 55 * Math.sin(angle * 1.4))
        operations++
        await delay(6)
      }
      await page.mouse.up()
      await delay(250)
    }
    const trace = async (label, zoom = false) => {
      const events = []
      const names = {}
      const collect = ({ value }) => {
        for (const event of value) {
          names[event.name] = (names[event.name] ?? 0) + 1
          if (
            /FrameDisplayed|FrameSequence|^Frame\s*$|PipelineReporter|process_name|thread_name/.test(event.name) ||
            (/RunTask/.test(event.name) && event.dur >= 5000)
          )
            events.push(event)
        }
      }
      cdp.on('Tracing.dataCollected', collect)
      await cdp.send('Tracing.start', {
        categories:
          'benchmark,viz,cc,devtools.timeline,disabled-by-default-devtools.timeline,disabled-by-default-devtools.timeline.frame,disabled-by-default-display.framedisplayed',
        transferMode: 'ReportEvents',
      })
      await gesture(1)
      const begin = await timestamp()
      if (zoom) {
        for (let index = 0; index < (options.probe ? 4 : 6); index++) {
          await page.mouse.wheel(0, index % 2 ? 90 : -90)
          operations++
          await delay(800)
        }
      } else await gesture(options.probe ? 5 : 8)
      const end = await timestamp()
      await delay(500)
      const completed = new Promise((resolve) => cdp.once('Tracing.tracingComplete', resolve))
      await cdp.send('Tracing.end')
      const completion = await completed
      cdp.off('Tracing.dataCollected', collect)
      traces.push({ label, begin, end, events, names, completion })
    }
    step = '冷启动记录与全场景预热'
    const coldStart = await sample('cold-start')
    memory.pop()
    // 首次发现页与名称层会初始化有界UI缓存；保留冷样本，但稳定性基线取实际用过这些功能之后。
    await nav('发现')
    await nav('巡航')
    await showNames()
    await sample('initial')
    step = '初始样本与呈现跟踪'
    await trace('initial')
    await trace('zoom', true)
    await sample('post-warmup')
    step = '持续交互'
    const started = Date.now()
    let nextSample = started + 60000
    while (Date.now() - started < options.seconds * 1000) {
      await gesture(Math.min(4, Math.max(0, (options.seconds * 1000 - Date.now() + started) / 1000)))
      // 真实滚轮及页面切换；不通过开发调试全局操纵地图。
      await page.mouse.wheel(0, -90)
      operations++
      await delay(250)
      await page.mouse.wheel(0, 90)
      operations++
      await delay(250)
      if (Date.now() >= nextSample) {
        await nav('发现')
        await nav('巡航')
        // 每分钟真实放大到名称层生效，再回全图采样；不改图层或工作负载。
        await showNames()
        await sample('minute-' + memory.length)
        nextSample += 60000
      }
    }
    const actualSeconds = (Date.now() - started) / 1000
    await showNames()
    await trace('names')
    await page.screenshot({ path: options.media + '-names.png' })
    await sample('post-names')
    await trace('final')
    const last = await sample('final')
    await page.screenshot({ path: options.media + '-dense.png' })
    const mutations = await page.evaluate(() => ({
      landmarksAdded: window.__g14.landmarksAdded,
      landmarksRemoved: window.__g14.landmarksRemoved,
      canvasAdded: window.__g14.canvasAdded,
      canvasRemoved: window.__g14.canvasRemoved,
      longTasks: window.__g14.longTasks,
    }))
    require(last.scene.maps === 1 && last.scene.sameMap, '持续负载未重建地图')
    require(last.scene.landmarks === 80 && last.scene.discoveries === 200, '持续负载目录与发现未丢失')
    require(Math.abs(last.scene.dpr - options.ratio) < 0.001 &&
      last.scene.visibility === 'visible', '目标DPR且页面保持前台')
    require(errors.length === 0, '无未预期页面或控制台错误')
    return {
      ok: true,
      workloadVerified: true,
      checks,
      errors,
      version,
      graphics: graphics.gpu,
      actualSeconds,
      coldStart,
      memory,
      traces,
      mutations,
      operations,
    }
  } catch (error) {
    return { ok: false, step, reason: error.message, checks, errors, memory, traces, operations }
  } finally {
    await page
      .evaluate(() => {
        window.__g14?.observer?.disconnect()
        window.__g14?.performanceObserver?.disconnect()
      })
      .catch(() => {})
    await cdp.detach()
    await host.detach()
  }
}
