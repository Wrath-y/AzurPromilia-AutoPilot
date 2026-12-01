/** G15从首个应用文档开始捕获请求；目录故障只在隔离浏览器上下文注入。 */
export default async function mapStartup(page, options, { check, until, nav, fault }) {
  const reads = []
  const explorationRequests = []
  const cases = []
  let mode = 'delay'
  let release = () => {}
  let hold = new Promise((resolve) => {
    release = resolve
  })
  const read = (request) => {
    const path = new URL(request.url()).pathname
    const match = /^\/api\/maps\/([^/]+)\//.exec(path)
    if (/^\/api\/maps\/[^/]+\/exploration$/.test(path)) explorationRequests.push({ method: request.method(), path })
    if (match && request.method() === 'GET') reads.push({ path, mid: decodeURIComponent(match[1]), mode })
  }
  page.on('request', read)
  const directory = async (route) => {
    if (mode === 'delay') await hold
    if (mode === 'empty')
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ ok: true, maps: [] }),
      })
    if (mode === 'failure')
      return route.fulfill({
        status: 503,
        contentType: 'application/json',
        body: JSON.stringify({ ok: false, error: 'G15地图目录故障' }),
      })
    return route.continue()
  }
  const state = (pageName, mapId) => ({
    state: { page: pageName, mapId, theme: 'dark', palette: 'sprout', reducedMotion: true, layers: {} },
    version: 0,
  })
  const seed = async (pageName, mapId) =>
    page.evaluate((value) => localStorage.setItem('kibo.ui.v2', JSON.stringify(value)), state(pageName, mapId))
  const waitMap = async () => {
    await page.locator('.leaflet-container').waitFor()
    await until(
      async () => /验收[甲乙]地图/.test(await page.getByRole('combobox', { name: '地图', exact: true }).innerText()),
      '有效地图未自动选定',
    )
  }
  try {
    check(page.url() === 'about:blank', '从空白页开始监听首个应用文档')
    await page.addInitScript(
      (value) => {
        if (!sessionStorage.getItem('__g15_seeded')) {
          localStorage.setItem('kibo.ui.v2', JSON.stringify(value))
          sessionStorage.setItem('__g15_seeded', '1')
        }
      },
      state('patrol', 'felis'),
    )
    await page.route(options.base + '/api/maps', directory)
    await page.goto(options.base + '/?t=' + encodeURIComponent(options.token), { waitUntil: 'domcontentloaded' })
    await page.getByRole('heading', { level: 1, name: '巡航', exact: true }).waitFor()
    await page.waitForTimeout(600)
    check(
      await page.getByRole('button', { name: '运行界面演示', exact: true }).isDisabled(),
      '目录延迟时不允许启动巡航',
    )
    for (const name of ['发现', '航线', '记录']) {
      await nav(name)
      check(
        (await page.getByRole('status', { name: '地图目录状态', exact: true }).innerText()).includes('正在读取'),
        '目录未就绪时' + name + '页明确等待',
      )
    }
    check(reads.length === 0, '目录未确认前六类地图读取均未发送')
    mode = 'normal'
    release()
    await waitMap()
    await until(async () => reads.some((entry) => entry.path.endsWith('/viewer')), '目录恢复后未读取记录')
    check(
      reads.every((entry) => ['island', 'forest'].includes(entry.mid)),
      '默认felis缺失时只读取目录内有效ID',
    )
    cases.push({ name: 'default-and-delayed', reads: reads.length })
    for (const [pageName, title] of [
      ['discoveries', '发现'],
      ['routes', '航线'],
      ['history', '记录'],
    ]) {
      await seed(pageName, 'deleted-map')
      const start = reads.length
      mode = 'delay'
      hold = new Promise((resolve) => {
        release = resolve
      })
      await page.reload({ waitUntil: 'domcontentloaded' })
      await page.getByRole('heading', { level: 1, name: title, exact: true }).waitFor()
      await page.getByRole('status', { name: '地图目录状态', exact: true }).waitFor()
      await page.waitForTimeout(200)
      check(reads.length === start, '持久化失效ID的' + title + '首屏不抢跑地图请求')
      mode = 'normal'
      release()
      await waitMap()
      await until(async () => reads.length > start, '有效地图恢复未启动读取')
      check(
        reads.slice(start).every((entry) => entry.mid !== 'deleted-map'),
        '持久化失效ID的' + title + '首屏自动恢复',
      )
      cases.push({ name: 'persisted-' + pageName, reads: reads.length - start })
    }
    mode = 'empty'
    await seed('routes', 'felis')
    const emptyStart = reads.length
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.getByRole('status', { name: '地图目录状态', exact: true }).waitFor()
    for (const title of ['航线', '发现', '记录']) {
      await nav(title)
      check(
        (await page.getByRole('status', { name: '地图目录状态', exact: true }).innerText()).includes('地图管理'),
        '空目录的' + title + '页不陷入永久加载',
      )
    }
    await nav('巡航')
    check(await page.getByRole('button', { name: '运行界面演示', exact: true }).isDisabled(), '空目录巡航保持禁用')
    check(reads.length === emptyStart, '空目录不读取任何地图子资源')
    await page.screenshot({ path: options.media + '-startup-empty.png' })
    cases.push({ name: 'empty', reads: reads.length - emptyStart })

    mode = 'failure'
    fault(true)
    await seed('history', 'deleted-map')
    const failedStart = reads.length
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.getByRole('alert', { name: '地图目录状态', exact: true }).waitFor()
    check(
      (await page.getByRole('alert', { name: '地图目录状态', exact: true }).innerText()).includes('G15地图目录故障'),
      '目录失败显示真实错误而非伪装为空',
    )
    check(reads.length === failedStart, '目录失败不继续读取地图子资源')
    await page.screenshot({ path: options.media + '-startup-error.png' })
    mode = 'normal'
    await page.getByRole('button', { name: '重试地图目录', exact: true }).click()
    await waitMap()
    await until(async () => reads.length > failedStart, '目录重试后未恢复读取')
    check(
      reads.slice(failedStart).every((entry) => ['island', 'forest'].includes(entry.mid)),
      '目录重试成功后恢复有效地图读取',
    )
    cases.push({ name: 'failure-and-recovery', reads: reads.length - failedStart })
    await page.waitForTimeout(100)
    fault(false)
    // 运行控制与地图读取解耦：目录失败不能遮住暂停/继续/停止。
    await seed('patrol', 'island')
    await page.reload({ waitUntil: 'domcontentloaded' })
    await until(
      async () => !(await page.getByRole('button', { name: '运行界面演示', exact: true }).isDisabled()),
      '合成任务未就绪',
    )
    const health = await (await page.request.get(options.base + '/api/health')).json()
    check(health.simulate === true && health.readonly === options.readonly, '首屏运行控制仅操作隔离MockRuntime')
    const schemaResponse = await page.request.get(options.base + '/api/config/schema')
    check(schemaResponse.ok(), '可读取首轮配置元数据')
    const schema = await schemaResponse.json()
    const exploration = schema.categories.flatMap((category) => category.items).find((item) => item.key === '地图探索偏好')?.value
    check(exploration != null && typeof exploration === 'object' && !Array.isArray(exploration) && Object.keys(exploration).length === 0,
      '首轮夹具没有探索偏好')
    await waitMap()
    await page.getByRole('button', { name: '运行界面演示', exact: true }).click()
    await page.getByRole('button', { name: '暂停', exact: true }).waitFor()
    check(await page.getByRole('alertdialog').count() === 0, '没有探索偏好也能直接启动演示，不弹探索度对话框')
    mode = 'failure'
    fault(true)
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: '暂停', exact: true }).waitFor()
    await page.getByRole('alert').filter({ hasText: '地图列表读取失败' }).waitFor()
    check(await page.getByRole('button', { name: '停止', exact: true }).isVisible(), '目录失败时运行控制仍可达')
    await page.getByRole('button', { name: '暂停', exact: true }).click()
    await page.getByRole('button', { name: '继续', exact: true }).waitFor()
    await page.getByRole('button', { name: '继续', exact: true }).click()
    await page.getByRole('button', { name: '暂停', exact: true }).waitFor()
    await page.getByRole('button', { name: '停止', exact: true }).click()
    await page.getByRole('button', { name: '运行界面演示', exact: true }).waitFor()
    check(
      await page.getByRole('button', { name: '运行界面演示', exact: true }).isDisabled(),
      '目录失败可暂停继续停止但不能重新启动',
    )
    await page.getByRole('button', { name: '重试地图列表', exact: true }).waitFor()
    mode = 'normal'
    await page.getByRole('button', { name: '重试地图列表', exact: true }).click()
    await waitMap()
    await page.waitForTimeout(100)
    fault(false)
    cases.push({ name: 'active-directory-failure', controls: 'pause-resume-stop' })
    check(
      reads.every((entry) => ['island', 'forest'].includes(entry.mid)),
      '全部首屏场景均无失效地图请求',
    )
    // 旧后端未声明模式不能被默认当成真实引擎；仍只连接本测试的MockRuntime。
    const oldHealth = await (await page.request.get(options.base + '/api/health')).json()
    delete oldHealth.simulate
    const unknownMode = (route) =>
      route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(oldHealth) })
    await page.route(options.base + '/api/health', unknownMode)
    await page.reload({ waitUntil: 'domcontentloaded' })
    const unknownStart = page.getByRole('button', { name: '等待确认运行模式', exact: true })
    await unknownStart.waitFor()
    check(await unknownStart.isDisabled(), '旧后端未声明运行模式时禁止误启动')
    await page.unroute(options.base + '/api/health', unknownMode)
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: '运行界面演示', exact: true }).waitFor()
    check(
      (await page.getByText('界面演示 · 未连接游戏', { exact: true }).count()) > 0,
      '演示模式有持续可见的非游戏说明',
    )
    await nav('巡航')
    check(explorationRequests.length === 0, `首屏及启动全程没有探索度请求：${JSON.stringify(explorationRequests)}`)
    await page.screenshot({ path: options.media + '-startup-recovered.png' })
    return { cases, reads, initializedBeforeNavigation: true }
  } finally {
    mode = 'normal'
    release()
    fault(false)
    page.off('request', read)
    await page.unroute(options.base + '/api/maps', directory)
  }
}
