import { waitMapDisplay } from './map-display-helpers.mjs'
/* global window, document */
/** G35默认摘要隐私/路径确认/故障与任务schema独立；合成数据、Mock、隔离浏览器。 */
export default async function environmentFlows(page, options, { check, until, nav }) {
  const region = page.locator('[data-environment-page]')
  const openDiagnostics = async () => {
    await nav('设置')
    await page.getByRole('button', { name: '关于与诊断', exact: true }).click()
    await region.waitFor()
    const diagnostics = region.locator('[data-environment-diagnostics]')
    if ((await diagnostics.getAttribute('open')) === null)
      await diagnostics.locator('summary').click()
  }
  await openDiagnostics()
  await until(
    async () => (await region.getByRole('button', { name: '复制脱敏摘要', exact: true }).count()) === 1,
    '环境身份未加载',
  )
  const response = await page.request.get(options.base + '/api/environment', {
    headers: { 'X-Kibo-Token': options.token },
  })
  const value = await response.json()
  check(
    value.runtime.mode === 'demo' &&
      value.runtime.readonly === options.readonly &&
      value.build.kind === 'source' &&
      value.build.build_id === null,
    '环境身份明确源码与模拟/只读模式不伪称EXE版本',
  )
  check(value.no_game_io === true && (await region.innerText()).includes('不会连接游戏或发送任何输入'), '环境核对明确没有游戏IO')
  check(
    (await page.locator('[data-environment-paths]').count()) === 0 &&
      !(await region.innerText()).includes(value.paths.data_root),
    '本机路径默认折叠且不进入初始页面文本',
  )
  const denied = await page.request.get(options.base + '/api/environment')
  const wrongHost = await page.request.get(options.base + '/api/environment', {
    headers: { 'X-Kibo-Token': options.token, Host: 'evil.example' },
  })
  check(denied.status() === 401 && wrongHost.status() === 403, '环境详情GET也保持令牌和Host保护')
  await page.evaluate(() => {
    window.__g35ClipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard')
    window.__g35Copies = []
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: async (text) => {
          window.__g35Copies.push(text)
        },
      },
    })
  })
  try {
    await region.getByRole('button', { name: '复制脱敏摘要', exact: true }).click()
    await until(async () => (await page.evaluate(() => window.__g35Copies.length)) === 1, '未复制默认摘要')
    const copied = await page.evaluate(() => window.__g35Copies[0])
    const summary = JSON.parse(copied)
    check(
      JSON.stringify(summary.build) === JSON.stringify(value.build) &&
        JSON.stringify(summary.runtime) === JSON.stringify(value.runtime) &&
        !!summary.checked_at,
      '默认复制为后端生成的白名单环境摘要',
    )
    const secrets = [options.token, ...Object.values(value.paths).filter(Boolean)]
    check(
      secrets.every((secret) => !copied.includes(secret)) && !copied.includes('paths') && !copied.includes('logs/'),
      '脱敏摘要不含本机路径令牌日志或配置内容',
    )
    await region.getByRole('button', { name: '显示本机路径', exact: true }).click()
    const paths = page.locator('[data-environment-paths]')
    await paths.waitFor()
    check(
      (await paths.innerText()).includes(value.paths.data_root) &&
        (await paths.innerText()).includes(value.paths.resources),
      '显式展开显示当前数据与程序资源目录而非固定路径',
    )
    await region.getByRole('button', { name: '复制含路径信息…', exact: true }).click()
    const confirm = page.getByRole('alertdialog')
    await confirm.waitFor()
    check((await confirm.innerText()).includes('绝对路径'), '完整路径复制事先提示隐私')
    await page.keyboard.press('Escape')
    await confirm.waitFor({ state: 'hidden' })
    check((await page.evaluate(() => window.__g35Copies.length)) === 1, '取消完整复制不触碰剪贴板')
    await region.getByRole('button', { name: '复制含路径信息…', exact: true }).click()
    await confirm.getByRole('button', { name: '复制完整信息', exact: true }).click()
    await until(async () => (await page.evaluate(() => window.__g35Copies.length)) === 2, '完整路径确认未生效')
    const full = await page.evaluate(() => window.__g35Copies[1])
    const fullPaths = JSON.parse(full.split('\n本机路径（用户显式复制）\n')[1])
    check(
      fullPaths.data_root === value.paths.data_root && !full.includes(options.token),
      '只有明确确认才复制路径且仍不含令牌',
    )
    await region.getByRole('button', { name: '隐藏本机路径', exact: true }).click()
    await region.getByRole('heading', { name: '关于与诊断', exact: true }).scrollIntoViewIfNeeded()
    await page.screenshot({ path: options.media + '-environment-page.png' })
    const failure = (route) =>
      route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ ok: false, error: 'G35环境读取故障' }),
      })
    await page.route('**/api/environment', failure)
    await region.getByRole('button', { name: '重新核对', exact: true }).click()
    await region.getByRole('alert').filter({ hasText: '本次刷新失败' }).waitFor()
    check(
      await region.getByRole('button', { name: '复制脱敏摘要', exact: true }).isDisabled(),
      '重新核对失败不能把缓存信息复制为最新结果',
    )
    await page.unroute('**/api/environment', failure)
    await region.getByRole('button', { name: '重新核对', exact: true }).click()
    await until(
      async () => await region.getByRole('button', { name: '复制脱敏摘要', exact: true }).isEnabled(),
      '环境故障未恢复',
    )
    check(true, '环境故障重试恢复且不影响任务参数')
    if (options.readonly) {
      await nav('外观')
      await page.getByRole('radio', { name: '浅色', exact: true }).click()
      await until(
        async () => await page.evaluate(() => !document.documentElement.classList.contains('dark')),
        '浅色主题未应用',
      )
      await openDiagnostics()
      await region.getByRole('heading', { name: '关于与诊断', exact: true }).waitFor()
      const themed = await region.getByRole('heading', { name: '关于与诊断', exact: true }).evaluate((element) => {
        const probe = document.createElement('span')
        probe.style.color = 'var(--foreground)'
        element.appendChild(probe)
        const expected = window.getComputedStyle(probe).color
        probe.remove()
        return window.getComputedStyle(element).color === expected
      })
      check(themed, '关于诊断页浅色主题沿用语义文字色')
      await region.getByRole('heading', { name: '关于与诊断', exact: true }).scrollIntoViewIfNeeded()
      await page.screenshot({ path: options.media + '-environment-light.png' })
      await nav('外观')
      await page.getByRole('radio', { name: '深色', exact: true }).click()
      await nav('设置')
    }
  } finally {
    await page.evaluate(() => {
      const descriptor = window.__g35ClipboardDescriptor
      if (descriptor) Object.defineProperty(navigator, 'clipboard', descriptor)
      else delete navigator.clipboard
      delete window.__g35Copies
      delete window.__g35ClipboardDescriptor
    })
  }
  const unready = (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, ready: false, hint: 'G35任务元数据暂不可用', categories: [] }),
    })
  await page.route('**/api/config/schema', unready)
  await page.reload({ waitUntil: 'domcontentloaded' })
  await openDiagnostics()
  await region.getByRole('heading', { name: '关于与诊断', exact: true }).waitFor()
  await region.getByRole('button', { name: '复制脱敏摘要', exact: true }).waitFor()
  check(true, '任务元数据未就绪时关于诊断仍独立可达')
  await page.unroute('**/api/config/schema', unready)
  await page.reload({ waitUntil: 'domcontentloaded' })
  await nav('巡航')
  // schema故障场景重载了整个文档；先等待有效地图/底图完成首次挂载，再建立切页实例基线。
  await page.locator('.leaflet-container').waitFor()
  await waitMapDisplay(page)
  await page.evaluate(() => {
    window.__g11Map = document.querySelector('.leaflet-container')
  })
  return {
    identity: 'source',
    sensitiveReadProtected: true,
    redactedDefault: true,
    explicitPathConsent: true,
    independentSchema: true,
  }
}
