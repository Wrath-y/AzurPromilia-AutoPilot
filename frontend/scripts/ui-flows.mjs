/* global window, document */
import { waitMapDisplay } from './map-display-helpers.mjs'
import mapAids from './map-aids-flows.mjs'
import discoveryEvidence from './discovery-evidence-flows.mjs'
import mapStartup from './map-startup-flows.mjs'
import nameLabels from './name-label-flows.mjs'
import workspacePolish from './workspace-polish-flows.mjs'
import routeWorkbench from './route-workbench-flows.mjs'
import routeEditing from './route-editing-flows.mjs'
import environmentFlows from './environment-flows.mjs'
/** Edge生产页流程；只在浏览器测试上下文注入时钟/故障，不修改生产安全策略。 */
export default async function run(page, options) {
  const checks = []
  const pageErrors = []
  const expectedOfflineErrors = []
  const expectedStartupErrors = []
  const consoleErrors = []
  const reads = new Map()
  const explorationRequests = []
  let step = '启动'
  let savedRouteId = null
  let guideEvidence = null
  let nameEvidence = null
  let polishEvidence = null
  let workbenchEvidence = null
  let editingEvidence = null
  let environmentEvidence = null
  let offlinePhase = false
  let startupFault = false
  let startupEvidence = null
  page.on('pageerror', (error) => pageErrors.push(error.message))
  page.on('console', (message) => {
    if (message.type() !== 'error') return
    const text = message.text()
    if (startupFault && message.location().url === options.base + '/api/maps' && /status of 503/.test(text))
      expectedStartupErrors.push(text)
    else if (offlinePhase && /ERR_INTERNET_DISCONNECTED|WebSocket.*failed/.test(text)) expectedOfflineErrors.push(text)
    else consoleErrors.push(`${text} · ${message.location().url}`)
  })
  page.on('request', (request) => {
    const url = new URL(request.url())
    if (/^\/api\/maps\/[^/]+\/exploration$/.test(url.pathname)) explorationRequests.push(`${request.method()} ${url.pathname}`)
    if (request.method() === 'GET' && url.pathname.endsWith('/viewer')) {
      const key = url.pathname + url.search
      reads.set(key, (reads.get(key) ?? 0) + 1)
    }
  })
  const assert = (value, message) => {
    if (!value) throw new Error(message)
  }
  const check = (value, message) => {
    assert(value, message)
    checks.push(message)
  }
  const until = async (fn, message, timeout = 10000) => {
    const deadline = Date.now() + timeout
    while (Date.now() < deadline) {
      if (await fn()) return
      await page.waitForTimeout(80)
    }
    throw new Error(message)
  }
  const api = async (path, body) => {
    const response =
      body === undefined
        ? await page.request.get(options.base + path)
        : await page.request.post(options.base + path, { data: body, headers: { 'X-Kibo-Token': options.token } })
    assert(response.ok(), '接口状态异常：' + path)
    return response.json()
  }
  const config = async (key) =>
    (await api('/api/config/schema')).categories.flatMap((cat) => cat.items).find((item) => item.key === key).value
  const nav = async (name) => {
    await page.getByRole('navigation').getByRole('button', { name, exact: true }).click()
    await page.getByRole('heading', { name, level: 1, exact: true }).waitFor()
  }
  const selectMap = async (name) => {
    await page.getByRole('combobox', { name: '地图', exact: true }).click()
    await page.getByRole('option', { name, exact: true }).click()
    await until(
      async () => (await page.getByRole('combobox', { name: '地图', exact: true }).innerText()).includes(name),
      '地图未切换',
    )
    await page.getByRole('listbox').waitFor({ state: 'hidden' })
    // Radix Select卸载时会归还焦点；等两个实际呈现帧再开下一工具，避免焦点归还误关新浮层。
    await page.evaluate(
      () => new Promise((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(resolve))),
    )
  }
  const routes = async () => (await api('/api/maps/island/routes')).route_store.routes
  const answer = async (value) => page.evaluate((value) => window.__g11Answers.push(value), value)
  try {
    await page.setViewportSize({ width: 1440, height: 900 })
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await page.clock.setFixedTime(new Date(options.before))
    await page.addInitScript(() => {
      const NativeSocket = window.WebSocket
      window.__g11Answers = []
      window.__g11Prompts = []
      window.__g11AnswerDialog = () => {
        const modal = document.querySelector('[data-themed-dialog]')
        if (!modal || window.__g11Seen.has(modal) || !window.__g11Answers.length) return
        window.__g11Seen.add(modal)
        window.__g11Prompts.push(modal.textContent)
        const accept = window.__g11Answers.shift()
        window.requestAnimationFrame(() =>
          modal.querySelector(accept ? '[data-dialog-confirm]' : '[data-dialog-cancel]')?.click(),
        )
      }
      window.__g11Seen = new WeakSet()
      new window.MutationObserver(window.__g11AnswerDialog).observe(document, { childList: true, subtree: true })
      window.__g11Sockets = []
      window.WebSocket = class extends NativeSocket {
        constructor(...args) {
          super(...args)
          window.__g11Sockets.push(this)
        }
      }
    })
    if (options.guideSmoke) {
      step = '坐标覆盖局部专项（不替代完整UI验收）'
      await page.goto(options.base + '/?t=' + encodeURIComponent(options.token))
      await page.getByRole('button', { name: '运行界面演示', exact: true }).waitFor()
      await selectMap('验收甲地图')
      await waitMapDisplay(page, 'island')
      guideEvidence = await mapAids(page, options, { check, until, nav, selectMap, answer })
      return { ok: pageErrors.length === 0 && consoleErrors.length === 0, scope: 'guide-smoke-only',
        checks, guideEvidence, pageErrors, consoleErrors }
    }
    step = '首屏地图查询门控'
    startupEvidence = await mapStartup(page, options, {
      check,
      until,
      nav,
      fault: (active) => {
        startupFault = active
      },
    })
    step = '首屏完成后的既有UI流程'
    await page.reload()
    await page.getByRole('button', { name: '运行界面演示', exact: true }).waitFor()
    await page.waitForFunction(() => document.querySelectorAll('.leaflet-container').length === 1)
    await selectMap('验收甲地图')
    await until(
      async () => !(await page.getByRole('button', { name: '运行界面演示', exact: true }).isDisabled()),
      '替身启动门控未通过',
    )
    check(await page.getByRole('button', { name: '失败后继续', exact: true }).isDisabled(), '界面演示不允许失败后继续')
    await waitMapDisplay(page, 'island')
    await page.evaluate(() => {
      window.__g11Map = document.querySelector('.leaflet-container')
    })
    const health = await api('/api/health')
    check(health.simulate === true && health.readonly === options.readonly, '只读/可写隔离模式正确')
    const noToken = await page.request.post(options.base + '/api/config', { data: {} })
    const badHost = await page.request.get(options.base + '/api/health', { headers: { Host: 'evil.example' } })
    check(noToken.status() === 401 && badHost.status() === 403, '令牌与Host保护保持')

    step = '坐标参考与业务图例'
    guideEvidence = await mapAids(page, options, { check, until, nav, selectMap, answer })
    step = '发现证据结构化展示'
    await discoveryEvidence(page, options, { check, until, nav, selectMap, api })
    step = '高密度名称避让'
    nameEvidence = await nameLabels(page, options, { check, until, nav, selectMap, api })
    step = '页面图层与航点时间线打磨'
    polishEvidence = await workspacePolish(page, options, { check, until, nav, selectMap, api, answer })
    await page.evaluate(() => {
      window.__g11Map = document.querySelector('.leaflet-container')
    })

    step = '长航线工作台上下文'
    workbenchEvidence = await routeWorkbench(page, options, { check, until, nav, selectMap, api, answer })
    step = '数值事务与航线诊断'
    editingEvidence = await routeEditing(page, options, { check, until, nav, api, answer })
    step = '运行环境身份与隐私'
    environmentEvidence = await environmentFlows(page, options, { check, until, nav })
    step = '六页与81项schema的设置分组'
    const schema = await api('/api/config/schema')
    const schemaItems = schema.categories.flatMap((cat) => cat.items)
    const maskKey = '小地图图标遮挡掩膜'
    const scaleRetryKey = 'AA尺度定位备用'
    const smoothAltitudeKey = 'AA平滑升降'
    const smoothAltitudeItem = schemaItems.find((item) => item.key === smoothAltitudeKey)
    const failurePolicyKey = '航线失败处理'
    const failurePolicy = schemaItems.find((item) => item.key === failurePolicyKey)
    check(
      failurePolicy?.type === 'drop_down' && failurePolicy.options.join(',') === 'rejoin,teleport,defer' &&
        failurePolicy.options.every((value) => Boolean(failurePolicy.option_labels?.[value])) &&
        !schemaItems.some((item) => item.key === '航线失败时自动跳至下一航线'),
      '航线失败配置使用后端的下拉值和选项标签，不再发出旧布尔字段',
    )
    const modules = schema.experiments?.modules ?? []
    const smoothModule = modules.find((module) => module.id === 'smooth_altitude')
    check(
      schema.ready && schemaItems.length === 81 && new Set(schemaItems.map((item) => item.key)).size === 81 &&
        schemaItems.some((item) => item.key === scaleRetryKey) && !smoothAltitudeItem,
      '使用不含退役升降配置的真实81字段元数据',
    )
    check(modules.length === 11 && modules.filter((module) => module.mode === 'live').length === 7 &&
      modules.filter((module) => module.mode === 'shadow').length === 4 && !smoothModule,
      '11项AA模块不再包含全局升降',
    )
    const hiddenKeys = new Set([
      '冲刺加速', '冲刺时长(秒)', '冲刺冷却(秒)',
      '发现识别方式', '地图探索偏好', 'B转身点按时长倍率',
      '启用旧版方案C', 'A大角快速转向', 'A跟随宽容恢复', 'B大角两阶段转向', 'B预测偏航恢复',
      'AA报告发布', 'AA持键续期', 'AA转身控制', 'AA发现领取',
      'AA定位影子', 'AA图标掩膜影子', 'AA跳变隔离影子', 'AA蛋壳复核影子',
      'AA图标时序识别', 'AA固定站点绑定',
      '运行模式',
      '扫描方式',
      '输出坐标清单',
      '输出标注图',
      '画调试框',
      '_配准置信度阈值',
      '_配准重试时限(秒)',
      '_图标聚类距离(米)',
      '_最少观测次数',
      '_到点容差(米)',
      '_校准间隔站数',
      '_转向增益',
      '_转向死区(度)',
      '_转向校正间隔(秒)',
      '_单次转向限幅(像素)',
      '_单次运行时长上限(秒)',
      '_检测间隔(秒)',
      '地图',
      '校准策略',
      '巡航航线',
      '巡航控制方式',
      '镜头导航方案',
      '_起飞方式已确认',
    ])
    check(hiddenKeys.size === 44 && schemaItems.filter((item) => hiddenKeys.has(item.key)).length === 44,
      '44项设置外配置仍保留在API schema中')
    const settingsGroups = [
      {
        title: '飞行与动作',
        keys: [
          '起飞方式',
          '飞行速度(单位)',
          '停键点按S刹车',
          '刹车点按时长(秒)',
        ],
      },
      {
        title: '转向与过点',
        keys: [
          '镜头转向灵敏度(像素/度)',
          '镜头转向反向',
          '镜头灵敏度在线标定',
          '镜头单次转向上限(像素)',
          '终点允许小地图确认',
          '镜头弧线过点',
          'B实测航迹镜头纠正',
        ],
      },
      { title: '定位与恢复', keys: [maskKey] },
      {
        title: '速度与校准',
        keys: [
          '米↔单位换算',
          '速度采样间隔(秒)',
          '饱食度采样间隔(秒)',
          'TP落地朝向覆盖',
          '固定镜头标识',
        ],
      },
      { title: '安全与诊断', keys: ['截图后端', '游戏内巡航HUD', '急停热键', '_全图巡航时长上限(秒)', failurePolicyKey, '失败截图调试'] },
    ]
    const experimentalKeys = [
      '发现识别模型', '后台运行（实验）', '小地图可信分数', '小地图警戒分数',
      '小地图watch融合权重', '小地图低分连击上限', '盲推额度倍率', '小地图朝向算法',
      '镜头转向死区(度)', '大地图校准间隔(秒)', '_特殊巡航校准间隔秒',
      '_速度增益(实测)', '巡航测试按键时长(秒)', scaleRetryKey,
    ]
    const ordinaryKeys = settingsGroups.flatMap((group) => group.keys)
    const visibleKeys = [...ordinaryKeys, ...experimentalKeys]
    check(
      ordinaryKeys.length === 23 && visibleKeys.length === 37 && new Set(visibleKeys).size === visibleKeys.length &&
        schemaItems.filter((item) => !hiddenKeys.has(item.key)).every((item) => visibleKeys.includes(item.key)),
      '普通与实验设置分组无重复遗漏',
    )
    await nav('设置')
    let fields = 0
    for (const group of settingsGroups) {
      await page.getByRole('button', { name: group.title, exact: true }).click()
      await page.getByRole('heading', { name: group.title, level: 2, exact: true }).waitFor()
      if (group.title === '定位与恢复') {
        const mask = page.getByRole('switch', { name: maskKey, exact: true })
        await mask.waitFor()
        check(
          (await mask.count()) === 1 && await mask.isEnabled() && (await mask.getAttribute('aria-checked')) === 'false',
          '普通定位设置直接提供一个默认关闭的掩膜开关',
        )
      }
      const advanced = page.locator('summary').filter({ hasText: '高级参数' })
      if (await advanced.count()) {
        check(!(await advanced.evaluate((element) => element.parentElement.open)), '高级参数默认折叠：' + group.title)
        await advanced.click()
      }
      for (const key of group.keys) {
        const item = schemaItems.find((entry) => entry.key === key)
        assert(item, '缺少配置字段：' + key)
        const label = {
          '飞行速度(单位)': '飞行速度', '停键点按S刹车': '停止前进后刹车', '刹车点按时长(秒)': '刹车时长（秒）',
          '镜头转向灵敏度(像素/度)': '镜头转向灵敏度', '镜头转向反向': '镜头反向转向',
          '镜头灵敏度在线标定': '自动校准镜头灵敏度', '镜头单次转向上限(像素)': '单次转向上限',
          '终点允许小地图确认': '小地图确认终点', '镜头弧线过点': '平滑通过航点',
          'B实测航迹镜头纠正': '实测航迹镜头纠正', '米↔单位换算': '距离单位换算',
          '速度采样间隔(秒)': '速度采样间隔（秒）', '饱食度采样间隔(秒)': '饱食度采样间隔（秒）',
          'TP落地朝向覆盖': '传送落地朝向', '固定镜头标识': '定位缓存标识',
          '_全图巡航时长上限(秒)': '巡航时长上限（秒）', '失败截图调试': '保留失败截图',
        }[key] ?? item.label
        const title = page.getByText(label, { exact: true })
        await title.waitFor()
        check(
          await title.evaluate(
            (element) => !!element.parentElement.parentElement.querySelector('input,textarea,button[role]'),
          ),
          '参数控件：' + key,
        )
        fields++
      }
      for (const item of schemaItems.filter((entry) => hiddenKeys.has(entry.key)))
        check(
          (await page.locator('main fieldset').getByText(item.label, { exact: true }).count()) === 0,
          '设置页无重复入口：' + group.title + '/' + item.key,
        )
    }
    check(fields === 23, '23项普通设置均可访问')
    check((await page.getByRole('button', { name: '实验性选项', exact: true }).count()) === 0, '实验入口默认隐藏')
    await page.getByRole('button', { name: '关于与诊断', exact: true }).click()
    const version = page.getByRole('button', { name: /^版本 / })
    for (let click = 0; click < 7; click++) await version.click()
    await page.getByRole('button', { name: '实验性选项', exact: true }).click()
    await page.getByRole('heading', { name: '实验性选项', exact: true }).waitFor()
    const recognitionPicker = page.locator('[aria-label="发现识别方式"]')
    await recognitionPicker.waitFor()
    check((await recognitionPicker.count()) === 1 &&
      (await page.locator('[data-config-key="发现识别方式"] + [data-config-key="发现识别模型"]').count()) === 1,
    '发现识别方式仅有一个设置入口且与模型相邻')
    for (const key of experimentalKeys) {
      const label = {
        '镜头转向死区(度)': '转向容差（度）', '大地图校准间隔(秒)': '大地图复核间隔（秒）',
        '_特殊巡航校准间隔秒': '特殊巡航复核间隔（秒）', '_速度增益(实测)': '速度换算校正',
        '巡航测试按键时长(秒)': '校准动作时长（秒）',
      }[key] ?? schemaItems.find((item) => item.key === key).label
      if (key === '发现识别模型') await page.locator('[data-config-key="发现识别模型"]').waitFor()
      else await page.locator('section[aria-labelledby="settings-experimental"] > fieldset')
        .getByText(label, { exact: true }).waitFor()
    }
    await page.locator(`article[data-config-key="${scaleRetryKey}"]`).waitFor()
    check(true, '14项实验与兼容设置解锁后可访问')
    check((await page.locator('section[aria-labelledby="optimization-modules-title"] article[data-config-key]').count()) === 11 &&
      (await page.locator(`[data-config-key="${smoothAltitudeKey}"]`).count()) === 0 &&
      (await page.getByRole('switch', { name: '平滑升降', exact: true }).count()) === 0, '实验设置不再提供全局升降开关')
    await nav('巡航')
    await page.locator('[aria-label="导航选择"]').waitFor()
    check((await recognitionPicker.count()) === 0, '实验解锁后巡航仍不显示发现识别选择')
    await nav('设置')
    await page.getByRole('button', { name: '关于与诊断', exact: true }).click()
    await page.getByRole('button', { name: '关闭实验入口', exact: true }).click()
    check((await page.getByRole('button', { name: '实验性选项', exact: true }).count()) === 0, '实验入口可重新关闭')
    for (const name of ['发现', '航线', '记录', '外观', '巡航']) await nav(name)
    check((await page.getByRole('switch', { name: maskKey, exact: true }).count()) === 0, '巡航页没有掩膜开关')
    check(
      await page.evaluate(() => document.querySelector('.leaflet-container') === window.__g11Map),
      '六页切换保持同图地图实例',
    )

    step = '配置并发/失败恢复'
    let activeWrites = 0,
      maxWrites = 0,
      rejectNext = false
    const configHandler = async (route) => {
      if (route.request().method() !== 'POST') return route.continue()
      activeWrites++
      maxWrites = Math.max(maxWrites, activeWrites)
      try {
        await page.waitForTimeout(180)
        if (rejectNext) {
          rejectNext = false
          return await route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({ ok: false, error: 'G11配置失败' }),
          })
        }
        await route.fulfill({ response: await route.fetch() })
      } finally {
        activeWrites--
      }
    }
    await page.route('**/api/config', configHandler)
    await page.getByRole('checkbox', { name: /201 验收甲/ }).click()
    await until(async () => await page.getByRole('checkbox', { name: /201 验收甲/ }).isChecked(), '第一条选择未生效')
    await page.getByRole('checkbox', { name: /202 验收甲/ }).click()
    await until(async () => (await config('巡航航线')).length === 2 && activeWrites === 0, '连续选择未正确串行保存')
    check(maxWrites === 1, '延迟下配置写入最大并发为1')
    rejectNext = true
    await page.getByRole('checkbox', { name: /201 验收甲/ }).click()
    await page.getByRole('alert').filter({ hasText: 'G11配置失败' }).waitFor()
    await until(async () => await page.getByRole('checkbox', { name: /201 验收甲/ }).isChecked(), '失败后选择未回滚')
    check((await config('巡航航线')).length === 2, 'HTTP200业务失败未修改后端且UI回滚')
    await page.unroute('**/api/config', configHandler)
    await selectMap('验收乙地图')
    await until(async () => (await config('地图')) === '验收乙地图', '空闲地图未同步任务')
    await selectMap('验收甲地图')
    await until(async () => (await config('巡航航线')).length === 2, '切图后选择未恢复')
    check(true, '双图任务上下文与各图选线记忆正确')

    step = '草稿/取消/失败保存/重载'
    await nav('航线')
    await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await page.getByRole('button', { name: '复制', exact: true }).click()
    await page.getByText('草稿 · 未保存', { exact: true }).waitFor()
    await answer(false)
    await page.getByRole('navigation').getByRole('button', { name: '发现', exact: true }).click()
    await until(
      async () =>
        (await page.evaluate(() => window.__g11Answers.length === 0)) &&
        (await page.getByRole('alertdialog').count()) === 0,
      '取消离开尚未完成',
    )
    check(await page.getByRole('heading', { level: 1, name: '航线', exact: true }).isVisible(), '取消丢稿仍留在航线页')
    await answer(false)
    await page.getByRole('combobox', { name: '地图', exact: true }).click()
    await page.getByRole('option', { name: '验收乙地图', exact: true }).click()
    await until(
      async () =>
        (await page.evaluate(() => window.__g11Answers.length === 0)) &&
        (await page.getByRole('alertdialog').count()) === 0,
      '取消切图尚未完成',
    )
    check((await config('地图')) === '验收甲地图', '取消切图不改任务地图')
    const failedSave = async (route) =>
      route.request().method() === 'POST'
        ? route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({ ok: false, error: 'G11航线失败' }),
          })
        : route.continue()
    await page.route('**/api/maps/island/routes', failedSave)
    await page.getByRole('button', { name: '保存航线', exact: true }).click()
    await page.getByRole('alert').filter({ hasText: 'G11航线失败' }).waitFor()
    check((await routes()).length === 2, '航线失败不改库且草稿保留')
    await page.getByText('草稿 · 未保存', { exact: true }).waitFor()
    await page.unroute('**/api/maps/island/routes', failedSave)
    await page.getByRole('button', { name: '保存航线', exact: true }).click()
    if (options.readonly) {
      await page.getByText('演示模式：未写盘，草稿仍未保存。', { exact: true }).waitFor()
      check((await routes()).length === 2, '只读保存不增加航线')
      await answer(true)
      await nav('巡航')
    } else {
      // 合成航线的 TP 起点升降为 0（G49 起飞升降提醒）：保存成功但提示看红字，不阻止保存。
      await page.getByText('航线已保存，但起飞点升降未填写，见下方红字。', { exact: true }).waitFor()
      const stored = await routes()
      check(stored.length === 3, '显式保存只新增一条航线')
      savedRouteId = stored.find((route) => route.id !== '201' && route.id !== '202').id
    }
    await page.reload()
    await page.waitForFunction(() => document.querySelectorAll('.leaflet-container').length === 1)
    await nav('航线')
    check((await routes()).length === (options.readonly ? 2 : 3), '重载后航线与持久化边界正确')
    if (!options.readonly) {
      await page.getByRole('combobox', { name: '航线库', exact: true }).click()
      await page.getByRole('option', { name: /副本/ }).click()
      check(
        (await page.getByRole('combobox', { name: '航线库', exact: true }).innerText()).includes('副本'),
        '重载后可从UI选中新航线',
      )
    }

    step = '历史/运行/浏览切图隔离'
    await nav('记录')
    for (const run of [1, 0]) {
      const row = page.locator(`[data-run-id="g11-island-${run}"]`)
      await row.click()
      await until(async () => (await row.getAttribute('aria-pressed')) === 'true', '历史选择未更新')
      await until(
        async () =>
          (await page
            .getByRole('complementary')
            .getByText('验收甲地图报告' + run, { exact: true })
            .count()) === 1,
        '历史报告未更新',
      )
    }
    await nav('巡航')
    await page.getByRole('button', { name: '运行界面演示', exact: true }).waitFor()
    await page.getByRole('button', { name: '运行界面演示', exact: true }).click()
    await page.getByRole('button', { name: '全局停止', exact: true }).waitFor()
    await page.locator('[data-runtime-status]').waitFor()
    check(await page.getByRole('alertdialog').count() === 0, '巡航演示不弹探索度对话框')
    check(
      await page.getByRole('status', { name: '界面演示运行中（未连接游戏）', exact: true }).isVisible(),
      '导航状态灯明确演示而非真实巡航',
    )
    await page.evaluate(() => {
      window.__g18Status = document.querySelector('[data-runtime-status]')
      window.__g18Map = document.querySelector('.leaflet-container')
    })
    await page.waitForTimeout(1800)
    const stableDemo = await page.evaluate(() => ({
      status: window.__g18Status === document.querySelector('[data-runtime-status]'),
      map: window.__g18Map === document.querySelector('.leaflet-container'),
      text: document.querySelector('[data-runtime-status]').textContent,
    }))
    check(stableDemo.status && stableDemo.map, '演示计时更新不重挂状态面板或地图')
    check(
      stableDemo.text.includes('界面演示') && !/当前区域|命中目标|识别耗时|帧率/.test(stableDemo.text),
      '演示遥测不展示虚构地名命中或性能',
    )
    const demoSnapshot = (await api('/api/snapshot')).snapshot
    check(
      Object.keys(demoSnapshot.info).every((key) => ['运行模式', '演示说明'].includes(key)),
      'Mock接口只返回演示说明不编造游戏业务结果',
    )
    await page.screenshot({ path: options.media + '-runtime-demo.png' })
    await page.evaluate(() => {
      delete window.__g18Status
      delete window.__g18Map
    })
    await nav('航线')
    await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await page.getByRole('button', { name: '恢复出厂', exact: true }).click()
    const restoreDialog = page.getByRole('alertdialog')
    await restoreDialog.getByRole('button', { name: '取消', exact: true }).focus()
    await page.evaluate(() => new Promise((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(resolve))))
    await page.keyboard.press('Escape')
    await restoreDialog.waitFor({ state: 'hidden' })
    check((await api('/api/snapshot')).snapshot.running, '弹窗Esc只取消确认不穿透停止任务')
    await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await page.getByRole('dialog', { name: '航线管理', exact: true }).waitFor({ state: 'hidden' })
    await nav('设置')
    await page.getByRole('button', { name: '关于与诊断', exact: true }).click()
    await page.getByRole('heading', { name: '关于与诊断', exact: true }).waitFor()
    await page.locator('[data-environment-diagnostics] > summary').click()
    await until(
      async () => await page.getByRole('button', { name: '重新核对', exact: true }).isEnabled(),
      '运行中环境读取未完成',
    )
    check(
      await page.locator('[data-environment-page]').evaluate((element) => !element.closest('fieldset[disabled]')),
      '任务运行中环境诊断不受配置写锁禁用',
    )
    await page.getByRole('button', { name: '飞行与动作', exact: true }).click()
    check(
      (await page.locator('fieldset').count()) > 0 &&
        (await page.locator('fieldset:not([disabled])').count()) === 0 &&
        (await page.getByRole('spinbutton', { name: '飞行速度', exact: true }).isDisabled()),
      '运行中设置控件锁定',
    )
    check((await api('/api/config', { key: '飞行速度(单位)', value: 99 })).ok === false, '运行中API同样拒绝配置写入')
    await nav('记录')
    await page.locator('[data-run-id="g11-island-0"]').click()
    await page.waitForTimeout(300)
    const key = '/api/maps/island/viewer?run=g11-island-0'
    const historicalReads = reads.get(key) ?? 0
    await page.waitForTimeout(2500)
    check((reads.get(key) ?? 0) === historicalReads, '运行中指定历史不进入实时轮询')
    await selectMap('验收乙地图')
    check((await config('地图')) === '验收甲地图', '运行中切图只浏览，不改执行上下文')
    await selectMap('验收甲地图')
    await nav('巡航')
    await page.getByRole('button', { name: '暂停', exact: true }).click()
    await page.getByRole('button', { name: '继续', exact: true }).waitFor()
    await nav('记录')
    await page.keyboard.press('Escape')
    await until(async () => !(await api('/api/snapshot')).snapshot.enabled, '跨页Esc未停止替身')
    check(true, '暂停与跨页全局停止闭环')

    step = '断线重连保留草稿'
    await nav('航线')
    await page.getByRole('button', { name: '航线更多操作', exact: true }).click()
    await page.getByRole('button', { name: '复制', exact: true }).click()
    await page.getByText('草稿 · 未保存', { exact: true }).waitFor()
    offlinePhase = true
    await page.context().setOffline(true)
    await page.evaluate(() => window.__g11Sockets.at(-1).close())
    await page.getByRole('status', { name: '未连接后端', exact: true }).waitFor()
    await page.waitForTimeout(450)
    check(await page.getByText('草稿 · 未保存', { exact: true }).isVisible(), '断线不清草稿')
    await page.context().setOffline(false)
    await until(
      async () => !(await page.getByRole('status', { name: '未连接后端', exact: true }).count()),
      'WebSocket未自动重连',
    )
    offlinePhase = false
    check(await page.getByText('草稿 · 未保存', { exact: true }).isVisible(), '重连刷新不覆盖草稿')
    await answer(true)
    await nav('发现')

    step = '北京时间04:00发现周期'
    const metric = page.getByText('本周期有效发现', { exact: true }).locator('..')
    await until(async () => (await metric.innerText()).trim().startsWith('1'), '合成发现未通过坐标/周期门控')
    const marker = page.locator('.map-discovery:not(.map-egg)').first()
    await marker.waitFor()
    check(await marker.evaluate((element) => !!element.style.boxShadow), '04:00前发现使用本周期地图高亮')
    await page.screenshot({ path: options.media + '-before-cycle.png' })
    const cycleRecords = (await api('/api/maps/island/sightings')).data.sightings
    await page.clock.setFixedTime(new Date(options.after))
    await until(async () => (await metric.innerText()).trim().startsWith('0'), '04:00后相同数据未自动退出本周期', 12500)
    check(await marker.evaluate((element) => !element.style.boxShadow), '04:00后地图高亮同步过期')
    await page.screenshot({ path: options.media + '-after-cycle.png' })
    check(
      JSON.stringify((await api('/api/maps/island/sightings')).data.sightings) === JSON.stringify(cycleRecords) &&
        (await page.locator('button[data-discovery-key]').count()) > 0,
      '过期发现保留为历史，不删除证据',
    )
    check(explorationRequests.length === 0, `UI 流程没有探索度请求：${explorationRequests.join(', ')}`)
    check(pageErrors.length === 0 && consoleErrors.length === 0, '没有未预期页面/控制台错误')
    await page.setViewportSize({ width: 1100, height: 700 })
    await page.screenshot({ path: options.media + '-minimum-window.png' })
    return {
      ok: true,
      checks,
      pageErrors,
      consoleErrors,
      expectedOfflineErrors,
      expectedStartupErrors,
      startupEvidence,
      savedRouteId,
      guideEvidence,
      nameEvidence,
      polishEvidence,
      workbenchEvidence,
      editingEvidence,
      environmentEvidence,
    }
  } catch (error) {
    await page.context().setOffline(false)
    return {
      ok: false,
      step,
      reason: error.message,
      checks,
      pageErrors,
      consoleErrors,
      expectedOfflineErrors,
      expectedStartupErrors,
      startupEvidence,
      savedRouteId,
      guideEvidence,
      nameEvidence,
      polishEvidence,
      workbenchEvidence,
      editingEvidence,
      environmentEvidence,
    }
  } finally {
    await page.request.dispose()
  }
}
