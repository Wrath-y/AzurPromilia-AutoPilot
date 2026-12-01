/* global window, document */
/** 成员、分类、门控与来源的真实页面回归；只浏览合成证据，不修改原记录。 */
export default async function discoveryEvidence(page, options, { check, until, nav, selectMap, api }) {
  const region = page.getByRole('region', { name: '结构化发现证据', exact: true })
  const field = (scope, name) => scope.getByText(name, { exact: true }).locator('..').locator('dd')
  const before = (await api('/api/maps/island/sightings')).data
  const eggs = (await api('/api/maps/island/eggs')).data
  const forest = (await api('/api/maps/forest/sightings')).data
  const forestEggs = (await api('/api/maps/forest/eggs')).data
  const recordFor = (records, id) => {
    const matches = records.filter((record) => record.id === id)
    check(matches.length === 1, `合成证据记录唯一且存在：${id}`)
    return matches[0]
  }
  const groupFor = (data, record) => {
    const matches = data.groups.filter((group) => group.members.some((member) => member.ref === record.ref))
    check(matches.length === 1, `合成证据成员归属唯一发现组：${record.id}`)
    return matches[0]
  }
  const openGroup = async (kind, group) => {
    const key = `${kind}:${group.group_id ?? group.ref}`
    // 未定位感知批次不显示代表ID，按组件的稳定选择键查找。
    const button = page.locator(`button[data-discovery-key=${JSON.stringify(key)}]`)
    await button.waitFor()
    if ((await button.getAttribute('aria-pressed')) !== 'true') await button.click()
    await region.waitFor()
    check((await button.getAttribute('aria-pressed')) === 'true', '证据选择与地图发现组引用一致')
  }
  const choose = async (record) => {
    await region.getByRole('combobox', { name: '观测成员', exact: true }).click()
    await page
      .getByRole('option')
      .filter({ hasText: ` · ${record.id}` })
      .click()
    await until(async () => (await region.getAttribute('data-evidence-ref')) === record.ref, '成员证据未切换')
    await page.getByRole('listbox').waitFor({ state: 'hidden' })
    // 等待Select归还焦点，避免随后的工具或切页被归还焦点打断。
    await page.evaluate(
      () => new Promise((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(resolve))),
    )
    check((await field(region, '记录ID').innerText()) === record.id, '成员引用与当前证据记录一致')
  }
  const openRecord = async (kind, data, record) => {
    await openGroup(kind, groupFor(data, record))
    await choose(record)
  }
  const expand = async (label) => {
    // 只取该summary的直接父details，避免嵌套折叠区匹配到多个祖先。
    const summary = region.getByText(label, { exact: true })
    const section = summary.locator('..')
    if ((await section.getAttribute('open')) === null) await summary.click()
    return section
  }
  const unlocated = async (message) => {
    check(
      (await field(region, '世界 X/Y').innerText()) === '仅感知 · 未定位' &&
        (await region.getByRole('button', { name: '定位此成员', exact: true }).isDisabled()) &&
        (await region.getByRole('button', { name: '复制坐标', exact: true }).isDisabled()),
      message,
    )
  }
  const location = (source) => `${source.file}${source.json_pointer ? '#' + source.json_pointer : ''}`
  const copy = async (button, expected, message) => {
    await page.evaluate(() => {
      window.__g13Clipboard = null
    })
    await region.getByRole('button', { name: button, exact: true }).click()
    await until(async () => (await page.evaluate(() => window.__g13Clipboard)) !== null, '复制证据未完成')
    const value = await page.evaluate(() => window.__g13Clipboard)
    check(value === expected, message)
  }
  const peer = recordFor(before.sightings, 'g13-peer')
  const group = groupFor(before, peer)
  await page.evaluate(() => {
    window.__g13Clipboard = null
    window.__g13WriteText = navigator.clipboard.writeText
    navigator.clipboard.writeText = async (value) => {
      window.__g13Clipboard = value
    }
  })
  try {
    await nav('发现')
    await openRecord('sightings', before, peer)
    check((await field(region, '世界 X/Y').innerText()) === '31.0, 20.0', '同组成员使用自己的锚点而非原始估计')
    check((await field(region, '定位置信度').innerText()) === '0', '零置信度保留且不冒充分类分数')
    check(
      !(await region.getByRole('button', { name: '定位此成员', exact: true }).isDisabled()) &&
        !(await region.getByRole('button', { name: '复制坐标', exact: true }).isDisabled()),
      '有效历史锚点仍允许成员定位与复制',
    )
    await region.getByRole('button', { name: '定位此成员', exact: true }).click()
    await copy('复制坐标', '31.0, 20.0', '复制坐标使用当前成员锚点')
    await copy('复制成员证据', JSON.stringify(peer, null, 2), '复制成员证据不误取其他成员')
    const memberRecords = group.members.map((member) => before.sightings.find((record) => record.ref === member.ref))
    await copy(
      '复制详情',
      JSON.stringify({ group, members: memberRecords }, null, 2),
      '复制详情保留整组与各成员独立证据',
    )

    await expand('识别与定位详情')
    check(
      (await field(region, '当前分类').innerText()) === '特殊奇波' &&
        (await field(region, '采用来源').innerText()) === '原始记录' &&
        (await field(region, '修正是否采用').innerText()) === '未采用：unknown不覆盖原记录',
      'unknown分类修正没有覆盖原记录',
    )
    const peerBasis = await expand('记录的分类修正依据')
    check(
      (await field(peerBasis, '记录分数').innerText()) === '0' &&
        (await peerBasis.getByText('记录阈值', { exact: true }).count()) === 0,
      '分类零分保留且不推断未记录的阈值',
    )
    const latest = await expand('最新观测门控')
    const adopted = await expand('采用坐标的自动门控')
    check(
      (await field(latest, '服务端结论').innerText()) === '未通过' &&
        (await field(latest, '原因').innerText()) === '超出可信半径' &&
        (await field(adopted, '服务端结论').innerText()) === '通过',
      '最新观测与所用坐标门控分别展示',
    )
    await expand('分类来源文件与位置')
    check(
      (await field(region, '分类来源位置').innerText()) === location(peer.classification_provenance) &&
        (await field(region, '修正记录位置').innerText()) === '/records/g13-peer',
      '未采用的分类修正与实际采用的原记录来源分别保留',
    )
    await copy('复制分类来源位置', location(peer.classification_provenance), '复制分类来源指向实际采用的成员分类')
    await expand('来源与运行记录')
    check((await field(region, 'JSON位置').innerText()) === '/sightings/1', '当前成员展示自己的原始JSON位置')
    await copy('复制来源位置', location(peer.source_provenance), '复制原始来源指向当前成员记录')
    await region.getByRole('button', { name: '查看会话记录', exact: true }).click()
    await page.getByRole('heading', { name: '记录', level: 1, exact: true }).waitFor()
    const report = page.locator(`button[data-run-id=${JSON.stringify(peer.run_id)}]`)
    await until(async () => {
      const errors = await page.getByRole('alert').allTextContents()
      if (errors.length) throw new Error(`成员会话报告加载失败：${errors.join('；')}`)
      return (await report.count()) === 1 && (await report.getAttribute('aria-pressed')) === 'true'
    }, '成员会话报告未选中')
    check((await report.getAttribute('aria-pressed')) === 'true', '查看会话记录跳到该成员所属报告')

    await nav('发现')
    await openGroup('sightings', group)
    const original = recordFor(before.sightings, 'g11-special')
    await choose(original)
    await expand('识别与定位详情')
    await expand('分类来源文件与位置')
    await expand('来源与运行记录')
    check(
      (await field(region, '世界 X/Y').innerText()) === '30.0, 20.0' &&
        (await field(region, 'JSON位置').innerText()) === '/sightings/0' &&
        (await field(region, '分类来源位置').innerText()) === location(original.classification_provenance),
      '选择其他成员更新坐标与来源',
    )
    await copy('复制成员证据', JSON.stringify(original, null, 2), '切换成员后复制不残留上一成员证据')
    await choose(peer)
    check((await field(region, '世界 X/Y').innerText()) === '31.0, 20.0', '成员往返切换恢复各自独立锚点')

    const outside = recordFor(before.sightings, 'g13-outside')
    await openRecord('sightings', before, outside)
    await unlocated('未定位成员禁止借用原始或组代表坐标')
    await expand('识别与定位详情')
    check((await field(region, '拒绝原因').innerText()) === '超出可信半径', '未定位成员保留服务端拒绝原因')
    await copy('复制成员证据', JSON.stringify(outside, null, 2), '未定位成员仍可复制原始候选作为证据')
    const orphan = recordFor(before.sightings, 'g13-no-report')
    await openRecord('sightings', before, orphan)
    await expand('来源与运行记录')
    check(
      (await field(region, '会话ID').innerText()) === orphan.run_id &&
        (await region.getByRole('button', { name: '查看会话记录', exact: true }).isDisabled()),
      '缺报告证据不跳到最新或其他地图会话',
    )

    const exclusion = page.getByText('统计口径与排除记录', { exact: true })
    if ((await exclusion.locator('..').getAttribute('open')) === null) await exclusion.click()
    const puzzle = recordFor(before.sightings, 'g13-puzzle')
    await page.getByRole('button', { name: '查看排除证据 · g13-puzzle', exact: true }).click()
    await choose(puzzle)
    await expand('识别与定位详情')
    check(
      (await field(region, '当前分类').innerText()) === '谜题' &&
        (await field(region, '采用来源').innerText()) === '分类修正文件' &&
        (await field(region, '修正是否采用').innerText()) === '已采用' &&
        (await region.getByRole('button', { name: '标记误报 / 隐藏', exact: true }).count()) === 0,
      '发现排除记录可追溯已采用分类修正',
    )
    const puzzleBasis = await expand('记录的分类修正依据')
    check(
      (await field(puzzleBasis, '记录阈值').innerText()) === '0.8' &&
        (await field(puzzleBasis, '原字段：constructor').innerText()) === '合成未知字段' &&
        (await region.locator('b').count()) === 0 &&
        (await field(puzzleBasis, '记录说明').innerText()).includes('<b>仅文本</b>'),
      '只展示已有分类阈值且来源内容作为纯文本',
    )
    await expand('分类来源文件与位置')
    check(
      (await field(region, '分类来源位置').innerText()) === location(puzzle.classification_provenance),
      '已采用分类修正展示修正文件与准确JSON位置',
    )
    await copy('复制分类来源位置', location(puzzle.classification_provenance), '排除记录可复制已采用分类修正来源')
    await region.getByText('分类依据', { exact: true }).scrollIntoViewIfNeeded()
    await page.screenshot({ path: options.media + '-evidence-classification.png' })
    const background = recordFor(eggs.records, 'g13-egg-background')
    await page.getByRole('button', { name: '查看排除证据 · g13-egg-background', exact: true }).click()
    await choose(background)
    await expand('识别与定位详情')
    await expand('来源与运行记录')
    check(
      (await field(region, '当前分类').innerText()) === '背景' &&
        (await field(region, 'JSON位置').innerText()) === '/eggs/1',
      '蛋排除记录使用自己的原始来源',
    )

    const reclassified = recordFor(eggs.records, 'g13-reclassified')
    await openRecord('eggs', eggs, reclassified)
    await expand('识别与定位详情')
    await expand('来源与运行记录')
    check(
      (await field(region, '当前分类').innerText()) === '奇波蛋' &&
        (await field(region, 'JSON位置').innerText()) === '/sightings/4' &&
        (await field(region, '记录引用').innerText()) === reclassified.ref &&
        (await field(region, '拒绝原因').innerText()) === '玩家位姿未经验证',
      '重分类蛋保留发现原引用且使用蛋档案证据',
    )
    await unlocated('重分类蛋遵循蛋坐标门控不借用原发现坐标')
    await copy('复制成员证据', JSON.stringify(reclassified, null, 2), '重分类蛋复制蛋档案投影而非同引用发现副本')
    const nativeEgg = recordFor(eggs.records, 'g11-special')
    await choose(nativeEgg)
    check((await field(region, 'JSON位置').innerText()) === '/eggs/0', '蛋批次切换到原生蛋后来源不串用重分类发现')
    await choose(reclassified)
    check((await field(region, 'JSON位置').innerText()) === '/sightings/4', '蛋批次往返切换恢复重分类成员来源')

    await selectMap('验收乙地图')
    const manual = recordFor(forest.sightings, 'g13-manual')
    await openRecord('sightings', forest, manual)
    check(
      (await field(region, '世界 X/Y').innerText()) === '90.0, 45.0' &&
        (await field(region, '坐标状态').innerText()).includes('不代表通过自动投影门控'),
      '人工确认坐标不伪称自动门控通过',
    )
    await expand('识别与定位详情')
    check(
      (await field(region, '身份/指纹校验').innerText()) === '记录绑定通过' &&
        (await field(region, '原自动候选').innerText()) === '80.0, 45.0（仅诊断，不替代当前坐标）',
      '人工修正展示记录绑定及原自动候选',
    )
    const manualGate = await expand('采用坐标的自动门控')
    check(
      (await manualGate.getByText('未提供此门控结果，不推断为通过。', { exact: true }).isVisible()) &&
        (await manualGate.getByText('当前坐标来自人工确认，没有伪造自动门控通过。', { exact: true }).isVisible()),
      '人工确认缺少自动门控时明确不推断通过',
    )
    await copy('复制坐标', '90.0, 45.0', '人工确认成员复制采用坐标而非原自动候选')
    await region.getByText('人工修正与记录绑定', { exact: true }).scrollIntoViewIfNeeded()
    await page.screenshot({ path: options.media + '-evidence-review.png' })
    const rejected = recordFor(forest.sightings, 'g13-rejected')
    await openRecord('sightings', forest, rejected)
    await expand('识别与定位详情')
    check(
      (await field(region, '身份/指纹校验').innerText()).startsWith('未通过') &&
        (await field(region, '原自动候选').innerText()) === '110.0, 65.0（仅诊断，不替代当前坐标）' &&
        (await region.getByRole('button', { name: '定位此成员', exact: true }).isDisabled()),
      '指纹失配锚点不恢复自动或人工坐标',
    )
    await unlocated('指纹失配成员同时禁止复制候选或伪造锚点为坐标')
    await selectMap('验收甲地图')
    await openRecord('sightings', before, peer)
    await expand('来源与运行记录')
    check(
      (await field(region, '会话ID').innerText()) === peer.run_id &&
        (await field(region, '记录引用').innerText()) === peer.ref,
      '切图后成员选择不串用上一地图证据',
    )
    if (options.readonly) {
      await nav('外观')
      await page.getByRole('radio', { name: '浅色', exact: true }).click()
      await page.waitForFunction(() => !document.documentElement.classList.contains('dark'))
      await nav('发现')
      await openRecord('sightings', before, peer)
      await region.getByText('成员定位', { exact: true }).scrollIntoViewIfNeeded()
      await page.screenshot({ path: options.media + '-evidence-light.png' })
      await nav('外观')
      await page.getByRole('radio', { name: '深色', exact: true }).click()
      await page.waitForFunction(() => document.documentElement.classList.contains('dark'))
    }
    const after = (await api('/api/maps/island/sightings')).data
    const afterEggs = (await api('/api/maps/island/eggs')).data
    const afterForest = (await api('/api/maps/forest/sightings')).data
    const afterForestEggs = (await api('/api/maps/forest/eggs')).data
    check(
      JSON.stringify([before, eggs, forest, forestEggs]) ===
        JSON.stringify([after, afterEggs, afterForest, afterForestEggs]),
      '查看复制与跳转没有改变发现证据或统计',
    )
    await nav('巡航')
  } finally {
    await page.evaluate(() => {
      navigator.clipboard.writeText = window.__g13WriteText
      delete window.__g13WriteText
      delete window.__g13Clipboard
    })
  }
}
