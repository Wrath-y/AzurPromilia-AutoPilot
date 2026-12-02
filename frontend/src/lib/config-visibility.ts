import type { ConfigItem, ConfigSchema } from './types'

// 只过滤设置页的展示；后端 schema、默认值与已有配置继续保留兼容。
const hiddenConfigKeys = new Set([
  '冲刺加速', '冲刺时长(秒)', '冲刺冷却(秒)',
  '运行模式',
  '扫描方式',
  '航线失败时自动跳至下一航线', // 旧后端兼容字段，不提供编辑入口。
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
  '发现识别方式',
  '地图探索偏好',
  'B转身点按时长倍率',
  '启用旧版方案C',
  'A大角快速转向',
  'A跟随宽容恢复',
  'B大角两阶段转向',
  'B预测偏航恢复',
  // 模块卡单独展示；完整 categories 仍保留这些选择，供写队列与启动 token 使用。
  'AA报告发布',
  'AA持键续期',
  'AA转身控制',
  'AA发现领取',
  'AA定位影子',
  'AA图标掩膜影子',
  'AA跳变隔离影子',
  'AA蛋壳复核影子',
  'AA图标时序识别',
  'AA固定站点绑定',
  'AA平滑升降',
  // 首次真实起飞弹窗写入的确认标记，不进设置页。
  '_起飞方式已确认',
])

/** 设置页独立的信息架构，不沿用后端兼容分类，也不按当前转向模式删减参数。 */
export const settingsGroups = [
  {
    key: 'flight',
    title: '飞行与动作',
    desc: '调整起飞、采集录制替代键与刹车动作。',
    keys: [
      '起飞方式',
      'F替代键',
      '飞行速度(单位)',
      '地面速度(单位)',
      '停键点按S刹车',
      '刹车点按时长(秒)',
    ],
  },
  {
    key: 'camera',
    title: '转向与过点',
    desc: '调整镜头转向手感、航点衔接与终点确认。',
    keys: [
      '镜头转向灵敏度(像素/度)',
      '镜头转向反向',
      '终点允许小地图确认',
      '镜头弧线过点',
      '镜头灵敏度在线标定',
      '镜头转向死区(度)',
      '镜头单次转向上限(像素)',
    ],
  },
  {
    key: 'localization',
    title: '定位与恢复',
    desc: '调整小地图识别与大地图复核条件。',
    keys: [
      '小地图图标遮挡掩膜',
      '大地图校准间隔(秒)',
    ],
  },
  {
    key: 'quick_scan',
    title: '快速扫描',
    desc: '配置纯水平巡航时的自动切人刷新参数，扩大探测覆盖宽度。',
    keys: ['快速扫描刷新', '快速扫描间隔(秒)', '快速扫描角色键'],
  },
  {
    key: 'safety',
    title: '安全与诊断',
    desc: '设置截图方式、急停热键、巡航保护与调试图开关。',
    keys: ['截图后端', '游戏内巡航HUD', '急停热键', '_全图巡航时长上限(秒)', '航线失败处理', '失败截图调试', '诊断模式', '超级诊断模式'],
  },
] as const

const advancedConfigKeys = new Set([
  '飞行速度(单位)',
  '地面速度(单位)',
  '刹车点按时长(秒)',
  '镜头灵敏度在线标定',
  '镜头转向死区(度)',
  '镜头单次转向上限(像素)',
  '大地图校准间隔(秒)',
])

export const isConfigVisible = (key: string) => !hiddenConfigKeys.has(key)
export const isAdvancedConfig = (key: string) => advancedConfigKeys.has(key)
const experimentalConfigKeys = new Set([
  '发现识别模型', '后台运行（实验）', '直线冲刺加速（实验）',
  '陆行镜头灵敏度自校准', 'B实测航迹镜头纠正',
  '小地图可信分数', '小地图警戒分数', '小地图watch融合权重', '小地图低分连击上限',
  '盲推额度倍率', '小地图朝向算法', '_特殊巡航校准间隔秒',
  '米↔单位换算', '_速度增益(实测)', '速度采样间隔(秒)', '饱食度采样间隔(秒)',
  'TP落地朝向覆盖', '固定镜头标识', '巡航测试按键时长(秒)',
])
export const isExperimentalConfig = (key: string) => experimentalConfigKeys.has(key)

/** 只描述配置分支，不从参数值、模块评分或历史报告猜测本轮运行结果。 */
export function configApplicability(item: ConfigItem) {
  return item.applicability
}

export const applicabilityLabels = {
  applicable: '当前配置适用',
  inapplicable: '当前配置不适用',
  compatibility: '兼容保留',
  unknown: '适用范围待核对',
} as const

// 普通页仅使用经核对的短文案，不透传后端开发说明；未知参数统一收进实验区。
const productCopy: Record<string, [string, string]> = {
  '起飞方式': ['起飞方式', '连续跳跃（2次短按空格+1次0.5秒长按空格，默认）或长按跳跃（长按空格）。'],
  'F替代键': ['F替代键', '录制采集路线时替代 F 键的触发按键（默认 i）。按 F 或此键都会录为按 F 采集动作，方便不消耗采集物反复测试。'],
  '陆行镜头灵敏度自校准': ['陆行镜头灵敏度自校准', '实验项（默认关闭）：开启后陆行边走边转时根据小地图箭头实际转角在线微调镜头像素/度灵敏度。'],
  '直线冲刺加速（实验）': ['直线 Shift 冲刺（实验）', '实验项（默认关闭，不保证稳定）：纯水平安全直线路段（无需升降、已对准且距下一航点≥55m）按 6 秒冷却自动点按 Shift 冲刺，独立异步触发不卡 1/2/3 切人。'],
  '飞行速度(单位)': ['飞行速度', '设置巡航使用的参考速度，下一轮生效。'],
  '地面速度(单位)': ['地面参考速度', '手飞录制和回放的地面水平速度。0 表示未知，不使用飞行速度代替。'],
  '停键点按S刹车': ['停止前进后刹车', '松开前进键后短按后退，帮助减速。'],
  '刹车点按时长(秒)': ['刹车时长（秒）', '设置后退键的短按时间。'],
  '镜头转向灵敏度(像素/度)': ['镜头转向灵敏度', '设置镜头转向幅度与角度的换算。'],
  '镜头转向反向': ['镜头反向转向', '镜头实际方向相反时启用。'],
  '镜头灵敏度在线标定': ['自动校准镜头灵敏度', '运行时根据有效观测校准转向灵敏度。'],
  '镜头转向死区(度)': ['转向容差（度）', '方向误差在此范围内时不调整镜头。'],
  '镜头单次转向上限(像素)': ['单次转向上限', '限制一次镜头转向的幅度。'],
  '终点允许小地图确认': ['小地图确认终点', '允许用通过检查的小地图定位确认终点。'],
  '镜头弧线过点': ['平滑通过航点', '调整相邻航段的镜头衔接。'],
  'B实测航迹镜头纠正': ['实测航迹镜头纠正', '根据稳定的实际航迹纠正镜头偏差。'],
  '小地图图标遮挡掩膜': ['小地图图标遮挡掩膜', '按当前巡航地图保存，默认关闭。开启后会在小地图定位时过滤高亮图标，但可能误遮水域地形。不影响奇波蛋识别。'],
  '大地图校准间隔(秒)': ['大地图复核间隔（秒）', '设置需要复核时的大地图检查间隔。'],
  '_特殊巡航校准间隔秒': ['特殊巡航复核间隔（秒）', '设置特殊巡航的位置复核间隔。'],
  '米↔单位换算': ['距离单位换算', '设置地图单位与米的换算关系。'],
  '_速度增益(实测)': ['速度换算校正', '调整实测速度的换算比例。'],
  '速度采样间隔(秒)': ['速度采样间隔（秒）', '设置速度读数的采样间隔。'],
  '饱食度采样间隔(秒)': ['饱食度采样间隔（秒）', '设置饱食度读数的采样间隔。'],
  'TP落地朝向覆盖': ['传送落地朝向', '管理已保存的传送点朝向校准数据。'],
  '固定镜头标识': ['定位缓存标识', '用于区分已有定位校准缓存。'],
  '巡航测试按键时长(秒)': ['校准动作时长（秒）', '设置校准动作的持续时间。'],
  '截图后端': ['截图后端', '选择前台截图方式，停止巡航后修改。'],
  '游戏内巡航HUD': ['游戏内巡航HUD', '在游戏上方显示巡航进度与状态。'],
  '急停热键': ['急停热键', '设置立即停止任务的快捷键。'],
  '_全图巡航时长上限(秒)': ['巡航时长上限（秒）', '达到上限后结束本轮巡航。'],
  '航线失败处理': ['航线失败处理', '仅在引擎确认可安全恢复时提供“失败后继续”。近场接回尚未启用，手动恢复时改用起点传送（TP）。'],
  '失败截图调试': ['保留失败截图', '发生失败时保留截图，便于核查。'],
  '诊断模式': ['诊断模式', '开启后保存起飞、升降、重锚、小地图 ROI 和候选过程调试图；默认关闭以节省磁盘空间。'],
  '超级诊断模式': ['超级诊断模式', '开启后通过 WGC 在 TP 结束、起飞前后、航点到达、边飞边调起止、原地升降起止及异常瞬间留存关键帧截图，用于 Z 轴校准与箭头 CNN 采样。'],
  '快速扫描刷新': ['快速扫描刷新（v77）', '纯水平巡航期间按间隔轮切角色（1/2/3）重置 15s 扫描 CD，将有效走廊半宽拉宽至 75~80m；升降期间自动挂起，不打断边飞边调。'],
  '快速扫描间隔(秒)': ['快速扫描间隔（秒）', '轮切角色刷新扫描的间隔（默认 4.5s，最低 1.8s，避开 1.5s 切人 CD 并为黄色光圈留足散开识别窗口）。'],
  '快速扫描角色键': ['快速扫描角色键', '轮切的角色按键列表（默认 1,2，可填 1,2,3）。'],
}
const experimentalCopy: Record<string, string> = {
  '冲刺加速': '历史兼容参数，当前导航不执行冲刺。',
  '冲刺时长(秒)': '历史兼容参数，当前导航不执行冲刺。',
  '冲刺冷却(秒)': '历史兼容参数，当前导航不执行冲刺。',
  '后台运行（实验）': '仅实验基准导航的 WASD 模式支持，效果待验证。',
  '小地图可信分数': '仅兼容旧定位链，不是推荐导航的定位阈值。',
  '小地图警戒分数': '仅兼容旧定位链，不是推荐导航的定位阈值。',
  '小地图watch融合权重': '仅调整旧定位链的观测融合，推荐导航不使用此权重。',
  '小地图低分连击上限': '仅用于旧定位链的低分处理。',
  '盲推额度倍率': '仅用于兼容链的位置推算。',
  '小地图朝向算法': '用于镜头模式传送落地的朝向先验；巡航中的箭头识别使用独立实现。',
}
function presentConfigItem(item: ConfigItem): ConfigItem {
  const copy = productCopy[item.key]
  return copy ? { ...item, label: copy[0], desc: copy[1] }
    : { ...item, desc: experimentalCopy[item.key] ?? '开发参数，通常保持默认；停止巡航后调整。' }
}

export interface SettingsCategory {
  key: string
  title: string
  desc: string
  items: ConfigItem[]
}

/** 新建展示容器，仅缓存标识复制显示名；配置值与查询缓存中的 schema 均保持原样。 */
export function visibleConfigCategories(
  categories: ConfigSchema['categories'],
  experiments?: ConfigSchema['experiments'],
  experimentalUnlocked = false,
): SettingsCategory[] {
  const items = new Map<string, ConfigItem>()
  for (const category of categories ?? []) {
    for (const item of category.items) {
      const applicability = configApplicability(item)
      if (isConfigVisible(item.key) && !items.has(item.key)) {
        // 已确认不适用的参数不占普通设置；实验页保留入口和消费者说明。
        const presented = presentConfigItem(item)
        items.set(item.key, applicability && applicability.status !== 'applicable'
          ? { ...presented, desc: `${applicabilityLabels[applicability.status]}。${applicability.reason} 消费者：${applicability.consumer}。适用：${applicability.scope}` }
          : presented)
      }
    }
  }

  const experimentalOrder = [...experimentalConfigKeys]
  const experimentalItems = [...items.values()].filter((item) => isExperimentalConfig(item.key) || !productCopy[item.key] ||
    (configApplicability(item) && configApplicability(item)?.status !== 'applicable'))
    .sort((a, b) => {
      const left = experimentalOrder.indexOf(a.key)
      const right = experimentalOrder.indexOf(b.key)
      return (left < 0 ? experimentalOrder.length : left) - (right < 0 ? experimentalOrder.length : right)
    })
  experimentalItems.forEach((item) => items.delete(item.key))
  const result: SettingsCategory[] = settingsGroups.map(({ key, title, desc, keys }) => ({
    key,
    title,
    desc,
    items: keys.flatMap((itemKey) => {
      const item = items.get(itemKey)
      items.delete(itemKey)
      return item ? [item] : []
    }),
  }))
  if (experimentalUnlocked) result.push({
    key: 'experimental',
    title: '实验性选项',
    desc: '试验功能与开发参数。通常保持默认，停止巡航后修改，下一轮生效。',
    items: experimentalItems,
  })
  return result.filter((category) => category.items.length > 0 ||
    (category.key === 'experimental' && Boolean(experiments?.modules.length)))
}
