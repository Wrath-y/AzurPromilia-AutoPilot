"""优化模块目录与选择合同；纯数据，不加载图像、线程、模型或用户文件。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

VERSION = 'optimization-registry-v26'
ORDINARY_ALTITUDE_KEY = 'AA普通升降准入'
STOPPED_REJOIN_KEY = 'AA停车接回'
STOPPED_OBSTACLE_CLEARANCE_KEY = 'AA停车后避开枝叶'
DEPARTURE_CLEARANCE_KEY = 'AA起点爬升分段'
DEFERRED_ALTITUDE_RECOVERY_KEY = 'AA待升降原地复核'
QUEUED_TERRAIN_TRIM_KEY = 'AA排队升降地形修正'
TRANSIT_CLIMB_CLEARANCE_KEY = 'AA过点后的地形净空'
ANCHORED_TERRAIN_FIX_KEY = 'AA升降时的地形画面复核'
PIVOT_FIX_WINDOW_KEY = 'AA转身定位搜索范围'
PIVOT_QUIET_ORIGIN_KEY = 'AA停车取证起点'
# 旧版全局设置不参与选择或配置指纹；不修改磁盘上的旧配置。
_RETIRED_ALTITUDE_KEY = 'AA平滑升降'
ICON_TRACKING_KEY = 'AA图标时序识别'
SITE_BINDING_KEY = 'AA固定站点绑定'
REPORT_KEY = 'AA报告发布'
HOLD_KEY = 'AA持键续期'
TURN_KEY = 'AA转身控制'
INTAKE_KEY = 'AA发现领取'
LOCALIZER_KEY = 'AA定位影子'
SCALE_RETRY_KEY = 'AA尺度定位备用'
MASK_KEY = 'AA图标掩膜影子'
RECOVERY_KEY = 'AA跳变隔离影子'
SHELL_KEY = 'AA蛋壳复核影子'
SHELL_TEMPLATE_RELATIVE = 'models/icon-baselines/egg-shell-v1/manifest.json'
SHELL_MANIFEST_MAX_BYTES = 65_536
SHELL_MAX_ASSETS = 16
SHELL_MAX_ASSET_BYTES = 8_000_000
SHELL_MAX_TOTAL_BYTES = 8_000_000


def _variant(value, label, version, *, status='candidate', expected=0, measured=None,
             benefit='', cost='', evidence='', scope='', available=True):
    return dict(value=value, label=label, version=version, status=status, available=available,
                runtime_available=available, unavailable_reason='',
                expected_score=expected, measured_score=measured, benefit=benefit, cost=cost,
                evidence=evidence, measurement_scope=scope)


def _legacy(version):
    return _variant('legacy', 'A基线', version, status='baseline',
                    benefit='保留原实现，作为单模块对照', cost='保留该模块原有限制', scope='对照基准，0不代表无缺陷')


def _off():
    return _variant('off', '关闭', 'off-v1', status='baseline', benefit='不运行额外计算', cost='不生成影子比较')


# 模型资源选择不新增界面配置项，也不改变原蛋识别设置；实际生效信息由 Journal 记录。
SPECIAL_ICON_CLASSIFIER = dict(
    id='special_icon_classifier', mode='live', selection='adjacent_model_or_explicit_legacy',
    rollback='ActualSpecialKiboDetector(model_path=False) / APAP_SPECIAL_ICON_DETECTOR=legacy',
    variants=[_legacy('special-color-core8-v77'), _variant('cnn4', '特殊奇波四分类CNN',
        'special-icon-cnn-v1', expected=1, measured=None,
        benefit='局部提案统一经四分类模型确认，阻断旧颜色旁路与同帧明确其他类别续票',
        cost='新增有界CPU批量推理；依赖本地模型，损坏时停用特殊类别；低置信暗帧仍未知',
        evidence='tests/test_special_icon_cnn_runtime.py',
        scope='离线接线合同；模型样本和独立留出回放另行记录，不代表实机验收')])


# 输入轨专用合同：由轨型及已验来源选择，不向 AA 或编辑器增加配置项。
# 回退应停用本条输入轨，而非退回已证实不等价的坐标格或无证据补键。
RECORDED_REPLAY = _variant('input_track_v1', '原始输入轨', 'recorded-bounded-late-drain-v35',
    expected=2, measured=None, benefit='原定松键优先，少量迟到位移保序排空；短视觉波动有独立复核窗',
    cost='符合条件的小位移可在原纯松键后提交，保持其相互顺序，不延长持键或追发未知回执',
    evidence='tests/test_recorded_tolerance_v35.py；tests/test_recorded_mouse_batch_native.py；tests/test_recorded_release_v34.py',
    scope='内存复现历史晚唤醒及混合键鼠调用；不代表游戏收包或完整实机通过')


RECORDED_FEEDBACK = _variant('derived_feedback', '编辑后跟线', 'recorded-feedback-v1',
    expected=1, measured=None, benefit='删点与拖点同步改变执行几何，所选直线沿进度完成空中净升降，原轨只读',
    cost='编辑后整条使用视觉反馈及相机转向；输入秒数是高度代理，不是实测海拔；无地形净空预测',
    evidence='tests/test_route_workbench_execution.py；tests/test_recorded_feedback_runtime.py',
    scope='用户显式几何编辑才选择此变体；原始录制保持v29宏；纯Mock接线验证，实机待验')


RECORDED_FOLLOW_VISUAL = _variant('recorded_follow_visual', '跟飞同帧复核', 'recorded-follow-visual-recheck-v55',
    expected=1, measured=None, benefit='隔离小地图地形金色污染；短时重新验证曾被当前纹理支持的固定尺度',
    cost='少量额外同帧几何计算；只在原升降内且两张真实位置及朝向一致时跨一个尺度失读窗，不增加输入许可',
    evidence='tests/test_recorded_follow_full_route.py；tests/test_recording_steady_v27.py',
    scope='显式按路线跟飞；仅两张留存原帧和受控时序，原始回放和普通巡航不变')


RECORDED_FOLLOW_CRUISE_RECOVERY = _variant('recorded_follow_cruise_recovery', '巡航朝向两帧恢复',
    'recorded-follow-cruise-heading-v56', expected=1, measured=None,
    benefit='同一直段上连续定位有效时，两张可信实测箭头之间允许短暂的箭头失读',
    cost='核对额外的同帧位移和航段边界；只保留恢复锚点，不凭失读续租或放宽转向、升降和刹车门',
    evidence='tests/test_recorded_follow_full_route.py',
    scope='仅显式跟飞的空中巡航段；按 V55 已保存时序复核，不代表实机整线或地形净空')


RECORDED_FOLLOW_POSE_PRIORITY = _variant('recorded_follow_pose_priority', '临界帧位姿优先',
    'recorded-follow-pose-before-ocr-v57', expected=1, measured=None,
    benefit='世界证据仍新鲜且位置许可即将先到期时，本帧定位和箭头不与新启动的 OCR 争抢',
    cost='本帧的 OCR 发起稍晚；已完成结果仍先消费，过期不提交，不延长世界或位置许可',
    evidence='tests/test_input_track_launch_v21.py；tests/test_recorded_follow_full_route.py',
    scope='仅空中录制跟飞的恢复窗口；真实末帧与受控调度对照，非实时保证')


RECORDED_FOLLOW_OUTLINE = _variant('recorded_follow_outline', '固定圆心平面箭头',
    'recorded-follow-center-outline-v58', expected=1, measured=None,
    benefit='金色地形污染时，固定圆心平面轮廓与独立白边、暗纹可确认少量同帧朝向',
    cost='仅原读数拒绝时额外复核，随原帧龄预算撤下；不提高转向级别、定位或续租资格',
    evidence='tests/test_altitude_arrow.py；tests/test_recorded_follow_full_route.py',
    scope='仅显式空中跟飞；原帧离线及反例，不是整体识别率或飞行验收')


RECORDED_FOLLOW_CONTROL_PRIORITY = _variant('recorded_follow_control_priority', '跟飞控制优先',
    'recorded-follow-control-priority-v59', expected=1, measured=None,
    benefit='保留同帧实测轨迹和地图位置，去掉发键前同步的非控制发现识别',
    cost='按路线跟飞期间不扫描沿途奇波或蛋；不排队补旧帧，不创建额外工作器',
    evidence='tests/test_input_track_display.py；tests/test_recorded_follow_full_route.py',
    scope='仅显式按路线跟飞；受控耗时对照，普通巡航和原始输入回放不变')


RECORDED_FOLLOW_REJOIN_HOLD = _variant('recorded_follow_rejoin_hold', '直段并回等待',
    'recorded-follow-straight-rejoin-v60', expected=1, measured=None,
    benefit='箭头失读时，连续定位证实同一直段正在并回且保有余量，允许原 W 等待新的箭头',
    cost='短时继续已有水平输入；不发转向或升降，横偏、世界证据、原超时和松键保护仍生效',
    evidence='tests/test_recorded_follow_full_route.py',
    scope='仅显式空中跟飞、非升降窗；按 V59 留存位置和时序核验并回，不代表实机已续飞')


RECORDED_FOLLOW_VERTICAL_CONTINUITY = _variant('recorded_follow_vertical_continuity', '升降中实测续接',
    'recorded-follow-vertical-continuity-v61', expected=1, measured=None,
    benefit='原升降内用连续位置验证有余量的直段，短等两次新朝向；原主参考过期时同帧双读法可作一票',
    cost='只保留原持键；不越动作窗口，不把位移当作朝向，不改截止、时长或识别阈值',
    evidence='tests/test_recorded_follow_full_route.py；tests/test_recorded_follow_runtime.py',
    scope='仅显式空中跟飞、非起飞过渡；保存实测时序与异形路线替身，非实机整线验收')


RECORDED_FOLLOW_EARLY_WORLD_TAKE = _variant('recorded_follow_early_world_take', '已完成世界证据优先交付',
    'recorded-follow-world-take-before-capture-v62', expected=1, measured=None,
    benefit='上一空中帧的后台界面确认已完成时，不在当前取帧与 HUD 复核后排队交付',
    cost='控制线程多一次非阻塞领取；只使用原采集时刻世界证据，不更新位置、朝向或原动作截止',
    evidence='tests/test_input_track_launch_v21.py；tests/test_recorded_follow_full_route.py',
    scope='仅跟飞后台界面确认；原帧及实际启动时序回归，非实机整线验收')


RECORDED_FOLLOW_ORIGIN_WAIT = _variant('recorded_follow_origin_wait', '无键起步重新取证',
    'recorded-follow-origin-requalification-v63', expected=1, measured=None,
    benefit='未提交第一键时允许在准备预算内重新取得原点证据；按源顺序接手 W／Space',
    cost='失读后等两张新原点帧，启动可能稍晚；第一个提交尝试后不可回到准备态，不延长总截止',
    evidence='tests/test_recorded_follow_runtime.py',
    scope='仅显式跟飞，非原始按键回放；独立模拟录制和时序，不是实机验收')


RECORDED_FOLLOW_TIMED_VERTICAL = _variant('recorded_follow_timed_vertical', '升降按时长独立收尾',
    'recorded-follow-timed-vertical-release-v63', expected=1, measured=None,
    benefit='已按下的升降不再因同一航段的水平航程提前到达而判整趟失败',
    cost='松键仍由独立绝对时限和回执核对；保留下一动作开始窗、平面纠偏和边界，不测高度',
    evidence='tests/test_recorded_follow_full_route.py；tests/test_recorded_follow_runtime.py',
    scope='仅显式跟飞；V62 原时序和独立原轨离线对照，非实机整线验收')


RECORDED_FOLLOW_OBSERVATION_RECOVERY = _variant('recorded_follow_observation_recovery', '同航段重新取证',
    'recorded-follow-shared-evidence-recovery-v64', expected=1, measured=None,
    benefit='定位、朝向、阶段、投影和方向失读共用恢复状态；第一票先试算，不改已确认航程',
    cost='第二张有效帧才推进；通过原资格的并回等真实响应，仍受原持键、界面和绝对时限约束',
    evidence='tests/test_recorded_follow_runtime.py；tests/test_recorded_follow_full_route.py',
    scope='显式跟飞，不包含松开 W 后自动复飞；独立合成路线与实测时序离线回归')


RECORDED_FOLLOW_WORLD_HANDOFF = _variant('recorded_follow_world_handoff', '世界确认按同一采集时钟交付',
    'recorded-follow-world-source-handoff-v64', expected=1, measured=None,
    benefit='去掉已有效的世界证据重复过期；单槽 OCR 按实际提交间隔限频，位姿后再非阻塞领一次上一帧结果',
    cost='不主动等待 OCR；仍用原截图的绝对截止，不让迟到或旧上下文续期',
    evidence='tests/test_input_track_launch_v21.py',
    scope='仅跟飞后台世界确认；保持独立位置许可，非实机断档率验收')


RECORDED_FOLLOW_STOPPED_REJOIN = _variant('recorded_follow_stopped_rejoin', '刹停后同航段接回',
    'shared-stopped-rejoin-v66', expected=1, measured=None,
    benefit='原地重新搜索并核对双帧，空中先短 S、地面只松键；测得回正后才重新开始 W',
    cost='新增 W 区间和停留；保留事件顺序、总截止和松键回执，未知高度的已中断升降不补发',
    evidence='tests/test_recorded_follow_rejoin.py；tests/test_recorded_follow_full_route.py',
    scope='显式跟飞，可独立关闭；仅原航段内有空间余量的接回，不是飞行绕障或实机验收')


RECORDED_FOLLOW_RESILIENT_V66 = _variant('recorded_follow_resilient_v66', '抗中断融合跟飞',
    'recorded-follow-resilient-fusion-v66', expected=3, measured=None,
    benefit='转向预测+SIFT航迹角+箭头校准融合航向、异步OCR与位置租期解耦、弯道连续PD转向与分层横偏回线',
    cost='短时箭头失读期间使用融合航向维持飞行，失焦/离世/卡死仍硬停；可独立开关回退至v65严格门限',
    evidence='tests/test_recorded_follow_resilient_v66.py',
    scope='显式录制跟飞；离线A/B对照覆盖箭头遮挡、毫秒超时、急弯外甩与升降中断恢复')


MODULES = (
    dict(id='anchored_terrain_fix', key=ANCHORED_TERRAIN_FIX_KEY, label='升降时用已定位的小地图复核',
         default='paired', mode='live', reason='局部地形与地图底图差异较大时，小地图中仍可能看到刚刚定位过的同一片地面。',
         variants=[_variant('off', '只用原有定位证据', 'anchored-terrain-off-v1', status='baseline',
             benefit='无需额外匹配小地图', cost='短暂地形失配时，已开始的升降可能提前停止'),
             _variant('paired', '与两张已定位的地形画面分别核对', 'anchored-terrain-paired-v1', expected=1,
             benefit='当前画面与两张独立定位过的画面直接匹配，可在原时限内为平滑升降补充位置证据',
             cost='需要两张可靠原图及重叠地形，增加有限的图像计算；重复纹理可能导致拒绝',
             evidence='008 沐风小径 d5777630 的连续小地图与升降回执；tests/test_aa_anchored_terrain.py',
             scope='普通空中导航的平滑升降，独立记录采集时刻；到点、终点和相机校准仍使用原有证据')], history=[]),
    dict(id='departure_clearance', key=DEPARTURE_CLEARANCE_KEY, label='起飞后的爬升顺序',
         default='split', mode='live', reason='起点附近有树或岩坎时，推迟全部爬升会让坐骑在低空转身时受阻。',
         variants=[_variant('deferred', '对准后边飞边升', 'departure-climb-deferred-v1', status='baseline',
             benefit='水平起步后连贯完成爬升', cost='转身期间保持在起飞高度'),
             _variant('split', '先原地抬升，再边飞边升', 'departure-climb-split-v1', expected=1,
             benefit='使用一部分计划爬升量取得起步净空，再用剩余爬升量完成出发动作',
             cost='起点多一次短暂停留；剩余爬升量依赖两种飞行模式的垂速标定',
             evidence='008 沐风小径 5e801544 起点停机记录；旧航线出发段的原地拉升实现',
             scope='普通推荐导航从传送点起飞且紧接较长平滑爬升时，按地形与动作回执执行')], history=[]),
    dict(id='pivot_fix_window', key=PIVOT_FIX_WINDOW_KEY, label='急转弯时的小地图定位',
         default='bounded', mode='live', reason='急转弯时位置预测可能落后，连续两次可信匹配被滤波拒绝后，下一帧的位置可能已在原搜索范围外。',
         variants=[_legacy('pivot-predicted-window-v1'), _variant('bounded', '按近期匹配调整一次搜索中心',
             'pivot-sift-rejection-window-v1', expected=1,
             benefit='在转身中给已有的三帧定位复核提供第三次匹配机会',
             cost='若重复地物造成错配，一次局部搜索可能偏离预测位置，候选仍须通过图像匹配与位置复核',
             evidence='tests/test_aa_pivot_sift_prior.py；008 沐风小径急转弯留存小地图回放',
             scope='普通推荐导航连续转身期间的原生 SIFT 定位；实机整线待验')], history=[]),
    dict(id='pivot_quiet_origin', key=PIVOT_QUIET_ORIGIN_KEY, label='转身停车后的取证起点',
         default='capture_verified', mode='live',
         reason='首次确认停稳时，当前帧已经采集。按决策时刻开始计数会漏掉这帧的位置和箭头。',
         variants=[_variant('decision', '从确认低速的决策时刻开始', 'pivot-quiet-decision-v1', status='baseline',
             benefit='只使用控制器确认低速后采集的画面', cost='须等待后续帧，可能耗尽停车复核时间'),
             _variant('capture_verified', '从已核实低速的首帧开始', 'pivot-quiet-capture-verified-v1',
             expected=1, measured=None, benefit='在原有停车时限内，可计入首帧的位置和箭头',
             cost='须核对采集与决策属于同一次松键，且两个时刻的速度均满足停车门槛',
             evidence='008 沐风小径 93ff202e 停车复核时序',
             scope='普通推荐导航连续转身后的停车复核，实际航线完成率待测')], history=[]),
    dict(id='transit_climb_clearance', key=TRANSIT_CLIMB_CLEARANCE_KEY, label='爬升经过中间点的地形净空',
         default='crest', mode='live', reason='若爬升和下降之间的过点处地面较低，只按这一点估算会提前结束爬升。',
         variants=[_variant('next_point', '只看当前航段和下一点', 'transit-climb-next-point-v1', status='baseline',
             benefit='按当前航段的地面高程规划升降', cost='可能在较低的中间点结束爬升'),
             _variant('crest', '同时检查过点后的地形高点', 'transit-climb-crest-v1', expected=1,
             benefit='在爬升经过普通过点后即将下降时，给下一段升高的地形预留已有的航点净空',
             cost='需要两段完整的地面采样；可能增加本次爬升时长，地形数据不含树冠高度',
             evidence='008 沐风小径 d501e499、fe5a2196 同位置受阻；tests/test_transit_climb_clearance.py',
             scope='普通空中导航中具有明确后续下降的平滑爬升，沿用本次动作的时长与飞行高度上限')], history=[]),
    dict(id='queued_terrain_trim', key=QUEUED_TERRAIN_TRIM_KEY, label='连续航点的升降修正',
         default='projected', mode='live', reason='前一个升降尚未完成时，后续航点需要计入已经安排的高度变化。',
         variants=[_variant('authored', '排队时沿用航线秒数', 'queued-terrain-authored-v1', status='baseline',
             benefit='前序升降未结算时保留后续动作的原定时长', cost='有积压时无法按地表高程调整后续动作'),
             _variant('projected', '按前序升降估算高度', 'queued-terrain-projection-v1', expected=1,
             benefit='每个已派发或排队动作只计一次，避免在同一高度上反复追加下降或上升',
             cost='依赖标定垂速和地表高程，碰撞或实际飞行速度差异会影响预测',
             evidence='tests/test_queued_terrain_trim.py', scope='普通推荐导航有地形数据的连续航点；实机复飞待验')], history=[]),
    dict(id='ordinary_altitude', key=ORDINARY_ALTITUDE_KEY, label='普通航线自动升降', default='stopped', mode='live',
         reason='普通路线自动短升降的控制帧截止在慢帧时可能先于当前证据交付；自动模式先停车保持原时长。',
         variants=[_legacy('ordinary-auto-moving-altitude-v64'), _variant('stopped', '自动动作停车执行',
             'ordinary-auto-stopped-altitude-v66', expected=1, measured=None,
             benefit='自动短升降保留原时长和顺序，避免新移动辅助键证据墙截断动作',
             cost='增加停车和恢复时间；显式 smooth 仍按原门控执行，未知部分动作不补发',
             evidence='tests/test_aa_continuity.py；tests/test_ordinary_rejoin.py',
             scope='仅普通 AA 自动模式；隔离时序验证，不是实机飞行验收')], history=[]),
    dict(id='deferred_altitude_recovery', key=DEFERRED_ALTITUDE_RECOVERY_KEY, label='待升降时原地复核',
         default='off', mode='live', reason='起步或转弯时，待执行的平滑升降可能遇到短暂缺帧或前进卡住。',
         variants=[_variant('off', '按原保护停止', 'deferred-altitude-stop-v1', status='baseline',
             benefit='按已有条件及时结束未完成的升降', cost='短暂中断也可能结束本航线'),
             _variant('same_leg_once', '原航段原地复核一次', 'deferred-altitude-same-leg-v1',
             expected=1, measured=None, benefit='取得新的位置和朝向后可重新对准，稳定巡航后再开始升降',
             cost='增加一次停车取证和重新对准的时间，取证失败时仍会停止',
             evidence='tests/test_deferred_altitude_recovery.py；tests/test_v79_phase1_smooth_batch.py',
             scope='普通推荐导航中尚未派发的平滑升降；实机通过率待验证')], history=[]),
    dict(id='stopped_obstacle_clearance', key=STOPPED_OBSTACLE_CLEARANCE_KEY, label='停车后避开枝叶',
         default='visual_once', mode='live', reason='树冠可能挡住飞行路线；重新定位并再次前飞后，坐骑仍会停在原处。',
         variants=[_variant('off', '保持停车', 'stopped-obstacle-stop-v1', status='baseline',
             benefit='同一航段再次受阻时及时停车', cost='角色可能停在可绕过的枝叶旁'),
             _variant('visual_once', '朝画面开阔侧尝试一次升降', 'stopped-obstacle-visual-v2', expected=1,
             benefit='两次前飞受阻后，结合空中画面和地形净空选择一次短升降，再复核原航段',
             cost='画面在夜间或遮挡处可能无法判向；估算高度与实际高度的偏差也会影响效果',
             evidence='008 沐风小径 d501e499、fe5a2196 停机画面与原生定位；tests/test_aa_obstacle_escape.py',
             scope='同段停车接回后再受阻时，在原截止内等两张同向世界画面，结合原生定位及地形净空判定')],
         history=[dict(version='stopped-obstacle-visual-v1', outcome='密叶填满上方时未检出下方开口；首张未知帧即结束取证')]),
    dict(id='stopped_rejoin', key=STOPPED_REJOIN_KEY, label='普通航线停车接回', default='shared', mode='live',
         reason='失读后先松键，在冻结原航段取新位置及方向证据，复用录制 V65 接回状态机。',
         variants=[_off(), _variant('shared', '同航段重新取证', 'shared-stopped-rejoin-v66',
             expected=1, measured=None, benefit='局部不足才扩大搜索，双帧和测向通过后回到原游标；中等横偏走临时接回段',
             cost='有界额外定位与短停；空中点 S，地面不点 S；未知升降、硬输入故障保持终止',
             evidence='tests/test_recorded_follow_rejoin.py；tests/test_ordinary_rejoin.py',
             scope='普通 AA 使用原 Actuator/Flight，录制保留原 Owner；离线验证，实机待验')], history=[]),
    dict(id='report', key=REPORT_KEY, label='报告发布', default='async', mode='live',
         reason='避免文件读取、覆盖计算和报告写入占用控制线程。',
         variants=[_legacy('sync-publish-v1'), _variant('async', '异步发布', 'aa-report-writer-v2',
             expected=2, measured=2, benefit='控制线程不等写盘，保留覆盖尾段与关闭屏障',
             cost='后台队列和快照复制；关闭失败必须保留资源',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='ce4运行publish最大约3.45ms；仅发布阶段，整线仍失败')],
         history=[dict(version='aa-report-writer-v2', outcome='发布阻塞明显下降；未解决全部心跳超时')]),
    dict(id='hold', key=HOLD_KEY, label='持键续期时序', default='before_yaw', mode='live',
         reason='慢转镜头调用可能让原本新鲜的续期证据过期。',
         variants=[_legacy('yaw-before-hold-v1'), _variant('before_yaw', '已有W先续期', 'aa-renew-before-yaw-v1',
             expected=1, benefit='当前决策继续持W时，先用新鲜证据续期再转镜头',
             cost='改变输入时序；旧帧按实际心跳软释放，可能增加短停',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='定向反例通过，尚无完整实机收益评分')], history=[]),
    dict(id='turn', key=TURN_KEY, label='转身控制', default='continuous', mode='live',
         reason='原短W/S可能拉回角色朝向；预测对齐不能替代真实箭头。',
         variants=[_legacy('brain-pivot-ws-v1'), _variant('continuous', '有界连续转身', 'aa-continuous-align-v1',
             expected=1, benefit='避免循环S打断跟随，保留原箭头/SIFT校正资格',
             cost='连续转身会产生位移，受6秒/25米限制；实机仍待验',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='有限模拟；不能推断实际转弯通过')],
         history=[dict(version='recorded-shape-corridor-v2', outcome='仅录制航线：按安全的前方航段转弯，用连续原生定位确认越过形状点。104 的 w223/w230 两处短弯在定位与朝向可用的闭环 Mock 中均未刹车；尚非实机复飞成绩。'),
                  dict(version='recorded-path-v1', outcome='仅明确录制＋连续转身：原生定位测速、小弯前视及相邻平滑动作交接。104的57个独立动作段模拟，0.8/1/1.2倍速松W 54→52/54→53/54→54；有界逐帧几何检查有额外成本，w26仍停车；非整线实机评分', expected_score=1, measured_score=1),
                  dict(version='aa-raw-gate-v1', outcome='负收益：9bbe起步偏移后停止；仅历史，不作为可用变体')]),
    dict(id='intake', key=INTAKE_KEY, label='模型结果领取', default='timely', mode='live',
         reason='模型完成后不应等待下一次旧识别入口才能领取。',
         variants=[_legacy('egg-trial-session-v1'), _variant('timely', '及时领取', 'aa-result-owner-v1',
             expected=2, measured=1, benefit='独立owner领取完成结果，保原源帧/取消规则',
             cost='额外owner与暂停/刷盘协调成本；现有识别模式不适用',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='45ms受控假推理领取296→31ms；不是实机模型性能')], history=[]),
    dict(id='icon_tracking', key=ICON_TRACKING_KEY, label='特殊奇波／蛋连续识别', default='multitracked', mode='live',
         reason='两类图标共用来源严格的连续跟踪，保留清晰类别证据并处理金光期间的当前帧观测。',
         variants=[_legacy('journal-single-frame-v1'),
             _variant('tracked', '清晰证据＋连续跟踪', 'shared-icon-lk-v2', expected=2, measured=1,
             benefit='蛋原节拍12帧中单帧5次→确认7次，真实Journal仍同蛋一条小地图记录',
             cost='首帧待确认；强光仍可能无图像支持，新增平均约2ms；本批仅AA＋现有识别',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='单遭遇观察覆盖局部收益，非独立召回/精度；特殊奇波连续实机素材不足'),
             _variant('multitracked', '多目标连续识别', 'shared-icon-multi-v1', expected=2, measured=1,
             benefit='受控16px近邻双蛋和同站三目标可分轨，蛋/特殊轨迹身份进入实际记录与目录配对',
             cost='重叠或关联不唯一仍未知；6px关联窗可能增加高速重获失败，本批仅AA＋现有识别',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='受控多目标+原单蛋序列仍7观察，非真实双蛋召回/精度保证')],
         history=[dict(version='shared-icon-lk-v1', outcome='单LK反复丢清晰种子，12帧仅1次确认，负收益不交付'),
                  dict(version='shared-icon-lk-v2', outcome='短期身份重获＋双向局部匹配，真实蛋链5→7观察，待实机')]),
    dict(id='site_binding', key=SITE_BINDING_KEY, label='发现固定站点绑定', default='catalog_site', mode='live',
         reason='识别与坐标来源分开；可靠唯一关联后用固定目录坐标显示并按站点去重。',
         variants=[_legacy('journal-projected-position-v1'),
             _variant('catalog', '唯一站点关联', 'fixed-site-binding-v1', expected=2,
             benefit='特殊奇波与蛋共用固定点关联，保留原始观测并明确目录位置来源',
             cost='需要同帧原定位与两个不同源帧的唯一候选；贴边/无定位/竞争站点不强绑',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='目录坐标为关联推测，非新的绝对定位测量；实机正确率待验'),
             _variant('catalog_site', '巢穴跨短轨迹关联', 'fixed-site-egg-pool-v2', expected=2, measured=1,
             benefit='先配原始定位帧再识别；首帧只供证据，存储与Viewer复用严格双源类别确认，不重复要求两次落库',
             cost='识别依赖合格SIFT源帧，有限3帧引用和0.6秒准入；特殊不跨轨合票，歧义不强绑',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='v7实机已5次关联；单次落库被重复确认门隐藏已修，定向持久化/Viewer通过，下一轮实机待验')],
         history=[dict(version='fixed-site-binding-v1', outcome='202实测绑定未开启；即使开启，短轨隔离仍可能让每轨只得一张内区定位证据'),
                  dict(version='fixed-site-egg-pool-v1', outcome='2e6e两次pending曾失败；15b822后续202成功绑定300036且用户确认落图，不能把该成功归作v2调度实机验证'),
                  dict(version='fixed-site-egg-pool-v2', outcome='最新2d967实机5次绑定，但单次落库又被单帧门排除；registry v8补严格双源确认复用，不虚增观测次数，待新实机')]),
    dict(id='scale_retry', key=SCALE_RETRY_KEY, label='尺度定位备用', default='off', mode='live',
         reason='原定位拒绝后，使用此前原接受帧的短期尺度档案复核，不扩大盲飞。',
         variants=[_off(), _variant('guarded', '有界尺度备用', 'sift-profile-fixed-retry-v1',
             expected=1, measured=1, benefit='同run预热40帧后，28帧探索对照13→20个几何接受，原53接受不变',
             cost='仅实验显式启用；须积累尺度档案；7次备用P95约21.18ms，纯水/掩膜不足仍拒绝',
             evidence='out/water-scale-cached-quiet-20261117/result.json；探索窗口，不是独立世界位置真值',
             scope='单CPU离线同68帧；新增7候选、非7次正确定位或实机收益；默认关闭')], history=[]),
    dict(id='localization_shadow', key=LOCALIZER_KEY, label='定位复核影子', default='off', mode='shadow',
         reason='同帧比较定位候选，只记录结果，不更新导航位置。',
         variants=[_off(), _variant('layered', '整环梯度复核', 'aa-layered-v1', expected=0, measured=-2,
             status='negative', benefit='有界局部复核与有限粗到细建议', cost='23张实录ROI全拒且耗时增加，不建议启用',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='23张有损ROI、无绝对真值；覆盖/成本负收益'),
             _variant('patch', '固定分区复核', 'aa-patch-consensus-v1', expected=0, measured=-2,
             status='negative', benefit='固定4区一致性复核，不按分数挑区域', cost='23张实录ROI全拒，不建议启用',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='6冲突/17不足，未证明精度'),
             _variant('feature_cache', '同候选集合特征缓存', 'aa-feature-cache-v1', expected=1, measured=-1,
             status='negative', benefit='21帧候选数组字节与全部非计时Fix字段等价，复用相同有序瓦片阵列',
             cost='本批17命中/4重建仍无净收益：整理均值0.243→0.468ms，额外峰值约2.20MiB；不建议启用',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='单轮21张有损ROI、同窗开/关；整次定位平均+0.28ms有计时噪声，不代表实机或精度')],
         history=[dict(version='aa-feature-cache-v1', outcome='预期减少重复拷贝，21帧对照未见净收益，保留影子选择且默认off；不晋升导航')]),
    dict(id='icon_mask_shadow', key=MASK_KEY, label='结构图标掩膜影子', default='off', mode='shadow',
         reason='减少粗颜色掩膜误删地形；影子SIFT不影响控制。',
         variants=[_off(), _variant('structural', '结构掩膜SIFT', 'aa-structural-sift-v1', expected=1, measured=0,
             benefit='按蛋壳、兔头、部分Boss结构局部排除，未知地形保留',
             cost='23帧位置与原SIFT相同，p50约8.49→11.05ms；帐篷/栖息地未验',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='覆盖相同、有额外计算；精度未知')], history=[]),
    dict(id='recovery_shadow', key=RECOVERY_KEY, label='跳变隔离影子', default='off', mode='shadow',
         reason='识别连续重复假峰可能绕过原滤波门的情况，不改滤波器。',
         variants=[_off(), _variant('quarantine', '同源跳变隔离', 'aa-prior-recovery-v1', expected=1, measured=1,
             benefit='重复远峰不凑次数重置，保原锚时刻与有限搜索', cost='可能误拒真实位移；无独立原始锚时仅记录缺锚，不使用TP缓存或融合位姿顶替',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='受控反例有效，真实恢复/误拒未知')], history=[]),
    dict(id='shell_shadow', key=SHELL_KEY, label='蛋白壳局部复核影子', default='off', mode='shadow',
         reason='已有候选时只复核局部白壳与金纹，不扫描整张图。',
         variants=[_off(), _variant('local', '局部白壳复核', 'icon-local-verify-v1', expected=1, measured=1,
             benefit='6帧中5帧有候选同中心，含提案p50约6.28ms，对比整图49.84ms',
             cost='无候选仍未知；需显式本地安装（--kind shell），模板与样本同遭遇，不能宣称召回/精度提升',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收',
             scope='单遭遇CPU计算收益；隔离安装/真实worker已贯通，非独立精度'),
             _variant('local_same_frame', '冷加载后同帧复核', 'icon-local-cold-frame-v1', expected=1, measured=1,
             benefit='固定5帧真实worker对照保住首帧清晰观察：原local只加载，新变体首帧完成candidate复核',
             cost='首次任务加载加复核约22.67ms；原150ms协作预算/鲜度/取消门不变，3张发光帧仍无中心',
             evidence='历史测量已归档；适用范围见本项说明，不代表当前实机验收', scope='单遭遇同5帧首帧消费收益；非召回/精度，不改变提案阈值或确认')],
         history=[dict(version='icon-local-verify-v1', outcome='补齐显式白壳安装；5帧真实worker含1冷加载/3无中心/1候选，默认off与+1成本范围不变')]),
)

DEFAULTS = {item['key']: item['default'] for item in MODULES}
KEYS = frozenset(DEFAULTS)
BY_ID = {item['id']: item for item in MODULES}
BY_KEY = {item['key']: item for item in MODULES}


def validate_value(key, value):
    item = BY_KEY.get(key)
    if item is None:
        raise ValueError('未知实验模块')
    if type(value) is not str or value not in {v['value'] for v in item['variants'] if v['available']}:
        raise ValueError(f'{item["label"]}选项无效或尚未实现')
    return value


def selection(config):
    return {item['id']: validate_value(item['key'], config.get(item['key'], item['default'])) for item in MODULES}


def config_metadata():
    return ({item['key']: item['reason'] + ' 停止后修改，下次运行生效。' for item in MODULES},
            {item['key']: dict(type='drop_down', options=[v['value'] for v in item['variants'] if v['available']],
                option_labels={v['value']: v['label'] for v in item['variants']}) for item in MODULES})


def catalog():
    modules = deepcopy(MODULES)
    for item in modules:
        item['reference_ids'] = []
    return dict(version=VERSION, score_scale=dict(min=-2, max=2,
        description='工程估计：-2明显负收益、-1可能负收益、0未见净收益/基准、+1局部收益、+2较大收益；实测null为未测'),
        modules=modules, references=[], reference_scope='',
        resource_selected_modules=[deepcopy(SPECIAL_ICON_CLASSIFIER)])


def snapshot(config, *, scheme_id, perception_mode='existing'):
    selected = selection(config)
    rows = []
    for item in MODULES:
        value = selected[item['id']]
        variant = next(v for v in item['variants'] if v['value'] == value)
        applicable = (scheme_id == 'autopilot_aa'
                      and not (item['id'] == 'intake' and perception_mode == 'existing'))
        rows.append(dict(module_id=item['id'], requested=value, effective=value if applicable else 'not_applicable',
                         version=variant['version'], mode=item['mode']))
    effective_config = {k: v for k, v in config.items() if k != _RETIRED_ALTITUDE_KEY}
    encoded = json.dumps(effective_config, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(registry_version=VERSION, config_fingerprint=hashlib.sha256(encoded.encode('utf-8')).hexdigest(),
                modules=rows)
