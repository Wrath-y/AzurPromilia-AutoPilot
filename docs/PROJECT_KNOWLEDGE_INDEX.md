# 开发代码索引

状态和待办看[当前计划](PROJECT_RELEASE_PLAN.md)；真实巡航逐次报错与累计回归要求看[巡航实测失败清单](REAL_FLIGHT_FAILURES.md)。此页只列入口，不承载历史报告。

| 主题 | 入口 | 注意事项 |
|---|---|---|
| 桌面启动与CLR | `app_desktop.py`、`skibo/desktop_clr.py`、`skibo/desktop_network.py` | 默认Mock；冻结原生组件按构建清单hash验证，不降系统信任、不改全局代理。 |
| 服务与写权限 | `skibo/server/app.py`、`skibo/server/api.py`、`skibo/server/mock_runtime.py` | Host/token、readonly和运行锁必须保留；路由不堆业务逻辑。 |
| 资源准备 | `skibo/resource_setup.py`、`resources/setup-catalog.json`、`tools/prepare_internal_resources.py` | 正式catalog仍空；侧包必须显式来源清单，不能目录复制旧图集。 |
| 生产构建 | `tools/build_desktop.py`、`packaging/desktop.spec`、`tools/check_desktop_artifact.py` | 包与源码/资源身份关联；本机logo不自动获再分发权。 |
| 导航与动作守卫 | `src/map/patrol_motion.py`、`src/autopilot/`、`src/task/` | 源帧时钟、输入鲜度、心跳和取消边界不放宽；不要只恢复单一Brain。 |
| 手飞录制与原始输入轨 | `skibo/recording*.py`、`src/map/input_track.py`、`input_timeline.py`、`recording_localizer.py`、`src/tasks/input_track_policy.py`、`input_track_tolerant.py`、`input_track_monitor.py`、`input_track_replay.py` | 原时轴独立形状；录制默认容错分soft/多帧确认/hard，具体期限与响应代价记录policy；普通AA不读取。raw/显示/稳定先验资格分开。 |
| 当前位姿与观察轨迹 | `src/tasks/input_track_display.py`、`skibo/live_trajectory.py`、`frontend/src/stores/engine.ts`、`features/map/MapView.tsx` | 原生当前点须run/token/seq及原绝对到期；因果显示窗仅给Marker/跟随，观察流读取已提交raw，不扩大到点、覆盖或发现资格。 |
| 捕获 | `src/core/capture.py`、`src/core/wgc_capture.py` | 前台默认BitBlt，后台WGC；缺帧/帧龄与导航成功分别判断。 |
| 定位和地图 | `src/map/localization_quality.py`、`src/map/map_data.py`、`src/map/map_source.py` | 地图单位不是米；按运行时比例；新地图不能只换图而沿用未校准坐标。 |
| 水域尺度备用 | `src/autopilot/scale_profile.py`、`scale_geometry.py`、`icon_mask.py`、`localizer.py`、`src/experiment_registry.py` | `AA尺度定位备用`默认off；只从旧接受建立短期档案，固定变换后仅估平移，保几何/竞争/预算门。不续绝对锚、不充发现/到点/镜头真值；原接受与节拍须逐项保护。 |
| 相对导航诊断与离线岸线 | `src/autopilot/odometry.py`、`estimator.py`、`shoreline_shadow.py`、`tools/evaluate_water_shoreline.py` | bridge_quality为未校准只读诊断；岸线仅离线且不返回Fix。来源区间/关键帧共享不能充独立证据，不增加默认放行。 |
| 连续图标识别 | `src/perception/icon_tracking.py`、`src/perception/icon_multitrack.py`、`src/image/actual_special_kibo.py` | 蛋与特殊共享来源链，轨迹身份隔离；无特殊连续样本不能宣称泛化通过。 |
| 目录关联与发现 | `src/map/site_binding.py`、`src/map/discovery_journal.py`、`src/map/special_kibo_sightings.py`、`viewer/data.py` | `shared_egg_temporal_confirmed`和`egg_category_confirmed`统一资格；located/unlocated/pending不混，目录关联不是目标实测。 |
| 栖息地与首领 | `src/map/habitat_catalog.py`、`src/map/fixed_sites.py`、`src/map/boss_sites.py` | 同站最多3个体、每巢1蛋；邻近不同巢不合并。网站头像不是实机识别模板。 |
| 模型与实验 | `src/inference/`、`src/experiment_registry.py`、`src/perception/icon_cnn4.py`、`src/perception/special_icon_cnn.py`、`tools/install_perception_model.py` | 原1427参数蛋CNN保留；新增1536参数四分类模型仅输出特殊奇波，程序权重为 `assets/map/special_kibo_cnn.npz`。实际加载/缺失/错误记录在 `special_icon_detector`；`APAP_SPECIAL_ICON_DETECTOR=legacy` 回退。中性闪光只续已有身份，不更新类别证据。素材与模型来源见独立 `APAP-Training-Assets`。 |
| UI与配置 | `frontend/src/lib/queries.ts`、`types.ts`、`features/settings/`、`components/shell/` | 请求集中、地图常驻、实验会话隐藏；参见[前端设计](frontend/DESIGN.md)。 |
| 测试与许可 | `tools/check_offline.py`、`tests/`、`tools/verify_project_licenses.py` | 逐文件新进程、768MiB、单线程；离线通过不等于实机或权利放行。 |

历史原帧/报告留在原开发目录；换机器不得假设这些本机文件存在。需要重放时先核文件身份，不执行历史脚本、不复制整套旧资源回当前树。
