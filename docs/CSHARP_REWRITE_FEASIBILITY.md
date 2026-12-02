# C# 改写可行性报告

日期：2026-11-14。应用户要求对当前 Python 代码库做 C# 改写可行性分析；本文只做评估，不改任何代码，也不是改写开工许可。

## 一、结论先行

**技术上可行，工程上不推荐现在做。**若未来真要转 C#，正确路径是"在 Python 版功能冻结、实机验收完成后，作为独立重建项目立项"，而不是作为清洗手段或性能手段插入当前开发。

核心矛盾：改写最大收益（性能、部署体积、类型安全）对本项目**当前瓶颈都不是决定因素**；改写最大代价（3-6 个月重建＋全量实机重新验收）恰好砸在项目最值钱的资产上——**已实机验收的巡航与识别链**。

## 二、现状规模盘点（实测）

| 层 | 文件数 | 行数 | 说明 |
|---|---|---|---|
| src（引擎） | 178 | 55,677 | map 18k / autopilot 10.7k / tasks 7.1k / perception 6.3k / image 4.7k / core 3.8k / interaction 2.8k / inference 1.4k |
| skibo（桌面/服务） | 26 | 5,584 | pywebview 宿主、FastAPI、CLR、资源安装 |
| viewer（投影） | 7 | 2,306 | 发现/记录/证据只读投影 |
| frontend（React+TS） | 92 | 12,939 | **改写不影响此层**，API 契约不变可复用 |
| tests | 209 | 52,252 | 合同/回归资产，改写需全部重写 |
| tools | 68 | 10,792 | 构建/验收工具，多为 Python 专属 |

Python 引擎＋服务合计约 **63,600 行**（不含前端与测试）。

## 三、依赖面与 C# 等价映射

| Python 依赖 | 使用面 | C# 等价 | 等价难度 |
|---|---|---|---|
| numpy | 65 个文件 | System.Numerics / MathNet / 手写 | 中（无直接等价的广播语义，重写量大） |
| OpenCV (cv2) | 57 文件、29 处匹配调用 | OpenCvSharp（完整绑定） | 低（API 几乎一一对应） |
| Win32 (win32gui/api/con/process + ctypes) | 17 个文件 | P/Invoke 直接等价 | 低 |
| Windows Capture (WGC) | 1 处 | Windows.Graphics.Capture 原生 API | 低（C# 反而更顺） |
| OpenVINO | 推理 1 adapter | OpenVINO C# API 官方支持 | 低 |
| onnxocr-ppocrv5（PaddleOCR 封装） | OCR | PaddleOCR C++/C# 或 ONNX runtime | **中高**（Python 封装逻辑要重做） |
| pynput（前台键盘） | 输入 | P/Invoke SendInput | 低 |
| pywebview + pythonnet + CLR | 桌面宿主 | **整体消失**（C# 原生 WinForms/WPF） | 收益项 |
| FastAPI + uvicorn + pydantic | 本地 REST/WS | ASP.NET Core minimal API | 低-中 |
| PIL | 少量 | SkiaSharp / ImageSharp | 低 |

关键观察：**C# 对 Win32、WGC、CLR/WebView2 这三块反而是优势**——当前 Python 方案为绕开 CLR 初始化做了整套 desktop_clr 缓存机制，C# 原生就不需要。

## 四、逐模块改写评估

| 模块 | 行数 | C# 可行性 | 关键风险 |
|---|---|---|---|
| src/map（地图/定位/航线/日志） | 18,263 | 可行，纯计算为主 | 坐标系/单位换算/纪元语义必须逐行保真；**这是实机验收的核心资产** |
| src/autopilot（AA 引擎/定位/SIFT） | 10,657 | 可行（OpenCvSharp） | SIFT 行为差异会直接改变定位结果；需全量 A/B 对拍 |
| src/tasks（特殊奇波扫描任务） | 7,081 | 可行但最大 | 7k 行单任务状态机，实机语义最密；一处节拍差异就毁掉已验收巡航 |
| src/perception（连续识别/多目标） | 6,260 | 可行 | 与 map/tasks 强耦合 |
| src/image（箭头/朝向/图标检测） | 4,653 | 可行 | 29 处 cv2 匹配调用需逐个对拍 |
| src/core（捕获/时钟/输入） | 3,765 | 可行，C# 优势区 | WGC/时钟语义需重验 |
| src/interaction | 2,838 | 可行 | 前台/后台双通道语义 |
| src/inference（OCR/分类） | 1,384 | 中 | OpenVINO C# ✓；ppocrv5 封装重做 |
| skibo（宿主/服务） | 5,584 | **大幅简化**（pywebview/pythonnet/CLR 全消失） | 最大收益项 |
| viewer | 2,306 | 低 | API 契约不变可直接对齐 |

## 五、改写的真实收益评估（对本项目）

| 收益 | 实际适用度 |
|---|---|
| 性能 | **低**。当前瓶颈是截图→定位→控制的端到端延迟，Python 侧已验证满足实机节拍（202 全程 0 缺帧）；SIFT/模板匹配在 OpenCvSharp 里是同一套 C++ 实现，单帧开销差异毫秒级，非瓶颈 |
| 部署体积 | **中**。省掉 Python 运行时约 40-60MB，但对目录式包不是硬需求 |
| 单文件 EXE | **中**。自包含单 EXE 分发确实更干净（现 583 文件目录包） |
| 类型安全 | **中**。当前 52k 行测试合同已覆盖大部分类型风险 |
| 进程模型 | **高**。CLR 初始化/WebView2 宿主/代理绕行这些"Python 搭桥"代码全部消失——这是当初 C# 想法最正当的理由 |
| 用户修改门槛 | **看受众**。会 C# 的贡献者更容易参与；但目标用户是普通玩家，不开发 |

## 六、改写的真实代价

1. **全量实机重新验收**。已验收的 202/101 巡航、蛋落图、特殊奇波链全部作废重测——按项目经验这至少是数周实机迭代。
2. **数值行为保真**。SIFT 随机向量、模板匹配亚像素、坐标换算浮点序——任何差异都会改变定位结果；需要建立 Python/C# 双跑对拍工具链才能安全切换。
3. **52k 行测试合同重写**。这是项目最大的质量资产。
4. **OCR/PP-OCRv5 管线重做**。onnxocr Python 封装的预处理/后处理逻辑需要逐段移植并验证识别结果一致。
5. **期间功能冻结**。双线作战必然拖垮两边。

## 七、推荐路径

**现在：** 不改写。按[开发计划](PROJECT_RELEASE_PLAN.md)完成清洗收尾、实机测试、首版发布。当前架构的已知痛点（CLR 宿主、代理绕行）都已有可工作补丁。

**发布后若仍要转 C#，推荐渐进路径而非整体重写：**

1. **第一阶段（收益最大、风险最小）**：只把 **skibo 宿主层**换成 C# 原生（WinForms + WebView2 + 本地 ASP.NET Core），Python 引擎作为子进程通过现有 REST/WS 契约服务。前端零改动，引擎零改动，实机行为零变化。这拿走了 80% 的部署收益，且引擎仍是 Python。
2. **第二阶段（可选）**：把 **src/core 捕获与输入**（3.7k 行，C# 优势区）迁入 C# 宿主进程，引擎通过共享内存/管道取帧。需对拍帧时序。
3. **第三阶段（仅当确有性能需求）**：逐模块迁移 map/autopilot，每迁一个模块跑一次实机 A/B。此阶段开始前必须已有双跑对拍框架。

**不推荐**：一次性把 6 万行引擎整体翻译成 C#。那等于同时重写产品＋重写全部测试＋重新验收，且失去"Python 版作为行为基准"的对拍能力。

## 八、与清洗目标的关系

改语言**不改变代码来源**。上游派生的算法结构翻译成 C# 仍然是派生。清洗的完成标准是当前[计划](PROJECT_RELEASE_PLAN.md)里定义的三件事：跨仓库查重归零（已达成）、死代码审计归零（进行中）、逐模块来源审查记录。C# 重写如果做，必须在清洗**完成之后**从干净基线起步，而不是借改写绕过清洗。

## 九、工具与生态清单（若启动）

- **OpenCvSharp4**：OpenCV 完整绑定（MIT），SIFT/matchTemplate 全覆盖
- **Windows.Graphics.Capture**：WGC 原生（现 windows_capture Python 包就是它的封装）
- **Microsoft.Extensions.Hosting**：替代 FastAPI 的服务生命周期
- **ASP.NET Core minimal API + WebSocket**：对齐现有 REST/WS 契约
- **OpenVINO C# API**：NuGet 官方
- **PaddleOCR**：PP-OCRv5 ONNX 直接用 OnnxRuntime（Microsoft.ML.OnnxRuntime）加载，绕开 Python 封装
- **Playwright .NET**：现有 UI 验收流可平移
- **xUnit + Verify**：替代 unittest 快照断言

## 十、本报告的边界

本报告基于静态代码盘点与依赖分析，未做 C# 原型验证。若决定启动，第一步应做"第二阶段预研"：用 C# 宿主＋Python 引擎的双进程骨架跑通一次 Mock 巡航，实测帧传递延迟后再评估是否继续。**本报告不构成改写决定；改写启动需用户单独授权，并视为新项目立项。**
