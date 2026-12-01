# 奇波蛋多帧采样与显式只读识别

默认仍为纯采样。新增 `-Recognize existing|shadow|eggtrial` 才在关闭捕获后识别，`-View` 才打开已有默认 Mock 桌面；没有新增页面采样按钮。

优先使用 `sample_egg_frames.ps1` 启动器。默认生成合成 Mock 帧；只有用户显式加 `-Real`，才只读查找唯一 AzurPromilia 游戏窗口，并把固定 HWND 传给 Python 的 `--real --hwnd`。用户无需自行查找句柄。

脚本不发送键鼠输入，不聚焦窗口，不启动任务引擎或导航，不移动玩家，不修改 configs、历史发现或检测策略。以下命令均由用户手动执行。

每次启动只采 **一批 6 秒、4fps、最多 24 帧**，不提供 `-Count`，不自动重复采样。每个时隙只尝试一次。保存固定 **1920×1080** BGR 全帧，以及固定小地图裁剪 `[34, 13, 254, 233]`（220×220）。分辨率、窗口句柄、进程身份或客户区几何变化时停止，不切换窗口，不拉伸截图。

## 默认 Mock 演练

在 PowerShell 中先进入项目根目录（包含 `app_desktop.py` 和 `tools/` 的目录），再执行本文命令。启动器自动使用项目 `.venv\Scripts\python.exe`，不需要激活虚拟环境或新增依赖。

```powershell
& '.\tools\sample_egg_frames.ps1'
```

默认 Mock 不查询游戏窗口，也不进行真实截图。产物是合成样例，不能作为游戏检测证据。

启动器会打印输出目录的**绝对路径**。每次在项目根目录下的 `out/` 中创建带 UTC 时间和随机后缀的新子目录，不复用现有目录；相对布局如下：

```text
out/egg-frame-samples/<UTC时间>-<随机后缀>/
```

目录由 Python 独占创建，即使同名目录为空也会拒绝覆盖。启动器向 Python 传递的解释器、脚本和输出路径均为绝对路径，并使用 `-I -B`。

## 用户手动采真实帧

1. 用户自己移动到 **(246, 2387) 蛋附近**，停稳并保持视角，使世界蛋/浮标和左上小地图尽量同时可见。此坐标只是人工采样位置提示，不作为程序推导出的蛋坐标。
2. 用户自己停止巡航/自动任务，设置游戏客户区为 **1920×1080**，保持游戏窗口可见、未最小化，并关闭额外的游戏窗口。脚本不会调整分辨率、激活窗口或移动角色。
3. **由用户自己运行**下面命令，无需填写 HWND。

   ```powershell
   & '.\tools\sample_egg_frames.ps1' -Real
   ```

   启动器只读枚举 AzurPromilia 进程的可见顶层窗口。多个窗口时打印 PID、HWND、窗口类、最小化状态和标题，然后退出；不会按照前台状态、面积或列表顺序挑选。没有窗口、窗口最小化或唯一窗口不是 `UnityWndClass` 时也会拒绝。用户手动处理后可再次运行，不会自动重试。

   唯一可用窗口的 HWND 会固定传给 `ScreenCapture`。Python 在每次截图前后核对窗口/进程身份及客户区几何，绑定后不重新查找其它窗口。默认使用 WGC 源时间戳，初始化或读帧失败按缺帧/失败报告。

   **2026-11-09实采补充：** 本机WGC出现连续两批仅首帧、后续空帧；再次复现还出现关闭未确认。暂未证明底层根因，未修改巡航共享截图策略。可显式选择独立GDI整轮，已在同一窗口得到24/24帧且蛋的呼吸动画确实变化：

   ```powershell
   & '.\tools\sample_egg_frames.ps1' -Real -Backend gdi
   ```

   **2026-11-11纯BitBlt补充：** Python入口现支持`--backend bitblt`，跳过WGC和PrintWindow；本机只读6秒24/24帧已核，关闭确认正常。`gdi`仍是PrintWindow优先；采样默认仍为wgc，应用默认设置不改变独立采样命令。免PS签名入口：

   ```powershell
   & '.\.venv\Scripts\python.exe' -I -B '.\tools\sample_egg_frames.py' --real --auto-window --backend bitblt
   ```

   同批不自动换后端。每帧`capture_status`保留实际后端、等待和错误；GDI时间表示抓取开始，`capture_time_basis=gdi_acquisition_start_to_unix_estimate`，不能当作WGC呈现源时间。完整帧数量也不证明游戏内容有变化，仍须审核原图。

4. 保持视角约 6 秒，查看输出目录里的 `contact-sheet.png` 和 `summary.json`。把**整个新目录**（包括 `frames/`、`minimap/`）交给主代理核验。不要只提交拼图；原始全帧及采集时间是核验依据。不带 `-Recognize` 时，输出只含采样，时序检测保持关闭。

`Ctrl+C` 会停止并保留已采证据及未完成状态。默认纯采样的退出码 `0` 只表示本批所有计划帧成功落盘；退出码 `2` 表示启动拒绝、有缺帧或中止，不代表检测失败/成功。不带 `-View` 时启动器不打开查看器，也不自动执行下一批。

## 可选的小地图声明与 camera_up 人工采样

Python `--minimap-mode north_up|camera_up`、`--map-id <地图标识>`、`--sample-scenario stationary_turn|icon_dense_turn|moving_turn` 对应 PowerShell 的 `-MinimapMode`、`-MapId`、`-SampleScenario`。三个参数都可用于纯采样，不需要 `-Recognize` 或 `-DataRoot`；地图只记声明，不读取地图资源。省略模式时保持未知（`null`），既不假设当前游戏为 `north_up`，也不替历史样本补造朝向。场景不限制操作、不自动触发转向或移动。

| 场景值 | 人工采样分类 |
|---|---|
| `stationary_turn` | 角色静止、用户手动转镜头 |
| `icon_dense_turn` | 图标密集区域、用户手动转镜头 |
| `moving_turn` | 用户手动移动并转镜头 |

**实验第一停点仅记录样本元数据。** 选择 `camera_up` 时，用户需先自行把游戏小地图设置为**镜头朝向**；**A 方案仍需要锁定方向**。脚本会显示此说明，但不会读取、验证或切换这些设置，不会自动转镜头、移动玩家或新增飞行选项。模式和地图都是未经验证的用户声明，不能当作实测方向或可信位置。

仅用户按实验安排手动执行，例如一批静止转镜头采样。若PowerShell提示`.ps1`未签名，直接运行项目Python入口即可，**无需更改系统或用户执行策略**：

```powershell
& '.\.venv\Scripts\python.exe' -I -B '.\tools\sample_egg_frames.py' --real --auto-window --backend gdi --minimap-mode camera_up --map-id felis --sample-scenario stationary_turn
```

`--auto-window`仅在显式`--real`时只读枚举唯一AzurPromilia窗口；多个、最小化或非Unity窗口拒绝，不按前台/窗口大小选择。捕获仍固定绑定该HWND，后续身份/分辨率校验不变。也保留原`--hwnd`精确绑定和PS入口（本机允许脚本执行时）：

```powershell
& '.\tools\sample_egg_frames.ps1' -Real -Backend gdi -MinimapMode camera_up -MapId felis -SampleScenario stationary_turn
```

仍为单批 6 秒、4Hz、最多 24 帧，窗口绑定、源时间、关闭确认、磁盘与图像缓冲预算不变。**4Hz 仅用于离线几何分析，不能据此承诺控制延迟或实时闭环性能。** 此阶段不提供模型、页面入口或新的导航方案。

`camera_up` 不能传给本工具的旧 `--recognize` / `-Recognize` 链（包含 `existing`、`shadow`、`eggtrial`），`--replay-only` 也一样；只支持 `north_up` 或未知模式，拒绝在捕获和创建输出前发生。`camera_up` 的后续分析交给独立实验回放工具，本采样器不切换识别链。

## 显式采完 → 识别 → 发现页查看

以下仍由用户手动在项目根目录执行。示例中的 `用户填写的数据根绝对路径` 是占位符，须替换为实际地图/已安装模型的数据根；`DataRoot` 只用于读取指定 `assets/map/<MapId>.json` 和 `models/perception/<ModelRef>/`，不读取或保存配置、令牌。地图来自用户显式选择，并不证明素材实际位于该地图。

一条现有 PS 入口命令，真实只读采样后执行现有识别并打开已有默认 Mock 桌面：

```powershell
& '.\tools\sample_egg_frames.ps1' -Real -Backend gdi -Recognize existing -DataRoot '用户填写的数据根绝对路径' -MapId felis -View
```

省略 `-Real` 是合成 Mock 演练，不能当游戏检测证据。`-View` 只调用已有 `app_desktop.py --data-root <新结果根>`，不传 `--real`；在打开的桌面中选择指定地图和“发现”页。没有新增页面采样按钮，不把页面按钮标为完成。

试用模型须明确选择一次 `shadow` 或 `eggtrial`，并填写真实已安装模型标识；不自动连跑三模式、不回退 `existing`：

```powershell
& '.\tools\sample_egg_frames.ps1' -Real -Backend gdi -Recognize eggtrial -DataRoot '用户填写的数据根绝对路径' -MapId felis -ModelRef '已安装的模型目录名' -View
```

- `existing`：仅现有检测，禁止附带 `ModelRef`，不加载模型。
- `shadow`：现有正式记录加同帧试验对照；模型确认仅出现在试验区，不写作正式模型蛋。
- `eggtrial`：复用 `EggTrialProcessor → EggTrialProvider → EggTrialSession → DiscoveryJournal`，只替换小地图蛋来源；模型缺失、初始化/推理 error 明确失败，不自动恢复旧小地图蛋。
- `-ResultRoot` 可指定**尚不存在**的独占结果根，默认 `out/egg-discoveries/<UTC>-<随机后缀>/`。结果根必须与采样源分离，不能写入已有配置、模型、地图及运行数据目录。整个源目录只读。
- `-ReplaySource '<旧采样目录>'` 配合 `-Recognize` 可直接处理旧 `summary.json`，不采集、不重编码、不修改源帧；不能与 `-Real` 同用。对应 Python 是 `--offline <目录> --replay-only --recognize ...`。

标准结果布局如下；`eggs.json` 即使零发现也存在。只复制所选地图的小型白名单元数据，不复制地图图片、模型、路线、配置或 token；地图底图可选缺失在报告中明确说明。

```text
<新结果根>/
  assets/map/<MapId>.json
  checkpoints/short_full_patrol/readonly-<run>/
    summary.json
    source-manifest.json
    eggs.json
    egg_evidence/
    perception_trial/summary.json
    perception_trial/difference-NNN.png   # 仅生产链实际保留的有界证据
```

每帧保留原 `capture_timestamp` 与原 `capture_time_unix`。已审核的非实时映射是“原源时刻＋原 frame_age_ms（旧清单缺省记 0）＋本帧真实计算 elapsed”，不会换成当前时间，不改 0.75 秒、0.35 秒及 0.15 秒生产预算。PNG 解码和前一帧落盘不算实时帧输送；报告明确 `readonly-sampling/replay`，不得用此回放推断真实 FPS、端到端延迟或自动巡航效果。

后处理逐张检查实际 SHA-256；新采样还核对清单声明的 `full_frame_sha256`。旧清单没有哈希时从实际字节建立本轮只读基线，并在完成时复查清单、原图、地图和模型。拒绝非法路径、链接、超大文件、重复/倒序来源及超过 24 帧/6 秒跨度的清单。单图最大 8MiB、源清单/地图各 1MiB；结果预算 256MiB，每来源最多 64 条发现，模型每帧保持生产 32 候选上限。

没有同源可信位姿时始终传 `pose=None, pose_error=None, pose_verified=False`；坐标保留未知，人工选地图、世界浮标或感知批次都不能当已验证坐标。报告分别列采集、提交、处理完成、消费、模型确认观测、实际写入观察、正式条目数。确认观测数、感知批次及真实蛋个体数不是同一件事。

**6 秒只限制采集窗口。** 模型初始化、推理、等待和落盘另计。捕获关闭未确认时不开始后处理；每帧宿主等待最多 5 秒，工作器关闭最多 0.5 秒，未确认如实失败。仅后处理阶段单核、BelowNormal、数值线程 1，退出恢复本进程亲和性/优先级/线程环境；直接 Python 入口同样执行。采集不新增单核限制，独立查看器不继承后处理限制。

识别返回码 `0` 表示整个请求处理完成，不表示发现了蛋、准确率通过或每帧都获模型准入；时效/节拍/计算预算拒绝分别保留在生产诊断。返回码 `2` 表示采集不全、来源/模型错误、关闭或落盘失败；已有部分证据保留，不覆盖后重试。标准报告用 `status=readonly_sampling_complete|readonly_sampling_incomplete`、`processing_status` 与 `recognition_finalized` 描述识别；既有巡航 `finalized=False`，不会替换巡航的“上一轮结果”。

## 输出字段和资源上限

- `frames/frame-NNN.png`：全帧，不画检测结果。
- `minimap/frame-NNN.png`：同帧固定位置裁剪。
- `contact-sheet.png`：每格包含全帧缩略图、小地图和帧号/源时间戳；缺帧格标明原因。
- `summary.json`：计划数、实际保存数、缺失数、`complete`、停止原因、窗口身份、每个时隙的状态和输出路径；兼容原 `schema: 1`，新增以下批次共享字段，不在每帧重复。
- `minimap_mode`：`north_up` / `camera_up` / `null`；默认 `null` 表示 unknown。
- `map_id`：可选用户地图声明，默认 `null`；`sample_scenario`：上述三个场景之一，默认 `null`。
- `mode_basis`：有明确模式时为 `user_declared_unverified`；未知模式为 `null`。不由图像自动判断，不声明设置已验证。
- 直接调用 `sample_frames(..., minimap_mode=None, map_id=None, sample_scenario=None)` 可传相同声明；旧调用无需改动。非法声明和离线冲突在读取帧、创建输出前拒绝。
- 每帧 `capture_timestamp` 保留原始源时间戳；真实模式中它属于 `perf_counter`/QPC 时钟域。`capture_time_unix` 是启动时一次性时钟映射得到的墙钟估计，并明确标记 `capture_time_basis=perf_counter_to_unix_estimate`。消费时间、文件 mtime 不会覆盖源时间戳。
- 重复源时间戳、倒序帧、无源时间戳、过期帧、窗口变化及缺帧都不会计入成功数，也不会追加采样把失败填成成功。
- Python `main()` 使用 `cv2.setNumThreads(1)` 限制 OpenCV 工作线程。
- 默认磁盘预算 192MiB，最多允许 256MiB；Python CLI 的 `--disk-mb` 可调低。写原图前预留拼图和摘要空间。
- 默认图像工作缓冲预算 96MiB，最多允许 128MiB；Python CLI 的 `--memory-mb` 控制预估工作缓冲准入。流式处理只保留当前帧、编码临时数据及固定拼图，不把 24 张全帧积存在内存。该预算不包含 Python、OpenCV 和原生捕获库自身常驻内存，不是操作系统级进程内存限制。
- PowerShell 启动器固定单批 6 秒、4fps。直接使用 Python 时，`--seconds` 可缩短到 6 秒以下，`--fps` 可降低到 4 以下；不能通过参数扩大时长、帧率或 24 帧上限。

## 从已有帧目录离线整理

已有采样输出目录可直接作为 Python CLI 输入。默认会在项目 `out/egg-frame-samples/` 下创建另一全新目录；输入文件只读，不改旧截图、清单或源时间戳。先进入项目根目录，再把下面的 `用户填写的已有采样目录绝对路径` 占位符替换成已有采样目录的绝对路径，不要从下载/解压出的帧目录启动解释器。

```powershell
& '.\.venv\Scripts\python.exe' -I -B '.\tools\sample_egg_frames.py' --offline '用户填写的已有采样目录绝对路径'
```

Python CLI 也支持 `--output` 指定另一个**尚不存在**的绝对路径；离线输出不得位于源目录内。

`OfflineSource` 从原 `summary.json`（或 `frames.json`）继承 `minimap_mode`、`map_id`、`sample_scenario`。原模式字段缺失、`null` 或 `unknown` 都保持未知；不能通过 `--minimap-mode` 给未知旧素材补造已知模式，也不能把原 `north_up` 声明改成 `camera_up` 或反向覆盖。重复传相同声明可以接受。地图/场景仅在原记录缺失时允许显式补录，已有非空声明的冲突覆盖会拒绝。旧识别仍要求显式 `--map-id`，它不得与原已知地图冲突。所有拒绝均在读取 PNG、捕获或创建输出之前；原清单和帧保持只读。

普通已有帧目录需附 `frames.json`（最多 24 项），记录原始采集时间和帧路径。示例结构如下；数值应来自原采集记录，不能照抄或用文件时间补造。

```json
{
  "capture_clock": "perf_counter",
  "window_identity": {"hwnd": 123456, "pid": 2345},
  "frames": [
    {
      "file": "frame-001.png",
      "capture_timestamp": 12345.125,
      "capture_time_unix": 1794123456.125,
      "capture_time_basis": "original_capture_metadata",
      "sequence": 1
    }
  ]
}
```

离线模式只接受固定 1920×1080 PNG，单张输入不超过 8MiB，清单不超过 1MiB；拒绝越界路径和符号链接。没有已知墙钟时间可以省略 `capture_time_unix`，结果保留 `null`；没有原始 `capture_timestamp` 的图片保留为未计数条目，不生成假时间，也不会被算成成功帧。缺失文件同样保留缺帧状态。
