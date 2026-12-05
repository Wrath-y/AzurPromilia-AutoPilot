<div align="center">

# AzurPromilia-AutoPilot (APAP)

_飞遍星原，记录每一次特别的发现。_

[![Version](https://img.shields.io/badge/Release-v0.2.6--83-6366F1)](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/latest)
![Windows](https://img.shields.io/badge/Windows-10%20%2F%2011-0078D4?logo=windows)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-AGPL--3.0--only-blue)

[![QQ群](https://img.shields.io/badge/QQ%E7%BE%A4-1126835067-12B7F5?logo=qq&logoColor=white)](https://qm.qq.com/q/CRAQ5MlAXK)

面向《蓝色星原：旅谣》（Azur Promilia）的自动巡航、特殊奇波 / 奇波蛋实时识别与地图航线工作台。

</div>

---

## ✨ 核心功能

- **纯图像识别原理**：本软件完全基于屏幕截图、图像识别（CV / OCR）与前台键鼠模拟实现，**不读取或修改游戏内存、不注入游戏进程、不篡改游戏文件**。
- **跨地图多线连续巡航与 900 速动态高度校准**：支持跨新芽山谷与弗利斯城邦一键连跑多条已勾选航线；边飞边调升降时长按 900 速基准与实时 HUD 面板速度、饱食度状态动态换算，并接入官方传送点落地朝向表减少开跑偏航。
- **常驻扫描与独立覆盖浮窗**：自由探索时可在后台持续识别特殊奇波与奇波蛋，并在底部常驻扫描旁直接切换 `关闭 / 60m / 90m` 覆盖圈；范围内刷新点与奇波蛋自动计入「今日已访问」（与自动巡航共用每日进度，北京时间 04:00 准时清空），开启巡航时自动关闭防冲突。
- **两层区域发现与四档证据记录**：结合小地图闪烁特征、轻量 CNN 分类与 3D 浮标距离持续识别目标，邻近多点位线索自动合并为区域发现大图标；支持已确认 / 疑似 / 未知记录管理、证据图导出与奇波蛋消失自动标记。
- **骑乘状态感知与陆空混合航线**：支持「退出骑乘」「骑乘」航点动作及 78m 快速扫描刷新，提供 2D/3D 地形航线规划、批量勾选/排序/隐藏与社区航线库导入导出。
- **多源地图下载与一键自动更新**：软件内支持从 **BWIKI（默认）**、**promilia.wiki**、**GitHub Release** 一键下载并校验大地图底图，亦可在「设置 → 关于与诊断」直接检查更新并一键覆盖升级重启（自动保留已有大地图、个人配置与路线记录）。

---

## 🚀 快速开始（推荐：解压即用）

> **运行要求**：Windows 10 / 11、游戏分辨率 **`1920×1080`**、游戏内 **小地图锁定模式** 为 **锁定方向**，并安装 [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/)（Win11 通常自带）。

1. 前往 [**Releases**](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/latest) 下载最新的压缩包（如 `AzurPromilia-AutoPilot-v0.2.6-84.zip`），解压到不含特殊字符的独立目录。
2. 双击目录中唯一的 **`APAP-实机.exe`**（需要管理员权限以便向游戏窗口发送控制输入）启动软件。
3. **准备大地图底图（二选一）**：
   - **方式 A（软件内一键下载）**：在软件左侧进入 **「设置 → 运行资源」**，选择下载源（默认 **BWIKI**，也可切换 **promilia.wiki** 或 **GitHub Release**），勾选新芽山谷 / 弗利斯地图一键下载。
   - **方式 B（GitHub 手动下载）**：前往 [**公测大地图资源包 (OBT)**](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/tag/obt) 下载 `sprout_valley.png` 与 `felis.png`，放入解压目录下的 **`assets\map\`** 文件夹，重启软件即可：
     ```text
     AzurPromilia-AutoPilot-v0.2.6-84\
     └── assets\
         └── map\
             ├── sprout_valley.png
             └── felis.png
     ```
     > 如需历史三测底图归档，可前往 [**三测大地图资源包 (CBT3)**](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/tag/cbt3)。

---

## 🛠️ 从源码运行

需提前准备 Python 3.12（推荐 [uv](https://docs.astral.sh/uv/)）、Node.js 22+ 与 WebView2 Runtime：

```powershell
git clone https://github.com/xeKapw/AzurPromilia-AutoPilot.git
cd AzurPromilia-AutoPilot
uv sync --locked
.\tools\frontend.ps1 ci
.\tools\frontend.ps1 run build
.venv\Scripts\python.exe -B app_desktop.py
```

- 默认以演示模式启动（不连接游戏）。
- 实机运行请以管理员权限添加 `--real` 参数启动，并按上方说明准备好大地图底图。

### 本机 Agent 巡航接口

启动 APAP 时用 `--port` 指定固定端口，并在启动环境中设置 `KIBO_TOKEN`。Agent 连接同一台机器的 `http://127.0.0.1:<端口>`，写请求携带 `X-Kibo-Token` 请求头。工具定义见 `/openapi.json`。

1. 用 `GET /api/maps` 获取地图 ID，再用 `GET /api/maps/{mid}/routes` 查询对应的路线 ID。
2. 调用 `POST /api/maps/{mid}/patrol/selection`，传入 `{"route_ids": ["路线ID"]}`，一次设定执行地图和勾选路线。
3. 确认 `GET /api/gates` 返回的各项检查通过，再用相同地图和路线列表调用 `POST /api/maps/{mid}/patrol/start`。两个接口都要求至少传一条路线。启动成功表示引擎接受请求，实际进度可用 `GET /api/snapshot` 查询。如需停止，调用 `POST /api/engine/stop`。

---

## 💬 交流与反馈

- **官方交流 QQ 群**：**`1126835067`**（[点击直接加群](https://qm.qq.com/q/CRAQ5MlAXK)）
- **问题反馈**：请在 [Issues](https://github.com/xeKapw/AzurPromilia-AutoPilot/issues) 或群内反馈，建议附上软件「关于与诊断」页中的**脱敏摘要**与复现步骤（切勿泄露本机路径或个人账号信息）。
- **版本更新**：可在软件左侧「设置 → 关于与诊断」点击 **「检查更新」**，直接获取并下载 GitHub Releases 最新版本。

---

## ⚖️ 版权声明与开源许可

- **开源协议**：本项目源代码采用 [**GNU AGPL-3.0-only**](LICENSE) 协议开源，第三方开源组件保留各自原许可（详见 [NOTICE](NOTICE) 与 [LICENSES](LICENSES/README.md)）。
- **游戏素材版权**：**所使用的游戏图片、动画、音频及原文文本，其版权均属于上海蛮啾网络科技有限公司。**
- **第三方地图与资料来源**：[BWIKI（哔哩哔哩游戏 Wiki）](https://wiki.biligame.com/ap/)、[promilia.wiki](https://promilia.wiki)。
- **免责声明**：本项目为免费、非官方开源学习与辅助工具，不提供任何形式担保，不保证账号安全；请自行了解并遵守游戏用户协议。
