<div align="center">

# AzurPromilia-AutoPilot (APAP)

_飞遍星原，记录每一次特别的发现。_

[![Version](https://img.shields.io/badge/Release-v0.2.0--75.4-6366F1)](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/latest)
![Windows](https://img.shields.io/badge/Windows-10%20%2F%2011-0078D4?logo=windows)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-AGPL--3.0--only-blue)

[![QQ群](https://img.shields.io/badge/QQ%E7%BE%A4-1126835067-12B7F5?logo=qq&logoColor=white)](https://qm.qq.com/q/CRAQ5MlAXK)

面向《蓝色星原：旅谣》（Azur Promilia）的自动巡航、特殊奇波 / 奇波蛋实时识别与地图航线工作台。

</div>

---

## ✨ 核心功能

- **纯图像识别原理**：本软件完全基于屏幕截图、图像识别（CV / OCR）与前台键鼠模拟实现，**不读取或修改游戏内存、不注入游戏进程、不篡改游戏文件**。
- **自动巡航与跟飞**：支持按预设或录制航线自动传送、起飞、升降与巡航，实时展示当前位置、航迹与扫描覆盖范围。
- **特殊奇波 & 奇波蛋识别**：巡航过程中持续检测小地图目标，自动保存发现证据图、关联固定刷新点并记录巡航统计报告。
- **地图与航线工作台**：支持新芽山谷与弗利斯城邦两张大地图，提供点位检索、图层筛选、航线录制/编辑与导入导出。
- **内置 GitHub 更新与资源管理**：软件内支持从 BWIKI 一键在线下载地图底图，亦可在「关于与诊断」页直接检查更新、下载并一键覆盖安装重启（自动保留已有大地图与个人配置）。

---

## 🚀 快速开始（推荐：解压即用）

> **运行要求**：Windows 10 / 11、游戏分辨率 **`1920×1080`**、游戏内小地图设为 **北向锁定**，并安装 [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/)（Win11 通常自带）。

1. 前往 [**Releases**](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/latest) 下载最新的压缩包（如 `AzurPromilia-AutoPilot-v0.2.0-75.4.zip`），解压到不含特殊字符的独立目录。
2. 双击 **`APAP-实机.exe`**（需要管理员权限以便向游戏窗口发送控制输入）启动软件。
3. **准备大地图底图（二选一）**：
   - **方式 A（软件内一键下载）**：在软件左侧进入 **「设置 → 运行资源」**，点击下载新芽山谷 / 弗利斯地图（来自 BWIKI）。
   - **方式 B（GitHub 手动下载）**：前往 [**公测大地图资源包 (OBT)**](https://github.com/xeKapw/AzurPromilia-AutoPilot/releases/tag/obt) 下载 `sprout_valley.png` 与 `felis.png`，放入解压目录下的 **`assets\map\`** 文件夹，重启软件即可：
     ```text
     AzurPromilia-AutoPilot-v0.2.0-75.4\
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

---

## 💬 交流与反馈

- **官方交流 QQ 群**：**`1126835067`**（[点击直接加群](https://qm.qq.com/q/CRAQ5MlAXK)）
- **问题反馈**：请在 [Issues](https://github.com/xeKapw/AzurPromilia-AutoPilot/issues) 或群内反馈，建议附上软件「关于与诊断」页中的**脱敏摘要**与复现步骤（切勿泄露本机路径或个人账号信息）。
- **版本更新**：可在软件左侧「设置 → 关于与诊断」点击 **「检查更新」**，直接获取并下载 GitHub Releases 最新版本。

---

## ⚖️ 版权声明与开源许可

- **开源协议**：本项目源代码采用 [**GNU AGPL-3.0-only**](LICENSE) 协议开源，第三方开源组件保留各自原许可（详见 [NOTICE](NOTICE) 与 [LICENSES](LICENSES/README.md)）。
- **游戏素材版权**：**所使用的游戏图片、动画、音频及原文文本，其版权均属于上海蛮啾网络科技有限公司。**
- **地图资料来源**：[BWIKI 新芽山谷大地图](https://wiki.biligame.com/ap/%E6%96%B0%E8%8A%BD%E5%B1%B1%E8%B0%B7%E5%A4%A7%E5%9C%B0%E5%9B%BE)、[BWIKI 弗利斯大地图](https://wiki.biligame.com/ap/%E5%BC%97%E5%88%A9%E6%96%AF%E5%A4%A7%E5%9C%B0%E5%9B%BE)。
- **免责声明**：本项目为免费、非官方开源学习与辅助工具，不提供任何形式担保，不保证账号安全；请自行了解并遵守游戏用户协议。
