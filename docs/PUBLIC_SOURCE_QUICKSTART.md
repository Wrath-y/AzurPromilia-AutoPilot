# 源码启动

Windows，Python 3.12，uv，Node 22.13+（22.x）或24+，Microsoft Edge WebView2 Runtime。

```powershell
uv sync --locked
.\tools\frontend.ps1 ci
.\tools\frontend.ps1 run build
.venv\Scripts\python.exe -B app_desktop.py
```

默认Mock：不连接游戏、不发输入。资源清单仍未配置，空资源只能查看界面；资源页不是已完成的联网安装承诺。

公开纯源码不附带品牌 PNG/ICO；缺少这些文件时，界面显示 `AP` 文字占位，桌面窗口使用系统默认图标。这是预期回退，无需为此上传私有品牌资源。

真实游戏运行需用户自行准备来源可核的地图、独立识别模板和OCR模型，确认1920×1080、北向锁定小地图，并在用户主动操作下使用管理员权限显式添加 `--real`。进入界面后仍需手动开始；开发助手不得代为执行真实输入。当前没有合格的完整资源侧包，不建议将旧内部包用于新版本验收。

前端检查：

```powershell
.\tools\frontend.ps1 run typecheck
.\tools\frontend.ps1 run lint
.\tools\frontend.ps1 run build
.venv\Scripts\python.exe -B tools\check_offline.py --pattern test_server_contracts.py --memory-mb 768
```

日常只跑相关测试，单线程、低优先级、限内存；不要直接整仓unittest discover。不要读取或公开token/.env，不关闭Host/令牌校验。

构建入口 `tools/build_desktop.py`，只在新输出目录生成；当前未提供正式安装器。资源与数据根说明见[资源流程](FIRST_RUN_RESOURCES_20261113.md)，行为与支持限制见[已知问题](KNOWN_ISSUES.md)。
