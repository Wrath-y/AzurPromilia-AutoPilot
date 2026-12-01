# AGENTS.md

给在本仓库工作的编码代理（Codex 等）的规则。

## 开工与续接入口

先读 `docs/PROJECT_RELEASE_PLAN.md` 的「当前接续卡」与阶段表，再按任务查：

- `docs/PROJECT_KNOWLEDGE_INDEX.md`：已有坐标、样本、实现、恢复点及消费者。
- `docs/DECISIONS.md`：用户决定与适用边界；不要重新争论已定事项。
- `docs/KNOWN_ISSUES.md`：未解决问题、失败证据及防退化教训。

按需读现行文档，不恢复已清理的历史专题。开工核已有代码与调用；收尾只更新当前状态、有效约束和未解决问题，不追加聊天流水、日期报告或重复TODO。总计划是唯一进度总账，完成事项移除。最新用户明确指示优先；文档不扩大操作授权。

行为优化遵循 `docs/OPTIMIZATION_MODULE_POLICY.md`：先核可复用源码机制，独立实现；新变体登记 `src/experiment_registry.py` 的选择、版本、理由、正负成本与预期/已测评分。必须可独立回退、记录实际组合；未实现/缺资源不能假启用，未测不能用0分代替。默认做有界离线对照，禁止为测量擅自改生产控制节拍。

## 前端工作

涉及前端改动时必读：

1. `docs/frontend/TASKS.md` —— 任务卡，按编号一次做一张
2. `docs/frontend/DESIGN.md` —— 视觉与交互规范，所有界面改动以它为准
3. `docs/frontend/PLAN.md` —— 架构、目录、开发流程

2026-11-13用户已明确授权R1：退役第一/二代界面及Qt专属依赖，只保留`app_desktop.py`当前桌面端。删除前核对引用并保存退役副本；当前后端仍用到的API、契约、MockRuntime和引擎工具不能随旧UI误删。

## 常用命令（Windows PowerShell，项目根目录）

```powershell
# 后端（契约替身，不发游戏输入）
.venv\Scripts\python.exe -B app_desktop.py --serve-only --port 8765 --token dev
# 前端
cd frontend; npm run dev          # http://localhost:5173/?t=dev
cd frontend; npm run build        # 类型检查 + 生产构建
# 离线测试（逐文件新进程、限内存；不要直接跑 unittest discover）
.venv\Scripts\python.exe -B tools\check_offline.py --pattern "test_*.py" --memory-mb 768
```

## 必须遵守

- **绝不发送真实游戏输入**。开发与测试只用 `MockRuntime`（默认）；不要运行 `app_desktop.py --real`、`app.py`（不带 `--simulate`），不要调用 pynput / win32 输入 API。
- **不改写用户数据**：`configs/`、`special_kibo_outputs/`、`checkpoints/`、`logs/`、`cache/` 是用户运行数据。测试一律用临时目录副本。
- 每张任务卡完成后运行 `npm run build`，有后端改动再跑相关离线测试；失败就修，不要跳过。
- 新增依赖固定精确版本（Python 用 `uv add 包==版本`，npm 写精确版本号），只用 MIT / BSD / ISC / Apache-2.0 等宽松许可；引入 GPL / LGPL / AGPL 或无许可证的包之前先停下来问用户。
- 前端：用 Tailwind 语义类和 `src/components/ui/` 的组件；REST 读取集中在 `src/lib/queries.ts`；后端字段变动同步改 `src/lib/types.ts`。不要引入新的 UI 组件库、CSS-in-JS 或状态库。
- 后端：业务逻辑放在 `Api` / `ViewerData`，`skibo/server/app.py` 只做路由与校验。所有写操作走 POST/DELETE（会被令牌中间件保护）；只读模式（`api.readonly`）下不写盘。
- 代码注释与界面文案用中文，与现有代码保持一致。
- 不确定的行为（尤其引擎字段含义）先在任务书「未决问题」里记录，不要编造。

## 不要做

- R1已获用户确认；旧UI/Qt删除严格限于已核引用的退役范围，不删除用户数据、来源审计或当前共用业务代码。
- 不要修改 `release-policy.json` 的 commercial 批准状态，不要编造许可证或授权记录（见 `docs/COMMERCIAL_RELEASE.md`）。
- 不要把令牌校验、Host 校验关掉来"方便调试"；开发期用 `--token dev`。
