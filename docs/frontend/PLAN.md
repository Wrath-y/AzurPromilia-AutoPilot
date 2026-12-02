# 前端架构入口

```text
app_desktop.py → pywebview/WebView2 → frontend/dist
              → uvicorn → skibo/server/app.py
                         → Api / ViewerData / MockRuntime或真实引擎
```

React19、TypeScript、Vite6、Tailwind4、Leaflet CRS.Simple、TanStack Query、Zustand。只复用现有组件和依赖。

| 目录 | 职责 |
|---|---|
| `frontend/src/lib/` | API/查询、类型、WebSocket、配置队列与纯业务投影 |
| `frontend/src/stores/` | UI偏好和引擎快照 |
| `frontend/src/components/ui/` | 语义基础组件 |
| `frontend/src/components/shell/` | 导航、常驻地图外壳、面板、准备提示 |
| `frontend/src/features/` | 巡航/航线/发现/记录/设置/资源等页面 |
| `skibo/server/` | Host/token受保护REST/WS；业务在Api而非路由 |
| `viewer/` | 记录、地图、覆盖与发现投影 |

地图中心世界原点、Y向上；坐标与瓦片投影复用已有CRS，不改底图像素即假定新尺度。数据根、程序资源根与源码根分离；readonly不持久写用户数据。

开发/构建命令见[源码启动](../PUBLIC_SOURCE_QUICKSTART.md)，设计见[DESIGN](DESIGN.md)，当前任务见[TASKS](TASKS.md)。前端变更需相关组件脚本、lint、TypeScript和build；涉及真实交互另做GUI验证，不用合成测试冒称鼠标验收。
