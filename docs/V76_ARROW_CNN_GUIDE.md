# v76 箭头朝向微型 CNN 交接与训练指南

> 当所有路线实机跑完、准备开始训练并接入箭头朝向 CNN 时，直接按本指南执行即可，无需重新梳理上下文。

## 1. 既定设计约束（务必保留）
- **地图底图固定**：无白天/黑夜色温变化；
- **小地图半透明**：背景会透出 3D 场景渐变/色块；
- **中心箭头永不被遮挡**：样式固定且跨所有未来新地图通用，因此只训一套全局通用的轻量 CNN；
- **零重型依赖**：使用纯 NumPy 微型卷积回归网络 `TinyArrowRegressor`（`src/perception/arrow_cnn.py`），输入 `[batch, 3, 32, 32]`，输出 `(sin θ, cos θ)`，权重保存为 `.npz`（~30–60KB），CPU 单帧推理 `< 0.5ms`。

## 2. 样本目录约定（在 `v76/ready/code/datasets/arrow_cnn/` 下）
1. **干净箭头模板**：`datasets/arrow_cnn/arrow_sprite.png`（带透明通道或纯黑底，朝向 0°；如未提供可从真机截图抠取或从 `checkpoints/箭头.png` 制作）。
2. **全地形底图来源**：直接读取 `assets/map/` 下的全套大地图底图（新芽山谷 + 弗利斯城邦），训练脚本自动随机裁切黄土、草地、深林、水域、雪地、城邦等背景，并叠加随机色相抖动与半透明 3D 渐变模拟未来新地图。
3. **真机困难样本（可选但强烈推荐，100–300 帧即可）**：
   - 存放目录：`datasets/arrow_cnn/real/`
   - 索引文件：`datasets/arrow_cnn/real/manifest.jsonl`，每行一条：
     ```json
     {"image": "frame_001.png", "heading_deg": 142.5, "map_id": "felis", "note": "snow_turn"}
     ```
   - 角度约定与 APAP `ArrowReader` 一致（世界方位角：东 0°，逆时针 0°–360°）。

## 3. 一键训练与验收命令
```powershell
cd D:\Code\Project-SPECIALkibo\APAP-Release-exe-release-i1jegz56\out\gemini-recorded-follow-v76\ready\code
..\..\..\..\.venv\Scripts\python.exe tools/train_arrow_cnn.py --out models/arrow_cnn.npz --samples 12000 --epochs 30
```
验收目标：
- 全地形合成验证集：MAE < 1.5°，P95 < 4.0°；
- 真机困难帧验证集（若提供）：MAE < 2.5°，无 180°/90° 翻转误判。

## 4. 下一步接入点
训练验收通过后，在 `src/autopilot/arrow.py` 的 `ArrowReader` 中新增可选权重加载（默认检查 `models/arrow_cnn.npz`）：
- 当 CNN 置信度（输出向量模长 `norm >= 0.75`）达标时直接输出 CNN 回归角；
- 未安装权重或置信度不足时无缝回退至现有规则读取器。
