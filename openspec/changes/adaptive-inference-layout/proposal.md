## Why

模型推理对话框中，输入/输出参数数量变化时，窗口布局使用固定高度值，导致参数少时结果区域占比过大、结果行在大量空白中显得窄小难以阅读。需要改为根据实际参数数量自适应计算区域高度。

## What Changes

- 推理对话框结果滚动区高度由固定 `180px` 改为根据输出参数数量自适应计算
- 推理对话框输入滚动区高度增加下限 `58px`，防止极端情况（0 输入）下输入区塌缩
- 窗口总高度随内容动态调整，参数少时窗口更紧凑，参数多时自动启用滚动

## Capabilities

### New Capabilities
- `adaptive-inference-layout`: 推理对话框布局根据输入/输出参数数量自适应，保证任意参数组合下结果区域比例协调、内容可读。

### Modified Capabilities
<!-- No existing capability specs to modify -->

## Impact

- 仅影响 `app.py` 中 `_do_inference()` 方法的布局计算逻辑（约 3 行公式）
- 不涉及 API、数据流、其他模块
- 窗口仍保持 `resizable(False, False)` 不可调整大小
- 参数多时滚动行为不变（`CTkScrollableFrame` 封顶 220px）
