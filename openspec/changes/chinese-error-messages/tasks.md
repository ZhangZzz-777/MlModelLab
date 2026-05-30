# Tasks: Chinese Error Messages

## Implementation

### 1. `app.py` — 弹窗与状态栏消息
- [x] 翻译 `_show_error` 调用的所有英文消息（~10 处）
- [x] 翻译 `_show_info` 调用的英文消息（~2 处）
- [x] 翻译状态栏/进度文本（~4 处）
- [x] 翻译弹窗标题 `"Error"` → `"错误"`、按钮 `"OK"` → `"确定"`
- [x] 翻译 O(N²) 复杂度警告消息

### 2. `model_handler.py` — 导入错误异常
- [x] 翻译 XGBoost 未安装提示
- [x] 翻译 LightGBM 未安装提示
- [x] 翻译 UMAP 未安装提示

### 3. `time_series.py` — 时序数据校验异常
- [x] 翻译日期解析失败消息
- [x] 翻译数据量不足消息
- [x] 翻译滞后变换无有效行消息
- [x] 翻译递归预测维度不匹配消息

### 4. `algorithms/__init__.py` — 控制台 warning
- [x] 翻译 Task type mismatch warning
- [x] 翻译 Failed to load algorithm config warning

## Verification

- [x] `test_params.py` 通过 — ALL TESTS PASSED
- [ ] 手动启动 GUI，触发典型错误场景，确认弹窗显示中文
