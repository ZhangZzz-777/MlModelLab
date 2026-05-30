# Proposal: Chinese Error Messages

## What

将项目中所有面向用户的英文提示信息统一替换为简体中文，包括错误弹窗消息、状态栏文本、异常信息、弹窗标题和按钮标签。

## Why

项目已 95% 中文化（所有 UI 标签、算法名称、tooltip、参数描述均为中文），但目前存在约 45 条英文硬编码提示信息，造成用户体验不一致——用户看到的中文界面中会突然弹出英文错误提示。commit `fd23676` 曾为了统一格式去掉了双语标记，但消息内容仍为英文，本次改动将彻底完成中文化。

## Scope

- `app.py` — 约 24 处：`_show_error` / `_show_info` 调用、状态栏文本、弹窗标题与按钮
- `model_handler.py` — 约 4 处：纯英文的 `ImportError` 异常消息
- `time_series.py` — 约 5 处：`ValueError` 异常消息
- `algorithms/__init__.py` — 约 2 处：控制台 warning 打印

## Out of Scope

- 第三方库（`dist/` 下的 customtkinter、xgboost 等）的英文消息
- 算法配置文件（`algorithms/*/`）——已全部中文
- 测试文件

## Risk

零风险。改动为纯字符串替换，不涉及任何逻辑变更。
