# Design: Chinese Error Messages

## Approach

直接替换内联英文字符串为中文，不引入 i18n 框架。理由：
- 项目为纯中文应用，无多语言需求
- 消息入口已集中（`_show_error`、`_show_info`），未来如需 i18n 重构成本低
- 避免为 45 条消息增加间接层的复杂度

## Translation Principles

- **专业性**：机器学习术语使用业界标准译法
- **一致性**：同类消息采用相同句式
- **可操作性**：错误提示包含具体操作建议（例如"请先上传数据集"而非"数据不存在"）

## Files Changed

```
app.py                  — 弹窗消息、状态文本、弹窗标题/按钮
model_handler.py        — 导入错误异常信息
time_series.py          — 时序数据校验异常信息
algorithms/__init__.py  — 控制台 warning
```

## Key Translations

| Original | Translation |
|----------|-------------|
| `"Error"` (popup title) | `"错误"` |
| `"OK"` (button) | `"确定"` |
| `"Please upload a dataset first."` | `"请先上传数据集。"` |
| `"Model not trained."` | `"模型尚未训练。"` |
| `"Please select input features (X)."` | `"请选择输入特征（X）。"` |
| `"Please select output targets (Y)."` | `"请选择输出目标（Y）。"` |
| `"transductive algorithm; model saving is not supported"` | `"直推式算法，不支持模型保存。"` |
| `"O(N²) complexity..."` | `"具有 O(N²) 复杂度..."` |
| `"is not installed. Please run: pip install"` | `"未安装。请运行：pip install"` |
| `"no valid rows remain..."` | `"无有效数据行..."` |

## No Structural Changes

不新增模块，不修改函数签名，不改变任何调用方式。每处改动仅限于字符串字面量本身。
