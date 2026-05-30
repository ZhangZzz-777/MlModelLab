## Context

`ModelHandler` 有三个状态入口：
1. `__init__()` — 初始状态，`is_trained=False`
2. `load_model()` — 加载后 `is_trained=True`
3. `create_model()` — 创建新模型，但**未重置** `is_trained`

当用户流程为 `load → create → train → save` 时，即使中间某步异常，`is_trained` 可能保持 True（来自 load），导致错误地允许保存。

## Decisions

在 `create_model()` 中增加：
```python
self.is_trained = False
self.is_multioutput = False
```

`is_trained` 在 `train()` 成功 (line 466) 后才置 True。`is_multioutput` 在 `train()` 中根据数据重新计算。

## Risks

- 无破坏性影响，`create_model` 之后必然调用 `train`，`train` 会重新设置这些标志
