## Why

加载已保存的模型后重新训练新模型，保存时仍可能保存旧模型。根因是 `ModelHandler.create_model()` 未清除 `load_model()` 遗留的 `is_trained=True` 状态，导致模型状态不一致。

## What Changes

- `ModelHandler.create_model()` 中新增 `self.is_trained = False`，确保创建新模型后状态正确
- `ModelHandler.create_model()` 中重置 `self.is_multioutput = False`，防止加载的多输出状态泄漏

## Capabilities

### Modified Capabilities
- `model-lifecycle`: `create_model()` 现在会正确重置训练状态标志，确保新旧模型状态隔离

## Impact

- 仅影响 `model_handler.py` 中 `ModelHandler.create_model()` 方法（约 2 行新增）
- 不改变 API、数据流、UI
