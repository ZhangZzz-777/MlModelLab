## 1. Implementation

- [x] 1.1 修改 `_do_inference()` 中输入区高度计算，增加 `max(58, ...)` 下限
- [x] 1.2 修改 `_do_inference()` 中结果区高度计算，从固定 `180` 改为自适应公式 `max(80, min(220, (n_out + 1) * 44))`
- [x] 1.3 新增 `n_out = max(len(output_feats), 1)` 变量，处理聚类/降维输出为空的情况

## 2. Verification

- [x] 2.1 运行 `test_params.py` 确保无回归
- [ ] 2.2 手动测试：加载 1 入 1 出模型 → 打开推理 → 确认结果区域紧凑可读
- [ ] 2.3 手动测试：加载多入多出模型 → 打开推理 → 确认结果区域正常滚动
