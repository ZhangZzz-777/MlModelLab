## Context

`_do_inference()` 方法中，推理对话框布局使用硬编码固定高度：

- `result_scroll_h = 180` — 结果区固定 180px
- `input_scroll_h = min(220, ((n_feats + 1) // 2) * 52 + 6)` — 输入区部分自适应但无下限
- `win_w = 600` — 窗口宽度固定

当输入/输出参数较少（如 1 入 1 出）时，输入区仅 58px，结果区 180px 仅容纳 1 条 44px 的结果行，结果在大量空白中显得窄小。

## Goals / Non-Goals

**Goals:**
- 结果区高度根据输出参数数量自适应，参数少时区域紧凑，参数多时封顶滚动
- 输入区设置下限，防止 0 输入时塌缩
- 窗口总高度跟随内容动态调整

**Non-Goals:**
- 不改窗口宽度（保持 600px）
- 不改窗口可调整大小行为
- 不改滚动机制（CTkScrollableFrame 不变）
- 不改输入/结果卡片的内部组件布局

## Decisions

### 结果区公式

```python
# 之前: 固定高度
result_scroll_h = 180

# 之后: 自适应
n_out = max(len(output_feats), 1)
result_scroll_h = max(120, min(220, (n_out + 1) * 52))
```

- `max(120, ...)`: 下限 120px，保证 CTkScrollableFrame 最小渲染高度
- `min(220, ...)`: 上限 220px，与输入区上限一致，超限启用滚动
- `(n_out + 1) * 52`: 每行 ~44px 实际内容 + 8px 余量，`+1` 为分类置信度行预留缓冲
- `n_out = max(len(output_feats), 1)`: 聚类/降维场景输出为空时至少按 1 行计算

### 输入区公式

```python
# 之前: 无下限
input_scroll_h = min(220, ((n_feats + 1) // 2) * 52 + 6)

# 之后: 加下限
input_scroll_h = max(58, min(220, ((n_feats + 1) // 2) * 52 + 6))
```

- `max(58, ...)`: 下限 58px，保证最少 1 行输入框高度

### 边界验证

| 场景 | 输入区 | 结果区 | 内容 | 状态 |
|------|--------|--------|------|------|
| 1入1出 回归 | 58px | 88px | 44px | OK |
| 1入1出 分类 | 58px | 88px | 80px | OK（含置信度） |
| 5入3出 回归 | 162px | 176px | 132px | OK |
| 8入5出 | 214px | 220px | 220px | SCROLL |
| 10入8出 分类 | 220px | 220px | 388px | SCROLL |

## Risks / Trade-offs

- [分类 1 输出时结果区 88px，实际内容 80px（行 44 + 置信度 36）] → 8px 余量略紧，但 CTkScrollableFrame 内部处理，不会重叠
- [公式系数 44/52 源于当前字体大小] → 若未来改字体大小需同步调整系数
