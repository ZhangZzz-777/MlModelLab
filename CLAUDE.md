# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ML Model Lab — 机器学习训练平台，基于 CustomTkinter 构建的现代风格 GUI 应用。窗口 1100×750，支持 PyInstaller 打包为独立 exe。覆盖 4 种任务类型：分类(9)、回归(11)、聚类(5)、降维(3)，共计 28 个算法。

## Commands

```bash
pip install -r requirements.txt    # 安装依赖
python main.py                     # 运行 (Windows: py -3 main.py)
python test_params.py              # 参数管道验证 (10 regression + 7 classification)
python test_discovery.py           # 算法目录发现 + 28 config 字段完整性
python test_e2e_full.py            # 全链路: 28 算法 config→创建→训练→评估

# 打包
pyinstaller build.spec --clean     # 输出 dist/MLModelLab/
```

**环境变量**: `app.py` / `test_params.py` 导入前设置 `LOKY_MAX_CPU_COUNT=4` 消除 joblib 警告；`NUMBA_CACHE_DIR=%TEMP%` 防 PyInstaller 权限错误。`matplotlib` 配置 `Microsoft YaHei` 中文字体。

**可选依赖**: `xgboost`、`lightgbm` 在 `requirements.txt` 中；`umap-learn` 不在但代码通过 `HAS_UMAP` 标志 try/except 可选导入，缺失时抛出 `ImportError` 而非启动崩溃。

## Architecture

```
├── main.py              # 入口：logging 双输出 (logs/app.log + 控制台)
├── app.py               # GUI 核心 (CustomTkinter)
│   ├── COLORS, ToolTip           # 颜色系统 + 悬停提示
│   ├── create_truncated_label()  # 截断文本+ToolTip 公共入口
│   ├── ModernMetricsCard         # 指标卡片 (120×80)
│   ├── FeatureRow                # 特征行 (X/Y 勾选，is_numeric 前置拦截)
│   └── MLTrainingApp             # 主应用 (两级选择器 + 状态机 + 3 线程)
├── data_handler.py      # CSV/Excel 加载 → 列分类 → 缺失填充 → Label/OneHot 编码
├── model_handler.py     # 3 个 Handler 类 (ModelHandler, ClusterHandler, DimReductionHandler)
├── time_series.py       # 日期检测、滞后特征、递归多步预测、MAPE/SMAPE
├── algorithms/          # 4 子目录，递归发现加载
│   ├── __init__.py           # 递归扫描 → ALGO_CONFIGS (key="category:name")
│   ├── classification/       # 9 配置
│   ├── regression/           # 11 配置
│   ├── clustering/           # 5 配置 (含 scaler_type)
│   └── dimensionality_reduction/  # 3 配置
├── build.spec           # PyInstaller 打包 (含 xgboost/lightgbm VERSION 文件)
└── test_params.py / test_discovery.py / test_e2e_full.py
```

### 3 个 Handler 类

| 类 | 职责 | 关键方法 |
|---|------|----------|
| `ModelHandler` | 监督学习 | `create_model(algo_key, params)`, `train()`, `predict()`, `evaluate()`, `save_model()`/`load_model()` |
| `ClusterHandler` | 无监督聚类 | `create_model()`, `fit(X)` → labels, `evaluate()` → silhouette/DB/簇数, `predict()` — 直推式抛 `NotImplementedError` |
| `DimReductionHandler` | 无监督降维 | `create_model()`, `fit_transform(X)` → embedding, `transform()`, `get_explained_variance()` (PCA) |

**直推式算法** (不可 predict/transform，UI 禁用推理和保存):
- ClusterHandler: `TRANSUDUCTIVE = {'层次聚类', '谱聚类', 'DBSCAN'}` (DBSCAN 的 sklearn 实现无 `.predict()`)
- DimReductionHandler: `TRANSUDUCTIVE = {'t-SNE'}`

**活跃处理器路由** (`self._active_handler`): 统一引用当前处理器。`_cancel_training`、`_save_model`、`_show_inference` 均通过它路由，不再硬编码 `self.model_handler`。

## Algorithm Config Format

每个算法文件导出 `ALGO_CONFIG` 字典，放在对应类别的子目录下。`__init__.py` 递归扫描并做 `task_type` 与目录名的强校验。

```python
ALGO_CONFIG = {
    "name": "支持向量机",           # 中文显示名称
    "task_type": "classification",  # 必须与子目录名一致
    "description": "...",
    "needs_scaling": True,
    "is_neural_network": False,     # 专属：驱动隐藏层滑块+神经元输入框
    "default_layers": 2,            # NN 专属
    "default_neurons": [100, 50],   # NN 专属
    "fixed_params": {               # 不暴露 UI，直接传 sklearn
        "random_state": 42,
    },
    "params": {                     # UI 渲染，type: float|int|select|boolean
        "C": {
            "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.1,
            "tooltip": "正则化参数..."
        },
        "kernel": {
            "type": "select", "options": ["linear", "poly", "rbf", "sigmoid"],
            "default": "rbf",
        },
    },
}
ITER_MAPPING = {"param": "max_iter", "label": "最大迭代"}  # 可选
```

### Param Type System (config → UI → collect → process → sklearn)

| config `type` | `_render_params` 控件 | `_collect_params` 转换 | `_process_params` (仅 ModelHandler) |
|---------------|----------------------|----------------------|-------------------------------------|
| `float` | CTkSlider + CTkEntry (`.2f`) | `float(val)` | float 列表 key → `float(value)` |
| `int` | CTkSlider + CTkEntry (整数) | `int(float(val))` | int 列表 key → `int(float(value))` |
| `select` | CTkOptionMenu | `_parse_param_value` (int→float→str) | 按 key 特殊处理或 pass-through |
| `boolean` | CTkOptionMenu (True/False) | `val.lower() in ('true','yes','1')` | pass-through |
| `entry` | CTkEntry | 原样 | pass-through |

> `ClusterHandler` 和 `DimReductionHandler` **不使用** `_process_params`，仅 `fixed_params.update(user_params)` 后直接传 sklearn。`scaler_type` 在 `ClusterHandler.create_model` 中 pop 出来后用于选择 StandardScaler/MinMaxScaler/RobustScaler。

### `_process_params` 特殊转换

- `hidden_layers` (NN): `"100,50"` → `hidden_layer_sizes=(100,50)` (仅 MLP/深度MLP/神经网络分类)
- `subsample` → `bagging_fraction` (仅 LightGBM)
- `class_weight` = `"None"` → Python `None`
- `max_features` = `'all'` → `None`
- `gamma`: `'scale'/'auto'` 保留字符串，其他 → float
- int 列表: `n_estimators, max_depth, num_leaves, min_samples_split, min_samples_leaf, n_neighbors, max_iter, n_clusters, n_components, min_samples, perplexity`
- float 列表: `learning_rate, learning_rate_init, C, epsilon, alpha, ccp_alpha, eps, min_dist`

### Factory 特殊处理

| 模型 | 处理 |
|------|------|
| SVR | 过滤 `random_state` (SVR 不接受) |
| SVC | 过滤 `epsilon` (仅 SVR 接受)；`probability=False` 时 `predict_proba()` 返回 None（try/except 防护） |
| AdaBoost | `pop('estimator__max_depth', 3)` → 传给基 `DecisionTreeRegressor/Classifier` |
| 多输出分类 | `MultiOutputClassifier` 自动包装非原生支持的分类器 |
| 多输出回归 | `MultiOutputRegressor` 自动包装非原生支持的回归器 |

## Critical Rules

- **修改算法配置或 `_process_params()` 后必须运行 `test_params.py`**
- **新增第三方库时同步更新 `build.spec` 的 `hiddenimports` 和 `binaries`**
- **算法配置是纯字典**: 新增算法在对应子目录创建 `.py`，导出 `ALGO_CONFIG` (+可选 `ITER_MAPPING`)，无需手动注册
- **`task_type` 必须与所在子目录名一致** — `__init__.py` 做 `assert` 强校验
- **打包输出在 `dist/MLModelLab/`**，不要提交到 git
- **`build.spec` 必须包含 xgboost/VERSION 和 lightgbm/VERSION.txt** 作为 datas，否则 EXE 启动崩溃

## Key Design Patterns

### 参数传递管道

`_collect_params()` (主线程) → `_build_model_params()` (fixed_params + defaults → 用户覆盖) → `_process_params()` (类型转换/名称映射) → sklearn

### 线程模型

3 个后台线程，`_collect_params()` 在**主线程**调用（tkinter 非线程安全），params 通过 `args` 传入线程。所有 UI 更新通过 `root.after(0, ...)` 回主线程。handler 在主线程创建后传入线程。`TrainingCancelled` + `_cancel_training` 实现安全取消。

### 缺失值处理 (防数据泄露)

`_handle_missing_values()`: 类别列→众数填充；整数型低基数列(≤10类)→众数；**连续数值列保留 NaN**，在 `train_test_split` 后由 `SimpleImputer` 分别处理，避免全量填充导致训练集信息泄露到测试集。

### 聚类/降维编码提示

无监督模式下，若编码方式为 Label，底部状态栏显示 `"⚠ 建议切换为OneHot编码(避免Label伪距离)"`。用户手动切换编码方式（左侧面板底部），避免自动切换导致数据重载和特征池频繁刷新。非数值列在无监督模式下 FeatureRow 复选框 `state="disabled"` + 红色 ⚠ 标记。

### 布局稳定

主区域 4:6 使用 `grid_columnconfigure(weight, uniform="main_col")` 强制按权重分配，切换类别时布局不漂移。`lock_notice` 通过 `pack(before=self.param_card)` 插入到正确位置。

### 弹窗系统

- **错误弹窗**: 中英双语 (`ERROR_I18N` 字典 + `_bilingual()`)，固定 620px，`wraplength` 自动换行
- **ImportError**: 独立 `except` 分支，格式化为 `"依赖缺失，请安装: pip install xxx"`
- **推理弹窗**: `_do_inference` 泛型支持监督/聚类/降维三种 handler

### 评估指标

| 任务 | 主指标 | 辅助 |
|------|--------|------|
| 分类 | F1-Score (weighted) | Accuracy |
| 回归 | R² | MAE, RMSE (+ MAPE/SMAPE for TS) |
| 聚类 | 轮廓系数 | DB指数, 簇数 |
| 降维 | 解释方差比 (PCA only) | 目标维度 |

### t-SNE 注意事项

`max_iter` 是独立 param (min=250, max=5000, default=1000)，**不使用**全局迭代滑块。sklearn 要求 `max_iter ≥ 250`。

### algorithms/ API

| 函数 | 说明 |
|------|------|
| `get_categories()` | → `['classification', 'regression', 'clustering', 'dimensionality_reduction']` |
| `get_algorithms_by_category(key)` | → `{"算法名": config, ...}` |
| `get_algo_config("category:name")` | → 单个 config dict |
| `is_supervised(cat_or_key)` | → `True` for classification/regression |
| `ALGO_CONFIGS` | 全局 dict，key = `"category:name"` |
| `GLOBAL_ITER_MAPPING` | key → `ITER_MAPPING` 或 `None` |
