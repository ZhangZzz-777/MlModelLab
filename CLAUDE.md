# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ML Model Lab — 机器学习训练平台，基于 CustomTkinter 构建的现代风格 GUI 应用。窗口默认尺寸 1100x750，支持打包为独立 exe。覆盖 4 种任务类型：分类、回归、聚类、降维，共计 28 个算法。详细功能清单见 `功能概述.md`，UI 设计规范见 `UI设计规范.md`，技术架构与异常处理见 `技术架构与实现细节.md`。

> **注意**: `README.md` 已过时（描述的是旧版 KNN-only 架构），不要参考其中的文件结构或功能描述。

## Commands

```bash
pip install -r requirements.txt    # 安装依赖
python main.py                     # 运行程序 (py -3 main.py on Windows)
python test_params.py              # 参数管道验证 (10 regression + 7 classification)
python test_discovery.py           # 验证 algorithms/ 目录发现和 28 个 config 字段完整性
python test_e2e_full.py            # 全链路验证: 28 算法 config→创建→训练/拟合→评估

# 打包 exe
pyinstaller build.spec --clean     # 输出: dist/MLModelLab/
build.bat                          # 交互式打包（自动安装 pyinstaller）
```

**环境变量**: `app.py` 和 `test_params.py` 导入前设置 `LOKY_MAX_CPU_COUNT=4` 消除 joblib 警告；`NUMBA_CACHE_DIR` 设为 `%TEMP%` 防止 PyInstaller 打包后权限错误。`matplotlib` 配置 `Microsoft YaHei` 中文字体。

**可选依赖**: `xgboost`, `lightgbm` 已在 `requirements.txt` 中。`umap-learn` 不在 `requirements.txt` 中但代码通过 try/except 可选导入（`HAS_XGBOOST`/`HAS_LIGHTGBM`/`HAS_UMAP` 标志），缺失时在创建对应模型时抛出 `ImportError` 而非启动崩溃。如需 UMAP 降维，手动 `pip install umap-learn`。

## Architecture

```
├── main.py              # 入口：logging 双输出（logs/app.log + 控制台）
├── app.py               # GUI 核心（CustomTkinter）
│   ├── COLORS, ToolTip           # 颜色系统 + 悬停提示（含 parent <Destroy> 防幽灵）
│   ├── create_truncated_label()  # 统管截断文本+ToolTip 的公共入口
│   ├── ModernMetricsCard         # 指标卡片（120×80, pack_propagate(False)）
│   ├── FeatureRow                # 特征行（X/Y 勾选，选中加粗+变色双反馈）
│   └── MLTrainingApp             # 主应用（两级选择器 + 状态机 + 3 线程 + 内存监控）
├── data_handler.py      # CSV/Excel 加载 → 列分类 → 缺失填充 → Label/OneHot 编码（可切换）
├── model_handler.py     # 3 个 Handler 类（见下文）
├── time_series.py       # 日期检测、滞后特征、递归多步预测、MAPE/SMAPE
├── algorithms/          # 4 个子目录，递归发现加载
│   ├── __init__.py           # 递归扫描 → ALGO_CONFIGS (key="category:name")
│   ├── base.py               # 配置字段文档 + 工厂函数
│   ├── classification/       # 9 个配置 (SVM, 决策树, 随机森林, KNN, 神经网络, XGBoost, LightGBM, GBDT, AdaBoost)
│   ├── regression/           # 11 个配置 (同上 + MLP, 深度MLP, 贝叶斯岭回归, SVR)
│   ├── clustering/           # 5 个配置 (K均值, 层次聚类, DBSCAN, 高斯混合, 谱聚类)
│   └── dimensionality_reduction/  # 3 个配置 (PCA, t-SNE, UMAP)
├── build.spec / build.bat  # PyInstaller 打包
├── test_params.py / test_discovery.py / test_e2e_full.py  # 测试脚本
└── logs/                # app.log (UTF-8)
```

### model_handler.py — 3 个 Handler 类

| 类 | 职责 | 关键方法 |
|---|------|----------|
| `ModelHandler` | 监督学习（分类/回归） | `create_model(algo_key, params)`, `train()`, `predict()`, `evaluate()`, `save_model()`/`load_model()` |
| `ClusterHandler` | 无监督聚类 | `create_model()`, `fit(X)` → labels, `evaluate()` → silhouette/DB/簇数, `predict()` — 直推式抛 `NotImplementedError` |
| `DimReductionHandler` | 无监督降维 | `create_model()`, `fit_transform(X)` → embedding, `transform()` — 直推式抛 `NotImplementedError`, `get_explained_variance()` (PCA) |

**直推式算法**: 层次聚类、DBSCAN、谱聚类、t-SNE 不支持 `predict()`/`transform()` — 对应 Handler 抛出 `NotImplementedError`，UI 禁用推理和保存按钮。DBSCAN 的 sklearn 实现无 `.predict()` 方法，同样归入直推式。

## Algorithm Config Format

每个算法文件导出 `ALGO_CONFIG` 字典，放在对应类别的子目录下。`__init__.py` 递归扫描并做 `task_type` 与目录名的强校验。

```python
# 示例: classification/svm.py
ALGO_CONFIG = {
    "name": "支持向量机",           # 中文显示名称
    "task_type": "classification",  # classification|regression|clustering|dimensionality_reduction
    "description": "...",
    "needs_scaling": True,
    "is_neural_network": False,     # 神经网络专属，驱动 UI 渲染层数滑块+神经元输入框
    "default_layers": 2,            # 神经网络专属
    "default_neurons": [100, 50],   # 神经网络专属
    "fixed_params": {               # 不暴露在 UI 的固定参数，直接传给 sklearn 构造函数
        "random_state": 42,
    },
    "params": {                     # UI 渲染的参数，type: float|int|select|boolean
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

# 可选：驱动全局迭代滑块的配置
ITER_MAPPING = {"param": "max_iter", "label": "最大迭代"}
```

### algorithms/ API

| 函数 | 说明 |
|------|------|
| `get_categories()` | → `['classification', 'regression', 'clustering', 'dimensionality_reduction']` |
| `get_category_label(key)` | → `"分类算子"` 等中文标签 |
| `get_algorithms_by_category(key)` | → `{"算法名": config, ...}` |
| `get_algo_config("category:name")` | → 单个 config dict |
| `is_supervised(cat_or_key)` | → `True` for classification/regression |
| `ALGO_CONFIGS` | 全局 dict，key = `"category:name"` |
| `GLOBAL_ITER_MAPPING` | key → `ITER_MAPPING` 或 `None` |

### Param Type System (config → UI → collect → process → sklearn)

Config 使用语义类型，渲染层映射为控件：

| config `type` | `_render_params` 控件 | `_collect_params` 转换 | `_process_params` 再处理 |
|---------------|----------------------|----------------------|--------------------------|
| `float` | CTkSlider + CTkEntry (联动，显示 `.2f`) | `float(val)` | `float(value)` (在 float 列表中的 key) |
| `int` | CTkSlider + CTkEntry (联动，显示整数) | `int(float(val))` (需 `default` 为 `int` 实例) | `int(float(value))` (在 int 列表中的 key) |
| `select` | CTkOptionMenu (values=`options`) | `_parse_param_value` (int→float→str) | 按 key 特殊处理或 pass-through |
| `boolean` | CTkOptionMenu (["True","False"]) | `val.lower() in ('true','yes','1')` | pass-through |
| `entry` | CTkEntry | 原样字符串 | pass-through |

> **重要**: config 的 `params` 中每个条目没有 `label` 字段时，`_render_params` 使用参数 key 名作为 UI 标签 (`cfg.get('label', name)`)。

**`_process_params` 特殊转换** (仅 ModelHandler 监督学习调用):
- `hidden_layers` (NN): `"100,50"` → `hidden_layer_sizes=(100, 50)` (仅 `MLP回归/深度MLP回归/神经网络分类`)
- `subsample` → `bagging_fraction` (仅 LightGBM)
- `max_features` = `'all'` → `None`
- `gamma` = `'scale'/'auto'` → 保留字符串，其他 → float
- int 列表: `n_estimators, max_depth, num_leaves, min_samples_split, min_samples_leaf, n_neighbors, max_iter, n_clusters, n_components, min_samples, perplexity`
- float 列表: `learning_rate, learning_rate_init, C, epsilon, alpha, ccp_alpha, eps, min_dist`

**Handler 差异**: `ClusterHandler` 和 `DimReductionHandler` **不使用** `_process_params`，仅做 `fixed_params.update(user_params)` 后直接传给 sklearn 构造函数。参数类型由 `_collect_params` 保证。

### Factory 函数特殊处理

`_create_regressor` / `_create_classifier` (model_handler.py:255-341):

| 模型 | 特殊处理 |
|------|----------|
| SVR | 过滤 `random_state` (SVR 不接受此参数) |
| SVC | 过滤 `epsilon` (仅 SVR 接受) |
| AdaBoost | `pop('estimator__max_depth', 3)` → 传给 `DecisionTreeRegressor/Classifier(max_depth=...)` |
| LightGBM | 构造函数不再显式传 `verbosity=-1` (已在 `fixed_params` 中) |
| ClusterHandler | `TRANSUDUCTIVE = {'层次聚类', '谱聚类', 'DBSCAN'}` 直推式不可 save/predict |
| DimReductionHandler | `TRANSUDUCTIVE = {'t-SNE'}` 直推式不可 save/transform |

**ClusterHandler / DimReductionHandler 的 save_model**: 仅归纳式算法支持。保存 model, scaler, imputer, algo_key, input_features (joblib)。暂未实现 load_model。

### t-SNE 注意事项

t-SNE 的 `max_iter` 是独立 param (min=250, max=5000, default=1000)，**不使用**全局迭代滑块。sklearn 要求 `max_iter ≥ 250`，全局滑块默认值 200 无法满足此约束。

## Training Data Flow

```
监督学习: CSV/Excel → DataHandler.load_file() → prepare_train_data()/generate_lag_features()
           → ModelHandler.create_model(algo_key, params) → .train() → .evaluate()

聚类:     CSV/Excel → DataHandler.load_file() → 全量数据 → ClusterHandler.fit(X) → .evaluate()

降维:     CSV/Excel → DataHandler.load_file() → 全量数据 → DimReductionHandler.fit_transform(X)
```

`warnings.filterwarnings('ignore')` 在 `data_handler.py` 和 `model_handler.py` 模块级生效。

**编码方式**: 左侧面板底部提供 Label / OneHot 切换。Label（默认）适合树模型，OneHot 适合线性模型/神经网络。切换时自动重新加载文件并重新编码，失败自动回滚。

## Critical Rules

- **修改算法配置或 `_process_params()` 后必须运行 `test_params.py`**。
- **新增第三方库时同步更新 `build.spec` 的 `hiddenimports` 和 `binaries`**。
- **算法配置是纯字典**: `base.py` 的 `AlgorithmConfig` 类仅作文档说明。新增算法：在对应子目录创建 `.py`，导出 `ALGO_CONFIG` 字典（+ 可选的 `ITER_MAPPING`），无需手动注册。
- **`task_type` 必须与所在子目录名一致** — `__init__.py` 加载时做 `assert` 强校验。
- **打包输出在 `dist/MLModelLab/`**，不要提交到 git。

## Key Design Patterns

### 参数传递管道

`app.py._collect_params()` → `ModelHandler._build_model_params()`（`fixed_params` + `params[].default` → 用户覆盖）→ `_process_params()`（类型转换/名称映射）→ sklearn 构造函数。

`_process_params` 关键转换:
- LightGBM: `subsample` → `bagging_fraction`
- 神经网络: `hidden_layers` "100,50" → `hidden_layer_sizes` (100, 50)
- `max_features`: 'all' → None; `gamma`: 'scale'/'auto' 保留字符串，其他 → float
- 贝叶斯: `alpha_1/alpha_2/lambda_1/lambda_2/tol` → float, `fit_intercept` → bool

### UI 两级选择器 + 状态机

类别下拉框（4 选项）→ 算法下拉框（动态填充）。`_on_category_change` 驱动 `_switch_task_mode(category_key)` 状态机：

- **监督 → 无监督**: 重置 `ts_toggle_var`, `is_time_series`, `test_ratio`, `shuffle_var`, `output_features`, 所有 Y 复选框
- **非回归 →**: 强制关闭 TS
- **控件显隐**: 监督显示 test_ratio/shuffle_cb；回归显示 TS 开关；无监督隐藏 Y 列、按钮改文字
- **指标面板切换**: 4 种类别各显示不同的卡片行

### 多线程引擎

3 个后台线程，统一 `root.after(0, ...)` 回调 UI。**`_collect_params()` 在主线程调用**（tkinter 控件非线程安全），params 通过 `args` 传入后台线程。`_set_progress_text()` 提供动态进度反馈。`TrainingCancelled` 异常 + `_cancel_training` 标志位实现安全取消，取消按钮**有条件显示**。

### Slider+Entry 双向联动

参数滑块的值标签是**可编辑的 Entry**，而非只读 Label。Slider 拖动实时写入 Entry；Entry `<Return>`/`<FocusOut>` 反向更新 Slider 并 clamp 到 `[min, max]`。空字符串或非法字符自动回滚到当前 Slider 值，防止组件假死。神经元输入框额外绑定了 `<KeyRelease>` 校验：非纯正整数时边框变红 `#EF4444`。

### UI 工具函数

- **`create_truncated_label(parent, text, max_len, ...)`**: 创建标签，超长自动截断并绑定 ToolTip。FeatureRow（24chars）、推理弹窗标签（20chars）、TS 表头（14chars）统一走此入口。
- **ToolTip**: 400ms 延迟显示，`#FFFFE0` 背景，绑定父窗口 `<Destroy>` 事件防止模态弹窗关闭后幽灵残留。
- **内存监控**: `psutil` 可选依赖，导航栏每 3s 刷新 RSS 占用，`ImportError` 静默降级。

### 内存/复杂度守卫

- **O(N²) 算法限制**: 层次聚类、谱聚类、t-SNE 在数据 > 10000 行时拒绝执行并给出替代建议
- **轮廓系数**: `silhouette_score(..., sample_size=min(n_valid, 10000))` 硬编码防护
- **非数值列预检**: 聚类/降维前检查输入列 dtype，发现非数值列提前报错

### 推理对话框

**常规推理** (`_do_inference`): 双列输入网格，默认值计算: `.dropna()` 前置 → 整数列众数>中位数(显示 int)，浮点列中位数(显示 `.4f`)，其他均值。含 Tab 键导航和输入校验。分类显示类别+置信度。

**TS 推理** (`_do_ts_inference`): Canvas+双滚动条的 Matrix 表格，窗口宽度自适应 `screen_w*0.85`，支持 resize。斑马纹交替底色（偶数行透明，奇数行 `#F3F4F6`）防止看串行。自回归走 `recursive_predict`，外生变量单步直接预测。

### 模型持久化

`save_model` 保存 `algo_key`（新格式 `"category:name"`）、model、scaler、imputer、特征名、`time_series_config` 至 .pkl (joblib)。`load_model` 兼容旧版无 `algo_key` 的模型文件（根据 `is_classification` 推断类别前缀）。

### 时间序列模式（仅回归类别可用）

- `generate_lag_features()`: 排序 → 重采样 → `np.roll` 创建 lag1~N 列 → NaN 裁剪
- `recursive_predict()`: 逐步预测 → 追加窗口 → 重复 fh 次（有 `n_in!=n_out` 守卫）
- 外生变量时 `forecast_horizon` 强制降为 1，推理走单步直接预测
- `TimeSeriesConfig` dataclass 通过 `to_dict()`/`from_dict()` 随模型持久化

### 多输出回归

不在 `MULTIOUTPUT_SUPPORTED_NAMES` 中的模型（LightGBM/GBDT/AdaBoost/SVM/BayesianRidge）自动用 `MultiOutputRegressor` 包装。分类不自动包装。

### 分类/回归自动检测

`ModelHandler.detect_task_type()`: 目标列唯一值 ≤10 且占比 <5% → 分类；纯 {0,1} → 分类。训练流程中 `create_model(algo_key)` 从配置的 `task_type` 字段读取，不再需要外部传 `is_classification`。

### 活跃处理器路由 (`_active_handler`)

`self._active_handler` 指向当前正在使用的处理器实例，所有 UI 操作统一通过它路由：

| 场景 | `_active_handler` | 设置时机 |
|------|-------------------|----------|
| 监督训练 | `self.model_handler` | `_start_training` |
| 聚类分析 | `self.cluster_handler` (主线程创建) | `_start_training` |
| 降维分析 | `self.dim_reduction_handler` (主线程创建) | `_start_training` |
| 加载模型 | `self.model_handler` | `_load_model` |

`_cancel_training`、`_save_model`、`_show_inference` 均通过 `_active_handler` 路由，不再硬编码 `self.model_handler`。

### 分类 vs 回归的评估指标

| 任务 | 主指标 | 辅助指标 | 说明 |
|------|--------|---------|------|
| 分类 | F1-Score (weighted) | Accuracy | R² 对离散标签无物理意义，已替换为 F1 |
| 回归 | R² | MAE, RMSE | 时间序列额外显示 MAPE/SMAPE |

### 缺失值智能填充

`_handle_missing_values()` 对数值列做分类检测：若列为整数型且唯一值 ≤10（如 0,1,2 的分类标签），用**众数**填充而非均值，防止分类目标列被填入 0.45 等非法值。

### 弹窗系统

- **错误弹窗** (`_show_error`): 中英双语自动匹配（`ERROR_I18N` 字典 + `_bilingual()` 格式化），固定 620px 宽，`wraplength` 自动换行
- **信息弹窗** (`_show_info`): 同上但单语，宽度 600px
- **推理弹窗**: `_do_inference` 泛型支持监督/聚类/降维三种 handler，聚类推理走 `predict()`，降维走 `transform()`
- **`predict_proba` 防护**: SVC 的 `probability=False` 时调用 `predict_proba()` 会抛 `AttributeError`，已用 try/except 包裹并返回 `None`，UI 显示"置信度: 不可用"

### 布局稳定

主区域 4:6 比例使用 `grid_columnconfigure(weight, uniform="main_col")` 强制按权重分配，切换类别时不会因子控件 pack/unpack 而漂移。`lock_notice` 通过 `pack(before=self.param_card)` 插入到正确位置，避免被 `expand=True` 的 param_card 挤压。

## UI Layout

```
窗口 1100×750, fg_color=#F0F2F5, light mode
Navbar: height=60, fg=#FFFFFF, corner_radius=0
主区域: 4:6 grid (左40% 右60%), padx=20, pady=20
  Left:  特征选择池 (ScrollableFrame, fg=#F9FAFB)
  Right: 3-row grid
    row0 weight=1: 配置区 (类别→算法→TS开关→参数卡)
    row1 fixed 56:  训练控制栏 (测试集|打乱|取消|训练按钮 + 进度条)
    row2 贴底:      性能看板 (4组卡片行 + algo_tag)
```

详尽的颜色、字体、尺寸规范见 `UI设计规范.md`。完整执行流程见 `分类算子执行流程.md` 和 `聚类算子执行流程.md`。
