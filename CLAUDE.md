# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ML Model Lab - 机器学习训练平台Demo，基于CustomTkinter构建的现代风格GUI应用，支持打包为独立exe运行。窗口默认尺寸 1100x750。支持常规表格数据预测和时间序列预测两种模式。

## Commands

```bash
# 安装依赖
pip install -r requirements.txt

# 运行程序（使用py -3启动器）
py -3 main.py

# 打包exe（清理构建，使用build.spec配置）
pyinstaller build.spec --clean
# 输出位置: dist/MLModelLab/

# 打包exe（交互式脚本，自动检查pyinstaller安装）
build.bat

# 验证算法参数传递正确性（无需数据，仅测试参数类型转换和模型创建）
py -3 test_params.py
```

**环境变量注意事项**: `app.py` 和 `test_params.py` 均在导入前设置 `os.environ['LOKY_MAX_CPU_COUNT'] = '4'` 以消除 joblib 警告。`matplotlib` 配置了 `Microsoft YaHei` 中文字体。

**依赖说明**: `requirements.txt` 中将 xgboost 和 lightgbm 列为必需依赖，但 `model_handler.py` 通过 try/except 做可选导入（`HAS_XGBOOST`/`HAS_LIGHTGBM` 标志），缺少时会在创建对应模型时抛出 `ImportError` 而非启动即崩溃。

## Architecture

```
├── main.py              # 入口：配置logging（同时输出到logs/app.log和控制台），启动MLTrainingApp
├── app.py               # GUI核心（CustomTkinter），包含:
│   ├── COLORS                # 颜色主题配置字典
│   ├── ModernMetricsCard     # 性能指标卡片组件（pack_propagate(False)锁定尺寸）
│   ├── FeatureRow            # 特征选择行组件（X/Y勾选框，选中高亮）
│   └── MLTrainingApp         # 主应用类
├── data_handler.py      # 数据处理：CSV/Excel加载、类别列检测、缺失值填充、编码
├── model_handler.py     # 模型层：11种算法创建/训练/评估/保存加载，自动分类/回归切换，多输出支持
├── time_series.py       # 时间序列模块：日期列检测、滞后特征生成、递归多步预测、MAPE/SMAPE指标
├── test_params.py       # 参数传递验证测试（含assert断言，退出码非0表示失败）
├── algorithms/          # 算法插件目录（自动发现加载）
│   ├── __init__.py           # 动态importlib加载所有算法配置，导出ALGO_CONFIGS和GLOBAL_ITER_MAPPING
│   ├── base.py               # AlgorithmConfig 模板类（仅作文档说明，实际配置为字典）+ 工厂函数
│   ├── knn.py, xgboost.py, lightgbm.py, gbdt.py, adaboost.py,
│   │   random_forest.py, decision_tree.py, mlp.py, deep_mlp.py,
│   │   svm.py, bayesian_ridge.py  # 各算法配置（ALGO_CONFIG字典）
├── build.spec           # PyInstaller配置，含DLL二进制和隐藏导入
└── build.bat            # 打包脚本（自动检查+安装pyinstaller，--clean构建）
```

## Training Data Flow

```
文件(CSV/Excel) → DataHandler.load_file() → 自动分类数值/类别列 → 缺失值填充 → LabelEncoder编码
                                                           ↓
                                      时间序列模式: generate_lag_features()（排序+滞后+裁剪）
                                      常规模式: prepare_train_data()（打乱/顺序划分）
                                                           ↓
                              ModelHandler.create_model() → .train() → .evaluate()
```
`warnings.filterwarnings('ignore')` 在 `data_handler.py` 和 `model_handler.py` 模块级生效，抑制 sklearn 等库的警告输出。

## Key Design Patterns

- **算法插件架构**: `algorithms/__init__.py` 通过 `importlib.import_module` 自动发现目录下所有 `ALGO_CONFIG`，跳过 `__init__.py`、`base.py`、`registry.py`。新增算法只需创建新 `.py` 文件并导出 `ALGO_CONFIG` 字典，无需手动注册。
- **算法配置是纯字典，非类实例**: `base.py` 中的 `AlgorithmConfig` 类未被任何算法继承，它仅作文档说明。所有算法配置均为直接的 `ALGO_CONFIG` 字典。字段包括: `name`, `description`, `category`(boosting/tree/neural_network/other), `needs_scaling`, `supports_classification`, `supports_regression`, `iter_param`, `params`, `model_params`, `is_neural_network`(神经网络专属), `default_layers`/`default_neurons`(神经网络专属)。
- **全局迭代映射**: `GLOBAL_ITER_MAPPING` 从各算法配置的 `iter_param` 字段聚合（格式: `{'param': '参数名', 'label': '显示标签'}`），驱动UI统一渲染迭代参数滑块。`iter_param` 为 `None` 的算法不显示迭代滑块。
- **UI控件参数格式**: 每个控件支持三种类型——`slider`(需 `min`/`max`，可选 `tooltip`)、`dropdown`(需 `options` 列表)、`entry`(自由输入)。`model_params` 是实际传递给 sklearn/xgboost/lightgbm 的默认参数字典。
- **布局比例**: 左侧特征选择池40%，右侧算法配置+性能看板60%（grid weight 4:6）；右侧内部配置区 weight=1 填充剩余空间，训练控制栏和性能看板固定高度
- **异步训练+取消**: `threading.Thread` + `root.after()` 防UI阻塞；`TrainingCancelled` 自定义异常 + `_cancel_training` 标志位实现安全取消
- **参数传递管道**: app.py从widget收集参数 → `ModelHandler._process_params()` 进行类型转换和名称映射:
  - LightGBM: `subsample` → `bagging_fraction`
  - 神经网络: `hidden_layers` 字符串(如 "100,50") → `hidden_layer_sizes` 元组
  - 贝叶斯: `alpha_1/alpha_2/lambda_1/lambda_2/tol` → float, `fit_intercept` → bool
  - `max_features`: 'all' → None, 'sqrt'/'log2' → 字符串保留, 其他 → int
  - 通用: `n_estimators`, `max_depth` 等 → int; `learning_rate` 等 → float; `gamma` → 字符串或float
- **SVM分类器特殊处理**: `_create_classifier` 创建 SVC 时过滤掉 `epsilon` 参数（仅 SVR 支持），避免 TypeError
- **模型默认参数的双重来源**: `_get_default_params()` 从算法配置的 `model_params` 读取（优先），`_create_regressor`/`_create_classifier` 中还有方法级的硬编码默认值（回退）。两处需保持一致。
- **多输出回归**: `output_features` 支持列表，y可为二维数组；不在 `MULTIOUTPUT_SUPPORTED` 列表中的模型（LightGBM/GBDT/AdaBoost/SVM/BayesianRidge）自动用 `MultiOutputRegressor` 包装。分类任务不自动包装。
- **需要特征缩放的模型**: `NEEDS_SCALING = ['KNN', 'SVM', 'MLPRegressor', 'DeepMLP']`，与各算法配置的 `needs_scaling` 字段对应
- **收敛警告捕获**: `train()` 用 `warnings.catch_warnings(record=True)` 捕获 `ConvergenceWarning`，通过 `train_result['convergence_warning']` 传递到 UI，`_finish()` 中通过 `hasattr` 检查并在结果弹窗中显示警告。仅 `MLPRegressor`/`DeepMLP` 等迭代模型会触发。
- **顺序划分**: 数据按顺序划分训练/测试集（不打乱），适用于时序数据
- **AdaBoost基础估计器**: 回归用 `DecisionTreeRegressor(max_depth=3)`，分类用 `DecisionTreeClassifier(max_depth=3)`，这两个参数硬编码不通过UI配置
- **test_params.py 回归测试**: 修改 `_process_params()` 或算法配置后必须运行，验证参数类型转换和模型创建无误
- **build.spec 依赖**: 新增第三方库时需同步更新 `build.spec` 的 `hiddenimports` 和 `binaries` 列表，否则打包后运行会缺模块
- **数据预处理**: 加载时自动分类数值/类别列；缺失值：数值列用均值填充，类别列用众数填充。DataHandler 在 `load_file()` 时自动执行编码（`_preprocess` 调用链: `_classify_columns` → `_handle_missing_values` → `_encode_categorical_columns`），使用 LabelEncoder
- **日志系统**: `main.py` 中 `logging.basicConfig` 统一配置（同时输出到 `logs/app.log` 和控制台），各模块通过 `logging.getLogger(__name__)` 获取 logger
- **分类/回归选择**: `ModelHandler.detect_task_type()` 根据唯一值数量（≤10且占比<5%）或0/1值判断任务类型（已定义但训练流程中默认使用回归，需在 `create_model(is_classification=True)` 显式启用分类）。分类模型子集见 `_create_classifier()`。
- **模型持久化**: `save_model` 保存模型、scaler、imputer、特征名(input_features/output_features)、time_series_config等完整元数据至 .pkl（使用 joblib）；`load_model` 完整恢复，支持旧版 .pkl（无特征名时回退为空列表）
- **常规推理**: 导航栏"模型推理"按钮（训练/加载后启用），Dashboard 布局：双列输入网格（每行 2 个特征）+ 固定底部白色结果卡片（始终可见，预测前显示 `--` 占位，预测后显示结果）。分类任务显示类别+置信度(`predict_proba`)，回归任务显示预测值，含输入校验

### 时间序列模式

- **开关**: 右侧面板"时间序列预测模式" CTkSwitch，切换时显示/隐藏 `ts_config_frame` 配置面板
- **日期列检测**: `time_series.detect_date_columns()` 按置信度评分（datetime64类型=100分，名称含date/time等+30分，字符串可解析为日期≥80%+60分），UI下拉框自动填充候选列。解析失败时自动重试 `dayfirst=True`。
- **日期频率重采样**: TS 参数区新增"日期频率"下拉框（自动推断/日/工作日/小时/月），传入 `generate_lag_features(freq=...)` 后对日期列 `set_index(date_col).resample(freq).ffill()` 重采样，补全缺失日期后再构建滞后特征，避免周末/节假日跳空导致的滞后错位。
- **滞后特征生成**: `generate_lag_features()` 先按日期排序 + 可选频率重采样，对每个输入特征创建 lag1~lag{N} 列（`np.roll` + NaN裁剪），目标值向后平移 forecast_horizon 步，裁剪后返回 5 元组 `(X, y, feature_names, label_names, last_window)`。特征命名规则: `{原列名}_lag{k}`。最小需求行数: `lag_window + forecast_horizon`。`last_window` 为 `(lag_window, n_in)` 的 ndarray，直接赋值给 `_ts_last_window` 供推理自动填充。
- **递归多步预测**: `recursive_predict()` 接收 (lag_window, n_in_orig) 窗口矩阵，每步展平为一行滞后特征 → `model_handler.predict()` → 将预测值追加到窗口末尾（丢弃最旧行）→ 重复 forecast_horizon 次。内置 `n_in != n_out` 守卫（外生变量时拒绝执行）。误差随步数累积。
- **协变量（外生变量）处理**: `_train_thread()` 中检查 `input_features != output_features` 时设置 `_has_external_vars=True`。若 `forecast_horizon > 1`，强制降级为 1 并弹窗提示；推理时 `_do_ts_inference()` 走单步直接预测路径（展平窗口 → `model.predict()` 一步），不调用 `recursive_predict`，避免 `np.vstack` 维度崩溃。
- **训练路径分支**: `_train_thread()` 中 `is_time_series=True` 时调用 `generate_lag_features()` 替代 `prepare_train_data()`，训练后将返回的 `last_window` 保存到 `_ts_last_window` 供推理自动填充
- **推理对话框**: `_do_ts_inference()` Matrix 表格布局：表头行（时间步 | 特征1 | 特征2…）+ 数据行（t(最新) / t-1 / … / t-N），自动填充 `_ts_last_window`。固定底部面板含预测按钮 + 水平排列的微型结果卡片（`pack(side=tk.LEFT)`），自回归显示 t+1~t+N 多卡片，外生变量只显示单张 t+1 卡片居中
- **TS指标**: 回归任务在 `include_time_series_metrics=True` 时额外返回 MAPE(%) 和 SMAPE(%)，UI 动态显示/隐藏对应指标卡片（零分母安全处理，返回 NaN）
- **配置持久化**: `TimeSeriesConfig` dataclass（字段: `enabled`, `date_column`, `lag_window`, `forecast_horizon`, `n_input_features_original`, `n_output_features_original`, `freq`）通过 `to_dict()`/`from_dict()` 序列化，随模型保存至 .pkl，加载时完整恢复
- **非TS路径完全隔离**: `is_time_series=False` 时所有代码路径与原逻辑一致，零影响

## UI Layout

- **左侧(40%)**: 特征选择池，CTkScrollableFrame列表，X输入/Y输出勾选框，选中行背景高亮
- **右侧(60%)**:
  - 上部(30%): 算法选择下拉框 → 时间序列开关+配置面板（日期列、滞后窗口1-30、预测步长1-20、频率重采样）→ 参数配置区（含全局迭代滑块）→ 训练控制 → 进度条
  - 下部(70%): 性能看板（R²、MAE、RMSE指标卡片，时间序列模式下额外显示MAPE/SMAPE，根据数值自动着色）
