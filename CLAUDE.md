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

# 打包exe（使用build.spec配置）
pyinstaller build.spec
# 输出位置: dist/MLModelLab/

# 打包exe（交互式脚本）
build.bat

# 验证算法参数传递正确性
py -3 test_params.py
```

## Architecture

```
├── main.py              # 入口，启动MLTrainingApp
├── app.py               # GUI核心（CustomTkinter），包含:
│   ├── COLORS                # 颜色主题配置字典
│   ├── ModernMetricsCard     # 性能指标卡片组件（pack_propagate(False)锁定尺寸）
│   ├── FeatureRow            # 特征选择行组件（X/Y勾选框，选中高亮）
│   └── MLTrainingApp         # 主应用类
├── data_handler.py      # 数据处理：CSV/Excel加载、类别列检测、缺失值填充、编码
├── model_handler.py     # 模型层：11种算法创建/训练/评估/保存加载，自动分类/回归切换，多输出支持
├── time_series.py       # 时间序列模块：日期列检测、滞后特征生成、递归多步预测、MAPE/SMAPE指标
├── test_params.py       # 参数传递验证测试（含assert断言）
├── algorithms/          # 算法插件目录（自动发现加载）
│   ├── __init__.py           # 动态importlib加载所有算法配置，导出ALGO_CONFIGS和GLOBAL_ITER_MAPPING
│   ├── base.py               # AlgorithmConfig基类 + create_slider/dropdown/entry_param工厂函数
│   ├── knn.py, xgboost.py, lightgbm.py, gbdt.py, adaboost.py,
│   │   random_forest.py, decision_tree.py, mlp.py, deep_mlp.py,
│   │   svm.py, bayesian_ridge.py  # 各算法配置（ALGO_CONFIG字典）
├── build.spec           # PyInstaller配置，含DLL二进制和隐藏导入
└── build.bat            # 打包脚本
```

## Key Design Patterns

- **算法插件架构**: `algorithms/__init__.py` 通过 `importlib.import_module` 自动发现目录下所有 `ALGO_CONFIG`，无需手动注册。新增算法只需创建新 `.py` 文件并导出 `ALGO_CONFIG` 字典。
- **算法配置结构**: 每个 `ALGO_CONFIG` 包含: `name`, `iter_param`(全局迭代参数映射，如 `{'param': 'n_estimators', 'label': '树的数量'}`), `params`(UI控件定义: slider/dropdown/entry), `model_params`(传递给sklearn/xgboost/lightgbm的默认参数), `is_neural_network`(神经网络标志), `default_layers`/`default_neurons`(神经网络专属)
- **全局迭代映射**: `GLOBAL_ITER_MAPPING` 从各算法配置的 `iter_param` 字段聚合，驱动UI统一渲染迭代参数滑块
- **布局比例**: 左侧特征选择池40%，右侧算法配置+性能看板60%（grid weight 4:6）；右侧内部上下3:7（配置:看板）
- **异步训练+取消**: `threading.Thread` + `root.after()` 防UI阻塞；`TrainingCancelled` 自定义异常 + `_cancel_training` 标志位实现安全取消
- **参数传递管道**: app.py从widget收集参数 → `model_handler._process_params()` 进行类型转换和名称映射（如LightGBM的 `subsample` → `bagging_fraction`，神经网络 `hidden_layers` 字符串 → `hidden_layer_sizes` 元组）
- **多输出回归**: `output_features` 支持列表，y可为二维数组；不支持多输出的模型自动用 `MultiOutputRegressor` 包装
- **顺序划分**: 数据按顺序划分训练/测试集（不打乱），适用于时序数据
- **数据预处理**: 加载时自动分类数值/类别列；缺失值：数值列用均值填充，类别列用众数填充
- **日志系统**: `main.py` 中 `logging.basicConfig` 统一配置（同时输出到 `logs/app.log` 和控制台），各模块通过 `logging.getLogger(__name__)` 获取 logger
- **分类/回归自动检测**: `ModelHandler.detect_task_type()` 根据唯一值数量和比例自动判断，决定使用 Regressor 还是 Classifier
- **模型持久化**: `save_model` 保存模型、scaler、imputer、特征名(input_features/output_features)、time_series_config等完整元数据至 .pkl；`load_model` 完整恢复，支持旧版 .pkl（无特征名时回退为空列表）
- **模型推理**: 导航栏"模型推理"按钮（训练/加载后启用），弹出 CTkToplevel 对话框，每输入特征一个输入框，支持单样本预测。分类任务显示类别+置信度(`predict_proba`)，回归任务显示预测值，含输入校验

### 时间序列模式

- **开关**: 右侧面板"时间序列预测模式" CTkSwitch，切换时显示/隐藏 `ts_config_frame` 配置面板
- **日期列检测**: `time_series.detect_date_columns()` 按置信度评分（datetime64类型=100分，名称含date/time等+30分，字符串可解析为日期≥80%+60分），UI下拉框自动填充候选列
- **滞后特征生成**: `generate_lag_features()` 先按日期排序，对每个输入特征创建 lag1~lag{N} 列（`np.roll` + NaN裁剪），目标值向后平移 forecast_horizon 步，裁剪后返回 (n_valid, n_in×lags) 的 X 和 (n_valid, n_out) 的 y。特征命名规则: `{原列名}_lag{k}`
- **递归多步预测**: `recursive_predict()` 接收 (lag_window, n_in_orig) 窗口矩阵，每步展平为一行滞后特征 → `model_handler.predict()` → 将预测值追加到窗口末尾（丢弃最旧行）→ 重复 forecast_horizon 次。误差随步数累积
- **训练路径分支**: `_train_thread()` 中 `is_time_series=True` 时调用 `generate_lag_features()` 替代 `prepare_train_data()`，训练后将最后 lag_window 行保存到 `_ts_last_window` 供推理自动填充
- **推理对话框**: `_do_ts_inference()` 按时间步（t最新, t-1, …, t-N）分组显示输入框，自动填充训练数据最后窗口值，点击后递归预测并显示 t+1, t+2, … 各步预测值
- **TS指标**: 回归任务在 `include_time_series_metrics=True` 时额外返回 MAPE(%) 和 SMAPE(%)，UI 动态显示/隐藏对应指标卡片（零分母安全处理，返回 NaN）
- **配置持久化**: `TimeSeriesConfig` dataclass 通过 `to_dict()`/`from_dict()` 序列化，随模型保存至 .pkl，加载时完整恢复，推理时据此重建正确的窗口大小和特征数
- **非TS路径完全隔离**: `is_time_series=False` 时所有代码路径与原逻辑一致，零影响

## UI Layout

- **左侧(40%)**: 特征选择池，CTkScrollableFrame列表，X输入/Y输出勾选框，选中行背景高亮
- **右侧(60%)**:
  - 上部(30%): 算法选择下拉框 → 时间序列开关+配置面板（日期列、滞后窗口1-30、预测步长1-20）→ 参数配置区（含全局迭代滑块）→ 训练控制 → 进度条
  - 下部(70%): 性能看板（R²、MAE、RMSE指标卡片，时间序列模式下额外显示MAPE/SMAPE，根据数值自动着色）
