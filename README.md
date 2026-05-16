# ML Model Lab

机器学习训练平台，基于 CustomTkinter 构建的现代风格 GUI 应用。覆盖 4 种任务类型，28 个算法。

## 功能

- **数据管理**: CSV/Excel 上传，自动编码检测，缺失值处理，Label/OneHot 编码切换
- **特征选择**: 双列 X/Y 复选框，选中高亮+变色反馈，无监督模式自适应隐藏 Y 列
- **分类** (9 算法): SVM / 决策树 / 随机森林 / KNN / 神经网络 / XGBoost / LightGBM / GBDT / AdaBoost
- **回归** (11 算法): SVR / 决策树 / 随机森林 / KNN / MLP / 深度MLP / XGBoost / LightGBM / GBDT / AdaBoost / 贝叶斯岭回归
- **聚类** (5 算法): K均值 / 层次聚类 / DBSCAN / 高斯混合模型 / 谱聚类
- **降维** (3 算法): PCA / t-SNE / UMAP
- **时间序列预测**: 滞后特征生成，递归多步预测，MAPE/SMAPE 评估
- **模型持久化**: .pkl 保存/加载，含完整元数据
- **性能看板**: 动态指标卡片，按类别自适应切换

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

## 打包

```bash
pyinstaller build.spec --clean
# 输出: dist/MLModelLab/
```

## 测试

```bash
python test_params.py       # 参数管道验证
python test_discovery.py    # 算法目录发现验证
python test_e2e_full.py     # 28 算法全链路验证
```

## 项目结构

```
├── main.py              # 入口
├── app.py               # GUI 核心 (CustomTkinter)
├── data_handler.py      # 数据处理
├── model_handler.py     # 模型处理器 (3 个 Handler 类)
├── time_series.py       # 时间序列模块
├── algorithms/          # 算法配置 (4 子目录, 28 算法)
├── build.spec           # PyInstaller 打包配置
└── logs/                # 日志
```

详细文档见 `功能概述.md` 及各算子执行流程文档。
