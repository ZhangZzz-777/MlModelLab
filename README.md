# ML Model Lab - 机器学习训练平台

现代风格机器学习训练软件，基于CustomTkinter构建。

## 功能特性

- **数据上传**: CSV、Excel单文件
- **特征选择**: 多选输入特征(X)和输出目标(Y)，选中高亮反馈
- **KNN训练**: 可配置邻居数、权重方式
- **性能看板**: R²、MAE、RMSE卡片化显示
- **结果图表**: 预测vs真实值散点图，支持多输出
- **模型保存**: .pkl格式

## 使用方法

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行程序

```bash
py -3 main.py
```

### 打包exe

```bash
pyinstaller build.spec
```

输出: `dist/MLTrainingDemo/`

## 界面设计

- **左侧**: 数据概览(5行预览) + 特征选择池(双列X/Y复选框)
- **右侧**: 算法选择 + 参数配置 + 性能看板 + 结果图表
- **风格**: 现代简约，圆角卡片，科技蓝强调色

## 文件结构

```
demo/
├── main.py           # 入口
├── app.py            # GUI(CustomTkinter)
├── data_handler.py   # 数据处理
├── model_handler.py  # KNN模型
├── requirements.txt  # 依赖
├── build.spec        # 打包配置
└── README.md
```