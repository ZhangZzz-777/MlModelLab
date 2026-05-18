"""
XGBoost 分类器配置
"""

ALGO_CONFIG = {
    "name": "XGBoost分类",
    "task_type": "classification",
    "description": "梯度提升树，效果通常最好，支持加权损失和正则化。",
    "needs_scaling": False,
    "params": {
        "max_depth": {
            "type": "int",
            "default": 6,
            "min": 3,
            "max": 15,
            "tooltip": "每棵树的最大深度。"
        },
        "learning_rate": {
            "type": "float",
            "default": 0.01,
            "min": 0.01,
            "max": 0.3,
            "step": 0.01,
            "tooltip": "学习率（shrinkage），控制每棵树的贡献。"
        },
        "subsample": {
            "type": "float",
            "default": 0.8,
            "min": 0.5,
            "max": 1.0,
            "step": 0.1,
            "tooltip": "每棵树使用的样本比例，防止过拟合。"
        },
    },
    "fixed_params": {
        "random_state": 42,
        "colsample_bytree": 0.8,
    },
}

ITER_MAPPING = {
    "param": "n_estimators",
    "label": "树的数量",
}
