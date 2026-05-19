"""
AdaBoost 分类器配置
"""

ALGO_CONFIG = {
    "name": "AdaBoost分类",
    "task_type": "classification",
    "description": "自适应提升，对异常值敏感，不断修正前一轮的错误样本权重。",
    "needs_scaling": False,
    "params": {
        "learning_rate": {
            "type": "float",
            "default": 0.01,
            "min": 0.01,
            "max": 1.0,
            "step": 0.01,
            "tooltip": "学习率。"
        },
    },
    "fixed_params": {
        "random_state": 42,
        "estimator__max_depth": 3,  # 基础决策树深度
    },
}

ITER_MAPPING = {
    "param": "n_estimators",
    "label": "迭代次数",
}
