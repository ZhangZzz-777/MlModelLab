"""
LightGBM 分类器配置
"""

ALGO_CONFIG = {
    "name": "LightGBM分类",
    "task_type": "classification",
    "description": "微软开源的高效梯度提升框架，训练速度极快，适合大规模数据。",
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
            "tooltip": "学习率。"
        },
        "num_leaves": {
            "type": "int",
            "default": 31,
            "min": 15,
            "max": 127,
            "tooltip": "每棵树的叶子节点数。"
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
        "verbosity": -1,
    },
}

ITER_MAPPING = {
    "param": "n_estimators",
    "label": "树的数量",
}
