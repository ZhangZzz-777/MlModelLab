"""
DeepMLP 回归器配置
"""

ALGO_CONFIG = {
    "name": "深度MLP回归",
    "task_type": "regression",
    "description": "深层神经网络回归器，支持最多6个隐藏层，适合复杂非线性关系建模。",
    "needs_scaling": True,
    "is_neural_network": True,
    "default_layers": 3,
    "default_neurons": [256, 128, 64],
    "params": {
        "activation": {
            "type": "select",
            "options": ["relu", "tanh", "logistic"],
            "default": "relu",
            "tooltip": "激活函数。"
        },
        "learning_rate_init": {
            "type": "float",
            "default": 0.001,
            "min": 0.0001,
            "max": 0.1,
            "step": 0.0001,
            "tooltip": "初始学习率。"
        },
    },
    "fixed_params": {
        "solver": "adam",
        "alpha": 0.001,
        "learning_rate": "adaptive",
        "early_stopping": True,
        "validation_fraction": 0.1,
        "random_state": 42,
    },
}

ITER_MAPPING = {
    "param": "max_iter",
    "label": "最大迭代",
}
