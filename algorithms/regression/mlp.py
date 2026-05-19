"""
MLP 回归器配置
"""

ALGO_CONFIG = {
    "name": "MLP回归",
    "task_type": "regression",
    "description": "BP神经网络回归器，自定义隐藏层数和每层神经元数量。",
    "needs_scaling": True,
    "is_neural_network": True,
    "default_layers": 2,
    "default_neurons": [100, 50],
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
            "tooltip": "初始学习率，太小收敛慢，太大易震荡。"
        },
    },
    "fixed_params": {
        "solver": "adam",
        "early_stopping": True,
        "random_state": 42,
    },
}

ITER_MAPPING = {
    "param": "max_iter",
    "label": "最大迭代",
}
