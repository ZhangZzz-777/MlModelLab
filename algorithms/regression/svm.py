"""
支持向量机回归 (SVR) 配置
"""

ALGO_CONFIG = {
    "name": "支持向量机回归 (SVR)",
    "task_type": "regression",
    "description": "基于支持向量机的回归算法，对异常值具有较好的鲁棒性。",
    "needs_scaling": True,
    "params": {
        "C": {
            "type": "float",
            "default": 1.0,
            "min": 0.01,
            "max": 100.0,
            "step": 0.1,
            "tooltip": "正则化参数。值越小，正则化越强。"
        },
        "kernel": {
            "type": "select",
            "options": ["linear", "poly", "rbf", "sigmoid"],
            "default": "rbf",
            "tooltip": "核函数类型。"
        },
        "epsilon": {
            "type": "float",
            "default": 0.1,
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "tooltip": "SVR 的不敏感管宽度。管内的误差不会受到惩罚。"
        },
        "gamma": {
            "type": "select",
            "options": ["scale", "auto"],
            "default": "scale",
            "tooltip": "核系数，仅对 'rbf', 'poly' 和 'sigmoid' 有效。"
        },
    },
    "fixed_params": {
        "random_state": 42,
    },
}

ITER_MAPPING = {
    "param": "max_iter",
    "label": "最大迭代",
}
