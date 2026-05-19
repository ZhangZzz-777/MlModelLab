"""
SVM 分类器配置
"""

ALGO_CONFIG = {
    "name": "支持向量机",
    "task_type": "classification",
    "description": "强大的非线性分类器，适合中小规模的高维数据集。",
    "needs_scaling": True,
    "params": {
        "C": {
            "type": "float",
            "default": 1.0,
            "min": 0.01,
            "max": 100.0,
            "step": 0.1,
            "tooltip": "正则化参数。值越小，正则化越强（容忍更多错分样本以换取更大的间隔）。"
        },
        "kernel": {
            "type": "select",
            "options": ["linear", "poly", "rbf", "sigmoid"],
            "default": "rbf",
            "tooltip": "核函数类型。'rbf' 通常是最佳默认选择。"
        },
        "gamma": {
            "type": "select",
            "options": ["scale", "auto"],
            "default": "scale",
            "tooltip": "核系数，仅对 'rbf', 'poly' 和 'sigmoid' 有效。"
        },
        "probability": {
            "type": "boolean",
            "default": True,
            "tooltip": "是否启用概率估计。开启会减慢训练速度，但预测时需要。"
        },
        "class_weight": {
            "type": "select",
            "options": ["None", "balanced"],
            "default": "None",
            "tooltip": "类别权重。'balanced' 自动按样本比例调整各类的 C 值，适合类别不平衡。"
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
