"""
随机森林分类器配置
"""

ALGO_CONFIG = {
    "name": "随机森林分类",
    "task_type": "classification",
    "description": "集成多棵决策树，稳定不易过拟合，适合高维特征和阶梯型数据。",
    "needs_scaling": False,
    "params": {
        "max_depth": {
            "type": "int",
            "default": 10,
            "min": 5,
            "max": 30,
            "tooltip": "每棵树的最大深度。"
        },
        "min_samples_split": {
            "type": "int",
            "default": 5,
            "min": 2,
            "max": 20,
            "tooltip": "内部节点再划分所需的最小样本数。"
        },
        "max_features": {
            "type": "select",
            "options": ["sqrt", "log2", "all"],
            "default": "sqrt",
            "tooltip": "每棵树使用的特征比例，sqrt/log2增加随机性。"
        },
        "class_weight": {
            "type": "select",
            "options": ["None", "balanced"],
            "default": "None",
            "tooltip": "类别权重。'balanced' 自动按样本比例加权，适合类别不平衡数据。"
        },
    },
    "fixed_params": {
        "random_state": 42,
    },
}

ITER_MAPPING = {
    "param": "n_estimators",
    "label": "树的数量",
}
