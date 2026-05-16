"""
决策树回归器配置
"""

ALGO_CONFIG = {
    "name": "决策树回归",
    "task_type": "regression",
    "description": "可解释性强，通过树结构直观展示决策逻辑，CCP后剪枝优化泛化。",
    "needs_scaling": False,
    "params": {
        "max_depth": {
            "type": "int",
            "default": 10,
            "min": 3,
            "max": 30,
            "tooltip": "树的最大深度。"
        },
        "min_samples_split": {
            "type": "int",
            "default": 5,
            "min": 2,
            "max": 20,
            "tooltip": "内部节点再划分所需的最小样本数。"
        },
        "min_samples_leaf": {
            "type": "int",
            "default": 2,
            "min": 1,
            "max": 10,
            "tooltip": "叶节点最少样本数。"
        },
        "ccp_alpha": {
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 0.1,
            "step": 0.01,
            "tooltip": "后剪枝复杂度参数。"
        },
    },
    "fixed_params": {
        "random_state": 42,
    },
}
