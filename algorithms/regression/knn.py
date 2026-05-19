"""
K近邻回归器配置
"""

ALGO_CONFIG = {
    "name": "K近邻回归",
    "task_type": "regression",
    "description": "简单直观，基于距离加权平均的回归方法，需特征归一化。",
    "needs_scaling": True,
    "params": {
        "n_neighbors": {
            "type": "int",
            "default": 5,
            "min": 1,
            "max": 20,
            "tooltip": "邻居数量。"
        },
        "weights": {
            "type": "select",
            "options": ["uniform", "distance"],
            "default": "distance",
            "tooltip": "'uniform' 平均权重，'distance' 近邻权重更大。"
        },
        "algorithm": {
            "type": "select",
            "options": ["auto", "ball_tree", "kd_tree", "brute"],
            "default": "auto",
            "tooltip": "最近邻搜索算法。"
        },
    },
    "fixed_params": {},
}
