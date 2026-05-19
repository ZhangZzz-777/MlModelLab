"""
K近邻分类器配置
"""

ALGO_CONFIG = {
    "name": "K近邻分类",
    "task_type": "classification",
    "description": "简单直观，基于距离投票的分类方法，需特征归一化。",
    "needs_scaling": True,
    "params": {
        "n_neighbors": {
            "type": "int",
            "default": 5,
            "min": 1,
            "max": 20,
            "tooltip": "投票的邻居数量，值越小边界越复杂。"
        },
        "weights": {
            "type": "select",
            "options": ["uniform", "distance"],
            "default": "distance",
            "tooltip": "'uniform' 所有邻居权重相同，'distance' 近邻权重更大。"
        },
        "algorithm": {
            "type": "select",
            "options": ["auto", "ball_tree", "kd_tree", "brute"],
            "default": "auto",
            "tooltip": "最近邻搜索算法，'auto' 会自动选择最佳算法。"
        },
    },
    "fixed_params": {},
}
