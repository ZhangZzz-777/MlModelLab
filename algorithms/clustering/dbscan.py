"""
DBSCAN 聚类配置
"""

ALGO_CONFIG = {
    "name": "DBSCAN",
    "task_type": "clustering",
    "description": "基于密度的聚类，无需预设簇数，自动识别噪声点(-1标签)，可发现任意形状簇。",
    "needs_scaling": True,
    "params": {
        "eps": {
            "type": "float",
            "default": 0.5,
            "min": 0.01,
            "max": 5.0,
            "step": 0.01,
            "tooltip": "邻域半径。两个样本被视为邻居的最大距离。"
        },
        "min_samples": {
            "type": "int",
            "default": 5,
            "min": 2,
            "max": 50,
            "tooltip": "核心点所需的最小邻居数（含自身）。"
        },
        "scaler_type": {
            "type": "select",
            "options": ["standard", "minmax", "robust"],
            "default": "robust",
            "tooltip": "特征缩放。DBSCAN 对异常值敏感，推荐 'robust'（基于分位数缩放）。"
        },
    },
    "fixed_params": {},
}
