"""
层次聚类配置
"""

ALGO_CONFIG = {
    "name": "层次聚类",
    "task_type": "clustering",
    "description": "自底向上合并簇，生成树状图，可通过树状图后选簇数。Ward方法需欧氏距离。",
    "needs_scaling": True,
    "params": {
        "n_clusters": {
            "type": "int",
            "default": 3,
            "min": 2,
            "max": 20,
            "tooltip": "从树状图切分的最终簇数。"
        },
        "linkage": {
            "type": "select",
            "options": ["ward", "complete", "average", "single"],
            "default": "ward",
            "tooltip": "簇间距离度量。'ward' 最小化簇内方差，'complete' 最远邻，'average' 平均距离。"
        },
        "scaler_type": {
            "type": "select",
            "options": ["standard", "minmax", "robust"],
            "default": "standard",
            "tooltip": "特征缩放。'ward' 方法需配合标准化使用。"
        },
    },
    "fixed_params": {},
}
