"""
谱聚类配置
"""

ALGO_CONFIG = {
    "name": "谱聚类",
    "task_type": "clustering",
    "description": "基于图论的聚类方法，将数据视为图的节点进行切分，适合非凸形状簇。",
    "needs_scaling": True,
    "params": {
        "n_clusters": {
            "type": "int",
            "default": 3,
            "min": 2,
            "max": 20,
            "tooltip": "最终切分的簇数。"
        },
        "affinity": {
            "type": "select",
            "options": ["rbf", "nearest_neighbors"],
            "default": "rbf",
            "tooltip": "构建相似度图的方法。'rbf' 使用高斯核，'nearest_neighbors' 使用近邻图。"
        },
        "scaler_type": {
            "type": "select",
            "options": ["standard", "minmax", "robust"],
            "default": "standard",
            "tooltip": "特征缩放。RBF 核对特征尺度敏感，推荐标准化。"
        },
    },
    "fixed_params": {
        "assign_labels": "kmeans",
        "random_state": 42,
    },
}
