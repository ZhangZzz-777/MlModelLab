"""
K均值聚类配置
"""

ALGO_CONFIG = {
    "name": "K均值聚类",
    "task_type": "clustering",
    "description": "经典聚类算法，需预设簇数，适合球形簇分布，收敛速度快。",
    "needs_scaling": True,
    "params": {
        "n_clusters": {
            "type": "int",
            "default": 3,
            "min": 2,
            "max": 20,
            "tooltip": "将数据划分的簇（类别）数量。"
        },
        "init": {
            "type": "select",
            "options": ["k-means++", "random"],
            "default": "k-means++",
            "tooltip": "'k-means++' 选择较好的初始中心，'random' 随机初始化。"
        },
        "scaler_type": {
            "type": "select",
            "options": ["standard", "minmax", "robust"],
            "default": "standard",
            "tooltip": "特征缩放方式。'standard' 标准化(Z-score)，'minmax' 归一化(0~1)，'robust' 对异常值鲁棒(基于分位数)。"
        },
    },
    "fixed_params": {
        "n_init": 10,
        "random_state": 42,
    },
}

ITER_MAPPING = {
    "param": "max_iter",
    "label": "最大迭代",
}
