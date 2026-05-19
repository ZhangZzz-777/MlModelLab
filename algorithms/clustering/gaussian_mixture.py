"""
高斯混合模型聚类配置
"""

ALGO_CONFIG = {
    "name": "高斯混合模型",
    "task_type": "clustering",
    "description": "软聚类（概率归属），假设数据来自多个高斯分布的混合，适合椭球形簇。",
    "needs_scaling": True,
    "params": {
        "n_components": {
            "type": "int",
            "default": 3,
            "min": 1,
            "max": 20,
            "tooltip": "高斯分布的数量（即簇数）。"
        },
        "covariance_type": {
            "type": "select",
            "options": ["full", "tied", "diag", "spherical"],
            "default": "full",
            "tooltip": "协方差类型。'full' 最灵活，'spherical' 最简单（各向同性）。"
        },
        "scaler_type": {
            "type": "select",
            "options": ["standard", "minmax", "robust"],
            "default": "standard",
            "tooltip": "特征缩放。GMM 对特征尺度敏感，推荐标准化。"
        },
    },
    "fixed_params": {
        "n_init": 1,
        "random_state": 42,
    },
}

ITER_MAPPING = {
    "param": "max_iter",
    "label": "最大迭代",
}
