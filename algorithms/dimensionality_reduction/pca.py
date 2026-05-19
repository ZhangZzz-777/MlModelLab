"""
PCA 降维配置
"""

ALGO_CONFIG = {
    "name": "PCA",
    "task_type": "dimensionality_reduction",
    "description": "主成分分析，线性降维方法，保留数据最大方差方向，速度快，可解释性强。",
    "needs_scaling": True,
    "params": {
        "n_components": {
            "type": "int",
            "default": 2,
            "min": 1,
            "max": 10,
            "tooltip": "降维后的目标维度（主成分数量）。"
        },
        "svd_solver": {
            "type": "select",
            "options": ["auto", "full", "arpack", "randomized"],
            "default": "auto",
            "tooltip": "SVD求解器。'auto' 自动选择，'randomized' 适合大数据。"
        },
    },
    "fixed_params": {
        "random_state": 42,
    },
}
