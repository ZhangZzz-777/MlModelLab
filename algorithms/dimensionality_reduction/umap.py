"""
UMAP 降维配置
"""

ALGO_CONFIG = {
    "name": "UMAP",
    "task_type": "dimensionality_reduction",
    "description": "统一流形逼近与投影，非线性降维方法，比t-SNE更快，同时保留局部和全局结构。",
    "needs_scaling": True,
    "params": {
        "n_components": {
            "type": "int",
            "default": 2,
            "min": 2,
            "max": 3,
            "tooltip": "降维后的目标维度（通常2或3用于可视化）。"
        },
        "n_neighbors": {
            "type": "int",
            "default": 15,
            "min": 2,
            "max": 100,
            "tooltip": "邻居数，越小越关注局部结构，越大越关注全局结构。"
        },
        "min_dist": {
            "type": "float",
            "default": 0.1,
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "tooltip": "嵌入空间中点之间的最小距离。较小值产生更紧密的簇。"
        },
    },
    "fixed_params": {
        "random_state": 42,
    },
}
