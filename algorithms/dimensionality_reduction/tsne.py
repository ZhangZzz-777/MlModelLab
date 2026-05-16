"""
t-SNE 降维配置
"""

ALGO_CONFIG = {
    "name": "t-SNE",
    "task_type": "dimensionality_reduction",
    "description": "t分布随机邻域嵌入，非线性流形学习方法，擅长保留数据局部结构，适合可视化。",
    "needs_scaling": True,
    "params": {
        "n_components": {
            "type": "int",
            "default": 2,
            "min": 2,
            "max": 3,
            "tooltip": "降维后的目标维度（通常2或3用于可视化）。"
        },
        "perplexity": {
            "type": "int",
            "default": 30,
            "min": 5,
            "max": 50,
            "tooltip": "平衡局部与全局结构的参数，建议在5-50之间。小数据集用较小值。"
        },
        "learning_rate": {
            "type": "float",
            "default": 200.0,
            "min": 10.0,
            "max": 1000.0,
            "step": 10.0,
            "tooltip": "优化学习率，通常10-1000，太大可能导致数据分布成球状。"
        },
        "max_iter": {
            "type": "int",
            "default": 1000,
            "min": 250,
            "max": 5000,
            "tooltip": "最大迭代次数。sklearn 要求至少 250，值越大嵌入质量越好但越慢。"
        },
    },
    "fixed_params": {
        "random_state": 42,
    },
}
