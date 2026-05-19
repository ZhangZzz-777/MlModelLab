"""
贝叶斯岭回归配置
"""

ALGO_CONFIG = {
    "name": "贝叶斯岭回归",
    "task_type": "regression",
    "description": "贝叶斯岭回归，自动从数据中学习正则化强度，适合高维小样本数据，可给出预测不确定性。",
    "needs_scaling": False,
    "params": {
        "tol": {
            "type": "float",
            "default": 1e-3,
            "min": 1e-5,
            "max": 1e-1,
            "step": 1e-4,
            "tooltip": "收敛阈值。两次迭代的参数变化小于此值时停止训练。值越小精度越高但越慢。"
        },
        "fit_intercept": {
            "type": "boolean",
            "default": True,
            "tooltip": "是否拟合截距项。关闭则强制回归直线经过原点。"
        },
    },
    "fixed_params": {
        "alpha_1": 1e-6,   # 噪声精度 Gamma 先验形状 (sklearn 默认)
        "alpha_2": 1e-6,   # 噪声精度 Gamma 先验速率
        "lambda_1": 1e-6,  # 权重精度 Gamma 先验形状
        "lambda_2": 1e-6,  # 权重精度 Gamma 先验速率
    },
}

ITER_MAPPING = {
    "param": "max_iter",
    "label": "贝叶斯迭代",
}
