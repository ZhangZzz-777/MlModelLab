"""
BayesianRidge 算法配置
可提供预测不确定性，完整的贝叶斯先验参数配置
"""

ALGO_CONFIG = {
    'name': 'BayesianRidge',
    'description': '贝叶斯岭回归，提供预测不确定性估计',
    'category': 'other',

    'needs_scaling': False,
    'supports_classification': False,
    'supports_regression': True,

    'iter_param': {'param': 'max_iter', 'label': '贝叶斯迭代'},

    'params': {
        # ===== 贝叶斯先验"四姊妹" =====
        # alpha参数控制噪声精度估计
        'alpha_1': {
            'label': 'α₁(噪声形状)',
            'type': 'entry',
            'default': '1e-6',
            'tooltip': '控制噪声精度Gamma分布的形状参数'
        },
        'alpha_2': {
            'label': 'α₂(噪声速率)',
            'type': 'entry',
            'default': '1e-6',
            'tooltip': '控制噪声精度Gamma分布的速率参数'
        },
        # lambda参数控制权重精度估计
        'lambda_1': {
            'label': 'λ₁(权重形状)',
            'type': 'entry',
            'default': '1e-6',
            'tooltip': '控制权重精度Gamma分布的形状参数'
        },
        'lambda_2': {
            'label': 'λ₂(权重速率)',
            'type': 'entry',
            'default': '1e-6',
            'tooltip': '控制权重精度Gamma分布的速率参数'
        },
        # ===== 收敛准则 =====
        'tol': {
            'label': '收敛阈值',
            'type': 'entry',
            'default': '1e-3',
            'tooltip': '两次迭代间参数变化小于此值时停止'
        },
        # ===== 线性模型标配 =====
        'fit_intercept': {
            'label': '计算截距',
            'type': 'dropdown',
            'default': 'True',
            'options': ['True', 'False'],
            'tooltip': '是否计算模型截距（直线是否经过原点）'
        },
    },

    'model_params': {
        'max_iter': 300,
        'tol': 1e-3,
        'alpha_1': 1e-6,
        'alpha_2': 1e-6,
        'lambda_1': 1e-6,
        'lambda_2': 1e-6,
        'fit_intercept': True
    },
}