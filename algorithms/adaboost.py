"""
AdaBoost 算法配置
对异常值敏感
"""

ALGO_CONFIG = {
    'name': 'AdaBoost',
    'description': '对异常值敏感',
    'category': 'boosting',

    'needs_scaling': False,
    'supports_classification': True,
    'supports_regression': True,

    'iter_param': {'param': 'n_estimators', 'label': '迭代次数'},

    'params': {
        'learning_rate': {
            'label': '学习率',
            'type': 'slider',
            'default': 0.1,
            'min': 0.01,
            'max': 1.0
        },
    },

    'model_params': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'random_state': 42
    },
}