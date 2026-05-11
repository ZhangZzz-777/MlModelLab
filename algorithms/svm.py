"""
SVM 算法配置
小样本效果好，Gamma控制样本影响范围
"""

ALGO_CONFIG = {
    'name': 'SVM',
    'description': '小样本效果好，Gamma控制样本影响范围',
    'category': 'other',

    'needs_scaling': True,
    'supports_classification': True,
    'supports_regression': True,

    'iter_param': {'param': 'max_iter', 'label': '最大轮数'},

    'params': {
        'kernel': {
            'label': '核函数',
            'type': 'dropdown',
            'default': 'rbf',
            'options': ['rbf', 'linear', 'poly', 'sigmoid']
        },
        'C': {
            'label': '正则化C',
            'type': 'slider',
            'default': 1.0,
            'min': 0.1,
            'max': 10.0
        },
        'epsilon': {
            'label': '容忍度',
            'type': 'slider',
            'default': 0.1,
            'min': 0.01,
            'max': 0.5
        },
        'gamma': {
            'label': 'Gamma',
            'type': 'dropdown',
            'default': 'scale',
            'options': ['scale', 'auto', '0.1', '0.01', '0.001']
        },
    },

    'model_params': {
        'kernel': 'rbf',
        'C': 1.0,
        'epsilon': 0.1,
        'gamma': 'scale'
    },
}