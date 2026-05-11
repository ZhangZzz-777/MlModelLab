"""
KNN 算法配置
简单直观，需归一化
"""

ALGO_CONFIG = {
    'name': 'KNN',
    'description': '简单直观，需归一化',
    'category': 'other',

    'needs_scaling': True,
    'supports_classification': True,
    'supports_regression': True,

    # 无迭代参数
    'iter_param': None,

    'params': {
        'n_neighbors': {
            'label': '邻居数',
            'type': 'slider',
            'default': 5,
            'min': 1,
            'max': 20
        },
        'weights': {
            'label': '权重方式',
            'type': 'dropdown',
            'default': 'distance',
            'options': ['uniform', 'distance']
        },
        'algorithm': {
            'label': '算法',
            'type': 'dropdown',
            'default': 'auto',
            'options': ['auto', 'ball_tree', 'kd_tree', 'brute']
        },
    },

    'model_params': {
        'n_neighbors': 5,
        'weights': 'distance'
    },
}