"""
RandomForest 算法配置
稳定，适合阶梯数据
"""

ALGO_CONFIG = {
    'name': 'RandomForest',
    'description': '稳定，适合阶梯数据',
    'category': 'tree',

    'needs_scaling': False,
    'supports_classification': True,
    'supports_regression': True,

    'iter_param': {'param': 'n_estimators', 'label': '树的数量'},

    'params': {
        'max_depth': {
            'label': '最大深度',
            'type': 'slider',
            'default': 10,
            'min': 5,
            'max': 30
        },
        'min_samples_split': {
            'label': '分裂阈值',
            'type': 'slider',
            'default': 5,
            'min': 2,
            'max': 20
        },
        'max_features': {
            'label': '特征采样',
            'type': 'dropdown',
            'default': 'sqrt',
            'options': ['sqrt', 'log2', 'all'],
            'tooltip': '每棵树使用的特征比例，sqrt/log2增加随机性'
        },
    },

    'model_params': {
        'n_estimators': 200,
        'max_depth': 10,
        'min_samples_split': 5,
        'random_state': 42
    },
}