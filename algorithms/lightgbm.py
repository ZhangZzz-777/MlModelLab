"""
LightGBM 算法配置
高效，适合大数据
"""

ALGO_CONFIG = {
    'name': 'LightGBM',
    'description': '高效，适合大数据',
    'category': 'boosting',

    'needs_scaling': False,
    'supports_classification': True,
    'supports_regression': True,

    'iter_param': {'param': 'n_estimators', 'label': '树的数量'},

    'params': {
        'max_depth': {
            'label': '最大深度',
            'type': 'slider',
            'default': 6,
            'min': 3,
            'max': 15
        },
        'learning_rate': {
            'label': '学习率',
            'type': 'slider',
            'default': 0.1,
            'min': 0.01,
            'max': 0.3
        },
        'num_leaves': {
            'label': '叶子数',
            'type': 'slider',
            'default': 31,
            'min': 15,
            'max': 127
        },
        'subsample': {
            'label': '子采样比例',
            'type': 'slider',
            'default': 0.8,
            'min': 0.5,
            'max': 1.0,
            'tooltip': '每棵树使用的样本比例，防止过拟合'
        },
    },

    'model_params': {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.1,
        'num_leaves': 31,
        'random_state': 42
    },
}