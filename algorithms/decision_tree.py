"""
DecisionTree 算法配置
可解释性强，CCP后剪枝优化泛化
"""

ALGO_CONFIG = {
    'name': 'DecisionTree',
    'description': '可解释性强，CCP后剪枝优化泛化',
    'category': 'tree',

    'needs_scaling': False,
    'supports_classification': True,
    'supports_regression': True,

    # 无迭代参数
    'iter_param': None,

    'params': {
        'max_depth': {
            'label': '最大深度',
            'type': 'slider',
            'default': 10,
            'min': 3,
            'max': 30
        },
        'min_samples_split': {
            'label': '分裂阈值',
            'type': 'slider',
            'default': 5,
            'min': 2,
            'max': 20
        },
        'min_samples_leaf': {
            'label': '叶节点阈值',
            'type': 'slider',
            'default': 2,
            'min': 1,
            'max': 10
        },
        'ccp_alpha': {
            'label': '后剪枝α',
            'type': 'slider',
            'default': 0.0,
            'min': 0.0,
            'max': 0.1
        },
    },

    'model_params': {
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'ccp_alpha': 0.0,
        'random_state': 42
    },
}