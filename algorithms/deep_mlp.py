"""
DeepMLP 算法配置
深层网络，支持最多6层
"""

ALGO_CONFIG = {
    'name': 'DeepMLP',
    'description': '深层网络，支持最多6层',
    'category': 'neural_network',

    'needs_scaling': True,
    'supports_classification': True,
    'supports_regression': True,

    'iter_param': {'param': 'max_iter', 'label': '最大轮数'},

    # 神经网络特殊配置
    'is_neural_network': True,
    'default_layers': 3,
    'default_neurons': [256, 128, 64],

    'params': {
        'activation': {
            'label': '激活函数',
            'type': 'dropdown',
            'default': 'relu',
            'options': ['relu', 'tanh', 'logistic']
        },
        'learning_rate_init': {
            'label': '初始学习率',
            'type': 'slider',
            'default': 0.001,
            'min': 0.0001,
            'max': 0.1,
            'tooltip': '神经网络步长，太小收敛慢，太大易震荡'
        },
    },

    'model_params': {
        'hidden_layer_sizes': (256, 128, 64),
        'activation': 'relu',
        'solver': 'adam',
        'alpha': 0.001,
        'learning_rate': 'adaptive',
        'max_iter': 1000,
        'early_stopping': True,
        'validation_fraction': 0.1,
        'random_state': 42
    },
}