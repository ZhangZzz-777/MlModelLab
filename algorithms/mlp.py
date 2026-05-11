"""
MLPRegressor 算法配置
BP神经网络，自定义层数和神经元
"""

ALGO_CONFIG = {
    'name': 'MLPRegressor',
    'description': 'BP神经网络，自定义层数和神经元',
    'category': 'neural_network',

    'needs_scaling': True,
    'supports_classification': True,
    'supports_regression': True,

    'iter_param': {'param': 'max_iter', 'label': '最大轮数'},

    # 神经网络特殊配置
    'is_neural_network': True,
    'default_layers': 2,
    'default_neurons': [100, 50],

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
        'hidden_layer_sizes': (100, 50),
        'activation': 'relu',
        'solver': 'adam',
        'max_iter': 500,
        'early_stopping': True,
        'random_state': 42
    },
}