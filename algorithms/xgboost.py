"""
XGBoost 算法配置
效果最好，支持加权损失
"""

ALGO_CONFIG = {
    # 基本信息
    'name': 'XGBoost',
    'description': '效果最好，支持加权损失',
    'category': 'boosting',

    # 是否需要特征缩放
    'needs_scaling': False,

    # 支持的任务类型
    'supports_classification': True,
    'supports_regression': True,

    # 迭代参数
    'iter_param': {'param': 'n_estimators', 'label': '树的数量'},

    # UI参数配置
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
        'subsample': {
            'label': '子采样比例',
            'type': 'slider',
            'default': 0.8,
            'min': 0.5,
            'max': 1.0,
            'tooltip': '每棵树使用的样本比例，防止过拟合'
        },
    },

    # 模型默认参数
    'model_params': {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    },
}