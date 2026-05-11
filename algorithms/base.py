"""
算法配置基础结构定义
所有算法配置应遵循此结构
"""

from typing import Dict, Any, Optional, List


class AlgorithmConfig:
    """算法配置基类"""

    # 算法名称
    name: str = ""

    # 算法描述
    description: str = ""

    # 算法类别: boosting, tree, neural_network, other
    category: str = "other"

    # 是否需要特征缩放 (StandardScaler)
    needs_scaling: bool = False

    # 是否支持分类任务
    supports_classification: bool = True

    # 是否支持回归任务
    supports_regression: bool = True

    # 迭代参数配置 (None表示无迭代参数)
    iter_param: Optional[Dict] = None
    # 格式: {'param': '参数名', 'label': '显示标签'}

    # UI参数配置
    params: Dict[str, Dict] = {}
    # 格式: {
    #     'param_name': {
    #         'label': '显示名称',
    #         'type': 'slider/dropdown/entry',
    #         'default': 默认值,
    #         'min': 最小值,  # slider
    #         'max': 最大值,  # slider
    #         'options': [],  # dropdown
    #     }
    # }

    # 模型默认参数 (传递给sklearn/xgboost/lightgbm)
    model_params: Dict[str, Any] = {}

    # 特殊配置
    special_config: Dict[str, Any] = {}


def create_slider_param(label: str, default: float, min_val: float, max_val: float) -> Dict:
    """创建滑块参数配置"""
    return {
        'label': label,
        'type': 'slider',
        'default': default,
        'min': min_val,
        'max': max_val
    }


def create_dropdown_param(label: str, default: str, options: List[str]) -> Dict:
    """创建下拉框参数配置"""
    return {
        'label': label,
        'type': 'dropdown',
        'default': default,
        'options': options
    }


def create_entry_param(label: str, default: str) -> Dict:
    """创建输入框参数配置"""
    return {
        'label': label,
        'type': 'entry',
        'default': default
    }