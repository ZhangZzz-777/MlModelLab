"""
算法模块 - 统一算法配置和实现
支持动态加载和扩展新算法
"""

import importlib
import logging
import os
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

# 自动发现并加载所有算法模块
def load_algorithms() -> Dict[str, Dict]:
    """
    自动加载 algorithms 目录下的所有算法配置

    Returns:
        算法配置字典 {算法名: 配置}
    """
    configs = {}

    # 获取当前目录下的所有算法模块
    current_dir = os.path.dirname(__file__)

    for filename in os.listdir(current_dir):
        if filename.endswith('.py') and filename not in ['__init__.py', 'base.py', 'registry.py']:
            module_name = filename[:-3]  # 去掉 .py

            try:
                module = importlib.import_module(f'algorithms.{module_name}')

                # 获取算法配置
                if hasattr(module, 'ALGO_CONFIG'):
                    algo_name = module.ALGO_CONFIG.get('name', module_name)
                    configs[algo_name] = module.ALGO_CONFIG

            except Exception as e:
                logger.warning("加载算法模块 %s 失败: %s", module_name, e)

    return configs


def get_algo_list() -> List[str]:
    """获取所有算法名称列表"""
    configs = load_algorithms()
    return list(configs.keys())


def get_algo_config(algo_name: str) -> Dict:
    """获取指定算法的配置"""
    configs = load_algorithms()
    return configs.get(algo_name, {})


def get_global_iter_mapping() -> Dict[str, Dict]:
    """获取全局迭代参数映射"""
    configs = load_algorithms()
    mapping = {}

    for algo_name, config in configs.items():
        iter_config = config.get('iter_param')
        if iter_config:
            mapping[algo_name] = iter_config
        else:
            mapping[algo_name] = None

    return mapping


# 导出加载的配置
ALGO_CONFIGS = load_algorithms()
GLOBAL_ITER_MAPPING = get_global_iter_mapping()