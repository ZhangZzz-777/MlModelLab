"""
算法模块 - 按类别组织
支持4种任务类型: classification / regression / clustering / dimensionality_reduction
递归扫描子目录，自动发现加载
"""

import os
import importlib

# 导出给外部使用的核心变量
ALGO_CONFIGS = {}
GLOBAL_ITER_MAPPING = {}

# 任务大类定义及其在 UI 上的显示名称
TASK_CATEGORIES = {
    "classification": "分类算子",
    "regression": "回归算子",
    "clustering": "聚类算子",
    "dimensionality_reduction": "降维算子"
}

# 监督学习类别（需要 Y 列 + 测试集划分）
SUPERVISED_CATEGORIES = {"classification", "regression"}


def _load_algorithms():
    """
    启动时自动扫描 algorithms 下的子目录，并加载所有的 ALGO_CONFIG。
    返回: Dict[str, Dict]  key = "category:name"
    """
    base_dir = os.path.dirname(__file__)

    for category in TASK_CATEGORIES.keys():
        category_dir = os.path.join(base_dir, category)

        # 如果目录不存在（可能还没建全），跳过
        if not os.path.exists(category_dir):
            continue

        for filename in sorted(os.listdir(category_dir)):
            if filename.endswith(".py") and not filename.startswith("__"):
                module_name = f"algorithms.{category}.{filename[:-3]}"

                try:
                    module = importlib.import_module(module_name)

                    if hasattr(module, "ALGO_CONFIG"):
                        config = module.ALGO_CONFIG

                        # 强校验：确保配置文件里的 task_type 和它所在的目录匹配
                        actual_task = config.get("task_type")
                        assert actual_task == category, \
                            f"[{filename}] task_type='{actual_task}' 与所在目录 '{category}' 不符！"

                        algo_name = config["name"]
                        # 构建核心路由 Key: 例如 "classification:支持向量机"
                        algo_key = f"{category}:{algo_name}"

                        ALGO_CONFIGS[algo_key] = config

                        # 提取迭代映射（如果有）
                        if hasattr(module, "ITER_MAPPING"):
                            GLOBAL_ITER_MAPPING[algo_key] = module.ITER_MAPPING
                        else:
                            GLOBAL_ITER_MAPPING[algo_key] = None

                except AssertionError as e:
                    print(f"[Warning] Task type mismatch: {e}")
                except Exception as e:
                    print(f"[Warning] Failed to load algorithm config from {module_name}: {e}")


# 执行扫描
_load_algorithms()


# ==========================================
# 供外界 (ModelHandler, UI) 调用的辅助 API
# ==========================================

def get_categories():
    """返回所有支持的任务大类的内部标识符，如 ['classification', ...]"""
    return list(TASK_CATEGORIES.keys())


def get_category_label(category_key):
    """根据标识符返回 UI 显示名称，如 '分类算子'"""
    return TASK_CATEGORIES.get(category_key, category_key)


def get_algorithms_by_category(category_key):
    """
    返回特定大类下的所有算法配置。
    返回格式: { "algo_name": config_dict, ... }
    """
    prefix = f"{category_key}:"
    result = {}
    for key, config in ALGO_CONFIGS.items():
        if config.get("task_type") == category_key:
            short_name = key.split(":", 1)[1] if ":" in key else key
            result[short_name] = config
    return result


def get_algo_config(full_key):
    """通过完整 key (如 'classification:支持向量机') 获取算法配置"""
    return ALGO_CONFIGS.get(full_key, {})


def is_supervised(category_or_key):
    """
    判断给定的类别或算法 key 是否属于监督学习。
    影响 UI 是否显示 Y 列和测试集划分控件。
    """
    if category_or_key in SUPERVISED_CATEGORIES:
        return True
    # 也可能是完整算法 key
    config = ALGO_CONFIGS.get(category_or_key)
    if config:
        return config.get("task_type") in SUPERVISED_CATEGORIES
    return False
