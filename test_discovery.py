"""
验证 Layer 1 + Layer 2: 算法配置发现与加载
"""

import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

from algorithms import (ALGO_CONFIGS, GLOBAL_ITER_MAPPING,
                         get_categories, get_category_label,
                         get_algorithms_by_category, is_supervised)

print("=" * 60)
print("Algorithm Discovery Verification")
print("=" * 60)

# 1. 统计各分类的算法数量
print("\n[1] Algorithm count by category:")
for cat in get_categories():
    algos = get_algorithms_by_category(cat)
    print(f"  {get_category_label(cat)} ({cat}): {len(algos)} algorithms")
    for name, config in algos.items():
        task_ok = "OK" if config.get("task_type") == cat else "MISMATCH!"
        needs_scale = "scale" if config.get("needs_scaling") else "no-scale"
        nn = ", NN" if config.get("is_neural_network") else ""
        has_iter = ", has_iter" if GLOBAL_ITER_MAPPING.get(f"{cat}:{name}") else ""
        print(f"    - {name} [{task_ok}] [{needs_scale}{nn}{has_iter}]")

# 2. 验证 key 格式
print(f"\n[2] Total ALGO_CONFIGS keys: {len(ALGO_CONFIGS)}")
for key in sorted(ALGO_CONFIGS.keys()):
    cat, name = key.split(":", 1)
    print(f"  {key}")

# 3. 验证 is_supervised
print(f"\n[3] is_supervised checks:")
for cat in get_categories():
    print(f"  {cat}: {is_supervised(cat)}")

# 4. 验证 GLOBAL_ITER_MAPPING
print(f"\n[4] GLOBAL_ITER_MAPPING entries: {len(GLOBAL_ITER_MAPPING)}")
iter_count = sum(1 for v in GLOBAL_ITER_MAPPING.values() if v is not None)
print(f"  With iter mapping: {iter_count}")
print(f"  Without iter mapping: {len(GLOBAL_ITER_MAPPING) - iter_count}")

# 5. Check for required fields
print(f"\n[5] Config field validation:")
for key, config in ALGO_CONFIGS.items():
    required = ["name", "task_type", "description", "needs_scaling", "params"]
    missing = [f for f in required if f not in config]
    if missing:
        print(f"  [FAIL] {key}: missing fields: {missing}")
    else:
        print(f"  [OK] {key}")

print("\n" + "=" * 60)
print("VERIFICATION COMPLETE")
print("=" * 60)
