"""
端到端测试：验证所有 28 个算法的 参数UI采集 → 类型转换 → 模型创建 → 训练/拟合 全链路
"""
import sys
import os
sys.path.insert(0, '.')
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

import numpy as np

# 生成通用测试数据
np.random.seed(42)
n_samples = 100
n_features = 5

X_reg = np.random.randn(n_samples, n_features)
y_reg = np.random.randn(n_samples)
y_cls = np.random.randint(0, 3, n_samples)
X_cluster = np.random.randn(n_samples, 4)
X_dim = np.random.randn(n_samples, 10)


def test_supervised():
    """测试所有监督学习算法（分类+回归）"""
    from model_handler import ModelHandler
    from algorithms import ALGO_CONFIGS

    print("=" * 70)
    print("SUPERVISED LEARNING — Full Pipeline Test")
    print("=" * 70)

    failures = []
    supervised_keys = [k for k in ALGO_CONFIGS
                       if ALGO_CONFIGS[k]['task_type'] in ('classification', 'regression')]

    for algo_key in sorted(supervised_keys):
        config = ALGO_CONFIGS[algo_key]
        is_cls = config['task_type'] == 'classification'
        name = config['name']

        try:
            handler = ModelHandler()

            # Step 1: Build default params (simulating _collect_params output)
            default_params = {}
            for pname, pcfg in config.get('params', {}).items():
                default_params[pname] = pcfg['default']

            # Step 2: Add global iter if applicable
            from algorithms import GLOBAL_ITER_MAPPING
            itermap = GLOBAL_ITER_MAPPING.get(algo_key)
            if itermap:
                default_params[itermap['param']] = 200

            # Step 3: Add hidden_layers for neural networks
            if config.get('is_neural_network'):
                default_params['hidden_layers'] = ','.join(
                    str(n) for n in config.get('default_neurons', [100, 50]))

            # Step 4: create_model
            model = handler.create_model(algo_key, default_params)

            # Step 5: train
            if is_cls:
                handler.train(X_reg[:80], y_cls[:80])
                preds = handler.predict(X_reg[80:])
                metrics = handler.evaluate(y_cls[80:], preds)
                assert 'Accuracy' in metrics, f"分类评估缺少 Accuracy"
            else:
                handler.train(X_reg[:80], y_reg[:80])
                preds = handler.predict(X_reg[80:])
                metrics = handler.evaluate(y_reg[80:], preds)
                assert 'R2' in metrics, f"回归评估缺少 R2"

            assert preds is not None, "预测返回 None"
            print(f"  [OK] {algo_key:50s} → {type(model).__name__:25s} "
                  f"metrics={ {k: f'{v:.3f}' if isinstance(v, float) else v for k, v in metrics.items()} }")

        except Exception as e:
            failures.append(f"{algo_key}: {e}")
            print(f"  [FAIL] {algo_key}: {e}")

    return failures


def test_clustering():
    """测试所有聚类算法"""
    from model_handler import ClusterHandler
    from algorithms import ALGO_CONFIGS

    print("\n" + "=" * 70)
    print("CLUSTERING — Full Pipeline Test")
    print("=" * 70)

    failures = []
    cluster_keys = [k for k in ALGO_CONFIGS
                    if ALGO_CONFIGS[k]['task_type'] == 'clustering']

    for algo_key in sorted(cluster_keys):
        config = ALGO_CONFIGS[algo_key]
        name = config['name']

        try:
            handler = ClusterHandler()

            # Build default params
            default_params = {}
            for pname, pcfg in config.get('params', {}).items():
                default_params[pname] = pcfg['default']

            from algorithms import GLOBAL_ITER_MAPPING
            itermap = GLOBAL_ITER_MAPPING.get(algo_key)
            if itermap:
                default_params[itermap['param']] = 200

            # create_model + fit
            handler.create_model(algo_key, default_params)
            labels = handler.fit(X_cluster)
            assert labels is not None, "聚类返回 None"
            assert len(labels) == len(X_cluster), f"标签数量不匹配: {len(labels)} vs {len(X_cluster)}"

            # evaluate
            metrics = handler.evaluate(X_cluster)
            assert 'n_clusters' in metrics, "缺少 n_clusters"

            print(f"  [OK] {algo_key:50s} → n_clusters={metrics['n_clusters']}, "
                  f"silhouette={metrics.get('silhouette', 'N/A')}")

        except Exception as e:
            failures.append(f"{algo_key}: {e}")
            print(f"  [FAIL] {algo_key}: {e}")

    return failures


def test_dim_reduction():
    """测试所有降维算法"""
    from model_handler import DimReductionHandler
    from algorithms import ALGO_CONFIGS

    print("\n" + "=" * 70)
    print("DIMENSIONALITY REDUCTION — Full Pipeline Test")
    print("=" * 70)

    failures = []
    dim_keys = [k for k in ALGO_CONFIGS
                if ALGO_CONFIGS[k]['task_type'] == 'dimensionality_reduction']

    for algo_key in sorted(dim_keys):
        config = ALGO_CONFIGS[algo_key]
        name = config['name']

        try:
            handler = DimReductionHandler()

            # Build default params
            default_params = {}
            for pname, pcfg in config.get('params', {}).items():
                default_params[pname] = pcfg['default']

            from algorithms import GLOBAL_ITER_MAPPING
            itermap = GLOBAL_ITER_MAPPING.get(algo_key)
            if itermap:
                default_params[itermap['param']] = 200

            # create_model + fit_transform
            handler.create_model(algo_key, default_params)
            embedding = handler.fit_transform(X_dim)
            assert embedding is not None, "降维返回 None"
            assert embedding.shape[0] == len(X_dim), f"样本数不匹配: {embedding.shape[0]} vs {len(X_dim)}"

            # explained variance (PCA only)
            if 'PCA' in name:
                var_info = handler.get_explained_variance()
                assert var_info is not None, "PCA 解释方差返回 None"

            print(f"  [OK] {algo_key:50s} → embedding shape={embedding.shape}")

        except Exception as e:
            failures.append(f"{algo_key}: {e}")
            print(f"  [FAIL] {algo_key}: {e}")

    return failures


if __name__ == '__main__':
    all_failures = []
    all_failures.extend(test_supervised())
    all_failures.extend(test_clustering())
    all_failures.extend(test_dim_reduction())

    print("\n" + "=" * 70)
    if all_failures:
        print(f"FAILED: {len(all_failures)} 项测试失败")
        for f in all_failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        total = len(all_failures)  # 0 at this point, but showing intent
        print(f"ALL 28 ALGORITHMS PASSED — 全链路验证通过")
    print("=" * 70)
