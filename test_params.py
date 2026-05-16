"""
参数传递验证测试
检查UI参数是否正确传递到模型（新版 alog_key = "category:name" 格式）
"""
import sys
import os
sys.path.insert(0, '.')
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

from model_handler import ModelHandler, TrainingCancelled


def test_all_params():
    handler = ModelHandler()
    failures = []

    # 新版 key = "category:name"
    test_cases = [
        {
            'algo_key': 'regression:XGBoost回归',
            'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8}
        },
        {
            'algo_key': 'regression:LightGBM回归',
            'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'num_leaves': 31, 'subsample': 0.8}
        },
        {
            'algo_key': 'regression:GBDT回归',
            'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8}
        },
        {
            'algo_key': 'regression:随机森林回归',
            'params': {'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 5, 'max_features': 'sqrt'}
        },
        {
            'algo_key': 'regression:决策树回归',
            'params': {'max_depth': 10, 'min_samples_split': 5, 'min_samples_leaf': 2, 'ccp_alpha': 0.01}
        },
        {
            'algo_key': 'regression:MLP回归',
            'params': {'hidden_layers': '100,50', 'activation': 'relu', 'learning_rate_init': 0.001, 'max_iter': 500}
        },
        {
            'algo_key': 'regression:深度MLP回归',
            'params': {'hidden_layers': '256,128,64', 'activation': 'relu', 'learning_rate_init': 0.001, 'max_iter': 1000}
        },
        {
            'algo_key': 'regression:K近邻回归',
            'params': {'n_neighbors': 5, 'weights': 'distance', 'algorithm': 'auto'}
        },
        {
            'algo_key': 'regression:支持向量机回归 (SVR)',
            'params': {'kernel': 'rbf', 'C': 1.0, 'epsilon': 0.1, 'gamma': 'scale', 'max_iter': 1000}
        },
        {
            'algo_key': 'regression:贝叶斯岭回归',
            'params': {'max_iter': 300, 'alpha_1': 1e-6, 'alpha_2': 1e-6, 'lambda_1': 1e-6, 'lambda_2': 1e-6,
                       'tol': 1e-3, 'fit_intercept': True}
        },
    ]

    print("=" * 60)
    print("Parameter Validation Test")
    print("=" * 60)

    for case in test_cases:
        algo_key = case['algo_key']
        params = case['params']
        algo_name = algo_key.split(':', 1)[1]
        print(f"\n[{algo_name}] Input: {params}")

        try:
            handler._cancel_training = False
            model = handler.create_model(algo_key, params)
            processed = handler._process_params(algo_name, params)

            # LightGBM: subsample must be converted to bagging_fraction
            if 'LightGBM' in algo_key:
                assert 'bagging_fraction' in processed, \
                    f"[FAIL] {algo_name}: subsample 未转换为 bagging_fraction"
                assert processed['bagging_fraction'] == 0.8, \
                    f"[FAIL] {algo_name}: bagging_fraction 值不正确: {processed['bagging_fraction']}"

            # Neural networks: hidden_layers string must become hidden_layer_sizes tuple
            if 'MLP' in algo_key or '深度MLP' in algo_name:
                assert 'hidden_layer_sizes' in processed, \
                    f"[FAIL] {algo_name}: hidden_layers 未转换为 hidden_layer_sizes"
                assert isinstance(processed['hidden_layer_sizes'], tuple), \
                    f"[FAIL] {algo_name}: hidden_layer_sizes 不是 tuple: {type(processed['hidden_layer_sizes'])}"

            # BayesianRidge: all prior params must be present and numeric
            if '贝叶斯' in algo_key:
                for key in ['alpha_1', 'alpha_2', 'lambda_1', 'lambda_2', 'tol']:
                    assert key in processed, f"[FAIL] {algo_name}: {key} 缺失"
                    assert isinstance(processed[key], float), \
                        f"[FAIL] {algo_name}: {key} 应为 float，实际 {type(processed[key])}"
                assert 'fit_intercept' in processed, f"[FAIL] {algo_name}: fit_intercept 缺失"

            # KNN: int params must be int
            if 'K近邻' in algo_key:
                assert isinstance(processed.get('n_neighbors'), int), \
                    f"[FAIL] {algo_name}: n_neighbors 应为 int"

            # All models: model must be created without error
            assert model is not None, f"[FAIL] {algo_name}: 模型创建返回 None"

            print(f"  [OK] Model: {type(model).__name__} | Processed: {processed}")

        except Exception as e:
            failures.append(f"{algo_name}: {e}")
            print(f"  [FAIL] {e}")

    # --- Classification-specific tests ---
    print("\n--- Classification Tests ---")
    cls_tests = [
        'classification:XGBoost分类',
        'classification:随机森林分类',
        'classification:K近邻分类',
        'classification:支持向量机',
        'classification:神经网络分类',
        'classification:GBDT分类',
        'classification:AdaBoost分类',
    ]
    for algo_key in cls_tests:
        try:
            handler._cancel_training = False
            model = handler.create_model(algo_key, {})
            print(f"  [OK] {algo_key}: {type(model).__name__}")
        except Exception as e:
            failures.append(f"{algo_key}: {e}")
            print(f"  [FAIL] {algo_key}: {e}")

    # Test BayesianRidge correctly rejects classification
    try:
        handler._cancel_training = False
        handler.create_model('classification:贝叶斯岭回归', {})
        failures.append("BayesianRidge: 应拒绝分类任务但未报错")
        print("  [FAIL] BayesianRidge: 应拒绝分类任务")
    except ValueError:
        print("  [OK] BayesianRidge: 正确拒绝分类任务")

    # Test TrainingCancelled exception
    try:
        raise TrainingCancelled()
    except TrainingCancelled:
        print("  [OK] TrainingCancelled: 异常正常抛出和捕获")

    print("\n" + "=" * 60)
    if failures:
        print(f"FAILED: {len(failures)} 项测试失败")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == '__main__':
    test_all_params()
