"""
参数传递验证测试
检查UI参数是否正确传递到模型
"""
import sys
import os
sys.path.insert(0, '.')
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

from model_handler import ModelHandler, TrainingCancelled


def test_all_params():
    handler = ModelHandler()
    failures = []

    test_cases = [
        {
            'algo': 'XGBoost',
            'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8}
        },
        {
            'algo': 'LightGBM',
            'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'num_leaves': 31, 'subsample': 0.8}
        },
        {
            'algo': 'GBDT',
            'params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8}
        },
        {
            'algo': 'RandomForest',
            'params': {'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 5, 'max_features': 'sqrt'}
        },
        {
            'algo': 'DecisionTree',
            'params': {'max_depth': 10, 'min_samples_split': 5, 'min_samples_leaf': 2, 'ccp_alpha': 0.01}
        },
        {
            'algo': 'MLPRegressor',
            'params': {'hidden_layers': '100,50', 'activation': 'relu', 'learning_rate_init': 0.001, 'max_iter': 500}
        },
        {
            'algo': 'DeepMLP',
            'params': {'hidden_layers': '256,128,64', 'activation': 'relu', 'learning_rate_init': 0.001, 'max_iter': 1000}
        },
        {
            'algo': 'KNN',
            'params': {'n_neighbors': 5, 'weights': 'distance', 'algorithm': 'auto'}
        },
        {
            'algo': 'SVM',
            'params': {'kernel': 'rbf', 'C': 1.0, 'epsilon': 0.1, 'gamma': 'scale', 'max_iter': 1000}
        },
        {
            'algo': 'BayesianRidge',
            'params': {'max_iter': 300, 'alpha_1': 1e-6, 'alpha_2': 1e-6, 'lambda_1': 1e-6, 'lambda_2': 1e-6,
                       'tol': 1e-3, 'fit_intercept': True}
        },
    ]

    print("=" * 60)
    print("Parameter Validation Test")
    print("=" * 60)

    for case in test_cases:
        algo = case['algo']
        params = case['params']
        print(f"\n[{algo}] Input: {params}")

        try:
            processed = handler._process_params(algo, params)
            model = handler.create_model(algo, params)

            # --- Assertions ---
            # LightGBM: subsample must be converted to bagging_fraction
            if algo == 'LightGBM':
                assert 'bagging_fraction' in processed, \
                    f"[FAIL] {algo}: subsample 未转换为 bagging_fraction"
                assert processed['bagging_fraction'] == 0.8, \
                    f"[FAIL] {algo}: bagging_fraction 值不正确: {processed['bagging_fraction']}"

            # Neural networks: hidden_layers string must become hidden_layer_sizes tuple
            if algo in ('MLPRegressor', 'DeepMLP'):
                assert 'hidden_layer_sizes' in processed, \
                    f"[FAIL] {algo}: hidden_layers 未转换为 hidden_layer_sizes"
                assert isinstance(processed['hidden_layer_sizes'], tuple), \
                    f"[FAIL] {algo}: hidden_layer_sizes 不是 tuple: {type(processed['hidden_layer_sizes'])}"

            # BayesianRidge: all prior params must be present and numeric
            if algo == 'BayesianRidge':
                for key in ['alpha_1', 'alpha_2', 'lambda_1', 'lambda_2', 'tol']:
                    assert key in processed, f"[FAIL] {algo}: {key} 缺失"
                    assert isinstance(processed[key], float), \
                        f"[FAIL] {algo}: {key} 应为 float，实际 {type(processed[key])}"
                assert 'fit_intercept' in processed, f"[FAIL] {algo}: fit_intercept 缺失"

            # KNN: int params must be int
            if algo == 'KNN':
                assert isinstance(processed.get('n_neighbors'), int), \
                    f"[FAIL] {algo}: n_neighbors 应为 int"

            # All models: model must be created without error
            assert model is not None, f"[FAIL] {algo}: 模型创建返回 None"

            print(f"  [OK] Model: {type(model).__name__} | Processed: {processed}")

        except Exception as e:
            failures.append(f"{algo}: {e}")
            print(f"  [FAIL] {e}")

    # --- Classification-specific tests ---
    print("\n--- Classification Tests ---")
    for algo in ['XGBoost', 'RandomForest', 'KNN', 'SVM', 'MLPRegressor', 'DeepMLP', 'GBDT', 'AdaBoost']:
        try:
            model = handler.create_model(algo, {}, is_classification=True)
            print(f"  [OK] {algo} Classifier: {type(model).__name__}")
        except Exception as e:
            failures.append(f"{algo} Classifier: {e}")
            print(f"  [FAIL] {algo} Classifier: {e}")

    # Test BayesianRidge correctly rejects classification
    try:
        handler.create_model('BayesianRidge', {}, is_classification=True)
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
