"""
模型训练模块
负责多种机器学习模型创建、训练、评估、保存/加载
支持：XGBoost, LightGBM, GBDT, AdaBoost, RandomForest, DecisionTree,
     MLPRegressor, DeepMLP, KNN, SVM, BayesianRidge, TwoStageModel
包含：类别变量处理、缺失值处理、分类/回归自动切换、多输出支持
"""

import numpy as np
import joblib
import re
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    AdaBoostRegressor, AdaBoostClassifier
)
from sklearn.multioutput import MultiOutputRegressor  # 多输出回归包装器（正确的导入位置）
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import BayesianRidge
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Dict, Optional, Tuple, Any, List
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class TrainingCancelled(Exception):
    """训练被用户取消"""
    pass


# 尝试导入XGBoost和LightGBM（可选依赖）
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


class ModelHandler:
    """模型训练类（支持多种算法，自动预处理，多输出支持）"""

    SUPPORTED_MODELS = [
        'XGBoost', 'LightGBM', 'GBDT', 'AdaBoost',
        'RandomForest', 'DecisionTree',
        'MLPRegressor', 'DeepMLP',
        'KNN', 'SVM', 'BayesianRidge'
    ]

    # 需要特征缩放的模型
    NEEDS_SCALING = ['KNN', 'SVM', 'MLPRegressor', 'DeepMLP']

    # 原生支持多输出的模型（不需要MultiOutputRegressor包装）
    # 注意：LightGBM的sklearn API不支持多输出，需要包装
    MULTIOUTPUT_SUPPORTED = ['XGBoost', 'RandomForest', 'DecisionTree', 'KNN', 'MLPRegressor', 'DeepMLP']

    def __init__(self):
        self.model: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.preprocessor: Optional[ColumnTransformer] = None
        self.imputer: Optional[SimpleImputer] = None
        self.is_trained: bool = False
        self.model_name: str = ''
        self.needs_scaling: bool = False
        self.is_classification: bool = False  # 是否分类任务
        self.is_multioutput: bool = False     # 是否多输出任务
        self.input_features: List[str] = []  # 输入特征名列表
        self.output_features: List[str] = []  # 输出特征名列表
        self._cancel_training: bool = False   # 取消训练标志
        self.time_series_config: Optional[dict] = None  # 时间序列配置

    def detect_task_type(self, y: np.ndarray) -> str:
        """
        自动检测任务类型（回归/分类）

        Args:
            y: 目标变量

        Returns:
            'regression' 或 'classification'
        """
        unique_values = np.unique(y)
        n_unique = len(unique_values)
        n_samples = len(y)

        # 判断条件：
        # 1. 唯一值数量 <= 10 且 占样本比例 < 5%
        # 2. 或者明确是 0/1 二分类
        if n_unique <= 10 and n_unique / n_samples < 0.05:
            return 'classification'
        elif set(unique_values) == {0, 1} or set(unique_values) == {0} or set(unique_values) == {1}:
            return 'classification'
        else:
            return 'regression'

    def parse_hidden_layers(self, layers_str: str) -> tuple:
        """
        安全解析隐藏层参数

        Args:
            layers_str: 如 "100,50" 或 "(100,50)" 或 "100"

        Returns:
            tuple: 如 (100, 50) 或 (100,)
        """
        numbers = re.findall(r'\d+', str(layers_str))
        if not numbers:
            return (100, 50)
        result = tuple(max(1, int(n)) for n in numbers)
        if len(result) > 6:
            result = result[:6]
        return result

    def preprocess_data(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        数据预处理：缺失值填充 + 类别变量编码

        Args:
            X: 输入特征
            fit: 是否拟合预处理器

        Returns:
            处理后的特征
        """
        # 1. 缺失值填充
        if fit:
            self.imputer = SimpleImputer(strategy='mean')
            X_imputed = self.imputer.fit_transform(X)
        else:
            X_imputed = self.imputer.transform(X)

        # 2. 类别变量处理（自动检测非数值列）
        # 注意：这里假设 X 已经是数值型，如果有字符串需要额外处理
        # 当前实现主要处理数值型数据

        return X_imputed

    def create_model(self, model_name: str, params: Dict = None, is_classification: bool = False) -> Any:
        """
        创建指定类型的模型

        Args:
            model_name: 模型名称
            params: 模型参数字典
            is_classification: 是否分类任务

        Returns:
            模型实例
        """
        self.model_name = model_name
        self.is_classification = is_classification
        self.needs_scaling = model_name in self.NEEDS_SCALING
        self._cancel_training = False

        # 默认参数
        default_params = self._get_default_params(model_name)
        if params:
            params = self._process_params(model_name, params)
            default_params.update(params)

        # 根据任务类型选择模型
        if is_classification:
            model = self._create_classifier(model_name, default_params)
        else:
            model = self._create_regressor(model_name, default_params)

        self.model = model

        # 创建缩放器（如果需要）
        if self.needs_scaling:
            self.scaler = StandardScaler()
        else:
            self.scaler = None

        return self.model

    def _create_regressor(self, model_name: str, params: Dict) -> Any:
        """创建回归模型"""
        if model_name == 'XGBoost':
            if not HAS_XGBOOST:
                raise ImportError("XGBoost未安装，请运行: pip install xgboost")
            return xgb.XGBRegressor(**params)

        elif model_name == 'LightGBM':
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM未安装，请运行: pip install lightgbm")
            return lgb.LGBMRegressor(**params, verbosity=-1)

        elif model_name == 'GBDT':
            return GradientBoostingRegressor(**params)

        elif model_name == 'AdaBoost':
            base = DecisionTreeRegressor(max_depth=3)
            return AdaBoostRegressor(estimator=base, **params)

        elif model_name == 'RandomForest':
            return RandomForestRegressor(**params)

        elif model_name == 'DecisionTree':
            return DecisionTreeRegressor(**params)

        elif model_name == 'MLPRegressor':
            # 合并默认参数和用户参数
            mlp_params = {
                'hidden_layer_sizes': params.get('hidden_layer_sizes', (100, 50)),
                'activation': params.get('activation', 'relu'),
                'solver': 'adam',
                'learning_rate_init': params.get('learning_rate_init', 0.001),
                'max_iter': params.get('max_iter', 500),
                'early_stopping': True,
                'random_state': 42
            }
            return MLPRegressor(**mlp_params)

        elif model_name == 'DeepMLP':
            deep_params = {
                'hidden_layer_sizes': params.get('hidden_layer_sizes', (256, 128, 64)),
                'activation': params.get('activation', 'relu'),
                'solver': 'adam',
                'alpha': 0.001,
                'learning_rate_init': params.get('learning_rate_init', 0.001),
                'learning_rate': 'adaptive',
                'max_iter': params.get('max_iter', 1000),
                'early_stopping': True,
                'validation_fraction': 0.1,
                'random_state': 42,
            }
            return MLPRegressor(**deep_params)

        elif model_name == 'KNN':
            return KNeighborsRegressor(**params)

        elif model_name == 'SVM':
            return SVR(**params)

        elif model_name == 'BayesianRidge':
            return BayesianRidge(**params)

        raise ValueError(f"不支持的模型: {model_name}")

    def _create_classifier(self, model_name: str, params: Dict) -> Any:
        """创建分类模型"""
        if model_name == 'XGBoost':
            if not HAS_XGBOOST:
                raise ImportError("XGBoost未安装")
            return xgb.XGBClassifier(**params)

        elif model_name == 'LightGBM':
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM未安装")
            return lgb.LGBMClassifier(**params, verbosity=-1)

        elif model_name == 'RandomForest':
            return RandomForestClassifier(**params)

        elif model_name == 'DecisionTree':
            return DecisionTreeClassifier(**params)

        elif model_name == 'KNN':
            return KNeighborsClassifier(**params)

        elif model_name == 'SVM':
            svc_params = {k: v for k, v in params.items() if k != 'epsilon'}
            return SVC(**svc_params)

        elif model_name == 'MLPRegressor':
            return MLPClassifier(**params)

        elif model_name == 'DeepMLP':
            deep_params = {
                'hidden_layer_sizes': params.get('hidden_layer_sizes', (256, 128, 64)),
                'activation': params.get('activation', 'relu'),
                'solver': 'adam',
                'alpha': 0.001,
                'learning_rate_init': params.get('learning_rate_init', 0.001),
                'learning_rate': 'adaptive',
                'max_iter': params.get('max_iter', 1000),
                'early_stopping': True,
                'validation_fraction': 0.1,
                'random_state': 42,
            }
            return MLPClassifier(**deep_params)

        elif model_name == 'GBDT':
            return GradientBoostingClassifier(**params)

        elif model_name == 'AdaBoost':
            base = DecisionTreeClassifier(max_depth=3)
            return AdaBoostClassifier(estimator=base, **params)

        elif model_name == 'BayesianRidge':
            raise ValueError("BayesianRidge 仅支持回归任务，不支持分类")

        else:
            raise ValueError(f"不支持的分类模型: {model_name}")

    def _get_default_params(self, model_name: str) -> Dict:
        """从算法配置读取模型默认参数（单一数据源）"""
        from algorithms import get_algo_config
        algo_config = get_algo_config(model_name)
        return algo_config.get('model_params', {}).copy()

    def _process_params(self, model_name: str, params: Dict) -> Dict:
        """处理特殊参数格式"""
        processed = {}
        for key, value in params.items():
            # 神经网络隐藏层处理
            if key == 'hidden_layers' and model_name in ['MLPRegressor', 'DeepMLP']:
                processed['hidden_layer_sizes'] = self.parse_hidden_layers(value)

            # LightGBM参数映射：subsample → bagging_fraction
            elif key == 'subsample' and model_name == 'LightGBM':
                processed['bagging_fraction'] = float(value)

            # 贝叶斯先验参数和收敛阈值（浮点数）
            elif key in ['alpha_1', 'alpha_2', 'lambda_1', 'lambda_2', 'tol']:
                try:
                    processed[key] = float(value)
                except:
                    if key == 'tol':
                        processed[key] = 1e-3
                    else:
                        processed[key] = 1e-6

            # 截距项（布尔值转换）
            elif key == 'fit_intercept':
                if isinstance(value, bool):
                    processed[key] = value
                elif isinstance(value, str):
                    processed[key] = value.lower() in ['true', 'yes', '1']
                else:
                    processed[key] = bool(value)

            # max_features特殊处理
            elif key == 'max_features':
                if value in ['sqrt', 'log2', 'all']:
                    if value == 'all':
                        processed[key] = None
                    else:
                        processed[key] = value
                else:
                    try:
                        processed[key] = int(float(value))
                    except:
                        processed[key] = 'sqrt'

            # 整数参数
            elif key in ['n_estimators', 'max_depth', 'num_leaves', 'min_samples_split',
                        'min_samples_leaf', 'n_neighbors', 'max_iter', 'n_iter']:
                processed[key] = int(float(value))

            # 浮点参数
            elif key in ['learning_rate', 'learning_rate_init', 'C', 'epsilon', 'alpha',
                        'ccp_alpha', 'subsample']:
                processed[key] = float(value)

            # gamma参数（字符串或数值）
            elif key == 'gamma':
                if value in ['scale', 'auto']:
                    processed[key] = value
                else:
                    try:
                        processed[key] = float(value)
                    except:
                        processed[key] = 'scale'

            # 其他参数直接传递
            else:
                processed[key] = value
        return processed

    def cancel_training(self):
        """取消训练"""
        self._cancel_training = True

    def train(self, X_train: np.ndarray, y_train: np.ndarray, progress_callback=None) -> Dict:
        """
        训练模型（支持取消和进度回调，自动处理多输出）

        Args:
            X_train: 训练特征
            y_train: 训练目标
            progress_callback: 进度回调函数

        Returns:
            训练信息字典
        """
        if self.model is None:
            raise ValueError("模型未创建，请先调用 create_model")

        self._cancel_training = False

        # 检测是否是多输出任务
        self.is_multioutput = y_train.ndim > 1 and y_train.shape[1] > 1

        # 如果是多输出且模型不支持，则使用MultiOutputRegressor包装
        if self.is_multioutput and self.model_name not in self.MULTIOUTPUT_SUPPORTED:
            if not self.is_classification:
                self.model = MultiOutputRegressor(self.model)
                logger.info("[多输出模式] %s 已自动包装为 MultiOutputRegressor", self.model_name)

        # 数据预处理
        if progress_callback:
            progress_callback(0.1)

        X_processed = self.preprocess_data(X_train, fit=True)

        if self._cancel_training:
            raise TrainingCancelled()

        # 特征缩放（如果需要）
        if self.needs_scaling and self.scaler:
            X_scaled = self.scaler.fit_transform(X_processed)
        else:
            X_scaled = X_processed

        if progress_callback:
            progress_callback(0.3)

        if self._cancel_training:
            raise TrainingCancelled()

        # 训练模型（捕获收敛警告）
        import warnings
        convergence_warning = None
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.model.fit(X_scaled, y_train)

            # 检查收敛警告
            for warning in w:
                if 'ConvergenceWarning' in str(warning.category):
                    convergence_warning = str(warning.message)

        if self._cancel_training:
            raise TrainingCancelled()

        self.is_trained = True

        result = {
            'train_samples': len(X_train),
            'model_name': self.model_name,
            'is_multioutput': self.is_multioutput,
            'convergence_warning': convergence_warning  # 收敛警告信息
        }

        return result

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """预测"""
        if not self.is_trained:
            raise ValueError("模型未训练")

        # 预处理
        X_processed = self.preprocess_data(X_test, fit=False)

        # 特征缩放
        if self.needs_scaling and self.scaler:
            X_scaled = self.scaler.transform(X_processed)
        else:
            X_scaled = X_processed

        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray):
        """预测类别概率（仅分类模型有效，否则返回 None）"""
        if not self.is_trained:
            raise ValueError("模型未训练")
        if not self.is_classification:
            return None

        X_processed = self.preprocess_data(X, fit=False)
        if self.needs_scaling and self.scaler:
            X_scaled = self.scaler.transform(X_processed)
        else:
            X_scaled = X_processed

        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)
        return None

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 include_time_series_metrics: bool = False) -> Dict:
        """评估模型性能（可选包含时间序列指标 MAPE/SMAPE）"""
        if self.is_classification:
            return {
                'Accuracy': accuracy_score(y_true, y_pred),
                'R2': r2_score(y_true, y_pred),
            }
        else:
            result = {
                'R2': r2_score(y_true, y_pred),
                'MAE': mean_absolute_error(y_true, y_pred),
                'MSE': mean_squared_error(y_true, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            }
            if include_time_series_metrics:
                from time_series import calculate_mape, calculate_smape
                result['MAPE'] = calculate_mape(y_true, y_pred)
                result['SMAPE'] = calculate_smape(y_true, y_pred)
            return result

    def save_model(self, path: str, input_features: list = None, output_features: list = None) -> bool:
        """保存模型（包含特征名、编码器和多输出状态）"""
        if not self.is_trained:
            return False
        try:
            save_data = {
                'model': self.model,
                'scaler': self.scaler,
                'imputer': self.imputer,
                'model_name': self.model_name,
                'needs_scaling': self.needs_scaling,
                'is_classification': self.is_classification,
                'is_multioutput': self.is_multioutput,
                'encoder': None,
                'input_features': input_features or [],
                'output_features': output_features or [],
                'time_series_config': self.time_series_config,
            }
            joblib.dump(save_data, path)
            return True
        except Exception as e:
            logger.error("保存模型失败: %s", e)
            return False

    def load_model(self, path: str) -> bool:
        """加载模型（包含编码器和多输出状态）"""
        try:
            save_data = joblib.load(path)
            self.model = save_data['model']
            self.scaler = save_data.get('scaler')
            self.imputer = save_data.get('imputer')
            self.model_name = save_data.get('model_name', 'Unknown')
            self.needs_scaling = save_data.get('needs_scaling', False)
            self.is_classification = save_data.get('is_classification', False)
            self.is_multioutput = save_data.get('is_multioutput', False)
            self.encoder = save_data.get('encoder')
            self.input_features = save_data.get('input_features', [])
            self.output_features = save_data.get('output_features', [])
            self.time_series_config = save_data.get('time_series_config', None)
            self.is_trained = True
            return True
        except Exception as e:
            logger.error("加载模型失败: %s", e)
            return False