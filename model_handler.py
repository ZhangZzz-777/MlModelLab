"""
模型训练模块
负责多种机器学习模型的创建、训练、评估、保存/加载
支持4种任务类型: classification / regression / clustering / dimensionality_reduction
"""

import numpy as np
import joblib
import re
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             accuracy_score, f1_score)
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    AdaBoostRegressor, AdaBoostClassifier
)
from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import BayesianRidge
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
from typing import Dict, Optional, Tuple, Any, List
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class TrainingCancelled(Exception):
    """训练被用户取消"""
    pass


def _translate_sklearn_error(e: Exception) -> str:
    """将常见 sklearn 异常消息翻译为中文"""
    msg = str(e)
    # 标签类型错误
    if "Unknown label type:" in msg:
        if "continuous-multioutput" in msg:
            return (
                "标签类型错误：检测到连续多输出目标变量。\n"
                "分类算法需要离散类别标签，但您选择的目标列包含连续数值。\n\n"
                "建议：\n"
                "1. 检查输出列选择是否正确\n"
                "2. 若目标确为连续值，请改用回归算法\n"
                "3. 若需分类，请确保目标列是离散类别（如 0/1/2）"
            )
        elif "continuous" in msg:
            return (
                "标签类型错误：检测到连续值目标变量。\n"
                "分类算法需要离散类别标签，但您选择的目标列包含连续数值。\n\n"
                "建议：\n"
                "1. 检查输出列选择是否正确\n"
                "2. 若目标确为连续值，请改用回归算法\n"
                "3. 若需分类，请确保目标列是离散类别"
            )
        return (
            "标签类型错误：无法识别的目标变量类型。\n"
            "分类算法需要离散类别标签。\n\n"
            "建议：检查输出列是否为类别数据，或改用回归算法。"
        )
    # 样本数不匹配
    if "Inconsistent number of samples" in msg:
        return (
            "数据维度不匹配：输入特征与输出目标的样本数不一致。\n"
            "请检查数据是否包含缺失行，或重新选择特征列与目标列。"
        )
    # NaN/Inf 错误
    if "Input X contains NaN" in msg or "Input X contains infinity" in msg:
        return (
            "数据包含无效值（NaN 或无穷大）。\n"
            "请检查数据中是否有空值或异常值，程序已尝试自动填充，"
            "但某些列可能填充后仍有问题。"
        )
    if "Input y contains NaN" in msg:
        return (
            "目标变量包含空值（NaN）。\n"
            "请检查输出列中是否有缺失数据，删除或填充后再试。"
        )
    # 其他错误：保留原始消息（技术信息在前，便于定位）
    return f"训练失败：{msg}"


def _safe_fit(model, X, y=None):
    """安全调用 model.fit()，将 sklearn 异常翻译为中文"""
    try:
        if y is not None:
            return model.fit(X, y)
        else:
            return model.fit(X)
    except ValueError as e:
        raise ValueError(_translate_sklearn_error(e)) from e


def _safe_fit_transform(model, X):
    """安全调用 model.fit_transform()，将 sklearn 异常翻译为中文"""
    try:
        return model.fit_transform(X)
    except ValueError as e:
        raise ValueError(_translate_sklearn_error(e)) from e


# 尝试导入可选依赖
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

try:
    import umap as _umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


# ============================================================
# ModelHandler — 监督学习（分类 / 回归）
# ============================================================

class ModelHandler:
    """监督学习模型训练类（分类 / 回归，支持多输出，自动预处理）"""

    # 原生支持多输出的模型（不需要MultiOutputRegressor包装）
    MULTIOUTPUT_SUPPORTED_NAMES = [
        'XGBoost回归', 'XGBoost分类',
        '随机森林回归', '随机森林分类',
        '决策树回归', '决策树分类',
        'K近邻回归', 'K近邻分类',
        'MLP回归', '深度MLP回归', '神经网络分类',
    ]

    def __init__(self):
        self.model: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.preprocessor: Optional[ColumnTransformer] = None
        self.imputer: Optional[SimpleImputer] = None
        self.is_trained: bool = False
        self.model_name: str = ''
        self.algo_key: str = ''           # "category:name" 格式
        self.needs_scaling: bool = False
        self.is_classification: bool = False
        self.is_multioutput: bool = False
        self.input_features: List[str] = []
        self.output_features: List[str] = []
        self._cancel_training: bool = False
        self.time_series_config: Optional[dict] = None

    def detect_task_type(self, y: np.ndarray) -> str:
        """自动检测目标任务类型（回归/分类）"""
        unique_values = np.unique(y)
        n_unique = len(unique_values)
        n_samples = len(y)

        if n_unique <= 10 and n_unique / n_samples < 0.05:
            return 'classification'
        elif set(unique_values) == {0, 1} or set(unique_values) == {0} or set(unique_values) == {1}:
            return 'classification'
        else:
            return 'regression'

    def parse_hidden_layers(self, layers_str: str) -> tuple:
        """安全解析隐藏层参数字符串 → 元组"""
        numbers = re.findall(r'\d+', str(layers_str))
        if not numbers:
            return (100, 50)
        result = tuple(max(1, int(n)) for n in numbers)
        if len(result) > 6:
            result = result[:6]
        return result

    def preprocess_data(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """缺失值填充"""
        if fit:
            self.imputer = SimpleImputer(strategy='mean')
            X_imputed = self.imputer.fit_transform(X)
        else:
            X_imputed = self.imputer.transform(X)
        return X_imputed

    # ─── 模型创建 ───

    def create_model(self, algo_key: str, params: Dict = None) -> Any:
        """
        根据 algo_key 创建模型（分类或回归）。

        Args:
            algo_key: 完整算法key，如 "regression:随机森林回归"
            params: 用户参数字典
        """
        from algorithms import ALGO_CONFIGS

        self.algo_key = algo_key
        config = ALGO_CONFIGS.get(algo_key)
        if not config:
            raise ValueError(f"未知算法 Key: {algo_key}")

        task_type = config.get("task_type")
        if task_type not in ("classification", "regression"):
            raise ValueError(f"ModelHandler 仅支持分类/回归，收到: {task_type}")

        self.model_name = config.get("name", algo_key)
        self.is_classification = (task_type == "classification")
        self.needs_scaling = config.get("needs_scaling", False)
        self._cancel_training = False
        self.is_trained = False
        self.is_multioutput = False

        # 组装完整参数字典: fixed_params + 从 params[].default 提取的默认值 → 用户覆盖
        full_params = self._build_model_params(config, params)

        if self.is_classification:
            self.model = self._create_classifier(self.model_name, full_params)
        else:
            self.model = self._create_regressor(self.model_name, full_params)

        if self.needs_scaling:
            self.scaler = StandardScaler()
        else:
            self.scaler = None

        return self.model

    def _build_model_params(self, config: Dict, user_params: Dict = None) -> Dict:
        """从新版配置格式构建传递给sklearn的完整参数字典"""
        # Step 1: 从 params[].default 提取默认值
        full = {}
        for param_name, param_cfg in config.get("params", {}).items():
            full[param_name] = param_cfg.get("default")

        # Step 2: 合并 fixed_params（不暴露在UI中的固定参数）
        full.update(config.get("fixed_params", {}))

        # Step 3: 合并用户参数（经 _process_params 转换）
        if user_params:
            processed = self._process_params(self.model_name, user_params)
            full.update(processed)

        return full

    def _process_params(self, model_name: str, params: Dict) -> Dict:
        """处理特殊参数格式（类型转换 + 名称映射）"""
        processed = {}
        for key, value in params.items():
            # 神经网络隐藏层: "100,50" → (100, 50)
            if key == 'hidden_layers' and model_name in ['MLP回归', '深度MLP回归', '神经网络分类']:
                processed['hidden_layer_sizes'] = self.parse_hidden_layers(value)

            # LightGBM: subsample → bagging_fraction
            elif key == 'subsample' and 'LightGBM' in model_name:
                processed['bagging_fraction'] = float(value)

            # 贝叶斯先验参数 + 收敛阈值
            elif key in ['alpha_1', 'alpha_2', 'lambda_1', 'lambda_2', 'tol']:
                try:
                    processed[key] = float(value)
                except Exception:
                    processed[key] = 1e-3 if key == 'tol' else 1e-6

            # 截距项（布尔值转换）
            elif key == 'fit_intercept':
                if isinstance(value, bool):
                    processed[key] = value
                elif isinstance(value, str):
                    processed[key] = value.lower() in ['true', 'yes', '1']
                else:
                    processed[key] = bool(value)

            # class_weight: 'None' → None
            elif key == 'class_weight':
                processed[key] = None if value in ('None', 'none', '') else value

            # max_features: 'all' → None
            elif key == 'max_features':
                if value in ['sqrt', 'log2']:
                    processed[key] = value
                elif value == 'all':
                    processed[key] = None
                else:
                    try:
                        processed[key] = int(float(value))
                    except Exception:
                        processed[key] = 'sqrt'

            # 整数参数
            elif key in ['n_estimators', 'max_depth', 'num_leaves', 'min_samples_split',
                         'min_samples_leaf', 'n_neighbors', 'max_iter',
                         'n_clusters', 'n_components', 'min_samples', 'perplexity']:
                processed[key] = int(float(value))

            # 浮点参数
            elif key in ['learning_rate', 'learning_rate_init', 'C', 'epsilon', 'alpha',
                         'ccp_alpha', 'eps', 'min_dist']:
                processed[key] = float(value)

            # gamma参数
            elif key == 'gamma':
                if value in ['scale', 'auto']:
                    processed[key] = value
                else:
                    try:
                        processed[key] = float(value)
                    except Exception:
                        processed[key] = 'scale'

            # 其他参数直接传递
            else:
                processed[key] = value

        return processed

    # ─── 回归器工厂 ───

    def _create_regressor(self, model_name: str, params: Dict) -> Any:
        """创建回归模型（按中文名称分发）"""
        name = model_name

        if 'XGBoost' in name:
            if not HAS_XGBOOST:
                raise ImportError("XGBoost 未安装。请运行：pip install xgboost")
            return xgb.XGBRegressor(**params)

        elif 'LightGBM' in name:
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM 未安装。请运行：pip install lightgbm")
            return lgb.LGBMRegressor(**params)

        elif 'GBDT' in name:
            return GradientBoostingRegressor(**params)

        elif 'AdaBoost' in name:
            base_depth = int(params.pop('estimator__max_depth', 3))
            base = DecisionTreeRegressor(max_depth=base_depth, random_state=params.get('random_state', 42))
            return AdaBoostRegressor(estimator=base, **params)

        elif '随机森林' in name:
            return RandomForestRegressor(**params)

        elif '决策树' in name:
            return DecisionTreeRegressor(**params)

        elif name == 'MLP回归':
            return MLPRegressor(**params)

        elif name == '深度MLP回归':
            return MLPRegressor(**params)

        elif 'K近邻' in name:
            return KNeighborsRegressor(**params)

        elif 'SVM' in name or '支持向量机' in name:
            svr_params = {k: v for k, v in params.items() if k != 'random_state'}
            return SVR(**svr_params)

        elif '贝叶斯' in name:
            return BayesianRidge(**params)

        raise ValueError(f"不支持的回归模型: {model_name}")

    # ─── 分类器工厂 ───

    def _create_classifier(self, model_name: str, params: Dict) -> Any:
        """创建分类模型（按中文名称分发）"""
        name = model_name

        if 'XGBoost' in name:
            if not HAS_XGBOOST:
                raise ImportError("XGBoost 未安装。请运行：pip install xgboost")
            return xgb.XGBClassifier(**params)

        elif 'LightGBM' in name:
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM 未安装。请运行：pip install lightgbm")
            return lgb.LGBMClassifier(**params)

        elif 'GBDT' in name:
            return GradientBoostingClassifier(**params)

        elif 'AdaBoost' in name:
            base_depth = int(params.pop('estimator__max_depth', 3))
            base = DecisionTreeClassifier(max_depth=base_depth, random_state=params.get('random_state', 42))
            return AdaBoostClassifier(estimator=base, **params)

        elif '随机森林' in name:
            return RandomForestClassifier(**params)

        elif '决策树' in name:
            return DecisionTreeClassifier(**params)

        elif '神经网络' in name:
            return MLPClassifier(**params)

        elif 'K近邻' in name:
            return KNeighborsClassifier(**params)

        elif 'SVM' in name or '支持向量机' in name:
            svc_params = {k: v for k, v in params.items() if k != 'epsilon'}
            return SVC(**svc_params)

        raise ValueError(f"不支持的分类模型: {model_name}")

    # ─── 训练 / 预测 / 评估 ───

    def train(self, X_train: np.ndarray, y_train: np.ndarray, progress_callback=None) -> Dict:
        """训练模型（支持取消、进度回调、多输出自动包装）"""
        if self.model is None:
            raise ValueError("模型未创建，请先调用 create_model")

        self._cancel_training = False
        self.is_multioutput = y_train.ndim > 1 and y_train.shape[1] > 1

        # 多输出自动包装（回归用 Regressor，分类用 Classifier）
        if self.is_multioutput and self.model_name not in self.MULTIOUTPUT_SUPPORTED_NAMES:
            if self.is_classification:
                self.model = MultiOutputClassifier(self.model)
                logger.info("[多输出] %s → MultiOutputClassifier", self.model_name)
            else:
                self.model = MultiOutputRegressor(self.model)
                logger.info("[多输出] %s → MultiOutputRegressor", self.model_name)

        if progress_callback:
            progress_callback(0.1)

        X_processed = self.preprocess_data(X_train, fit=True)

        if self._cancel_training:
            raise TrainingCancelled()

        if self.needs_scaling and self.scaler:
            X_scaled = self.scaler.fit_transform(X_processed)
        else:
            X_scaled = X_processed

        if progress_callback:
            progress_callback(0.3)

        if self._cancel_training:
            raise TrainingCancelled()

        convergence_warning = None
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _safe_fit(self.model, X_scaled, y_train)
            for warning in w:
                if 'ConvergenceWarning' in str(warning.category):
                    convergence_warning = str(warning.message)

        if self._cancel_training:
            raise TrainingCancelled()

        self.is_trained = True

        return {
            'train_samples': len(X_train),
            'model_name': self.model_name,
            'is_multioutput': self.is_multioutput,
            'convergence_warning': convergence_warning,
        }

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """预测"""
        if not self.is_trained:
            raise ValueError("模型未训练")

        X_processed = self.preprocess_data(X_test, fit=False)
        if self.needs_scaling and self.scaler:
            X_scaled = self.scaler.transform(X_processed)
        else:
            X_scaled = X_processed

        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray):
        """预测类别概率（仅分类模型有效）"""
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
            try:
                return self.model.predict_proba(X_scaled)
            except (AttributeError, ValueError) as e:
                logger.warning("predict_proba 不可用: %s", e)
                return None
        return None

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 include_time_series_metrics: bool = False) -> Dict:
        """评估模型性能"""
        if self.is_classification:
            return {
                'Accuracy': accuracy_score(y_true, y_pred),
                'F1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            }
        else:
            result = {
                'R2': r2_score(y_true, y_pred, multioutput='uniform_average'),
                'MAE': mean_absolute_error(y_true, y_pred, multioutput='uniform_average'),
                'MSE': mean_squared_error(y_true, y_pred, multioutput='uniform_average'),
                'RMSE': np.sqrt(mean_squared_error(y_true, y_pred, multioutput='uniform_average')),
            }
            if include_time_series_metrics:
                from time_series import calculate_mape, calculate_smape
                result['MAPE'] = calculate_mape(y_true, y_pred)
                result['SMAPE'] = calculate_smape(y_true, y_pred)
            return result

    # ─── 持久化 ───

    def save_model(self, path: str, input_features: list = None, output_features: list = None) -> bool:
        """保存模型（含完整元数据）"""
        if not self.is_trained:
            return False
        try:
            save_data = {
                'model': self.model,
                'scaler': self.scaler,
                'imputer': self.imputer,
                'model_name': self.model_name,
                'algo_key': self.algo_key,           # 新格式: "category:name"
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
        """加载模型（兼容旧版无 algo_key 的模型文件）"""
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

            # ─── 向后兼容：旧格式无 algo_key，根据 is_classification 推断 ───
            self.algo_key = save_data.get('algo_key', '')
            if not self.algo_key:
                category = 'classification' if self.is_classification else 'regression'
                self.algo_key = f"{category}:{self.model_name}"

            self.is_trained = True
            return True
        except Exception as e:
            logger.error("加载模型失败: %s", e)
            return False

    def cancel_training(self):
        """取消训练"""
        self._cancel_training = True


# ============================================================
# ClusterHandler — 无监督聚类分析
# ============================================================

class ClusterHandler:
    """聚类任务处理器：管理从数据预处理到评估的全流程

    注意:
    - KMeans / DBSCAN / GaussianMixture → 归纳式 (可保存模型、predict新数据)
    - Hierarchical / Spectral → 直推式 (不可predict新数据，不可保存)
    """

    # 直推式算法（sklearn 无 predict()，只能对训练数据分配标签）
    TRANSUDUCTIVE = {'层次聚类', '谱聚类', 'DBSCAN'}

    def __init__(self):
        self.model = None
        self.scaler = None
        self.imputer = None
        self.is_trained = False
        self.model_name = ''
        self.algo_key = ''
        self.labels_ = None
        self._cancel_training = False

    def create_model(self, algo_key: str, params: Dict = None) -> Any:
        """根据 algo_key 创建聚类模型实例"""
        from algorithms import ALGO_CONFIGS

        self.algo_key = algo_key
        config = ALGO_CONFIGS.get(algo_key, {})
        if not config:
            raise ValueError(f"未知聚类算法: {algo_key}")

        self.model_name = config.get("name", algo_key)
        self._cancel_training = False
        self.is_trained = False

        # 组装参数: fixed_params + 用户params
        full_params = config.get("fixed_params", {}).copy()
        if params:
            full_params.update(params)

        # 提取缩放器类型（不传给 sklearn 构造函数）
        scaler_type = full_params.pop('scaler_type', 'standard')

        name = self.model_name

        if 'K均值' in name:
            self.model = KMeans(**full_params)
        elif '层次聚类' in name:
            self.model = AgglomerativeClustering(**full_params)
        elif 'DBSCAN' in name:
            self.model = DBSCAN(**full_params)
        elif '高斯混合' in name:
            self.model = GaussianMixture(**full_params)
        elif '谱聚类' in name:
            self.model = SpectralClustering(**full_params)
        else:
            raise ValueError(f"不支持的聚类算法: {name}")

        # 缩放器：根据 scaler_type 创建对应缩放器
        if config.get("needs_scaling", True):
            if scaler_type == 'minmax':
                from sklearn.preprocessing import MinMaxScaler
                self.scaler = MinMaxScaler()
            elif scaler_type == 'robust':
                from sklearn.preprocessing import RobustScaler
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
        else:
            self.scaler = None
        self.imputer = SimpleImputer(strategy='mean')

        return self.model

    def fit(self, X: np.ndarray) -> np.ndarray:
        """拟合 + 返回聚类标签

        Raises:
            ValueError: 输入包含非数值类型
        """
        # ── 类型守卫 ──
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError(
                "聚类算法无法处理非数值列。\n"
                "请确保数据已完成编码，或手动排除字符串/类别列。\n"
                f"当前数据类型: {X.dtype}"
            )

        if self._cancel_training:
            raise TrainingCancelled()

        # 预处理
        X_filled = self.imputer.fit_transform(X)
        if self.scaler:
            X_scaled = self.scaler.fit_transform(X_filled)
        else:
            X_scaled = X_filled

        if self._cancel_training:
            raise TrainingCancelled()

        # 拟合
        if hasattr(self.model, "fit_predict"):
            self.labels_ = self.model.fit_predict(X_scaled)
        else:
            _safe_fit(self.model, X_scaled)
            self.labels_ = (self.model.predict(X_scaled)
                            if hasattr(self.model, "predict")
                            else self.model.labels_)

        self.is_trained = True
        return self.labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """对新数据进行聚类标签预测（仅归纳式算法支持）

        Raises:
            NotImplementedError: 直推式算法不支持
        """
        if self.model_name in self.TRANSUDUCTIVE:
            raise NotImplementedError(
                f"{self.model_name} 是直推式算法，不支持对新数据进行独立预测。\n"
                f"该算法只能对训练时使用的数据分配标签。\n"
                f"如需对新数据分类，请使用 K均值聚类、高斯混合模型等归纳式算法。"
            )
        if not self.is_trained:
            raise ValueError("模型未训练")

        X_filled = self.imputer.transform(X)
        if self.scaler:
            X_scaled = self.scaler.transform(X_filled)
        else:
            X_scaled = X_filled

        if hasattr(self.model, 'predict'):
            return self.model.predict(X_scaled)

        raise NotImplementedError(f"{self.model_name} 不支持 predict()")

    def evaluate(self, X: np.ndarray) -> Dict:
        """计算聚类质量指标（已内置 O(N²) 防护）

        Returns:
            {'n_clusters', 'silhouette', 'db_index', 'cluster_sizes', 'noise_points'}
        """
        X_filled = self.imputer.transform(X)
        if self.scaler:
            X_scaled = self.scaler.transform(X_filled)
        else:
            X_scaled = X_filled

        labels = self.labels_

        # 排除噪声点（DBSCAN 的 -1）
        valid_mask = labels != -1
        n_valid = valid_mask.sum()
        valid_labels = labels[valid_mask]
        unique_labels = np.unique(valid_labels)
        n_clusters = len(unique_labels)

        result = {
            'n_clusters': int(n_clusters),
            'cluster_sizes': {},
            'noise_points': int((labels == -1).sum()),
            'silhouette': None,
            'db_index': None,
        }

        # 统计各簇大小
        unique_all, counts = np.unique(labels, return_counts=True)
        for lbl, cnt in zip(unique_all, counts):
            lbl_int = int(lbl)
            if lbl_int != -1:
                result['cluster_sizes'][lbl_int] = int(cnt)

        # 轮廓系数 + DB指数（需要 ≥2 个簇，且样本量充足）
        if n_clusters >= 2 and n_valid > n_clusters:
            try:
                # ── 防 O(N²): 硬编码 sample_size ──
                sample_size = min(n_valid, 10000)
                result['silhouette'] = float(silhouette_score(
                    X_scaled[valid_mask], valid_labels,
                    sample_size=sample_size, random_state=42
                ))
                result['db_index'] = float(davies_bouldin_score(
                    X_scaled[valid_mask], valid_labels
                ))
            except Exception:
                pass

        return result

    def cancel_training(self):
        self._cancel_training = True

    def save_model(self, path: str, input_features: list = None, output_features: list = None) -> bool:
        """保存聚类模型（仅归纳式算法）"""
        if self.model_name in self.TRANSUDUCTIVE:
            return False
        if not self.is_trained:
            return False
        try:
            import joblib
            joblib.dump({
                'model': self.model,
                'scaler': self.scaler,
                'imputer': self.imputer,
                'model_name': self.model_name,
                'algo_key': self.algo_key,
                'needs_scaling': self.scaler is not None,
                'input_features': input_features or [],
            }, path)
            return True
        except Exception as e:
            logger.error(f"保存聚类模型失败: {e}")
            return False


# ============================================================
# DimReductionHandler — 无监督降维分析
# ============================================================

class DimReductionHandler:
    """降维任务处理器：管理从数据预处理到降维的全流程

    注意:
    - PCA / UMAP → 归纳式 (可保存模型、transform新数据)
    - t-SNE → 直推式 (不可transform新数据，不可保存)
    """

    # 直推式算法
    TRANSUDUCTIVE = {'t-SNE'}

    def __init__(self):
        self.model = None
        self.scaler = None
        self.imputer = None
        self.is_trained = False
        self.model_name = ''
        self.algo_key = ''
        self.embedding_ = None
        self._cancel_training = False

    def create_model(self, algo_key: str, params: Dict = None) -> Any:
        """根据 algo_key 创建降维模型实例"""
        from algorithms import ALGO_CONFIGS

        self.algo_key = algo_key
        config = ALGO_CONFIGS.get(algo_key, {})
        if not config:
            raise ValueError(f"未知降维算法: {algo_key}")

        self.model_name = config.get("name", algo_key)
        self._cancel_training = False
        self.is_trained = False

        full_params = config.get("fixed_params", {}).copy()
        if params:
            full_params.update(params)

        name = self.model_name

        if 'PCA' in name:
            self.model = PCA(**full_params)
        elif 't-SNE' in name:
            self.model = TSNE(**full_params)
        elif 'UMAP' in name:
            if not HAS_UMAP:
                raise ImportError(
                                        "UMAP 未安装。请运行：pip install umap-learn"
                )
            self.model = _umap.UMAP(**full_params)
        else:
            raise ValueError(f"不支持的降维算法: {name}")

        self.scaler = StandardScaler() if config.get("needs_scaling", True) else None
        self.imputer = SimpleImputer(strategy='mean')

        return self.model

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """拟合并降维，返回低维嵌入

        Raises:
            ValueError: 输入包含非数值类型
        """
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError(
                "降维算法无法处理非数值列。\n"
                "请确保数据已完成编码，或手动排除字符串/类别列。\n"
                f"当前数据类型: {X.dtype}"
            )

        if self._cancel_training:
            raise TrainingCancelled()

        X_filled = self.imputer.fit_transform(X)
        if self.scaler:
            X_scaled = self.scaler.fit_transform(X_filled)
        else:
            X_scaled = X_filled

        if self._cancel_training:
            raise TrainingCancelled()

        self.embedding_ = _safe_fit_transform(self.model, X_scaled)
        self.is_trained = True
        return self.embedding_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """对新数据进行降维（仅归纳式算法支持）

        Raises:
            NotImplementedError: 直推式算法不支持
        """
        if self.model_name in self.TRANSUDUCTIVE:
            raise NotImplementedError(
                f"{self.model_name} 是直推式算法，不支持对新数据进行降维。\n"
                f"该算法只能对训练时使用的数据降维。\n"
                f"如需对新数据降维，请使用 PCA、UMAP 等归纳式算法。"
            )
        if not self.is_trained:
            raise ValueError("模型未训练")

        X_filled = self.imputer.transform(X)
        if self.scaler:
            X_scaled = self.scaler.transform(X_filled)
        else:
            X_scaled = X_filled

        return self.model.transform(X_scaled)

    def get_explained_variance(self) -> Optional[Dict]:
        """PCA专用：获取各成分方差解释率"""
        if not hasattr(self.model, 'explained_variance_ratio_'):
            return None
        ratios = self.model.explained_variance_ratio_
        return {
            'per_component': ratios.tolist(),
            'cumulative': np.cumsum(ratios).tolist(),
            'total': float(np.sum(ratios)),
        }

    def cancel_training(self):
        self._cancel_training = True

    def save_model(self, path: str, input_features: list = None, output_features: list = None) -> bool:
        """保存降维模型（仅归纳式算法）"""
        if self.model_name in self.TRANSUDUCTIVE:
            return False
        if not self.is_trained:
            return False
        try:
            import joblib
            joblib.dump({
                'model': self.model,
                'scaler': self.scaler,
                'imputer': self.imputer,
                'model_name': self.model_name,
                'algo_key': self.algo_key,
                'needs_scaling': self.scaler is not None,
                'input_features': input_features or [],
            }, path)
            return True
        except Exception as e:
            logger.error(f"保存降维模型失败: {e}")
            return False
