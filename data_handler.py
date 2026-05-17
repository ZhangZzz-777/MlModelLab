"""
数据处理模块
负责加载CSV/Excel单文件、提取特征、数据预处理
支持多输入、多输出特征
包含：类别变量处理、缺失值处理、自动类型检测
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class DataHandler:
    """数据处理类（单文件模式，增强预处理）"""

    SUPPORTED_FORMATS = ['.csv', '.xlsx', '.xls']

    def __init__(self):
        self.data: Optional[pd.DataFrame] = None
        self.file_path: Optional[str] = None
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.encoders: Dict = {}  # 存储编码器
        self.imputer: Optional[SimpleImputer] = None
        self._preprocessed_data: Optional[pd.DataFrame] = None
        self.encode_method: str = 'label'  # 'label' | 'onehot'

    def load_file(self, file_path: str) -> pd.DataFrame:
        """加载单个CSV或Excel文件"""
        if not file_path:
            raise ValueError("文件路径为空，请先上传数据")
        ext = file_path.lower().split('.')[-1]

        if ext == 'csv':
            self.data = self._read_csv_with_encoding(file_path)
        elif ext in ['xlsx', 'xls']:
            self.data = pd.read_excel(file_path)
        else:
            raise ValueError(f"不支持的文件格式: .{ext}")

        self.file_path = file_path
        self._preprocess()
        return self.data

    def _read_csv_with_encoding(self, file_path: str) -> pd.DataFrame:
        """尝试多种编码读取CSV文件，解决中文Windows环境GBK编码问题"""
        for encoding in ['utf-8', 'gbk', 'gb18030', 'gb2312', 'latin-1']:
            try:
                logger.info("尝试用 %s 编码读取CSV...", encoding)
                df = pd.read_csv(file_path, encoding=encoding)
                logger.info("成功用 %s 编码读取CSV", encoding)
                return df
            except (UnicodeDecodeError, UnicodeError):
                continue
        raise ValueError("无法识别文件编码，已尝试: utf-8, gbk, gb18030, gb2312, latin-1")

    def _preprocess(self):
        """数据预处理"""
        self.data.columns = self.data.columns.str.strip()
        self._classify_columns()
        self._handle_missing_values()
        self._encode_categorical_columns()

    def _classify_columns(self):
        """自动分类数值列和类别列"""
        self.numeric_cols = []
        self.categorical_cols = []

        for col in self.data.columns:
            # 检查是否是数值类型
            if pd.api.types.is_numeric_dtype(self.data[col]):
                self.numeric_cols.append(col)
            else:
                # 检查是否可以转换为数值
                try:
                    self.data[col] = pd.to_numeric(self.data[col])
                    self.numeric_cols.append(col)
                except:
                    self.categorical_cols.append(col)

        if self.categorical_cols:
            logger.info("检测到类别列: %s", self.categorical_cols)

    def _handle_missing_values(self):
        """处理缺失值。
        类别列→众数填充（编码必需）；整数型低基数列→众数填充；
        连续数值列→跳过，留给 prepare_train_data 在划分后做 SimpleImputer，
        避免训练集信息泄露到测试集。
        """
        # 数值列：仅填充类标签型列，连续列保留 NaN
        for col in self.numeric_cols:
            if not self.data[col].isnull().any():
                continue

            col_data = self.data[col].dropna()
            n_unique = col_data.nunique()
            is_integer_like = (col_data == col_data.round()).all()

            if is_integer_like and n_unique <= 10:
                mode_val = col_data.mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 0
                self.data[col] = self.data[col].fillna(fill_val)
                logger.info("已填充类别型数值缺失: %s (众数=%.0f, %d类)",
                            col, fill_val, n_unique)
            # 连续数值列不填充，留给 train_test_split 后 SimpleImputer 处理

        # 类别列：用众数填充（编码必须无 NaN）
        for col in self.categorical_cols:
            if self.data[col].isnull().any():
                mode_val = self.data[col].mode()[0] if len(self.data[col].mode()) > 0 else 'Unknown'
                self.data[col] = self.data[col].fillna(mode_val)
                logger.info("已填充类别缺失值: %s", col)

    def _encode_categorical_columns(self):
        """自动对类别列进行编码（原地修改 self.data）"""
        if not self.categorical_cols:
            return
        if self.encode_method == 'onehot':
            self._apply_onehot_encoding()
        else:
            self._apply_label_encoding()

    def _apply_label_encoding(self):
        """LabelEncoder: 每列映射为 0..n_classes-1，适合树模型"""
        for col in self.categorical_cols:
            encoder = LabelEncoder()
            self.data[col] = encoder.fit_transform(self.data[col].astype(str))
            self.encoders[col] = encoder
            logger.info("Label编码: %s (%d 类)", col, len(encoder.classes_))
        self.numeric_cols = list(self.data.columns)
        self.categorical_cols = []

    def _apply_onehot_encoding(self):
        """OneHotEncoder: 每类展开为独立 0/1 列，适合线性模型和神经网络"""
        for col in self.categorical_cols:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = encoder.fit_transform(self.data[[col]].astype(str))
            new_cols = [f"{col}_{cat}" for cat in encoder.categories_[0]]
            encoded_df = pd.DataFrame(encoded, columns=new_cols, index=self.data.index)
            self.data = self.data.drop(col, axis=1)
            self.data = pd.concat([self.data, encoded_df], axis=1)
            self.encoders[col] = encoder
            logger.info("OneHot编码: %s → %d 列", col, len(new_cols))
        self.numeric_cols = list(self.data.columns)
        self.categorical_cols = []

    def encode_categorical(self, method: str = 'label') -> pd.DataFrame:
        """
        编码类别变量

        Args:
            method: 'label' 标签编码 | 'onehot' 独热编码

        Returns:
            编码后的DataFrame
        """
        if not self.categorical_cols:
            return self.data

        encoded_data = self.data.copy()

        if method == 'label':
            # 标签编码
            for col in self.categorical_cols:
                encoder = LabelEncoder()
                encoded_data[col] = encoder.fit_transform(encoded_data[col].astype(str))
                self.encoders[col] = encoder
                logger.info("标签编码: %s -> %s类别", col, len(encoder.classes_))

        elif method == 'onehot':
            # 独热编码
            for col in self.categorical_cols:
                encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoded_values = encoder.fit_transform(encoded_data[[col]].astype(str))
                # 创建新列名
                new_cols = [f"{col}_{cat}" for cat in encoder.categories_[0]]
                encoded_df = pd.DataFrame(encoded_values, columns=new_cols, index=encoded_data.index)
                # 删除原列，添加新列
                encoded_data = encoded_data.drop(col, axis=1)
                encoded_data = pd.concat([encoded_data, encoded_df], axis=1)
                self.encoders[col] = encoder
                logger.info("独热编码: %s -> %s列", col, len(new_cols))

        self._preprocessed_data = encoded_data
        return encoded_data

    def get_features(self, include_categorical: bool = False) -> List[str]:
        """
        获取所有特征列名

        Args:
            include_categorical: 是否包含类别列

        Returns:
            特征列表
        """
        if self.data is None:
            return []

        if include_categorical and self._preprocessed_data is not None:
            return self._preprocessed_data.columns.tolist()
        else:
            return self.numeric_cols

    def get_categorical_info(self) -> Dict:
        """获取类别列信息"""
        info = {}
        for col in self.categorical_cols:
            info[col] = {
                'unique_count': len(self.data[col].unique()),
                'unique_values': list(self.data[col].unique())[:10],  # 只显示前10个
                'dtype': str(self.data[col].dtype)
            }
        return info

    def get_data_shape(self) -> Tuple[int, int]:
        """获取数据形状 (行数, 列数)"""
        if self.data is None:
            return (0, 0)
        return self.data.shape

    def get_potential_date_columns(self) -> List[str]:
        """返回可能是日期/时间列的列名列表（按置信度排序）"""
        if self.data is None:
            return []
        from time_series import detect_date_columns
        return detect_date_columns(self.data)

    def get_sample_data(self, n_rows: int = 20) -> pd.DataFrame:
        """获取样本数据用于预览"""
        if self.data is None:
            return pd.DataFrame()
        return self.data.head(n_rows)

    def prepare_train_data(
        self,
        input_cols: List[str],
        output_cols: List[str],
        test_ratio: float = 0.2,
        shuffle: bool = True,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        准备训练数据（支持多输出特征）

        Args:
            input_cols: 输入特征列名列表
            output_cols: 输出目标列名列表
            test_ratio: 测试集比例
            shuffle: 是否打乱数据（非时间序列建议 True）
            random_state: 随机种子

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        if self.data is None:
            raise ValueError("数据未加载")

        data_source = self.data

        missing_cols = [c for c in input_cols + output_cols if c not in data_source.columns]
        if missing_cols:
            raise ValueError(f"列不存在: {missing_cols}")

        X = data_source[input_cols].values.astype(float)
        y = data_source[output_cols].values.astype(float)

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if np.isnan(X).any():
            imputer = SimpleImputer(strategy='mean')
            X = imputer.fit_transform(X)
            logger.info("特征矩阵已填充NaN值")

        if np.isnan(y).any():
            valid_mask = ~np.isnan(y).any(axis=1) if y.ndim > 1 else ~np.isnan(y)
            X = X[valid_mask]
            y = y[valid_mask]
            logger.info("删除了%s个含缺失输出的样本", np.sum(~valid_mask))

        if shuffle:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_ratio, shuffle=True, random_state=random_state
            )
        else:
            n = len(X)
            split_idx = int(n * (1 - test_ratio))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

        return X_train, X_test, y_train, y_test

    def validate_features(self, input_cols: List[str], output_cols: List[str]) -> Tuple[bool, str]:
        """验证特征选择是否有效"""
        if self.data is None:
            return False, "数据未加载"

        if not input_cols:
            return False, "请选择至少一个输入特征"

        if not output_cols:
            return False, "请选择至少一个输出特征"

        # 检查输入输出是否重叠
        overlap = set(input_cols) & set(output_cols)
        if overlap:
            return False, f"输入输出特征重叠: {overlap}"

        # 检查列是否存在
        available_cols = self.data.columns.tolist()
        missing_input = [c for c in input_cols if c not in available_cols]
        missing_output = [c for c in output_cols if c not in available_cols]

        if missing_input:
            return False, f"输入特征不存在: {missing_input}"
        if missing_output:
            return False, f"输出特征不存在: {missing_output}"

        return True, "验证通过"

    def get_column_stats(self) -> Dict:
        """获取所有列的统计信息"""
        if self.data is None:
            return {}

        stats = {}
        for col in self.data.columns:
            col_data = self.data[col]
            stats[col] = {
                'dtype': str(col_data.dtype),
                'missing': col_data.isnull().sum(),
                'unique': col_data.nunique(),
            }
            if col in self.numeric_cols:
                stats[col]['min'] = col_data.min()
                stats[col]['max'] = col_data.max()
                stats[col]['mean'] = col_data.mean()

        return stats