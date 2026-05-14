"""
Time series prediction module.
Handles date column detection, lag feature generation,
recursive multi-step forecasting, and time-series metrics.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TimeSeriesConfig:
    """Time series configuration, serializable for model persistence."""
    enabled: bool = False
    date_column: str = ""
    lag_window: int = 5
    forecast_horizon: int = 1
    n_input_features_original: int = 0
    n_output_features_original: int = 0
    freq: str = ""  # resample frequency: '', 'D', 'B', 'H', 'M'

    def to_dict(self) -> dict:
        return {
            'enabled': self.enabled,
            'date_column': self.date_column,
            'lag_window': self.lag_window,
            'forecast_horizon': self.forecast_horizon,
            'n_input_features_original': self.n_input_features_original,
            'n_output_features_original': self.n_output_features_original,
            'freq': self.freq,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'TimeSeriesConfig':
        defaults = cls()
        return cls(**{k: d.get(k, getattr(defaults, k)) for k in defaults.to_dict()})


# ---------------------------------------------------------------------------
# Date column detection
# ---------------------------------------------------------------------------

def detect_date_columns(df: pd.DataFrame) -> List[str]:
    """
    Return column names that appear to be dates/times, sorted by confidence.

    Scoring:
      - 100 pts: pandas datetime64 dtype
      - +30 pts: column name matches date patterns (date, time, timestamp, etc.)
      - +60 pts: string column where >= 80% of non-null values parse as dates
      - +20 pts: string column where >= 50% parse as dates
    """
    candidates: List[Tuple[str, int]] = []
    name_patterns = ['date', 'time', 'timestamp', 'datetime', 'dt',
                     'day', 'month', 'year', 'period']

    for col in df.columns:
        score = 0

        if pd.api.types.is_datetime64_any_dtype(df[col]):
            candidates.append((col, 100))
            continue

        name_lower = col.lower().strip()
        if any(p in name_lower for p in name_patterns):
            score += 30

        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            sample = df[col].dropna().head(200)
            if len(sample) == 0:
                continue
            parsed = pd.to_datetime(sample, errors='coerce')
            valid_ratio = parsed.notna().mean()
            if valid_ratio >= 0.8:
                score += 60
            elif valid_ratio >= 0.5:
                score += 20

        if score > 0:
            candidates.append((col, score))

    candidates.sort(key=lambda x: -x[1])
    return [c[0] for c in candidates]


# ---------------------------------------------------------------------------
# Lag feature generation
# ---------------------------------------------------------------------------

def generate_lag_features(
    df: pd.DataFrame,
    input_cols: List[str],
    output_cols: List[str],
    lag_window: int,
    forecast_horizon: int,
    date_col: str = "",
    freq: str = "",
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], Optional[np.ndarray]]:
    """
    Transform a sorted DataFrame into lagged feature/label arrays.

    For each input_col, creates ``lag_window`` columns:
        feat_lag1, feat_lag2, ..., feat_lag{lag_window}
    where feat_lag{k} is the value k time-steps ago.

    The target is shifted backward by ``forecast_horizon`` so that
    row i predicts row i + forecast_horizon.

    If ``freq`` is provided and ``date_col`` is set, the data is resampled
    to a regular frequency with forward-fill before lag generation.

    Rows with NaN (from lag boundaries) are trimmed.

    Returns:
        X: (n_valid_rows, n_input_cols * lag_window)
        y: (n_valid_rows, n_output_cols)  (always 2D)
        feature_names: generated lag column names
        label_names: output column names (unchanged)
        last_window: (lag_window, n_input_cols) last rows for inference prefill
    """
    df_work = df.copy()

    # Parse & sort by date if column provided
    if date_col and date_col in df_work.columns:
        # Check BEFORE pd.to_datetime: numeric cols (float seconds etc.)
        # would be misinterpreted as nanoseconds-since-epoch → useless 1970 dates.
        # Resampling is only meaningful for datetime/string date columns.
        date_is_numeric = pd.api.types.is_numeric_dtype(df_work[date_col])

        parsed = pd.to_datetime(df_work[date_col], errors='coerce')
        bad_dates = parsed.isna()
        if bad_dates.any():
            retry = pd.to_datetime(df_work[date_col], errors='coerce', dayfirst=True)
            if retry.notna().sum() > parsed.notna().sum():
                parsed = retry
                logger.info("Retried date parsing with dayfirst=True, improved coverage")
        bad_dates = parsed.isna()
        if bad_dates.any():
            logger.warning("Dropping %d rows with unparseable dates in '%s'",
                           bad_dates.sum(), date_col)
        df_work[date_col] = parsed
        df_work = df_work[~bad_dates].copy()
        if len(df_work) == 0:
            raise ValueError(f"After date parsing, no valid rows remain in column '{date_col}'")

        # Resample to regular frequency if requested
        if freq and date_col and not date_is_numeric:
            freq_map = {
                '秒 (S)': 'S', '分钟 (T)': 'T',
                '小时 (H)': 'H', '日 (D)': 'D',
                '工作日 (B)': 'B', '月 (M)': 'M',
            }
            pandas_freq = freq_map.get(freq, freq)
            if pandas_freq == 'auto':
                try:
                    inferred = pd.infer_freq(
                        df_work[date_col].dropna().sort_values()
                    )
                    pandas_freq = inferred if inferred else 'D'
                except Exception:
                    pandas_freq = 'D'
            # Sanity check: reject absurd frequencies (e.g. '2ns', '500us')
            if pandas_freq and len(str(pandas_freq)) <= 3:
                logger.info("Resampling to freq='%s' with ffill", pandas_freq)
                df_work = df_work.set_index(date_col).sort_index()
                before_rows = len(df_work)
                num_cols = [c for c in df_work.columns
                            if pd.api.types.is_numeric_dtype(df_work[c])]
                df_work = df_work[num_cols].resample(pandas_freq).ffill()
                df_work = df_work.reset_index()
                logger.info("Resample: %d → %d rows (freq=%s)",
                            before_rows, len(df_work), pandas_freq)

        df_work = df_work.sort_values(by=date_col).reset_index(drop=True)

    # Validate sufficient data
    min_required = lag_window + forecast_horizon
    if len(df_work) < min_required:
        raise ValueError(
            f"Not enough data: need at least {min_required} rows "
            f"(lag_window={lag_window} + forecast_horizon={forecast_horizon}), "
            f"but only {len(df_work)} rows available."
        )

    # Build lag features
    lag_columns: List[np.ndarray] = []
    feature_names: List[str] = []

    for col in input_cols:
        series = df_work[col].values.astype(float)
        for k in range(1, lag_window + 1):
            shifted = np.roll(series, k)
            shifted[:k] = np.nan
            lag_columns.append(shifted)
            feature_names.append(f"{col}_lag{k}")

    X_full = np.column_stack(lag_columns)

    # Build target: shift backward by forecast_horizon
    y_values = df_work[output_cols].values.astype(float)
    if y_values.ndim == 1:
        y_values = y_values.reshape(-1, 1)
    y_full = np.roll(y_values, -forecast_horizon, axis=0)
    y_full[-forecast_horizon:] = np.nan

    # Trim NaN rows from both ends
    start_idx = lag_window
    end_idx = len(df_work) - forecast_horizon
    if start_idx >= end_idx:
        raise ValueError(
            f"No valid rows after lag transformation. "
            f"lag_window={lag_window}, forecast_horizon={forecast_horizon}, "
            f"rows={len(df_work)}"
        )

    X = X_full[start_idx:end_idx, :]
    y = y_full[start_idx:end_idx, :]
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    logger.info("Lag features: %d cols x %d lags = %d features, %d samples",
                len(input_cols), lag_window, X.shape[1], X.shape[0])

    # Extract last lag_window rows of original features for inference prefill.
    # Exclude non-numeric cols (e.g. date column brought back by reset_index).
    window_df = df_work[input_cols].select_dtypes(include=[np.number])
    last_window = window_df.values[-lag_window:].astype(float)

    return X, y, feature_names, output_cols, last_window


# ---------------------------------------------------------------------------
# Recursive multi-step prediction
# ---------------------------------------------------------------------------

def recursive_predict(
    model_handler,
    last_known_window: np.ndarray,
    forecast_horizon: int,
    n_input_features_original: int,
) -> np.ndarray:
    """
    Recursive multi-step forecasting.

    Args:
        model_handler: trained ModelHandler instance (must have .predict())
        last_known_window: shape (lag_window, n_input_features_original)
            row 0 = oldest, row -1 = most recent
        forecast_horizon: number of future steps to predict
        n_input_features_original: count of original input columns

    Returns:
        predictions: shape (forecast_horizon, n_output_features)
    """
    window = last_known_window.copy().astype(float)
    n_in = last_known_window.shape[1]
    predictions = []

    # 外生变量检查：预测值回填窗口时列数必须一致
    n_out = 1
    if hasattr(model_handler, 'output_features') and model_handler.output_features:
        n_out = len(model_handler.output_features)
    elif hasattr(model_handler, 'is_multioutput') and model_handler.is_multioutput:
        n_out = last_known_window.shape[1]  # fallback
    if n_in != n_out:
        raise ValueError(
            f"recursive_predict requires input features ({n_in}) == "
            f"output features ({n_out}) for window sliding. "
            f"Use direct single-step prediction instead."
        )

    for _step in range(forecast_horizon):
        # Flatten window: for each feature, lag1 = most recent, lag2 = second-most, etc.
        flat = []
        for feat_idx in range(n_input_features_original):
            col_vals = window[:, feat_idx]
            for lag_offset in range(len(col_vals)):
                flat.append(col_vals[-(lag_offset + 1)])
        X_step = np.array(flat).reshape(1, -1)

        y_pred = model_handler.predict(X_step)

        if y_pred.ndim == 0:
            y_pred = np.array([y_pred])
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(1, -1)

        predictions.append(y_pred[0])

        # Slide window: discard oldest row, append prediction
        new_row = y_pred[0].reshape(1, -1)
        window = np.vstack([window[1:], new_row])

    return np.array(predictions)


# ---------------------------------------------------------------------------
# Time series metrics
# ---------------------------------------------------------------------------

def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error. Returns NaN if all true values are zero."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    nonzero_mask = np.abs(y_t) > 1e-10
    if not nonzero_mask.any():
        return float('nan')
    return float(np.mean(np.abs((y_t[nonzero_mask] - y_p[nonzero_mask]) /
                                y_t[nonzero_mask])) * 100.0)


def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE (0-200%). Returns NaN if denominator is always zero."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    denom = np.abs(y_t) + np.abs(y_p)
    valid_mask = denom > 1e-10
    if not valid_mask.any():
        return float('nan')
    return float(np.mean(
        2.0 * np.abs(y_t[valid_mask] - y_p[valid_mask]) / denom[valid_mask]
    ) * 100.0)
