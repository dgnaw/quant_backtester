"""Meta-Labeling ML Filter (inspired by Marcos López de Prado's AFML).

Pure NumPy / Pandas implementation with zero external ML dependencies.
Provides:
- `MetaLabelConfig`: serializable configuration for labeling and model fitting.
- `compute_meta_feature_frame` & `extract_meta_features`: strictly causal XAUUSD M15 feature engineering.
- `compute_triple_barrier_labels`: embargo-aware Triple-Barrier labeling with conservative conflict rules.
- `MetaLabelModel`: pure NumPy L2-regularized Logistic Regression with JSON serialization.
- `train_meta_label_model`: end-to-end training on any VECTORIZED or EVENT_DRIVEN `Strategy`.
- `MetaFilteredStrategy`: `Strategy` wrapper that filters low-probability entries while preserving all exits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionView
from quant_backtester.strategies.adapters import frame_to_signals
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.strategies.context import FillView, StrategyContext
from quant_backtester.strategies.indicators import adx, atr, bollinger_bands, ema, rsi


META_FEATURE_NAMES: tuple[str, ...] = (
    "direction",
    "ema_gap_pct",
    "trend_aligned",
    "rsi14_centered",
    "adx14_scaled",
    "atr_pct",
    "bb_pos",
    "body_atr",
    "wick_bias",
    "session_sin",
    "session_cos",
)

_BASE_FRAME_COLUMNS: tuple[str, ...] = (
    "ema_gap_pct",
    "rsi14_centered",
    "adx14_scaled",
    "atr_pct",
    "bb_pos",
    "body_atr",
    "raw_wick_bias",
    "session_sin",
    "session_cos",
)

_VERTICAL_BARRIER_RETURN_THRESHOLD: float = 0.0005
_CAUSAL_HISTORY_LOOKBACK: int = 250


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _sanitize_series(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, fill_value)
    return pd.Series(arr, index=series.index, dtype=np.float64)


@dataclass
class MetaLabelConfig:
    """Configuration for Triple-Barrier labeling and Meta-Labeling classifier."""

    min_prob: float = 0.55
    l2_reg: float = 1.5
    min_samples: int = 15
    n_iter: int = 350
    learning_rate: float = 0.15
    sl_pct: float = 0.0045
    tp_pct: float = 0.011
    use_atr_barriers: bool = True
    atr_period: int = 14
    atr_sl_mult: float = 1.5
    atr_tp_mult: float = 3.0
    min_sl_pct: float = 0.002
    max_sl_pct: float = 0.015
    max_holding_bars: int = 24

    def __post_init__(self) -> None:
        self.min_prob = float(self.min_prob)
        self.l2_reg = float(self.l2_reg)
        self.min_samples = int(self.min_samples)
        self.n_iter = int(self.n_iter)
        self.learning_rate = float(self.learning_rate)
        self.sl_pct = float(self.sl_pct)
        self.tp_pct = float(self.tp_pct)
        self.use_atr_barriers = bool(self.use_atr_barriers)
        self.atr_period = int(self.atr_period)
        self.atr_sl_mult = float(self.atr_sl_mult)
        self.atr_tp_mult = float(self.atr_tp_mult)
        self.min_sl_pct = float(self.min_sl_pct)
        self.max_sl_pct = float(self.max_sl_pct)
        self.max_holding_bars = int(self.max_holding_bars)

        if not (0.0 <= self.min_prob <= 1.0):
            raise ValueError(f"min_prob must be in [0.0, 1.0], got {self.min_prob}")
        if self.l2_reg < 0.0:
            raise ValueError(f"l2_reg must be >= 0.0, got {self.l2_reg}")
        if self.min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {self.min_samples}")
        if self.n_iter < 1:
            raise ValueError(f"n_iter must be >= 1, got {self.n_iter}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0.0, got {self.learning_rate}")
        if self.atr_period < 1:
            raise ValueError(f"atr_period must be >= 1, got {self.atr_period}")
        if self.min_sl_pct <= 0.0 or self.max_sl_pct < self.min_sl_pct:
            raise ValueError(
                f"Invalid SL bounds: min_sl_pct={self.min_sl_pct}, max_sl_pct={self.max_sl_pct}"
            )
        if self.max_holding_bars < 1:
            raise ValueError(f"max_holding_bars must be >= 1, got {self.max_holding_bars}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_prob": self.min_prob,
            "l2_reg": self.l2_reg,
            "min_samples": self.min_samples,
            "n_iter": self.n_iter,
            "learning_rate": self.learning_rate,
            "sl_pct": self.sl_pct,
            "tp_pct": self.tp_pct,
            "use_atr_barriers": self.use_atr_barriers,
            "atr_period": self.atr_period,
            "atr_sl_mult": self.atr_sl_mult,
            "atr_tp_mult": self.atr_tp_mult,
            "min_sl_pct": self.min_sl_pct,
            "max_sl_pct": self.max_sl_pct,
            "max_holding_bars": self.max_holding_bars,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> MetaLabelConfig:
        if not d:
            return cls()
        defaults = cls()
        return cls(
            min_prob=float(d.get("min_prob", defaults.min_prob)),
            l2_reg=float(d.get("l2_reg", defaults.l2_reg)),
            min_samples=int(d.get("min_samples", defaults.min_samples)),
            n_iter=int(d.get("n_iter", defaults.n_iter)),
            learning_rate=float(d.get("learning_rate", defaults.learning_rate)),
            sl_pct=float(d.get("sl_pct", defaults.sl_pct)),
            tp_pct=float(d.get("tp_pct", defaults.tp_pct)),
            use_atr_barriers=bool(d.get("use_atr_barriers", defaults.use_atr_barriers)),
            atr_period=int(d.get("atr_period", defaults.atr_period)),
            atr_sl_mult=float(d.get("atr_sl_mult", defaults.atr_sl_mult)),
            atr_tp_mult=float(d.get("atr_tp_mult", defaults.atr_tp_mult)),
            min_sl_pct=float(d.get("min_sl_pct", defaults.min_sl_pct)),
            max_sl_pct=float(d.get("max_sl_pct", defaults.max_sl_pct)),
            max_holding_bars=int(d.get("max_holding_bars", defaults.max_holding_bars)),
        )


def compute_meta_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal bar-level feature frame (<= bar_index, zero look-ahead).

    Returns a DataFrame aligned to `df.index` containing finite float64 values for
    all bar-level components used by `extract_meta_features`.
    """
    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLC columns for meta features: {sorted(missing)}")

    n = len(df)
    if n == 0:
        return pd.DataFrame(columns=list(_BASE_FRAME_COLUMNS), dtype=np.float64)

    open_s = df["open"].astype(np.float64)
    high_s = df["high"].astype(np.float64)
    low_s = df["low"].astype(np.float64)
    close_s = df["close"].astype(np.float64)

    ema12 = ema(close_s, 12)
    ema36 = ema(close_s, 36)
    rsi14 = rsi(close_s, 14)
    adx_df = adx(df, 14)
    adx14 = adx_df["adx"]
    atr14 = atr(df, 14)
    bb_df = bollinger_bands(close_s, period=20, std_multiplier=2.0)
    bb_mid = bb_df["middle"]
    bb_std = bb_df["std"]

    safe_close = close_s.where(close_s.abs() > 1e-12, np.nan)

    ema_gap_pct = _sanitize_series(((ema12 - ema36) / safe_close) * 100.0, fill_value=0.0)
    rsi14_centered = _sanitize_series((rsi14 - 50.0) / 50.0, fill_value=0.0)
    adx14_scaled = _sanitize_series(adx14 / 50.0, fill_value=0.0)
    atr_pct = _sanitize_series((atr14 / safe_close) * 100.0, fill_value=0.0)

    bb_pos_raw = (close_s - bb_mid) / (2.0 * bb_std + 1e-9)
    bb_pos = _sanitize_series(bb_pos_raw, fill_value=0.0).clip(-3.0, 3.0)

    body_atr_raw = (close_s - open_s).abs() / (atr14 + 1e-9)
    body_atr = _sanitize_series(body_atr_raw, fill_value=0.0).clip(0.0, 5.0)

    body_high = np.maximum(open_s.to_numpy(dtype=np.float64), close_s.to_numpy(dtype=np.float64))
    body_low = np.minimum(open_s.to_numpy(dtype=np.float64), close_s.to_numpy(dtype=np.float64))
    upper_wick = np.maximum(high_s.to_numpy(dtype=np.float64) - body_high, 0.0)
    lower_wick = np.maximum(body_low - low_s.to_numpy(dtype=np.float64), 0.0)
    bar_range = high_s.to_numpy(dtype=np.float64) - low_s.to_numpy(dtype=np.float64)
    raw_wick_arr = (lower_wick - upper_wick) / (bar_range + 1e-9)
    raw_wick_arr = np.where(np.isfinite(raw_wick_arr), raw_wick_arr, 0.0)
    raw_wick_bias = pd.Series(raw_wick_arr, index=df.index, dtype=np.float64)

    if "time" in df.columns:
        ts = pd.to_datetime(df["time"], utc=True, errors="coerce")
        hour_arr = (
            ts.dt.hour.fillna(0.0).to_numpy(dtype=np.float64)
            + ts.dt.minute.fillna(0.0).to_numpy(dtype=np.float64) / 60.0
        )
    elif isinstance(df.index, pd.DatetimeIndex):
        ts_idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
        hour_arr = ts_idx.hour.to_numpy(dtype=np.float64) + ts_idx.minute.to_numpy(dtype=np.float64) / 60.0
    else:
        hour_arr = np.zeros(n, dtype=np.float64)

    angle = (2.0 * math.pi * hour_arr) / 24.0
    session_sin = pd.Series(np.sin(angle), index=df.index, dtype=np.float64)
    session_cos = pd.Series(np.cos(angle), index=df.index, dtype=np.float64)

    return pd.DataFrame(
        {
            "ema_gap_pct": ema_gap_pct,
            "rsi14_centered": rsi14_centered,
            "adx14_scaled": adx14_scaled,
            "atr_pct": atr_pct,
            "bb_pos": bb_pos,
            "body_atr": body_atr,
            "raw_wick_bias": raw_wick_bias,
            "session_sin": session_sin,
            "session_cos": session_cos,
        },
        index=df.index,
        dtype=np.float64,
    )


def extract_meta_features(
    df_or_frame: pd.DataFrame,
    bar_indices: int | Sequence[int] | np.ndarray,
    directions: int | float | Sequence[int | float] | np.ndarray,
    *,
    feature_frame: pd.DataFrame | None = None,
) -> np.ndarray:
    """Extract directional meta-feature vector(s) matching `META_FEATURE_NAMES`.

    - When `bar_indices` is a scalar int, returns a 1D float64 array of shape `(11,)`.
    - When `bar_indices` is a sequence/array, returns a 2D float64 array of shape `(N, 11)`.
    """
    if feature_frame is not None:
        frame = feature_frame
    elif set(_BASE_FRAME_COLUMNS).issubset(df_or_frame.columns):
        frame = df_or_frame
    else:
        frame = compute_meta_feature_frame(df_or_frame)

    is_scalar = isinstance(bar_indices, (int, np.integer)) and not isinstance(bar_indices, bool)
    if is_scalar:
        idx_arr = np.array([int(bar_indices)], dtype=np.int64)
        dir_arr = np.array([1.0 if float(directions) >= 0.0 else -1.0], dtype=np.float64)
    else:
        idx_arr = np.asarray(bar_indices, dtype=np.int64).ravel()
        raw_dirs = np.asarray(directions, dtype=np.float64).ravel()
        if len(idx_arr) != len(raw_dirs):
            raise ValueError(
                f"bar_indices ({len(idx_arr)}) and directions ({len(raw_dirs)}) must have equal length."
            )
        dir_arr = np.where(raw_dirs >= 0.0, 1.0, -1.0)

    n = len(idx_arr)
    if n == 0:
        return np.empty((0, len(META_FEATURE_NAMES)), dtype=np.float64)

    n_frame = len(frame)
    if np.any((idx_arr < 0) | (idx_arr >= n_frame)):
        raise IndexError(f"bar_indices out of bounds for feature frame of length {n_frame}.")

    ema_gap = frame["ema_gap_pct"].to_numpy(dtype=np.float64)[idx_arr]
    rsi_c = frame["rsi14_centered"].to_numpy(dtype=np.float64)[idx_arr]
    adx_s = frame["adx14_scaled"].to_numpy(dtype=np.float64)[idx_arr]
    atr_p = frame["atr_pct"].to_numpy(dtype=np.float64)[idx_arr]
    bb_p = frame["bb_pos"].to_numpy(dtype=np.float64)[idx_arr]
    body_a = frame["body_atr"].to_numpy(dtype=np.float64)[idx_arr]
    raw_wick = frame["raw_wick_bias"].to_numpy(dtype=np.float64)[idx_arr]
    sess_sin = frame["session_sin"].to_numpy(dtype=np.float64)[idx_arr]
    sess_cos = frame["session_cos"].to_numpy(dtype=np.float64)[idx_arr]

    trend_aligned = np.where((dir_arr * ema_gap) >= 0.0, 1.0, -1.0)
    wick_bias = raw_wick * dir_arr

    mat = np.column_stack(
        [
            dir_arr,
            ema_gap,
            trend_aligned,
            rsi_c,
            adx_s,
            atr_p,
            bb_p,
            body_a,
            wick_bias,
            sess_sin,
            sess_cos,
        ]
    ).astype(np.float64)
    mat = np.where(np.isfinite(mat), mat, 0.0)

    if is_scalar:
        return mat[0]
    return mat


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    entry_indices: Sequence[int] | np.ndarray,
    directions: Sequence[int | float] | np.ndarray,
    config: MetaLabelConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute embargo-aware Triple-Barrier binary labels and realized returns.

    Parameters
    ----------
    df : pd.DataFrame
        OHLC DataFrame (index assumed positional 0..len(df)-1).
    entry_indices : sequence of int
        Signal bar indices where primary entries fire (executed on `bar_idx + 1` open).
    directions : sequence of int/float
        Directional signs (`+1` LONG, `-1` SHORT).
    config : MetaLabelConfig, optional
        Barrier and holding-period parameters.

    Returns
    -------
    (valid_mask, labels, realized_returns)
        Boolean mask of valid labeled entries, int64 binary labels `{0, 1}`, and float64 returns.
    """
    cfg = config if config is not None else MetaLabelConfig()
    idx_arr = np.asarray(entry_indices, dtype=np.int64).ravel()
    dir_arr = np.asarray(directions, dtype=np.float64).ravel()
    if len(idx_arr) != len(dir_arr):
        raise ValueError(
            f"entry_indices ({len(idx_arr)}) and directions ({len(dir_arr)}) must have equal length."
        )

    n_entries = len(idx_arr)
    valid_mask = np.zeros(n_entries, dtype=bool)
    labels = np.zeros(n_entries, dtype=np.int64)
    realized_returns = np.zeros(n_entries, dtype=np.float64)

    n_bars = len(df)
    if n_entries == 0 or n_bars == 0:
        return valid_mask, labels, realized_returns

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)

    atr_vals = (
        atr(df, period=cfg.atr_period).to_numpy(dtype=np.float64)
        if cfg.use_atr_barriers
        else None
    )
    rr_ratio = cfg.atr_tp_mult / max(cfg.atr_sl_mult, 1e-9)

    for k in range(n_entries):
        bar_idx = int(idx_arr[k])
        raw_dir = float(dir_arr[k])
        if raw_dir == 0.0 or not math.isfinite(raw_dir):
            continue
        direction = 1 if raw_dir > 0.0 else -1

        # Strict embargo: require at least one future execution bar inside df
        if bar_idx < 0 or bar_idx + 1 >= n_bars:
            continue

        exec_idx = bar_idx + 1
        entry_price = float(opens[exec_idx])
        if not math.isfinite(entry_price) or entry_price <= 0.0:
            continue

        # Determine SL / TP barrier percentages
        if (
            cfg.use_atr_barriers
            and atr_vals is not None
            and math.isfinite(atr_vals[bar_idx])
            and atr_vals[bar_idx] > 0.0
            and math.isfinite(closes[bar_idx])
            and closes[bar_idx] > 0.0
        ):
            atr_ratio = float(atr_vals[bar_idx]) / float(closes[bar_idx])
            sl_pct = float(np.clip(atr_ratio * cfg.atr_sl_mult, cfg.min_sl_pct, cfg.max_sl_pct))
            tp_pct = float(sl_pct * rr_ratio)
        else:
            sl_pct = float(cfg.sl_pct)
            tp_pct = float(cfg.tp_pct)

        if direction == 1:
            sl_price = entry_price * (1.0 - sl_pct)
            tp_price = entry_price * (1.0 + tp_pct)
        else:
            sl_price = entry_price * (1.0 + sl_pct)
            tp_price = entry_price * (1.0 - tp_pct)

        end_idx = min(n_bars - 1, exec_idx + cfg.max_holding_bars - 1)
        hit_label: int | None = None
        hit_ret: float = 0.0

        for j in range(exec_idx, end_idx + 1):
            if direction == 1:
                hit_sl = lows[j] <= sl_price
                hit_tp = highs[j] >= tp_price
            else:
                hit_sl = highs[j] >= sl_price
                hit_tp = lows[j] <= tp_price

            if hit_sl and hit_tp:
                # Conservative conflict rule: both barriers touched on same bar -> loss (0)
                hit_label = 0
                hit_ret = -sl_pct
                break
            if hit_tp:
                hit_label = 1
                hit_ret = tp_pct
                break
            if hit_sl:
                hit_label = 0
                hit_ret = -sl_pct
                break

        if hit_label is None:
            # Vertical barrier reached
            exit_price = float(closes[end_idx])
            if math.isfinite(exit_price) and exit_price > 0.0:
                hit_ret = direction * ((exit_price - entry_price) / entry_price)
            else:
                hit_ret = 0.0
            hit_label = 1 if hit_ret > _VERTICAL_BARRIER_RETURN_THRESHOLD else 0

        valid_mask[k] = True
        labels[k] = hit_label
        realized_returns[k] = hit_ret

    return valid_mask, labels, realized_returns


class MetaLabelModel:
    """Pure NumPy L2-regularized Logistic Regression for Meta-Labeling."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str] = META_FEATURE_NAMES,
        l2_reg: float = 1.5,
        n_iter: int = 350,
        learning_rate: float = 0.15,
        min_samples: int = 15,
    ) -> None:
        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self.l2_reg: float = float(l2_reg)
        self.n_iter: int = int(n_iter)
        self.learning_rate: float = float(learning_rate)
        self.min_samples: int = int(min_samples)

        n_feat = len(self.feature_names)
        self.weights_: np.ndarray = np.zeros(n_feat, dtype=np.float64)
        self.bias_: float = 0.0
        self.mean_: np.ndarray = np.zeros(n_feat, dtype=np.float64)
        self.std_: np.ndarray = np.ones(n_feat, dtype=np.float64)

        self.is_fitted: bool = False
        self.n_train_samples: int = 0
        self.positive_rate: float = 0.5
        self.train_accuracy: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> MetaLabelModel:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if X_arr.shape[0] != len(y_arr):
            raise ValueError(f"X rows ({X_arr.shape[0]}) != y length ({len(y_arr)})")

        n_samples, n_features = X_arr.shape
        if n_features != len(self.feature_names):
            self.feature_names = tuple(f"f{i}" for i in range(n_features))

        self.n_train_samples = int(n_samples)
        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.mean_ = np.zeros(n_features, dtype=np.float64)
        self.std_ = np.ones(n_features, dtype=np.float64)

        if n_samples < self.min_samples:
            self.is_fitted = False
            self.positive_rate = float(np.mean(y_arr)) if n_samples > 0 else 0.5
            self.train_accuracy = 0.0
            return self

        y_bin = (y_arr > 0.5).astype(np.float64)
        n_pos = float(np.sum(y_bin == 1.0))
        n_neg = float(n_samples) - n_pos
        self.positive_rate = float(n_pos / float(n_samples))

        # Cannot train a discriminative classifier on a single class; fall back to pass-through
        if n_pos <= 0.0 or n_neg <= 0.0:
            self.is_fitted = False
            self.train_accuracy = 1.0
            return self

        X_clean = np.where(np.isfinite(X_arr), X_arr, 0.0)
        mean = np.mean(X_clean, axis=0)
        std = np.std(X_clean, axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        Xs = (X_clean - mean) / std

        # Balanced class weights normalized to sum to 1.0
        w_pos = float(n_samples) / (2.0 * n_pos)
        w_neg = float(n_samples) / (2.0 * n_neg)
        sample_w = np.where(y_bin == 1.0, w_pos, w_neg)
        sample_w = sample_w / float(np.sum(sample_w))

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        reg_scale = self.l2_reg / float(n_samples)

        for _ in range(self.n_iter):
            logits = Xs @ w + b
            probs = _sigmoid(logits)
            err = (probs - y_bin) * sample_w
            grad_w = (Xs.T @ err) + reg_scale * w
            grad_b = float(np.sum(err))
            w -= self.learning_rate * grad_w
            b -= self.learning_rate * grad_b

        self.mean_ = mean
        self.std_ = std
        self.weights_ = w
        self.bias_ = float(b)
        self.is_fitted = True

        train_probs = self.predict_proba(X_clean)
        self.train_accuracy = float(np.mean((train_probs >= 0.5).astype(np.float64) == y_bin))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_2d = X_arr.reshape(1, -1)
        elif X_arr.ndim == 2:
            X_2d = X_arr
        else:
            raise ValueError(f"X must be 1D or 2D, got shape {X_arr.shape}")

        n_samples = X_2d.shape[0]
        if n_samples == 0:
            return np.empty((0,), dtype=np.float64)

        if not self.is_fitted:
            return np.full(n_samples, 0.5, dtype=np.float64)

        if X_2d.shape[1] != len(self.weights_):
            raise ValueError(
                f"Feature dimension mismatch: expected {len(self.weights_)}, got {X_2d.shape[1]}"
            )

        X_clean = np.where(np.isfinite(X_2d), X_2d, 0.0)
        Xs = (X_clean - self.mean_) / self.std_
        logits = Xs @ self.weights_ + self.bias_
        probs = _sigmoid(logits)
        return np.clip(probs, 1e-7, 1.0 - 1e-7)

    def feature_importances(self) -> dict[str, float]:
        return {
            name: float(weight)
            for name, weight in zip(self.feature_names, self.weights_)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "l2_reg": float(self.l2_reg),
            "n_iter": int(self.n_iter),
            "learning_rate": float(self.learning_rate),
            "min_samples": int(self.min_samples),
            "weights": [float(v) for v in self.weights_],
            "bias": float(self.bias_),
            "mean": [float(v) for v in self.mean_],
            "std": [float(v) for v in self.std_],
            "is_fitted": bool(self.is_fitted),
            "n_train_samples": int(self.n_train_samples),
            "positive_rate": float(self.positive_rate),
            "train_accuracy": float(self.train_accuracy),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MetaLabelModel:
        feature_names = tuple(d.get("feature_names", META_FEATURE_NAMES))
        model = cls(
            feature_names=feature_names,
            l2_reg=float(d.get("l2_reg", 1.5)),
            n_iter=int(d.get("n_iter", 350)),
            learning_rate=float(d.get("learning_rate", 0.15)),
            min_samples=int(d.get("min_samples", 15)),
        )
        n_feat = len(model.feature_names)
        model.weights_ = np.asarray(d.get("weights", [0.0] * n_feat), dtype=np.float64)
        model.bias_ = float(d.get("bias", 0.0))
        model.mean_ = np.asarray(d.get("mean", [0.0] * n_feat), dtype=np.float64)
        std_arr = np.asarray(d.get("std", [1.0] * n_feat), dtype=np.float64)
        model.std_ = np.where(std_arr < 1e-8, 1.0, std_arr)
        model.is_fitted = bool(d.get("is_fitted", False))
        model.n_train_samples = int(d.get("n_train_samples", 0))
        model.positive_rate = float(d.get("positive_rate", 0.5))
        model.train_accuracy = float(d.get("train_accuracy", 0.0))
        return model


def _is_entry_signal(sig: Signal) -> bool:
    if sig.is_entry:
        return True
    name = str(sig.signal_type.name).upper()
    return name in {"LONG", "SHORT", "ENTER_LONG", "ENTER_SHORT"}


def _is_exit_signal(sig: Signal) -> bool:
    if sig.is_exit:
        return True
    name = str(sig.signal_type.name).upper()
    return name in {"EXIT", "EXIT_LONG", "EXIT_SHORT", "EXIT_ALL", "CLOSE", "FLAT"}


def _signal_direction(sig: Signal) -> int:
    if sig.signal_type == SignalType.LONG or "LONG" in str(sig.signal_type.name).upper():
        return 1
    return -1


def _collect_primary_entries(
    df: pd.DataFrame,
    primary_strategy: Strategy,
    symbol: str = "XAUUSD",
) -> tuple[list[int], list[int]]:
    """Collect (bar_index, direction) for all primary entry signals on `df`."""
    entry_indices: list[int] = []
    directions: list[int] = []
    n = len(df)
    if n == 0:
        return entry_indices, directions

    warmup = int(getattr(primary_strategy, "warmup_period", 0))
    mode = getattr(primary_strategy, "mode", StrategyMode.VECTORIZED)

    if mode in (StrategyMode.VECTORIZED, StrategyMode.BOTH):
        primary_strategy.reset()
        raw_out = primary_strategy.generate_signals(df.copy())
        sig_df = raw_out.data if hasattr(raw_out, "data") else raw_out
        if "entry_signal" not in sig_df.columns:
            return entry_indices, directions
        sig_vals = pd.to_numeric(sig_df["entry_signal"], errors="coerce").fillna(0).to_numpy()
        for i in range(max(0, warmup), min(n, len(sig_vals))):
            val = int(sig_vals[i])
            if val > 0:
                entry_indices.append(i)
                directions.append(1)
            elif val < 0:
                entry_indices.append(i)
                directions.append(-1)
        return entry_indices, directions

    # EVENT_DRIVEN mode
    primary_strategy.reset()
    if hasattr(primary_strategy, "on_start"):
        try:
            primary_strategy.on_start(df)
        except TypeError:
            primary_strategy.on_start()

    flat_pos = PositionView(symbol=symbol)
    has_time = "time" in df.columns
    for i in range(n):
        row = df.iloc[i]
        ts = pd.Timestamp(row["time"]) if has_time else pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(minutes=15 * i)
        ctx = StrategyContext(
            time=ts,
            bar_index=i,
            symbol=symbol,
            position=flat_pos,
            data=df,
        )
        emitted = primary_strategy.on_bar(row, ctx)
        if emitted is None or i < warmup:
            continue
        sig_list = emitted if isinstance(emitted, list) else [emitted]
        for sig in sig_list:
            if isinstance(sig, Signal) and _is_entry_signal(sig):
                entry_indices.append(i)
                directions.append(_signal_direction(sig))
                break

    if hasattr(primary_strategy, "on_end"):
        try:
            primary_strategy.on_end()
        except Exception:
            pass

    return entry_indices, directions


def train_meta_label_model(
    train_df: pd.DataFrame,
    primary_strategy: Strategy,
    config: MetaLabelConfig | None = None,
    regime_series: pd.Series | Sequence[str] | None = None,
) -> tuple[MetaLabelModel, dict[str, Any]]:
    """Train a `MetaLabelModel` on `train_df` using primary signals + Triple-Barrier labels."""
    cfg = config if config is not None else MetaLabelConfig()
    df = train_df.reset_index(drop=True).copy()

    raw_indices, raw_dirs = _collect_primary_entries(df, primary_strategy)
    n_raw = len(raw_indices)

    # Enforce embargo: exclude entries in the last `max_holding_bars` bars when slice is large enough
    if len(df) > cfg.max_holding_bars + 50:
        max_entry_idx = len(df) - cfg.max_holding_bars - 1
        filtered_pairs = [(idx, d) for idx, d in zip(raw_indices, raw_dirs) if idx <= max_entry_idx]
    else:
        filtered_pairs = list(zip(raw_indices, raw_dirs))

    embargoed_indices = [p[0] for p in filtered_pairs]
    embargoed_dirs = [p[1] for p in filtered_pairs]

    valid_mask, labels, realized_returns = compute_triple_barrier_labels(
        df=df,
        entry_indices=embargoed_indices,
        directions=embargoed_dirs,
        config=cfg,
    )

    valid_indices = [idx for idx, ok in zip(embargoed_indices, valid_mask) if ok]
    valid_dirs = [d for d, ok in zip(embargoed_dirs, valid_mask) if ok]
    y_valid = labels[valid_mask]
    ret_valid = realized_returns[valid_mask]

    model = MetaLabelModel(
        feature_names=META_FEATURE_NAMES,
        l2_reg=cfg.l2_reg,
        n_iter=cfg.n_iter,
        learning_rate=cfg.learning_rate,
        min_samples=cfg.min_samples,
    )

    if len(valid_indices) > 0:
        feature_frame = compute_meta_feature_frame(df)
        X_valid = extract_meta_features(
            df,
            valid_indices,
            valid_dirs,
            feature_frame=feature_frame,
        )
        model.fit(X_valid, y_valid)
    else:
        model.is_fitted = False
        model.n_train_samples = 0
        model.positive_rate = 0.0
        model.train_accuracy = 0.0

    diagnostics: dict[str, Any] = {
        "n_raw_signals": int(n_raw),
        "n_samples": int(len(y_valid)),
        "positive_rate": float(np.mean(y_valid)) if len(y_valid) > 0 else 0.0,
        "train_accuracy": float(model.train_accuracy),
        "is_fitted": bool(model.is_fitted),
        "feature_weights": model.feature_importances(),
        "avg_realized_return": float(np.mean(ret_valid)) if len(ret_valid) > 0 else 0.0,
    }

    if regime_series is not None and len(valid_indices) > 0:
        reg_arr = np.asarray(regime_series)
        if len(reg_arr) >= len(df):
            reg_counts: dict[str, int] = {}
            for idx in valid_indices:
                r_key = str(reg_arr[idx])
                reg_counts[r_key] = reg_counts.get(r_key, 0) + 1
            diagnostics["regime_sample_counts"] = reg_counts

    return model, diagnostics


def _enrich_meta_signal(
    sig: Signal,
    *,
    prob: float,
    min_prob: float,
    is_fitted: bool,
) -> Signal:
    merged: dict[str, Any] = {}
    if sig.metadata:
        for k, v in sig.metadata.items():
            merged[k] = dict(v) if isinstance(v, Mapping) else v
    merged["meta_prob"] = float(prob)
    merged["meta_min_prob"] = float(min_prob)
    merged["meta_fitted"] = bool(is_fitted)
    return Signal(
        time=sig.time,
        symbol=sig.symbol,
        signal_type=sig.signal_type,
        strength=sig.strength,
        metadata=merged,
    )


class MetaFilteredStrategy(Strategy):
    """Event-driven Strategy wrapper applying a `MetaLabelModel` filter to entry signals.

    - Wraps any `VECTORIZED`, `EVENT_DRIVEN`, or `BOTH` primary strategy (including `RegimeAdaptiveStrategy`).
    - Suppresses entry signals when `model.is_fitted and prob < min_prob`.
    - NEVER blocks exit signals (`EXIT_LONG`, `EXIT_SHORT`, `EXIT_ALL`, `FLAT`).
    - Records per-bar probabilities in `last_prob_by_bar` (`last_meta_probs`) and blocked events in `last_filtered_events`.
    """

    name: str = "meta_filtered"
    version: ClassVar[str] = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN

    def __init__(
        self,
        primary_strategy: Strategy,
        model: MetaLabelModel | Mapping[str, Any] | None = None,
        min_prob: float = 0.55,
        **kwargs: Any,
    ) -> None:
        if not isinstance(primary_strategy, Strategy):
            raise TypeError(f"primary_strategy must be a Strategy, got {type(primary_strategy).__name__}")

        if model is None:
            resolved_model = MetaLabelModel()
        elif isinstance(model, MetaLabelModel):
            resolved_model = model
        elif isinstance(model, Mapping):
            resolved_model = MetaLabelModel.from_dict(model)
        else:
            raise TypeError(f"model must be MetaLabelModel, dict, or None, got {type(model).__name__}")

        super().__init__(**kwargs)
        self.primary_strategy: Strategy = primary_strategy
        self.model: MetaLabelModel = resolved_model
        self.min_prob: float = float(min_prob)
        self.name = f"meta_filtered_{getattr(primary_strategy, 'name', 'strategy')}"

        self._primary_is_vectorized: bool = (
            getattr(primary_strategy, "mode", StrategyMode.VECTORIZED) == StrategyMode.VECTORIZED
        )
        self._cached_feature_frame: pd.DataFrame | None = None
        self._cached_batch_signals: list[Signal] | None = None
        self._cached_batch_key: tuple[int, int, str] | None = None

        self.last_filtered_events: list[dict[str, Any]] = []
        self.last_prob_by_bar: dict[int, float] = {}
        self.last_meta_probs: dict[int, float] = self.last_prob_by_bar

        object.__setattr__(
            self,
            "_parameters",
            {
                **self._parameters,
                "primary_strategy": getattr(primary_strategy, "name", primary_strategy.__class__.__name__),
                "min_prob": self.min_prob,
                "model_fitted": self.model.is_fitted,
            },
        )

    @property
    def warmup_period(self) -> int:
        return int(getattr(self.primary_strategy, "warmup_period", 0))

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "primary_strategy"):
            self.primary_strategy.reset()
        self._cached_feature_frame = None
        self._cached_batch_signals = None
        self._cached_batch_key = None
        self.last_filtered_events = []
        self.last_prob_by_bar = {}
        self.last_meta_probs = self.last_prob_by_bar

    def on_start(self, df: pd.DataFrame | None = None) -> None:
        """Optional lifecycle hook to precompute causal features for O(1) per-bar lookup."""
        if df is not None and isinstance(df, pd.DataFrame) and len(df) > 0:
            self._cached_feature_frame = compute_meta_feature_frame(df.reset_index(drop=True))
        if hasattr(self.primary_strategy, "on_start"):
            try:
                self.primary_strategy.on_start(df)
            except TypeError:
                self.primary_strategy.on_start()

    def on_end(self) -> None:
        if hasattr(self.primary_strategy, "on_end"):
            self.primary_strategy.on_end()

    def on_fill(self, fill_view: FillView) -> None:
        self.primary_strategy.on_fill(fill_view)

    def on_intent_rejected(self, intent: Any, reason: str) -> None:
        self.primary_strategy.on_intent_rejected(intent, reason)

    def _get_primary_signal(self, bar: pd.Series, context: StrategyContext) -> Signal | list[Signal] | None:
        if not self._primary_is_vectorized:
            return self.primary_strategy.on_bar(bar, context)

        # Convert VECTORIZED primary strategy cleanly, caching by (data_id, len, symbol)
        data_df = context._data  # read-only reference for caching key
        key = (id(data_df), len(data_df), context.symbol)
        if self._cached_batch_key != key or self._cached_batch_signals is None:
            raw_out = self.primary_strategy.generate_signals(data_df.copy())
            self._cached_batch_signals = frame_to_signals(raw_out, symbol=context.symbol)
            self._cached_batch_key = key

        idx = context.bar_index
        if 0 <= idx < len(self._cached_batch_signals):
            sig = self._cached_batch_signals[idx]
            if sig.signal_type == SignalType.FLAT:
                return None
            return sig
        return None

    def _extract_bar_features(self, context: StrategyContext, direction: int) -> np.ndarray:
        b_idx = context.bar_index
        if self._cached_feature_frame is not None and 0 <= b_idx < len(self._cached_feature_frame):
            return extract_meta_features(
                self._cached_feature_frame,
                b_idx,
                direction,
                feature_frame=self._cached_feature_frame,
            )

        lookback = min(b_idx + 1, _CAUSAL_HISTORY_LOOKBACK)
        hist_df = context.history(max(1, lookback))
        return extract_meta_features(hist_df, len(hist_df) - 1, direction)

    @staticmethod
    def _is_effective_exit_from_legacy(sig: Signal, context: StrategyContext) -> bool:
        """Guard vectorized legacy signals that carry both entry and exit flags on the same bar."""
        pos = context.position
        if pos.is_flat or not sig.metadata:
            return False
        flags = sig.metadata.get("legacy_flags")
        if not isinstance(flags, Mapping):
            return False
        if pos.is_long and bool(flags.get("exit_long_signal", False)):
            return True
        if pos.is_short and bool(flags.get("exit_short_signal", False)):
            return True
        return False

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | list[Signal] | None:
        raw_emitted = self._get_primary_signal(bar, context)
        if raw_emitted is None:
            return None

        is_list = isinstance(raw_emitted, list)
        signals = raw_emitted if is_list else [raw_emitted]
        kept: list[Signal] = []

        for sig in signals:
            if not isinstance(sig, Signal):
                continue

            # NEVER block exit signals (or FLAT, or legacy dual-flag exits while in position)
            if _is_exit_signal(sig) or self._is_effective_exit_from_legacy(sig, context):
                kept.append(sig)
                continue

            if _is_entry_signal(sig):
                direction = _signal_direction(sig)
                x_vec = self._extract_bar_features(context, direction)
                prob = float(self.model.predict_proba(x_vec)[0])
                self.last_prob_by_bar[context.bar_index] = prob

                if self.model.is_fitted and prob < self.min_prob:
                    self.last_filtered_events.append(
                        {
                            "bar_index": int(context.bar_index),
                            "time": pd.Timestamp(bar["time"]) if "time" in bar else context.time,
                            "symbol": sig.symbol,
                            "signal_type": sig.signal_type.name,
                            "direction": int(direction),
                            "prob": prob,
                            "min_prob": self.min_prob,
                            "action": "BLOCKED",
                        }
                    )
                    continue

                kept.append(
                    _enrich_meta_signal(
                        sig,
                        prob=prob,
                        min_prob=self.min_prob,
                        is_fitted=self.model.is_fitted,
                    )
                )
            else:
                kept.append(sig)

        if not kept:
            return None
        return kept if is_list else kept[0]
