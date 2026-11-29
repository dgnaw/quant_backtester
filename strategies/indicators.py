"""Causal technical indicators for Trend Following and Breakout strategies.

All functions in this module are strictly causal (each value at index `t` depends
only on observations at indices `<= t`) and free of external TA library dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Compute causal Simple Moving Average."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    s = series.astype(float)
    return s.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Compute causal Exponential Moving Average (`adjust=False`, `min_periods=period`)."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    s = series.astype(float)
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """Compute causal True Range from `high`, `low`, and previous `close`."""
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính True Range: {sorted(missing)}")

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1, skipna=True)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's Average True Range (`alpha = 1 / period`, causal)."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / float(period), adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Compute Wilder's Directional Movement System (`plus_di`, `minus_di`, `adx`).

    Strictly causal: uses `alpha = 1 / period` with `adjust=False`.
    """
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính ADX: {sorted(missing)}")

    high = df["high"].astype(float)
    low = df["low"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )
    # Bar 0 has no prior bar; keep NaN before first valid diff
    if len(df) > 0:
        plus_dm.iloc[0] = np.nan
        minus_dm.iloc[0] = np.nan

    atr_series = atr(df, period=period)
    alpha = 1.0 / float(period)
    smooth_plus_dm = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    smooth_minus_dm = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = pd.Series(
            np.where(
                atr_series.notna() & (atr_series > 1e-12),
                100.0 * (smooth_plus_dm / atr_series),
                np.where(atr_series.notna(), 0.0, np.nan),
            ),
            index=df.index,
            dtype=float,
        )
        minus_di = pd.Series(
            np.where(
                atr_series.notna() & (atr_series > 1e-12),
                100.0 * (smooth_minus_dm / atr_series),
                np.where(atr_series.notna(), 0.0, np.nan),
            ),
            index=df.index,
            dtype=float,
        )
        di_sum = plus_di + minus_di
        dx = pd.Series(
            np.where(
                di_sum.notna() & (di_sum > 1e-12),
                100.0 * ((plus_di - minus_di).abs() / di_sum),
                np.where(di_sum.notna(), 0.0, np.nan),
            ),
            index=df.index,
            dtype=float,
        )

    adx_series = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return pd.DataFrame(
        {
            "plus_di": plus_di,
            "minus_di": minus_di,
            "adx": adx_series,
        },
        index=df.index,
    )


def donchian_channels(
    df: pd.DataFrame,
    period: int = 20,
    *,
    shift: int = 1,
) -> pd.DataFrame:
    """Compute Donchian Channels (`upper`, `lower`, `middle`).

    By default `shift=1` so the channel at bar `t` represents the highest high and
    lowest low of the preceding `period` closed bars `[t - period, ..., t - 1]`.
    This allows comparing `close[t] > upper[t]` without look-ahead or self-inclusion.
    """
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    if isinstance(shift, bool) or not isinstance(shift, int) or shift < 0:
        raise ValueError(f"shift phải là số nguyên không âm (>= 0), nhận {shift!r}.")
    required = {"high", "low"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc để tính Donchian Channels: {sorted(missing)}")

    high_src = df["high"].astype(float).shift(shift) if shift > 0 else df["high"].astype(float)
    low_src = df["low"].astype(float).shift(shift) if shift > 0 else df["low"].astype(float)

    upper = high_src.rolling(window=period, min_periods=period).max()
    lower = low_src.rolling(window=period, min_periods=period).min()
    middle = 0.5 * (upper + lower)

    return pd.DataFrame(
        {
            "upper": upper,
            "lower": lower,
            "middle": middle,
        },
        index=df.index,
    )


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (0..100, strictly causal)."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    s = series.astype(float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    if len(s) > 0:
        gain.iloc[0] = np.nan
        loss.iloc[0] = np.nan

    alpha = 1.0 / float(period)
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        valid = avg_gain.notna() & avg_loss.notna()
        flat_mask = valid & (avg_gain <= 1e-12) & (avg_loss <= 1e-12)
        all_gain_mask = valid & (avg_loss <= 1e-12) & (avg_gain > 1e-12)
        rs = avg_gain / avg_loss
        raw_rsi = 100.0 - (100.0 / (1.0 + rs))
        result = pd.Series(np.nan, index=s.index, dtype=float)
        result = result.where(~valid, raw_rsi)
        result = result.where(~all_gain_mask, 100.0)
        result = result.where(~flat_mask, 50.0)
    return result


def stochastic(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
) -> pd.DataFrame:
    """Compute causal Stochastic Oscillator (`percent_k`, `percent_d`) in [0, 100]."""
    if isinstance(k_period, bool) or not isinstance(k_period, int) or k_period < 1:
        raise ValueError(f"k_period phải là số nguyên >= 1, nhận {k_period!r}.")
    if isinstance(d_period, bool) or not isinstance(d_period, int) or d_period < 1:
        raise ValueError(f"d_period phải là số nguyên >= 1, nhận {d_period!r}.")
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính Stochastic: {sorted(missing)}")

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = highest_high - lowest_low

    with np.errstate(divide="ignore", invalid="ignore"):
        valid = lowest_low.notna() & highest_high.notna()
        percent_k = pd.Series(
            np.where(
                valid & (denom > 1e-12),
                100.0 * ((close - lowest_low) / denom),
                np.where(valid, 50.0, np.nan),
            ),
            index=df.index,
            dtype=float,
        ).clip(lower=0.0, upper=100.0)

    percent_d = percent_k.rolling(window=d_period, min_periods=d_period).mean()
    return pd.DataFrame(
        {
            "percent_k": percent_k,
            "percent_d": percent_d,
        },
        index=df.index,
    )


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_multiplier: float = 2.0,
) -> pd.DataFrame:
    """Compute causal Bollinger Bands (`middle`, `upper`, `lower`, `std`, `bandwidth`)."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 2:
        raise ValueError(f"period phải là số nguyên >= 2, nhận {period!r}.")
    if isinstance(std_multiplier, bool) or not isinstance(std_multiplier, (int, float)) or float(std_multiplier) <= 0.0:
        raise ValueError(f"std_multiplier phải > 0, nhận {std_multiplier!r}.")

    s = series.astype(float)
    middle = s.rolling(window=period, min_periods=period).mean()
    std = s.rolling(window=period, min_periods=period).std(ddof=1)
    upper = middle + float(std_multiplier) * std
    lower = middle - float(std_multiplier) * std

    with np.errstate(divide="ignore", invalid="ignore"):
        bandwidth = pd.Series(
            np.where(
                middle.notna() & (middle.abs() > 1e-12),
                (upper - lower) / middle.abs(),
                np.nan,
            ),
            index=s.index,
            dtype=float,
        )

    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
            "std": std,
            "bandwidth": bandwidth,
        },
        index=s.index,
    )


def keltner_channels(
    df: pd.DataFrame,
    ema_period: int = 20,
    atr_period: int = 14,
    atr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Compute causal Keltner Channels (`middle`, `upper`, `lower`) via EMA +/- mult * ATR."""
    if isinstance(atr_multiplier, bool) or not isinstance(atr_multiplier, (int, float)) or float(atr_multiplier) <= 0.0:
        raise ValueError(f"atr_multiplier phải > 0, nhận {atr_multiplier!r}.")
    if "close" not in df.columns:
        raise ValueError("Thiếu cột 'close' để tính Keltner Channels.")

    middle = ema(df["close"], period=ema_period)
    atr_series = atr(df, period=atr_period)
    upper = middle + float(atr_multiplier) * atr_series
    lower = middle - float(atr_multiplier) * atr_series
    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
        },
        index=df.index,
    )
