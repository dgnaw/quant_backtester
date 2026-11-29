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
