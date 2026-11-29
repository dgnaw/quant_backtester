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


def roc(series: pd.Series, period: int = 12) -> pd.Series:
    """Compute causal Rate of Change (%) over `period` bars: 100 * (c[t] - c[t-p]) / c[t-p]."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    s = series.astype(float)
    prev = s.shift(period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.Series(
            np.where(
                prev.notna() & (prev.abs() > 1e-12),
                100.0 * ((s - prev) / prev),
                np.nan,
            ),
            index=s.index,
            dtype=float,
        )
    return out


def macd(
    series: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> pd.DataFrame:
    """Compute causal MACD (`macd_line`, `signal_line`, `histogram`)."""
    if isinstance(fast_period, bool) or not isinstance(fast_period, int) or fast_period < 1:
        raise ValueError(f"fast_period phải là số nguyên >= 1, nhận {fast_period!r}.")
    if isinstance(slow_period, bool) or not isinstance(slow_period, int) or slow_period < 1:
        raise ValueError(f"slow_period phải là số nguyên >= 1, nhận {slow_period!r}.")
    if fast_period >= slow_period:
        raise ValueError(f"fast_period ({fast_period}) phải nhỏ hơn slow_period ({slow_period}).")
    if isinstance(signal_period, bool) or not isinstance(signal_period, int) or signal_period < 1:
        raise ValueError(f"signal_period phải là số nguyên >= 1, nhận {signal_period!r}.")

    ema_fast = ema(series, period=fast_period)
    ema_slow = ema(series, period=slow_period)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(
        span=signal_period, adjust=False, min_periods=signal_period
    ).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {
            "macd_line": macd_line,
            "signal_line": signal_line,
            "histogram": histogram,
        },
        index=series.index,
    )


def volatility_squeeze(
    df: pd.DataFrame,
    bb_period: int = 20,
    bb_mult: float = 2.0,
    kc_ema_period: int = 20,
    kc_atr_period: int = 14,
    kc_mult: float = 1.5,
) -> pd.DataFrame:
    """Detect causal Bollinger-inside-Keltner Volatility Squeeze and momentum oscillator."""
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính Volatility Squeeze: {sorted(missing)}")

    bb = bollinger_bands(df["close"], period=bb_period, std_multiplier=bb_mult)
    kc = keltner_channels(
        df, ema_period=kc_ema_period, atr_period=kc_atr_period, atr_multiplier=kc_mult
    )
    dc = donchian_channels(df, period=bb_period, shift=0)

    valid = bb["upper"].notna() & kc["upper"].notna()
    squeeze_on = (valid & (bb["upper"] < kc["upper"]) & (bb["lower"] > kc["lower"])).astype(bool)
    momentum_osc = df["close"].astype(float) - 0.5 * (dc["middle"] + kc["middle"])

    return pd.DataFrame(
        {
            "bb_upper": bb["upper"],
            "bb_lower": bb["lower"],
            "bb_middle": bb["middle"],
            "kc_upper": kc["upper"],
            "kc_lower": kc["lower"],
            "kc_middle": kc["middle"],
            "squeeze_on": squeeze_on,
            "momentum_osc": momentum_osc,
        },
        index=df.index,
    )


def volume_surge_ratio(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute causal relative volume ratio: volume[t] / SMA(volume, period).

    If `volume` column is absent, returns a neutral ratio of 1.0 so OHLC-only datasets
    remain seamlessly compatible.
    """
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"period phải là số nguyên >= 1, nhận {period!r}.")
    if "volume" not in df.columns:
        return pd.Series(1.0, index=df.index, dtype=float)

    vol = df["volume"].astype(float)
    avg_vol = vol.rolling(window=period, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pd.Series(
            np.where(
                avg_vol.notna() & (avg_vol > 1e-12),
                vol / avg_vol,
                np.where(avg_vol.notna(), 1.0, np.nan),
            ),
            index=df.index,
            dtype=float,
        )
    return ratio


def breakout_range_bands(
    df: pd.DataFrame,
    lookback_period: int = 20,
    atr_period: int = 14,
    buffer_atr_mult: float = 0.25,
    *,
    shift: int = 1,
) -> pd.DataFrame:
    """Compute causal breakout consolidation bands with ATR trigger buffers."""
    if (
        isinstance(buffer_atr_mult, bool)
        or not isinstance(buffer_atr_mult, (int, float))
        or float(buffer_atr_mult) < 0.0
    ):
        raise ValueError(f"buffer_atr_mult phải >= 0, nhận {buffer_atr_mult!r}.")

    dc = donchian_channels(df, period=lookback_period, shift=shift)
    atr_s = atr(df, period=atr_period)

    box_high = dc["upper"]
    box_low = dc["lower"]
    box_mid = dc["middle"]
    box_height = box_high - box_low
    buf = float(buffer_atr_mult)

    upper_trigger = box_high + buf * atr_s
    lower_trigger = box_low - buf * atr_s

    candle_range = df["high"].astype(float) - df["low"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        candle_atr_ratio = pd.Series(
            np.where(
                atr_s.notna() & (atr_s > 1e-12),
                candle_range / atr_s,
                np.nan,
            ),
            index=df.index,
            dtype=float,
        )

    return pd.DataFrame(
        {
            "box_high": box_high,
            "box_low": box_low,
            "box_mid": box_mid,
            "box_height": box_height,
            "atr": atr_s,
            "upper_trigger": upper_trigger,
            "lower_trigger": lower_trigger,
            "candle_atr_ratio": candle_atr_ratio,
        },
        index=df.index,
    )


def pullback_depth_ratio(
    df: pd.DataFrame,
    swing_period: int = 20,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Measure causal pullback depth from recent swing high/low in ATR units and retracement %."""
    if isinstance(swing_period, bool) or not isinstance(swing_period, int) or swing_period < 2:
        raise ValueError(f"swing_period phải là số nguyên >= 2, nhận {swing_period!r}.")
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính pullback_depth_ratio: {sorted(missing)}")

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    rolling_high = high.rolling(window=swing_period, min_periods=swing_period).max()
    rolling_low = low.rolling(window=swing_period, min_periods=swing_period).min()
    atr_s = atr(df, period=atr_period)

    with np.errstate(divide="ignore", invalid="ignore"):
        valid_atr = rolling_high.notna() & atr_s.notna() & (atr_s > 1e-12)
        drawback_from_high_atr = pd.Series(
            np.where(valid_atr, (rolling_high - close) / atr_s, np.nan),
            index=df.index,
            dtype=float,
        )
        bounce_from_low_atr = pd.Series(
            np.where(valid_atr, (close - rolling_low) / atr_s, np.nan),
            index=df.index,
            dtype=float,
        )
        span = rolling_high - rolling_low
        valid_span = rolling_high.notna() & rolling_low.notna()
        retracement_pct = pd.Series(
            np.where(
                valid_span & (span > 1e-12),
                (rolling_high - close) / span,
                np.where(valid_span, 0.0, np.nan),
            ),
            index=df.index,
            dtype=float,
        ).clip(lower=0.0, upper=1.0)

    return pd.DataFrame(
        {
            "rolling_high": rolling_high,
            "rolling_low": rolling_low,
            "atr": atr_s,
            "drawback_from_high_atr": drawback_from_high_atr,
            "bounce_from_low_atr": bounce_from_low_atr,
            "retracement_pct": retracement_pct,
        },
        index=df.index,
    )


def ema_ribbon_alignment(
    series: pd.Series,
    fast_period: int = 20,
    slow_period: int = 50,
    anchor_period: int = 100,
) -> pd.DataFrame:
    """Evaluate causal 3-EMA ribbon alignment and slow EMA slope."""
    for pname, pval in (
        ("fast_period", fast_period),
        ("slow_period", slow_period),
        ("anchor_period", anchor_period),
    ):
        if isinstance(pval, bool) or not isinstance(pval, int) or pval < 1:
            raise ValueError(f"{pname} phải là số nguyên >= 1, nhận {pval!r}.")
    if not (fast_period < slow_period < anchor_period):
        raise ValueError(
            f"Phải thỏa mãn fast_period < slow_period < anchor_period, nhận ({fast_period}, {slow_period}, {anchor_period})."
        )

    ef = ema(series, period=fast_period)
    es = ema(series, period=slow_period)
    ea = ema(series, period=anchor_period)
    slow_slope = es - es.shift(1)

    valid = ef.notna() & es.notna() & ea.notna() & slow_slope.notna()
    bull_aligned = (valid & (ef > es) & (es > ea) & (slow_slope > 0.0)).astype(bool)
    bear_aligned = (valid & (ef < es) & (es < ea) & (slow_slope < 0.0)).astype(bool)

    return pd.DataFrame(
        {
            "ema_fast": ef,
            "ema_slow": es,
            "ema_anchor": ea,
            "slow_slope": slow_slope,
            "bull_aligned": bull_aligned,
            "bear_aligned": bear_aligned,
        },
        index=series.index,
    )


def gap_metrics(
    df: pd.DataFrame,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute causal bar-to-bar gap metrics normalized by prior-bar ATR (`prev_atr`)."""
    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính gap_metrics: {sorted(missing)}")

    open_s = df["open"].astype(float)
    high_s = df["high"].astype(float)
    low_s = df["low"].astype(float)
    close_s = df["close"].astype(float)

    prev_close = close_s.shift(1)
    prev_high = high_s.shift(1)
    prev_low = low_s.shift(1)
    prev_atr = atr(df, period=atr_period).shift(1)

    gap_diff = open_s - prev_close
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_pct = pd.Series(
            np.where(
                prev_close.notna() & (prev_close.abs() > 1e-12),
                100.0 * (gap_diff / prev_close),
                np.nan,
            ),
            index=df.index,
            dtype=float,
        )
        gap_atr = pd.Series(
            np.where(
                prev_atr.notna() & (prev_atr > 1e-12),
                gap_diff / prev_atr,
                np.nan,
            ),
            index=df.index,
            dtype=float,
        )

    unfilled_gap_up = (prev_close.notna() & (gap_diff > 0.0) & (low_s > prev_close)).astype(bool)
    unfilled_gap_down = (prev_close.notna() & (gap_diff < 0.0) & (high_s < prev_close)).astype(bool)
    full_gap_up = (prev_high.notna() & (open_s > prev_high)).astype(bool)
    full_gap_down = (prev_low.notna() & (open_s < prev_low)).astype(bool)

    return pd.DataFrame(
        {
            "prev_close": prev_close,
            "prev_high": prev_high,
            "prev_low": prev_low,
            "prev_atr": prev_atr,
            "gap_diff": gap_diff,
            "gap_pct": gap_pct,
            "gap_atr": gap_atr,
            "unfilled_gap_up": unfilled_gap_up,
            "unfilled_gap_down": unfilled_gap_down,
            "full_gap_up": full_gap_up,
            "full_gap_down": full_gap_down,
        },
        index=df.index,
    )


def rolling_vwap_bands(
    df: pd.DataFrame,
    period: int = 20,
    std_multiplier: float = 1.5,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute causal Rolling VWAP and deviation bands (gracefully falls back to SMA(typical_price) if no volume)."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 2:
        raise ValueError(f"period phải là số nguyên >= 2, nhận {period!r}.")
    if isinstance(std_multiplier, bool) or not isinstance(std_multiplier, (int, float)) or float(std_multiplier) <= 0.0:
        raise ValueError(f"std_multiplier phải > 0, nhận {std_multiplier!r}.")
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính rolling_vwap_bands: {sorted(missing)}")

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    typical = (high + low + close) / 3.0
    tp_sma = typical.rolling(window=period, min_periods=period).mean()

    if "volume" in df.columns:
        vol = df["volume"].astype(float)
        sum_v = vol.rolling(window=period, min_periods=period).sum()
        sum_pv = (typical * vol).rolling(window=period, min_periods=period).sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            vwap = pd.Series(
                np.where(sum_v.notna() & (sum_v > 1e-12), sum_pv / sum_v, tp_sma),
                index=df.index,
                dtype=float,
            )
    else:
        vwap = tp_sma

    tp_std = typical.rolling(window=period, min_periods=period).std(ddof=1)
    upper_band = vwap + float(std_multiplier) * tp_std
    lower_band = vwap - float(std_multiplier) * tp_std

    atr_s = atr(df, period=atr_period)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_dev_atr = pd.Series(
            np.where(
                vwap.notna() & atr_s.notna() & (atr_s > 1e-12),
                (close - vwap) / atr_s,
                np.nan,
            ),
            index=df.index,
            dtype=float,
        )

    return pd.DataFrame(
        {
            "vwap": vwap,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "vwap_deviation_atr": vwap_dev_atr,
        },
        index=df.index,
    )


def candle_microstructure(
    df: pd.DataFrame,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute causal candle wick/body microstructure, CLV, and bull/bear pinbar flags."""
    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột OHLC bắt buộc để tính candle_microstructure: {sorted(missing)}")

    open_s = df["open"].astype(float)
    high_s = df["high"].astype(float)
    low_s = df["low"].astype(float)
    close_s = df["close"].astype(float)

    candle_range = high_s - low_s
    body = (close_s - open_s).abs()
    upper_wick = high_s - np.maximum(open_s, close_s)
    lower_wick = np.minimum(open_s, close_s) - low_s

    with np.errstate(divide="ignore", invalid="ignore"):
        clv = pd.Series(
            np.where(candle_range > 1e-12, (close_s - low_s) / candle_range, 0.5),
            index=df.index,
            dtype=float,
        ).clip(lower=0.0, upper=1.0)

    atr_s = atr(df, period=atr_period)
    valid_atr = atr_s.notna() & (atr_s > 1e-12)
    bull_pinbar = (
        valid_atr
        & (candle_range >= 0.8 * atr_s)
        & (lower_wick >= 0.55 * candle_range)
        & (clv >= 0.65)
    ).astype(bool)
    bear_pinbar = (
        valid_atr
        & (candle_range >= 0.8 * atr_s)
        & (upper_wick >= 0.55 * candle_range)
        & (clv <= 0.35)
    ).astype(bool)

    return pd.DataFrame(
        {
            "candle_range": candle_range,
            "body": body,
            "upper_wick": upper_wick,
            "lower_wick": lower_wick,
            "clv": clv,
            "bull_pinbar": bull_pinbar,
            "bear_pinbar": bear_pinbar,
        },
        index=df.index,
    )
