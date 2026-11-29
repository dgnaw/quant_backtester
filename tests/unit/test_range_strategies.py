"""Unit tests for Range Trading indicators, RsiBollingerRangeStrategy, SupportResistanceBoxStrategy, and CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    RsiBollingerRangeStrategy,
    StrategyMode,
    StrategyRegistry,
    SupportResistanceBoxStrategy,
    bollinger_bands,
    keltner_channels,
    rsi,
    stochastic,
)


def _make_range_oscillating_ohlc(n: int = 120, amplitude: float = 18.0, period: int = 16) -> pd.DataFrame:
    """Create clean sideways oscillating OHLC data inside a bounded range."""
    times = pd.date_range("2025-02-01", periods=n, freq="1h", tz="UTC")
    closes = [
        2000.0 + amplitude * math.sin(2.0 * math.pi * i / float(period))
        for i in range(n)
    ]
    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 2.2 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 2.2 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [800.0 + i for i in range(n)],
        }
    )


def _make_strong_trend_ohlc(n: int = 80) -> pd.DataFrame:
    """Create monotonic strong uptrend data where ADX exceeds range-trading caps."""
    times = pd.date_range("2025-03-01", periods=n, freq="1h", tz="UTC")
    closes = [2000.0 + i * 3.5 for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )


# =============================================================================
# 1. Range Indicators (Hand-Calculated Verification)
# =============================================================================


def test_rsi_flat_monotonic_and_hand_calculated() -> None:
    # Monotonic rise -> RSI == 100.0
    up = pd.Series([100.0, 102.0, 104.0, 106.0, 108.0])
    r_up = rsi(up, period=2)
    assert pd.isna(r_up.iloc[0]) and pd.isna(r_up.iloc[1])
    assert r_up.iloc[2] == pytest.approx(100.0)

    # Completely flat prices -> RSI == 50.0 (no division by zero)
    flat = pd.Series([100.0, 100.0, 100.0, 100.0])
    r_flat = rsi(flat, period=2)
    assert r_flat.iloc[2] == pytest.approx(50.0)
    assert r_flat.iloc[3] == pytest.approx(50.0)

    # Hand calculation for period=2 (alpha=0.5):
    # prices = [100, 104, 102, 106] -> deltas = [NaN, +4, -2, +4]
    # gains  = [NaN, 4, 0, 4] -> avg_g: i1=4, i2=2, i3=3
    # losses = [NaN, 0, 2, 0] -> avg_l: i1=0, i2=1, i3=0.5
    # i2: RS = 2/1 = 2 -> RSI = 100 - 100/3 = 66.666666...
    # i3: RS = 3/0.5 = 6 -> RSI = 100 - 100/7 = 85.714285...
    mixed = pd.Series([100.0, 104.0, 102.0, 106.0])
    r_mix = rsi(mixed, period=2)
    assert r_mix.iloc[2] == pytest.approx(100.0 - 100.0 / 3.0)
    assert r_mix.iloc[3] == pytest.approx(100.0 - 100.0 / 7.0)


def test_stochastic_bollinger_and_keltner_hand_calculated() -> None:
    df = pd.DataFrame(
        {
            "high": [105.0, 110.0, 115.0, 112.0],
            "low": [95.0, 100.0, 105.0, 102.0],
            "close": [100.0, 108.0, 110.0, 106.0],
        }
    )
    st = stochastic(df, k_period=3, d_period=2)
    assert pd.isna(st["percent_k"].iloc[1])
    # Index 2: high_max=115, low_min=95, close=110 -> %K = 100 * (15/20) = 75.0
    assert st["percent_k"].iloc[2] == pytest.approx(75.0)
    # Index 3: window [1..3] high_max=115, low_min=100, close=106 -> %K = 100 * (6/15) = 40.0
    assert st["percent_k"].iloc[3] == pytest.approx(40.0)
    assert st["percent_d"].iloc[3] == pytest.approx(57.5)

    bb = bollinger_bands(df["close"], period=3, std_multiplier=2.0)
    assert pd.isna(bb["middle"].iloc[1])
    exp_mid = (100.0 + 108.0 + 110.0) / 3.0
    exp_std = float(pd.Series([100.0, 108.0, 110.0]).std(ddof=1))
    assert bb["middle"].iloc[2] == pytest.approx(exp_mid)
    assert bb["upper"].iloc[2] == pytest.approx(exp_mid + 2.0 * exp_std)
    assert bb["lower"].iloc[2] == pytest.approx(exp_mid - 2.0 * exp_std)
    assert bb["bandwidth"].iloc[2] == pytest.approx((4.0 * exp_std) / exp_mid)

    kc = keltner_channels(df, ema_period=2, atr_period=2, atr_multiplier=1.5)
    assert pd.notna(kc["upper"].iloc[2])
    assert kc["upper"].iloc[2] > kc["middle"].iloc[2] > kc["lower"].iloc[2]


# =============================================================================
# 2. RsiBollingerRangeStrategy Unit Tests
# =============================================================================


def test_rsi_bollinger_range_validation_registry_and_adx_guard() -> None:
    assert StrategyRegistry.has("rsi_bollinger_range")
    strat = StrategyRegistry.get("rsi_bollinger_range", window=14, adx_max_threshold=25.0)
    assert isinstance(strat, RsiBollingerRangeStrategy)

    with pytest.raises(ValueError, match="rsi_oversold"):
        RsiBollingerRangeStrategy(rsi_oversold=70.0, rsi_overbought=60.0)
    with pytest.raises(ValueError, match="adx_exit_threshold"):
        RsiBollingerRangeStrategy(adx_max_threshold=25.0, adx_exit_threshold=20.0)

    # Strong monotonic uptrend -> ADX surges > 50 -> ADX guard must prevent fading the trend
    trend_df = _make_strong_trend_ohlc(80)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))
    guarded = RsiBollingerRangeStrategy(
        window=10,
        std_multiplier=1.2,
        rsi_period=6,
        rsi_oversold=35.0,
        rsi_overbought=65.0,
        adx_period=7,
        adx_max_threshold=25.0,
    )
    res_guarded = BacktestEngine(cfg).run(trend_df, guarded)
    assert len(res_guarded.trades) == 0


def test_rsi_bollinger_range_vectorized_and_event_driven_exact_equivalence() -> None:
    df = _make_range_oscillating_ohlc(140, amplitude=22.0, period=16)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.12))

    params = dict(
        window=14,
        std_multiplier=1.4,
        rsi_period=7,
        rsi_oversold=38.0,
        rsi_overbought=62.0,
        adx_period=7,
        adx_max_threshold=45.0,
        adx_exit_threshold=60.0,
        atr_period=7,
        atr_sl_multiplier=2.0,
    )
    res_vec = BacktestEngine(cfg).run(
        df, RsiBollingerRangeStrategy(**params), run_mode=StrategyMode.VECTORIZED
    )
    res_evt = BacktestEngine(cfg).run(
        df, RsiBollingerRangeStrategy(**params), run_mode=StrategyMode.EVENT_DRIVEN
    )

    assert len(res_vec.trades) >= 2
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)


# =============================================================================
# 3. SupportResistanceBoxStrategy Unit Tests
# =============================================================================


def test_sr_box_range_validation_bounce_breakout_abort_and_reset() -> None:
    assert StrategyRegistry.has("sr_box_range")
    with pytest.raises(ValueError, match="stoch_oversold"):
        SupportResistanceBoxStrategy(stoch_oversold=70.0, stoch_overbought=60.0)
    with pytest.raises(ValueError, match="min_box_width_pct"):
        SupportResistanceBoxStrategy(min_box_width_pct=0.2, max_box_width_pct=0.1)

    df = _make_range_oscillating_ohlc(120, amplitude=20.0, period=18)
    # Inject a sharp downward breakout near the end to exercise Breakout Abort
    df.loc[95:, "open"] -= 45.0
    df.loc[95:, "high"] -= 45.0
    df.loc[95:, "low"] -= 45.0
    df.loc[95:, "close"] -= 45.0

    strat = SupportResistanceBoxStrategy(
        lookback_period=16,
        touch_zone_pct=0.25,
        stoch_k_period=10,
        stoch_oversold=30.0,
        stoch_overbought=70.0,
        adx_period=7,
        adx_max_threshold=45.0,
        atr_period=7,
        atr_sl_multiplier=1.5,
        target_mode="MIDDLE",
    )
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.08, take_profit_pct=0.15))

    res1 = BacktestEngine(cfg).run(df, strat)
    assert len(res1.trades) >= 1

    # Re-running the same instance must produce identical results after state reset
    res2 = BacktestEngine(cfg).run(df, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)


# =============================================================================
# 4. CLI Runner with Range Strategies
# =============================================================================


def test_cli_runner_supports_range_strategies(tmp_path: Path) -> None:
    df = _make_range_oscillating_ohlc(100, amplitude=18.0, period=16)
    csv_path = tmp_path / "range_sample.csv"
    out_dir = tmp_path / "cli_range_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "rsi_bollinger_range",
            "--param",
            "window=12",
            "--param",
            "adx_max_threshold=45.0",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
