"""Unit tests for Momentum indicators, MacdRocMomentumStrategy, VolatilitySqueezeMomentumStrategy, and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    MacdRocMomentumStrategy,
    StrategyMode,
    StrategyRegistry,
    VolatilitySqueezeMomentumStrategy,
    ema,
    macd,
    roc,
    volatility_squeeze,
)


def _make_impulse_ohlc(n: int = 140) -> pd.DataFrame:
    """Create multi-wave OHLC series with quiet phases followed by sharp momentum bursts."""
    times = pd.date_range("2025-04-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 2000.0
    for i in range(n):
        if i < 30:
            p += 0.2 if i % 2 == 0 else -0.2
        elif i < 55:
            p += 4.5  # strong upward impulse
        elif i < 75:
            p -= 0.4  # deceleration
        elif i < 105:
            p -= 4.8  # strong downward impulse
        elif i < 120:
            p += 0.3
        else:
            p += 5.0  # second upward burst
        closes.append(p)

    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 2.0 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 2.0 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0 + i for i in range(n)],
        }
    )


def _make_squeeze_breakout_ohlc(n: int = 90) -> pd.DataFrame:
    """Create tight low-volatility compression (squeeze ON) followed by sharp expansion."""
    times = pd.date_range("2025-05-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    opens: list[float] = []
    p = 2000.0
    for i in range(n):
        prev_p = p
        if i < 35:
            # Very tight close dispersion inside wider candle wicks -> BB inside Keltner (squeeze ON)
            p = 2000.0 + (0.25 if i % 2 == 0 else -0.25)
            o = prev_p
            h = max(o, p) + 3.5
            l = min(o, p) - 3.5
        elif i < 55:
            # Sharp upward volatility expansion out of squeeze
            p += 6.0
            o = prev_p
            h = max(o, p) + 2.0
            l = min(o, p) - 1.5
        else:
            # Momentum fades and rolls over
            p -= 2.5
            o = prev_p
            h = max(o, p) + 2.0
            l = min(o, p) - 2.0
        opens.append(o)
        closes.append(p)
        highs.append(h)
        lows.append(l)

    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1200.0] * n,
        }
    )


# =============================================================================
# 1. Momentum Indicators (Hand-Calculated Verification)
# =============================================================================


def test_roc_and_macd_hand_calculated() -> None:
    s = pd.Series([100.0, 105.0, 110.0, 121.0, 115.0])
    r2 = roc(s, period=2)
    assert pd.isna(r2.iloc[0]) and pd.isna(r2.iloc[1])
    assert r2.iloc[2] == pytest.approx(10.0)  # (110 - 100) / 100 * 100
    assert r2.iloc[3] == pytest.approx(100.0 * (121.0 - 105.0) / 105.0)

    m = macd(s, fast_period=2, slow_period=3, signal_period=2)
    ef = ema(s, 2)
    es = ema(s, 3)
    assert pd.isna(m["macd_line"].iloc[1])
    assert m["macd_line"].iloc[2] == pytest.approx(float(ef.iloc[2] - es.iloc[2]))
    assert pd.isna(m["signal_line"].iloc[2])
    assert pd.notna(m["signal_line"].iloc[3])
    assert m["histogram"].iloc[3] == pytest.approx(
        float(m["macd_line"].iloc[3] - m["signal_line"].iloc[3])
    )

    with pytest.raises(ValueError, match="fast_period"):
        macd(s, fast_period=12, slow_period=12)


def test_volatility_squeeze_detects_compression_and_expansion() -> None:
    df = _make_squeeze_breakout_ohlc(60)
    sq = volatility_squeeze(
        df, bb_period=10, bb_mult=2.0, kc_ema_period=10, kc_atr_period=10, kc_mult=1.5
    )
    # Compression phase around bar 25..34 must have squeeze_on == True
    assert bool(sq["squeeze_on"].iloc[25:34].all()) is True
    # Expansion phase around bar 42..50 must release squeeze_on == False and positive momentum_osc
    assert bool((~sq["squeeze_on"].iloc[42:50]).all()) is True
    assert float(sq["momentum_osc"].iloc[45]) > 0.0


# =============================================================================
# 2. MacdRocMomentumStrategy Unit Tests
# =============================================================================


def test_macd_momentum_validation_registry_and_dual_mode_equivalence() -> None:
    assert StrategyRegistry.has("macd_momentum")
    with pytest.raises(ValueError, match="fast_period"):
        MacdRocMomentumStrategy(fast_period=20, slow_period=10)

    df = _make_impulse_ohlc(140)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.15))

    params = dict(
        fast_period=6,
        slow_period=14,
        signal_period=5,
        roc_period=6,
        roc_threshold=0.4,
        trend_ema_period=20,
        atr_period=7,
        atr_sl_multiplier=2.0,
        atr_tp_multiplier=4.0,
    )
    res_vec = BacktestEngine(cfg).run(
        df, MacdRocMomentumStrategy(**params), run_mode=StrategyMode.VECTORIZED
    )
    res_evt = BacktestEngine(cfg).run(
        df, MacdRocMomentumStrategy(**params), run_mode=StrategyMode.EVENT_DRIVEN
    )

    assert len(res_vec.trades) >= 2
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)


# =============================================================================
# 3. VolatilitySqueezeMomentumStrategy Unit Tests
# =============================================================================


def test_squeeze_momentum_validation_release_decay_and_reset() -> None:
    assert StrategyRegistry.has("squeeze_momentum")
    with pytest.raises(ValueError, match="min_squeeze_bars"):
        VolatilitySqueezeMomentumStrategy(min_squeeze_bars=8, squeeze_lookback=4)

    df = _make_squeeze_breakout_ohlc(85)
    strat = VolatilitySqueezeMomentumStrategy(
        bb_period=10,
        bb_std_mult=2.0,
        kc_atr_mult=1.5,
        atr_period=10,
        roc_period=5,
        roc_threshold=0.2,
        min_squeeze_bars=3,
        squeeze_lookback=6,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
        momentum_decay_bars=2,
        max_holding_bars=15,
    )
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.08, take_profit_pct=0.25))

    res1 = BacktestEngine(cfg).run(df, strat)
    assert len(res1.trades) >= 1
    assert res1.trades.iloc[0]["direction"] == "LONG"

    # Re-running the same instance must yield bit-for-bit identical results
    res2 = BacktestEngine(cfg).run(df, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)


# =============================================================================
# 4. CLI Runner with Momentum Strategies
# =============================================================================


def test_cli_runner_supports_momentum_strategies(tmp_path: Path) -> None:
    df = _make_impulse_ohlc(110)
    csv_path = tmp_path / "momentum_sample.csv"
    out_dir = tmp_path / "cli_momentum_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "macd_momentum",
            "--param",
            "fast_period=6",
            "--param",
            "slow_period=14",
            "--param",
            "trend_ema_period=20",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
