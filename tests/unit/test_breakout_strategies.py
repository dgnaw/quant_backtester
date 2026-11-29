"""Unit tests for Breakout indicators, AtrVolumeBreakoutStrategy, PendingStopBreakoutStrategy, and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    AtrVolumeBreakoutStrategy,
    PendingStopBreakoutStrategy,
    StrategyMode,
    StrategyRegistry,
    breakout_range_bands,
    volume_surge_ratio,
)


def _make_breakout_ohlc(n: int = 120) -> pd.DataFrame:
    """Create consolidation boxes followed by sharp wide-candle high-volume breakouts."""
    times = pd.date_range("2025-06-01", periods=n, freq="1h", tz="UTC")
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    p = 2000.0
    for i in range(n):
        prev_p = p
        if i < 25:
            p = 2000.0 + (0.6 if i % 2 == 0 else -0.6)
            v = 1000.0
            pad = 1.0
        elif i == 25:
            # Strong wide-range upward breakout with 3x volume surge
            p = 2012.0
            v = 3200.0
            pad = 1.5
        elif i < 42:
            p += 2.2
            v = 1400.0
            pad = 1.2
        elif i < 65:
            # Pullback & second consolidation box around 2030
            p = 2030.0 + (0.7 if i % 2 == 0 else -0.7)
            v = 1000.0
            pad = 1.0
        elif i == 65:
            # Strong wide-range downward breakout with 3x volume surge
            p = 2016.0
            v = 3500.0
            pad = 1.5
        elif i < 88:
            p -= 2.0
            v = 1400.0
            pad = 1.2
        else:
            p += 1.5
            v = 1100.0
            pad = 1.0

        opens.append(prev_p)
        closes.append(p)
        highs.append(max(prev_p, p) + pad)
        lows.append(min(prev_p, p) - pad)
        vols.append(v)

    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


# =============================================================================
# 1. Breakout Indicators (Hand-Calculated Verification)
# =============================================================================


def test_volume_surge_ratio_and_breakout_range_bands() -> None:
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 105.0],
            "high": [102.0, 103.0, 104.0, 112.0],
            "low": [99.0, 100.0, 101.0, 104.0],
            "close": [101.0, 102.0, 103.0, 111.0],
            "volume": [100.0, 100.0, 100.0, 300.0],
        }
    )
    vr = volume_surge_ratio(df, period=2)
    assert pd.isna(vr.iloc[0])
    assert vr.iloc[1] == pytest.approx(1.0)
    # Index 3: window [100, 300] -> avg=200, ratio = 300 / 200 = 1.5
    assert vr.iloc[3] == pytest.approx(1.5)

    # OHLC-only frame without volume column defaults smoothly to 1.0
    vr_no_vol = volume_surge_ratio(df.drop(columns=["volume"]), period=2)
    assert (vr_no_vol == 1.0).all()

    bands = breakout_range_bands(df, lookback_period=2, atr_period=2, buffer_atr_mult=0.5, shift=1)
    assert pd.isna(bands["box_high"].iloc[1])
    # At index 3, prior 2 bars are [1, 2]: highs [103, 104] -> box_high=104, lows [100, 101] -> box_low=100
    assert bands["box_high"].iloc[3] == pytest.approx(104.0)
    assert bands["box_low"].iloc[3] == pytest.approx(100.0)
    assert bands["box_mid"].iloc[3] == pytest.approx(102.0)
    assert bands["upper_trigger"].iloc[3] == pytest.approx(104.0 + 0.5 * float(bands["atr"].iloc[3]))


# =============================================================================
# 2. AtrVolumeBreakoutStrategy Unit Tests
# =============================================================================


def test_atr_volume_breakout_dual_mode_equivalence_and_filters() -> None:
    assert StrategyRegistry.has("atr_volume_breakout")
    df = _make_breakout_ohlc(110)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.20))

    params = dict(
        lookback_period=12,
        atr_period=7,
        buffer_atr_mult=0.2,
        min_candle_atr=1.1,
        volume_period=10,
        min_volume_ratio=1.2,
        atr_sl_multiplier=2.0,
        atr_tp_multiplier=5.0,
    )
    res_vec = BacktestEngine(cfg).run(
        df, AtrVolumeBreakoutStrategy(**params), run_mode=StrategyMode.VECTORIZED
    )
    res_evt = BacktestEngine(cfg).run(
        df, AtrVolumeBreakoutStrategy(**params), run_mode=StrategyMode.EVENT_DRIVEN
    )

    assert len(res_vec.trades) >= 2
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)

    # Raising min_volume_ratio impossibly high must block weak breakouts
    strict = AtrVolumeBreakoutStrategy(**{**params, "min_volume_ratio": 9.5})
    assert len(BacktestEngine(cfg).run(df, strict).trades) == 0


# =============================================================================
# 3. PendingStopBreakoutStrategy Unit Tests (STOP_MARKET Fill & Expiry)
# =============================================================================


def test_pending_stop_breakout_fills_on_breakout_and_expires_in_flat_box() -> None:
    assert StrategyRegistry.has("pending_stop_breakout")
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.20))

    # Scenario A: Tight consolidation followed by breakout -> STOP_MARKET order filled
    df_brk = _make_breakout_ohlc(95)
    strat = PendingStopBreakoutStrategy(
        box_period=10,
        atr_period=7,
        max_box_atr_mult=6.0,
        buffer_atr_mult=0.1,
        expire_after_bars=3,
        atr_sl_multiplier=2.0,
        trailing_atr_multiplier=2.0,
    )
    res1 = BacktestEngine(cfg).run(df_brk, strat)
    assert len(res1.trades) >= 1
    assert "STOP_MARKET" in set(res1.orders["order_type"].astype(str))

    # Re-running the same instance resets state cleanly
    res2 = BacktestEngine(cfg).run(df_brk, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)

    # Scenario B: Completely flat narrow range -> pending STOP_MARKET orders expire untouched
    n_flat = 40
    times = pd.date_range("2025-07-01", periods=n_flat, freq="1h", tz="UTC")
    closes = [2000.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(n_flat)]
    opens = [closes[max(0, i - 1)] for i in range(n_flat)]
    df_flat = pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 0.5 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 0.5 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * n_flat,
        }
    )
    res_flat = BacktestEngine(cfg).run(df_flat, strat)
    assert len(res_flat.trades) == 0
    assert "EXPIRED" in set(res_flat.orders["status"].astype(str))


# =============================================================================
# 4. CLI Runner with Breakout Strategies
# =============================================================================


def test_cli_runner_supports_breakout_strategies(tmp_path: Path) -> None:
    df = _make_breakout_ohlc(100)
    csv_path = tmp_path / "breakout_sample.csv"
    out_dir = tmp_path / "cli_breakout_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "atr_volume_breakout",
            "--param",
            "lookback_period=12",
            "--param",
            "min_candle_atr=1.0",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
