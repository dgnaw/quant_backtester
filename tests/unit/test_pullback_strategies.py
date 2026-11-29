"""Unit tests for Pullback indicators, EmaRsiPullbackStrategy, LimitEmaPullbackStrategy, and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig, SlippageConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    EmaRsiPullbackStrategy,
    LimitEmaPullbackStrategy,
    StrategyMode,
    StrategyRegistry,
    ema_ribbon_alignment,
    pullback_depth_ratio,
)


def _make_uptrend_with_pullbacks(n: int = 130) -> pd.DataFrame:
    """Create a clear macro uptrend punctuated by periodic 2-3 bar short-term dips."""
    times = pd.date_range("2025-07-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 2000.0
    for i in range(n):
        phase = i % 14
        if i >= 28 and phase in (8, 9, 10):
            # Sharp 3-bar pullback dip inside uptrend
            p -= 3.2
        else:
            p += 2.2
        closes.append(p)

    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 1.8 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 1.8 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0 + i for i in range(n)],
        }
    )


def _make_pure_runaway_uptrend(n: int = 60) -> pd.DataFrame:
    """Create a straight runaway uptrend without retracements so passive BUY LIMIT orders expire."""
    times = pd.date_range("2025-08-01", periods=n, freq="1h", tz="UTC")
    closes = [2000.0 + i * 4.0 for i in range(n)]
    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 0.5 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 0.1 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )


# =============================================================================
# 1. Pullback Indicators (Hand-Calculated Verification)
# =============================================================================


def test_pullback_depth_ratio_and_ema_ribbon_alignment() -> None:
    df = pd.DataFrame(
        {
            "high": [100.0, 110.0, 120.0, 115.0],
            "low": [90.0, 100.0, 110.0, 105.0],
            "close": [95.0, 108.0, 118.0, 105.0],
        }
    )
    pb = pullback_depth_ratio(df, swing_period=3, atr_period=2)
    assert pd.isna(pb["rolling_high"].iloc[1])
    # Index 3: window [1..3] high=120, low=100, close=105 -> retracement = (120-105)/(120-100) = 0.75
    assert pb["rolling_high"].iloc[3] == pytest.approx(120.0)
    assert pb["rolling_low"].iloc[3] == pytest.approx(100.0)
    assert pb["retracement_pct"].iloc[3] == pytest.approx(0.75)
    assert pb["drawback_from_high_atr"].iloc[3] == pytest.approx(15.0 / float(pb["atr"].iloc[3]))

    # 3-EMA ribbon alignment on monotonic uptrend
    up = pd.Series([100.0 + i * 2.0 for i in range(40)])
    rib = ema_ribbon_alignment(up, fast_period=5, slow_period=10, anchor_period=20)
    assert bool(rib["bull_aligned"].iloc[-1]) is True
    assert bool(rib["bear_aligned"].iloc[-1]) is False

    with pytest.raises(ValueError, match="fast_period < slow_period < anchor_period"):
        ema_ribbon_alignment(up, fast_period=10, slow_period=10, anchor_period=20)


# =============================================================================
# 2. EmaRsiPullbackStrategy Unit Tests
# =============================================================================


def test_ema_rsi_pullback_validation_registry_and_dual_mode_equivalence() -> None:
    assert StrategyRegistry.has("ema_rsi_pullback")
    with pytest.raises(ValueError, match="fast_period"):
        EmaRsiPullbackStrategy(fast_period=30, slow_period=20)
    with pytest.raises(ValueError, match="rsi_dip_level"):
        EmaRsiPullbackStrategy(rsi_dip_level=60.0, rsi_rally_level=50.0)

    df = _make_uptrend_with_pullbacks(130)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.15))

    params = dict(
        fast_period=10,
        slow_period=30,
        rsi_period=3,
        rsi_dip_level=35.0,
        rsi_rally_level=65.0,
        adx_period=7,
        adx_min_threshold=12.0,
        atr_period=7,
        atr_sl_multiplier=2.0,
    )
    res_vec = BacktestEngine(cfg).run(
        df, EmaRsiPullbackStrategy(**params), run_mode=StrategyMode.VECTORIZED
    )
    res_evt = BacktestEngine(cfg).run(
        df, EmaRsiPullbackStrategy(**params), run_mode=StrategyMode.EVENT_DRIVEN
    )

    assert len(res_vec.trades) >= 2
    assert (res_vec.trades["direction"] == "LONG").all()
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)


# =============================================================================
# 3. LimitEmaPullbackStrategy Unit Tests (Passive LIMIT Fill Zero-Slippage & Expiry)
# =============================================================================


def test_limit_ema_pullback_fills_with_zero_slippage_and_expires_in_runaway() -> None:
    assert StrategyRegistry.has("limit_ema_pullback")
    with pytest.raises(ValueError, match="min_pullback_atr"):
        LimitEmaPullbackStrategy(min_pullback_atr=3.0, max_pullback_atr=2.0)

    # Configure non-zero slippage to verify LIMIT orders still fill with zero entry slippage!
    cfg = EngineConfig(
        slippage=SlippageConfig(slippage_price=0.25),
        risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.15),
    )
    strat = LimitEmaPullbackStrategy(
        fast_period=8,
        slow_period=24,
        swing_period=12,
        adx_period=7,
        adx_min_threshold=10.0,
        atr_period=7,
        min_pullback_atr=0.0,
        max_pullback_atr=4.0,
        limit_offset_atr=0.2,
        expire_after_bars=3,
        atr_sl_multiplier=2.0,
        trailing_atr_multiplier=2.0,
    )

    # Scenario A: Uptrend with pullbacks -> passive BUY LIMIT fills with 0 entry slippage
    df_pb = _make_uptrend_with_pullbacks(120)
    res1 = BacktestEngine(cfg).run(df_pb, strat)
    assert len(res1.trades) >= 1
    assert "LIMIT" in set(res1.orders["order_type"].astype(str))
    assert float(res1.trades.iloc[0]["entry_slippage_cost"]) == pytest.approx(0.0)

    # Re-running the same instance must yield identical results after state reset
    res2 = BacktestEngine(cfg).run(df_pb, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)

    # Scenario B: Runaway uptrend without retracement -> passive LIMIT orders expire untouched
    df_run = _make_pure_runaway_uptrend(60)
    res_run = BacktestEngine(cfg).run(df_run, strat)
    assert len(res_run.trades) == 0
    assert "EXPIRED" in set(res_run.orders["status"].astype(str))


# =============================================================================
# 4. CLI Runner with Pullback Strategies
# =============================================================================


def test_cli_runner_supports_pullback_strategies(tmp_path: Path) -> None:
    df = _make_uptrend_with_pullbacks(110)
    csv_path = tmp_path / "pullback_sample.csv"
    out_dir = tmp_path / "cli_pullback_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "ema_rsi_pullback",
            "--param",
            "fast_period=10",
            "--param",
            "slow_period=30",
            "--param",
            "rsi_period=3",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
