"""Unit tests for Trend Following indicators, EmaTrendStrategy, DonchianBreakoutStrategy, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, ReversePolicy, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    DonchianBreakoutStrategy,
    EmaTrendStrategy,
    StrategyMode,
    StrategyRegistry,
    adx,
    atr,
    donchian_channels,
    ema,
    frame_to_signals,
    sma,
    true_range,
)


def _make_wave_ohlc(n: int = 120) -> pd.DataFrame:
    """Create deterministic multi-swing trending OHLC data for trend & breakout testing."""
    times = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    price = 2000.0
    for i in range(n):
        # Clear multi-bar trends: 0..39 up, 40..79 down, 80..119 up
        if i < 40:
            price += 2.2
        elif i < 80:
            price -= 2.5
        else:
            price += 2.8
        closes.append(price)

    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.6 for c in closes],
            "high": [c + 1.8 for c in closes],
            "low": [c - 1.8 for c in closes],
            "close": closes,
            "volume": [1000.0 + i for i in range(n)],
        }
    )


# =============================================================================
# 1. Causal Technical Indicators (Hand-Calculated Verification)
# =============================================================================


def test_sma_and_ema_hand_calculated_and_validation() -> None:
    s = pd.Series([10.0, 20.0, 30.0, 40.0])
    sma_3 = sma(s, 3)
    assert pd.isna(sma_3.iloc[0]) and pd.isna(sma_3.iloc[1])
    assert sma_3.iloc[2] == pytest.approx(20.0)
    assert sma_3.iloc[3] == pytest.approx(30.0)

    # EMA span=3 -> alpha = 2 / (3 + 1) = 0.5
    # e0 = 10, e1 = 0.5*20 + 0.5*10 = 15, e2 = 0.5*30 + 0.5*15 = 22.5, e3 = 0.5*40 + 0.5*22.5 = 31.25
    ema_3 = ema(s, 3)
    assert pd.isna(ema_3.iloc[0]) and pd.isna(ema_3.iloc[1])
    assert ema_3.iloc[2] == pytest.approx(22.5)
    assert ema_3.iloc[3] == pytest.approx(31.25)

    with pytest.raises(ValueError):
        sma(s, 0)
    with pytest.raises(ValueError):
        ema(s, True)  # type: ignore[arg-type]


def test_true_range_atr_adx_and_donchian_causality() -> None:
    df = pd.DataFrame(
        {
            "high": [105.0, 112.0, 115.0, 120.0, 118.0],
            "low": [100.0, 108.0, 110.0, 114.0, 109.0],
            "close": [102.0, 110.0, 113.0, 119.0, 110.0],
        }
    )
    # Bar 0: high-low = 5
    # Bar 1: max(112-108=4, |112-102|=10, |108-102|=6) = 10
    # Bar 2: max(115-110=5, |115-110|=5, |110-110|=0) = 5
    tr = true_range(df)
    assert tr.iloc[0] == pytest.approx(5.0)
    assert tr.iloc[1] == pytest.approx(10.0)
    assert tr.iloc[2] == pytest.approx(5.0)

    atr_2 = atr(df, period=2)
    assert pd.isna(atr_2.iloc[0])
    # alpha=0.5: rma0=5, rma1=0.5*10 + 0.5*5 = 7.5, rma2=0.5*5 + 0.5*7.5 = 6.25
    assert atr_2.iloc[1] == pytest.approx(7.5)
    assert atr_2.iloc[2] == pytest.approx(6.25)

    # Donchian with shift=1 must NOT include current bar's high/low
    dc = donchian_channels(df, period=2, shift=1)
    assert pd.isna(dc["upper"].iloc[0]) and pd.isna(dc["upper"].iloc[1])
    # At index 2, prior 2 bars are indices [0, 1]: highs [105, 112] -> upper=112, lows [100, 108] -> lower=100
    assert dc["upper"].iloc[2] == pytest.approx(112.0)
    assert dc["lower"].iloc[2] == pytest.approx(100.0)
    assert dc["middle"].iloc[2] == pytest.approx(106.0)

    # ADX bounded in [0, 100] and higher on strong monotonic trend
    wave_df = _make_wave_ohlc(60)
    adx_df = adx(wave_df, period=5)
    valid_adx = adx_df["adx"].dropna()
    assert not valid_adx.empty
    assert ((valid_adx >= 0.0) & (valid_adx <= 100.0)).all()
    assert float(adx_df["adx"].iloc[35]) > 50.0


def test_adapter_preserves_string_directives_for_vectorized_mode() -> None:
    df = pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=2, freq="1h", tz="UTC"),
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "entry_signal": [1, 0],
            "exit_long_signal": [False, False],
            "exit_short_signal": [False, False],
            "stop_price": [102.5, np.nan],
            "order_type": ["STOP_MARKET", None],
            "time_in_force": ["GTC", ""],
        }
    )
    sigs = frame_to_signals(df, symbol="XAUUSD")
    assert sigs[0].metadata["directives"]["order_type"] == "STOP_MARKET"
    assert sigs[0].metadata["directives"]["time_in_force"] == "GTC"
    assert sigs[0].metadata["directives"]["stop_price"] == pytest.approx(102.5)
    assert "order_type" not in sigs[1].metadata["directives"]


# =============================================================================
# 2. EmaTrendStrategy Unit Tests
# =============================================================================


def test_ema_trend_parameter_validation_and_registry() -> None:
    assert StrategyRegistry.has("ema_trend")
    strat = StrategyRegistry.get("ema_trend", fast_period=10, slow_period=30, adx_threshold=20.0)
    assert isinstance(strat, EmaTrendStrategy)
    assert strat.warmup_period == 31

    with pytest.raises(ValueError, match="fast_period"):
        EmaTrendStrategy(fast_period=30, slow_period=30)
    with pytest.raises(ValueError, match="fast_period"):
        EmaTrendStrategy(fast_period=40, slow_period=25)


@pytest.mark.parametrize(
    "reverse_signals,reverse_policy",
    [
        (False, ReversePolicy.IGNORE),
        (True, ReversePolicy.REVERSE),
    ],
)
def test_ema_trend_vectorized_and_event_driven_exact_equivalence(
    reverse_signals: bool,
    reverse_policy: ReversePolicy,
) -> None:
    df = _make_wave_ohlc(160)
    cfg = EngineConfig(
        risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.20),
        reverse_policy=reverse_policy,
    )
    strat_vec = EmaTrendStrategy(
        fast_period=8,
        slow_period=21,
        adx_period=7,
        adx_threshold=15.0,
        atr_period=7,
        atr_sl_multiplier=2.5,
        reverse_signals=reverse_signals,
    )
    strat_evt = EmaTrendStrategy(
        fast_period=8,
        slow_period=21,
        adx_period=7,
        adx_threshold=15.0,
        atr_period=7,
        atr_sl_multiplier=2.5,
        reverse_signals=reverse_signals,
    )

    res_vec = BacktestEngine(cfg).run(df, strat_vec, run_mode=StrategyMode.VECTORIZED)
    res_evt = BacktestEngine(cfg).run(df, strat_evt, run_mode=StrategyMode.EVENT_DRIVEN)

    assert len(res_vec.trades) >= 1
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)


# =============================================================================
# 3. DonchianBreakoutStrategy Unit Tests
# =============================================================================


def test_donchian_breakout_lifecycle_chandelier_stop_and_reset() -> None:
    assert StrategyRegistry.has("donchian_breakout")
    with pytest.raises(ValueError, match="exit_period"):
        DonchianBreakoutStrategy(entry_period=10, exit_period=15)

    # Construct a breakout up followed by a sharp pullback triggering Chandelier exit
    times = pd.date_range("2025-05-01", periods=30, freq="1h", tz="UTC")
    closes = [2000.0] * 12 + [2005.0 + i * 4.0 for i in range(10)] + [2025.0] * 8
    # Sharp drop at bar 23 above 10-bar low (~2000) if exit_period=12, testing Chandelier stop
    closes[23] = 2028.0
    df = pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [500.0] * 30,
        }
    )

    strat = DonchianBreakoutStrategy(
        entry_period=8,
        exit_period=8,
        atr_period=5,
        atr_sl_multiplier=2.5,
        chandelier_multiplier=2.0,
    )
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.10, take_profit_pct=0.50))
    res1 = BacktestEngine(cfg).run(df, strat)
    assert len(res1.trades) >= 1

    # Re-running the same instance must reset internal highest_high/lowest_low cleanly
    res2 = BacktestEngine(cfg).run(df, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)


# =============================================================================
# 4. CLI Runner with Registered Trend Strategy
# =============================================================================


def test_cli_runner_supports_trend_strategy_and_params(tmp_path: Path) -> None:
    df = _make_wave_ohlc(90)
    csv_path = tmp_path / "trend_sample.csv"
    out_dir = tmp_path / "cli_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "ema_trend",
            "--param",
            "fast_period=6",
            "--param",
            "slow_period=18",
            "--param",
            "adx_threshold=10.0",
            "--reverse-policy",
            "REVERSE",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
    assert (out_dir / "equity_train.csv").exists()
    assert (out_dir / "equity_test.csv").exists()
