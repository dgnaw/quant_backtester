"""Unit tests for Scalping indicators, VwapEmaScalperStrategy, WickRejectionScalperStrategy, and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig, SlippageConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    StrategyMode,
    StrategyRegistry,
    VwapEmaScalperStrategy,
    WickRejectionScalperStrategy,
    candle_microstructure,
    rolling_vwap_bands,
)


def _make_scalping_microflow_ohlc(n: int = 110) -> pd.DataFrame:
    """Create intraday micro-trends with pullbacks to fast EMA and strong CLV closes."""
    times = pd.date_range("2025-09-01", periods=n, freq="5min", tz="UTC")
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    p = 2000.0
    for i in range(n):
        prev_c = p
        if i < 55:
            # Bullish micro-flow with shallow dip touches and strong near-high closes
            if i % 6 == 3:
                o = prev_c
                c = prev_c + 1.8
                l = prev_c - 3.2  # dips down to fast EMA then rallies strongly
                h = c + 0.3
            else:
                o = prev_c
                c = prev_c + 1.2
                l = min(o, c) - 1.0
                h = max(o, c) + 0.5
        else:
            # Bearish micro-flow with shallow bounce touches and weak near-low closes
            if i % 6 == 3:
                o = prev_c
                c = prev_c - 1.8
                h = prev_c + 3.2
                l = c - 0.3
            else:
                o = prev_c
                c = prev_c - 1.2
                h = max(o, c) + 1.0
                l = min(o, c) - 0.5
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(1000.0 + (i % 5) * 150.0)
        p = c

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


def _make_pinbar_scalp_ohlc(n: int = 70) -> pd.DataFrame:
    """Create market data with clear oversold bull pinbars followed by wick retest bars."""
    times = pd.date_range("2025-09-02", periods=n, freq="5min", tz="UTC")
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    p = 2000.0
    for i in range(n):
        prev_c = p
        if i in (24, 25, 26):
            # 3-bar selloff to drive RSI(3) oversold and push below lower VWAP band
            o = prev_c
            c = prev_c - 3.5
            h = o + 0.4
            l = c - 0.6
        elif i == 27:
            # Huge bullish pinbar sweeping liquidity downward and closing near high
            o = prev_c - 0.5
            c = prev_c - 0.2
            h = prev_c + 0.3
            l = prev_c - 7.5  # lower_wick ~7.0 / range 7.8 >= 0.55, CLV ~0.93 >= 0.65
        elif i == 28:
            # Next bar dips slightly to trigger passive BUY LIMIT, then stays flat for Time Stop
            o = prev_c
            l = prev_c - 2.2
            h = prev_c + 0.8
            c = prev_c + 0.2
        elif i in (29, 30, 31, 32):
            # Sideways drift so max_holding_bars=3 Time Stop fires cleanly
            o = prev_c
            c = prev_c + 0.1
            h = c + 0.6
            l = o - 0.5
        else:
            o = prev_c
            c = prev_c + (0.3 if i % 2 == 0 else -0.3)
            h = max(o, c) + 1.0
            l = min(o, c) - 1.0

        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(1000.0)
        p = c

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
# 1. Scalping Indicators (Hand-Calculated Verification)
# =============================================================================


def test_rolling_vwap_bands_and_candle_microstructure() -> None:
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [103.0, 100.0, 101.0],
            "low": [97.0, 100.0, 90.0],
            "close": [100.0, 100.0, 100.5],
            "volume": [100.0, 300.0, 100.0],
        }
    )
    # Typical prices: [100, 100, 97.1666667]
    vb = rolling_vwap_bands(df, period=2, std_multiplier=1.5, atr_period=2)
    assert pd.isna(vb["vwap"].iloc[0])
    assert vb["vwap"].iloc[1] == pytest.approx(100.0)
    tp2 = (101.0 + 90.0 + 100.5) / 3.0
    exp_vwap2 = (100.0 * 300.0 + tp2 * 100.0) / 400.0
    assert vb["vwap"].iloc[2] == pytest.approx(exp_vwap2)

    # Without volume column, smoothly falls back to SMA(typical_price)
    vb_novol = rolling_vwap_bands(df.drop(columns=["volume"]), period=2, std_multiplier=1.5, atr_period=2)
    assert vb_novol["vwap"].iloc[2] == pytest.approx(0.5 * (100.0 + tp2))

    micro = candle_microstructure(df, atr_period=2)
    # Bar 1 is a flat Doji (high == low) -> CLV == 0.5 without division by zero
    assert micro["clv"].iloc[1] == pytest.approx(0.5)
    # Bar 2: open=100, close=100.5, low=90, high=101 -> range=11, lower_wick=10 (>= 0.55*11), CLV=10.5/11 >= 0.65
    assert bool(micro["bull_pinbar"].iloc[2]) is True
    assert bool(micro["bear_pinbar"].iloc[2]) is False


# =============================================================================
# 2. VwapEmaScalperStrategy Unit Tests
# =============================================================================


def test_vwap_ema_scalper_dual_mode_equivalence_and_friction_guard() -> None:
    assert StrategyRegistry.has("vwap_ema_scalper")
    with pytest.raises(ValueError, match="fast_period"):
        VwapEmaScalperStrategy(fast_period=15, slow_period=10)

    df = _make_scalping_microflow_ohlc(110)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.04, take_profit_pct=0.06))

    params = dict(
        vwap_period=12,
        fast_period=5,
        slow_period=13,
        atr_period=7,
        min_atr_pct=0.0005,
        min_clv=0.65,
        sl_atr_mult=1.0,
        tp_atr_mult=1.5,
    )
    res_vec = BacktestEngine(cfg).run(
        df, VwapEmaScalperStrategy(**params), run_mode=StrategyMode.VECTORIZED
    )
    res_evt = BacktestEngine(cfg).run(
        df, VwapEmaScalperStrategy(**params), run_mode=StrategyMode.EVENT_DRIVEN
    )

    assert len(res_vec.trades) >= 2
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)

    # Very high min_atr_pct Friction Guard must block all scalps when volatility is too narrow
    strict = VwapEmaScalperStrategy(**{**params, "min_atr_pct": 0.10})
    assert len(BacktestEngine(cfg).run(df, strict).trades) == 0


# =============================================================================
# 3. WickRejectionScalperStrategy Unit Tests (LIMIT Zero-Slippage & Strict Time Stop)
# =============================================================================


def test_wick_rejection_scalper_limit_zero_slippage_and_time_stop() -> None:
    assert StrategyRegistry.has("wick_rejection_scalper")
    with pytest.raises(ValueError, match="rsi_oversold"):
        WickRejectionScalperStrategy(rsi_oversold=70.0, rsi_overbought=60.0)

    df = _make_pinbar_scalp_ohlc(60)
    cfg = EngineConfig(
        slippage=SlippageConfig(slippage_price=0.20),
        risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.08),
    )
    strat = WickRejectionScalperStrategy(
        vwap_period=12,
        vwap_std_mult=1.2,
        rsi_period=3,
        rsi_oversold=35.0,
        rsi_overbought=65.0,
        atr_period=7,
        min_atr_pct=0.0002,
        execution_style="LIMIT",
        limit_pullback_atr=0.25,
        sl_wick_buffer_atr=0.5,
        tp_atr_mult=3.0,  # wide TP so Time Stop triggers first
        max_holding_bars=3,
    )

    res1 = BacktestEngine(cfg).run(df, strat)
    assert len(res1.trades) >= 1
    assert "LIMIT" in set(res1.orders["order_type"].astype(str))
    assert float(res1.trades.iloc[0]["entry_slippage_cost"]) == pytest.approx(0.0)
    assert int(res1.trades.iloc[0]["holding_bars"]) <= 4

    res2 = BacktestEngine(cfg).run(df, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)


# =============================================================================
# 4. CLI Runner with Scalping Strategies
# =============================================================================


def test_cli_runner_supports_scalping_strategies(tmp_path: Path) -> None:
    df = _make_scalping_microflow_ohlc(100)
    csv_path = tmp_path / "scalp_sample.csv"
    out_dir = tmp_path / "cli_scalp_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "vwap_ema_scalper",
            "--param",
            "vwap_period=12",
            "--param",
            "fast_period=5",
            "--param",
            "slow_period=13",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
