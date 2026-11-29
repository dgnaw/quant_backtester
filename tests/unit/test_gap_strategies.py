"""Unit tests for Gap indicators, GapFadeStrategy, GapAndGoStrategy, and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.run_backtest import main as run_backtest_cli
from quant_backtester.strategies import (
    GapAndGoStrategy,
    GapFadeStrategy,
    StrategyMode,
    StrategyRegistry,
    gap_metrics,
)


def _make_gap_events_ohlc(n: int = 100) -> pd.DataFrame:
    """Create OHLC data containing clean unfilled fade gaps, huge ignored gaps, and breakaway Gap & Go events."""
    times = pd.date_range("2025-08-01", periods=n, freq="1h", tz="UTC")
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    p = 2000.0
    for i in range(n):
        prev_c = p
        v = 1000.0
        if i == 25:
            # Moderate unfilled Gap Up (~+4 USD vs ATR ~2.5) with rejection close < open -> Gap Fade SHORT
            o = prev_c + 4.5
            c = prev_c + 3.2
            h = o + 0.8
            l = c - 0.5  # still > prev_c -> unfilled!
        elif i in (26, 27, 28):
            # Price drifts down to fill the gap (hits prev_c)
            o = prev_c
            c = prev_c - 2.0
            h = max(o, c) + 0.4
            l = min(o, c) - 0.8
        elif i == 45:
            # Moderate unfilled Gap Down (~-4.5 USD) with rejection close > open -> Gap Fade LONG
            o = prev_c - 4.5
            c = prev_c - 3.0
            h = c + 0.5  # still < prev_c -> unfilled!
            l = o - 0.8
        elif i in (46, 47, 48):
            # Price rallies back up to fill the gap
            o = prev_c
            c = prev_c + 2.2
            h = max(o, c) + 0.8
            l = min(o, c) - 0.4
        elif i == 65:
            # Strong breakaway Gap Up with wide bullish body & 3x volume -> Gap & Go LONG
            o = prev_c + 5.0
            c = o + 6.0
            h = c + 0.6
            l = o - 0.4
            v = 3400.0
        elif i in (66, 67, 68, 69):
            # Continuation rally
            o = prev_c
            c = prev_c + 2.5
            h = max(o, c) + 0.8
            l = min(o, c) - 0.5
            v = 1500.0
        elif i == 70:
            # Sharp reversal below gap anchor -> Gap Invalidation exit
            o = prev_c
            c = prev_c - 18.0
            h = o + 0.5
            l = c - 0.5
            v = 2000.0
        else:
            o = prev_c
            c = prev_c + (0.4 if i % 2 == 0 else -0.4)
            h = max(o, c) + 1.0
            l = min(o, c) - 1.0

        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(v)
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
# 1. Gap Indicators (Hand-Calculated Verification)
# =============================================================================


def test_gap_metrics_hand_calculated() -> None:
    df = pd.DataFrame(
        {
            "open": [100.0, 102.0, 108.0, 100.0],
            "high": [103.0, 104.0, 110.0, 101.0],
            "low": [99.0, 101.0, 106.0, 97.0],
            "close": [102.0, 103.0, 107.0, 98.0],
        }
    )
    gm = gap_metrics(df, atr_period=2)
    assert pd.isna(gm["gap_atr"].iloc[1])
    # Bar 2: prev_close=103, open=108 -> gap_diff=+5, gap_pct=5/103*100, low=106>103 -> unfilled_gap_up=True, open=108>prev_high=104 -> full_gap_up=True
    assert gm["gap_diff"].iloc[2] == pytest.approx(5.0)
    assert gm["gap_pct"].iloc[2] == pytest.approx(100.0 * 5.0 / 103.0)
    assert bool(gm["unfilled_gap_up"].iloc[2]) is True
    assert bool(gm["full_gap_up"].iloc[2]) is True
    assert bool(gm["unfilled_gap_down"].iloc[2]) is False

    # Bar 3: prev_close=107, open=100, high=101<107 -> unfilled_gap_down=True, open=100<prev_low=106 -> full_gap_down=True
    assert gm["gap_diff"].iloc[3] == pytest.approx(-7.0)
    assert bool(gm["unfilled_gap_down"].iloc[3]) is True
    assert bool(gm["full_gap_down"].iloc[3]) is True


# =============================================================================
# 2. GapFadeStrategy Unit Tests
# =============================================================================


def test_gap_fade_validation_registry_and_dual_mode_equivalence() -> None:
    assert StrategyRegistry.has("gap_fade")
    with pytest.raises(ValueError, match="min_gap_atr"):
        GapFadeStrategy(min_gap_atr=3.0, max_gap_atr=2.0)

    df = _make_gap_events_ohlc(95)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))

    params = dict(
        atr_period=7,
        min_gap_atr=0.5,
        max_gap_atr=3.5,
        require_rejection_candle=True,
        atr_sl_multiplier=1.5,
    )
    res_vec = BacktestEngine(cfg).run(df, GapFadeStrategy(**params), run_mode=StrategyMode.VECTORIZED)
    res_evt = BacktestEngine(cfg).run(df, GapFadeStrategy(**params), run_mode=StrategyMode.EVENT_DRIVEN)

    assert len(res_vec.trades) >= 2
    assert set(res_vec.trades["direction"]) == {"SHORT", "LONG"}
    assert res_vec.final_balance == pytest.approx(res_evt.final_balance)
    pd.testing.assert_frame_equal(res_vec.trades, res_evt.trades)
    pd.testing.assert_frame_equal(res_vec.orders, res_evt.orders)
    pd.testing.assert_frame_equal(res_vec.equity, res_evt.equity)

    # Very tight max_gap_atr must ignore larger gaps
    strict = GapFadeStrategy(atr_period=7, min_gap_atr=0.1, max_gap_atr=0.5)
    assert len(BacktestEngine(cfg).run(df, strict).trades) == 0


# =============================================================================
# 3. GapAndGoStrategy Unit Tests
# =============================================================================


def test_gap_and_go_breakaway_invalidation_and_reset() -> None:
    assert StrategyRegistry.has("gap_and_go")
    df = _make_gap_events_ohlc(95)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.08, take_profit_pct=0.25))

    strat = GapAndGoStrategy(
        atr_period=7,
        min_gap_atr=0.8,
        min_body_ratio=0.5,
        volume_period=10,
        min_volume_ratio=1.5,
        atr_sl_multiplier=2.0,
        trailing_atr_multiplier=3.0,
        max_holding_bars=12,
    )
    res1 = BacktestEngine(cfg).run(df, strat)
    assert len(res1.trades) >= 1
    assert res1.trades.iloc[0]["direction"] == "LONG"

    res2 = BacktestEngine(cfg).run(df, strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)


# =============================================================================
# 4. CLI Runner with Gap Strategies
# =============================================================================


def test_cli_runner_supports_gap_strategies(tmp_path: Path) -> None:
    df = _make_gap_events_ohlc(95)
    csv_path = tmp_path / "gap_sample.csv"
    out_dir = tmp_path / "cli_gap_out"
    df.to_csv(csv_path, index=False)

    run_backtest_cli(
        [
            str(csv_path),
            "--strategy",
            "gap_fade",
            "--param",
            "atr_period=7",
            "--param",
            "min_gap_atr=0.5",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "trades_train.csv").exists()
    assert (out_dir / "trades_test.csv").exists()
