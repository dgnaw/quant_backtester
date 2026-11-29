"""Integration tests for Trend Following strategies across Risk, Validation (Gate 04), and Parallel Runner."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    InstrumentConfig,
    ReversePolicy,
    RiskConfig,
    SizingMode,
)
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.run_trend_trading_example import run_trend_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import (
    DonchianBreakoutStrategy,
    EmaTrendStrategy,
    StrategyMode,
)
from quant_backtester.validation import (
    MarketRegimeConfig,
    ValidationConfig,
    ValidationStatus,
    analyze_market_regimes,
    run_walk_forward,
    verify_no_lookahead,
)


def _make_regime_ohlc(n: int = 180) -> pd.DataFrame:
    """Generate synthetic market data with distinct Bull, Sideways, and Bear regimes."""
    times = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 2000.0
    for i in range(n):
        if i < 60:
            # Strong Bull Trend
            p += 2.5 + (0.4 if i % 2 == 0 else -0.2)
        elif i < 110:
            # Sideways oscillation
            p += 1.2 if i % 2 == 0 else -1.2
        else:
            # Strong Bear Trend
            p -= 2.4 + (0.3 if i % 2 == 0 else -0.1)
        closes.append(p)

    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.8 for c in closes],
            "low": [c - 1.8 for c in closes],
            "close": closes,
            "volume": [1200.0] * n,
        }
    )


def test_trend_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_regime_ohlc(120)
    cfg = EngineConfig(
        risk=RiskConfig(stop_loss_pct=0.04, take_profit_pct=0.15),
        reverse_policy=ReversePolicy.REVERSE,
    )
    vcfg = ValidationConfig(random_seed=7, sample_step=25, max_lookahead_samples=3)

    ema_strat = EmaTrendStrategy(
        fast_period=6,
        slow_period=18,
        adx_period=7,
        adx_threshold=15.0,
        atr_period=7,
        atr_sl_multiplier=2.0,
        reverse_signals=True,
    )
    rep_vec = verify_no_lookahead(df, ema_strat, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, ema_strat, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    donchian_strat = DonchianBreakoutStrategy(
        entry_period=12,
        exit_period=6,
        atr_period=7,
        atr_sl_multiplier=2.0,
        chandelier_multiplier=2.5,
    )
    rep_don = verify_no_lookahead(df, donchian_strat, cfg, vcfg)
    assert rep_don.status == ValidationStatus.PASS, rep_don.messages


def test_dynamic_atr_stop_loss_integrates_with_risk_based_position_sizing() -> None:
    df = _make_regime_ohlc(120)
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=20_000.0, leverage=100.0),
        instrument=InstrumentConfig(
            symbol="XAUUSD",
            lot_size=0.01,
            contract_size=100.0,
            min_lot=0.01,
            max_lot=50.0,
            lot_step=0.01,
        ),
        risk=RiskConfig(
            default_sizing_mode=SizingMode.RISK_BASED,
            risk_per_trade_pct=0.01,  # $200 risk budget on $20,000
            stop_loss_pct=0.05,
            take_profit_pct=0.25,
            include_fees_in_risk=False,
        ),
    )
    strat = EmaTrendStrategy(
        fast_period=6,
        slow_period=16,
        adx_threshold=0.0,
        atr_period=7,
        atr_sl_multiplier=2.0,
    )
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    # Risk-based sizing with tight ~2*ATR (~7.5 USD) stop on $20k @ 1% ($200 risk) must size > default 0.01 lot
    first_qty = float(res.trades.iloc[0]["quantity"])
    assert first_qty > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])


def test_trend_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_regime_ohlc(180)
    cfg = EngineConfig(
        risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.20),
        reverse_policy=ReversePolicy.REVERSE,
    )

    wf = run_walk_forward(
        df,
        EmaTrendStrategy,
        cfg,
        param_grid={"fast_period": [5, 8], "slow_period": [15, 22], "adx_threshold": [0.0, 15.0]},
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df, EmaTrendStrategy(fast_period=6, slow_period=18, adx_threshold=15.0, reverse_signals=True)
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.trend_regime_stats.empty

    # Parallel runner parity across both new Trend strategies
    jobs = [
        BacktestJob(
            job_id="TREND-EMA",
            market_data=df,
            strategy_name="ema_trend",
            strategy_params={"fast_period": 6, "slow_period": 18, "reverse_signals": True},
            config=cfg,
        ),
        BacktestJob(
            job_id="TREND-DONCHIAN",
            market_data=df,
            strategy_name="donchian_breakout",
            strategy_params={"entry_period": 12, "exit_period": 6},
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_trend_workflow_example_executes_cleanly() -> None:
    out = run_trend_example(max_bars=320)
    assert out["ema_lookahead"].status == ValidationStatus.PASS
    assert out["donchian_lookahead"].status == ValidationStatus.PASS
    assert out["ema_result"].accounting_reconciliation.is_valid is True
    assert out["donchian_result"].accounting_reconciliation.is_valid is True
