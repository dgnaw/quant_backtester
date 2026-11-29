"""Integration tests for Range Trading strategies across Risk, Validation (Gate 04), and Parallel Runner."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    InstrumentConfig,
    RiskConfig,
    SizingMode,
)
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.run_range_trading_example import run_range_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import (
    RsiBollingerRangeStrategy,
    StrategyMode,
    SupportResistanceBoxStrategy,
)
from quant_backtester.validation import (
    MarketRegimeConfig,
    ValidationConfig,
    ValidationStatus,
    analyze_market_regimes,
    run_walk_forward,
    verify_no_lookahead,
)


def _make_sideways_ohlc(n: int = 180) -> pd.DataFrame:
    times = pd.date_range("2025-02-01", periods=n, freq="1h", tz="UTC")
    closes = [
        2000.0 + 20.0 * math.sin(2.0 * math.pi * i / 18.0) + (0.6 if i % 2 == 0 else -0.6)
        for i in range(n)
    ]
    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 2.5 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 2.5 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )


def test_range_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_sideways_ohlc(120)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.12))
    vcfg = ValidationConfig(random_seed=11, sample_step=25, max_lookahead_samples=3)

    rsi_bb = RsiBollingerRangeStrategy(
        window=14,
        std_multiplier=1.5,
        rsi_period=7,
        rsi_oversold=38.0,
        rsi_overbought=62.0,
        adx_period=7,
        adx_max_threshold=45.0,
        atr_period=7,
        atr_sl_multiplier=1.5,
    )
    rep_vec = verify_no_lookahead(df, rsi_bb, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, rsi_bb, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    sr_box = SupportResistanceBoxStrategy(
        lookback_period=16,
        touch_zone_pct=0.25,
        stoch_k_period=10,
        stoch_oversold=30.0,
        stoch_overbought=70.0,
        adx_period=7,
        adx_max_threshold=45.0,
        atr_period=7,
        atr_sl_multiplier=1.0,
    )
    rep_box = verify_no_lookahead(df, sr_box, cfg, vcfg)
    assert rep_box.status == ValidationStatus.PASS, rep_box.messages


def test_range_dynamic_atr_sl_integrates_with_risk_based_sizing() -> None:
    df = _make_sideways_ohlc(140)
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
            risk_per_trade_pct=0.01,
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
            include_fees_in_risk=False,
        ),
    )
    strat = RsiBollingerRangeStrategy(
        window=14,
        std_multiplier=1.4,
        rsi_period=7,
        rsi_oversold=38.0,
        rsi_overbought=62.0,
        adx_period=7,
        adx_max_threshold=45.0,
        atr_period=7,
        atr_sl_multiplier=1.5,
    )
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    assert float(res.trades.iloc[0]["quantity"]) > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])


def test_range_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_sideways_ohlc(180)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.12))

    wf = run_walk_forward(
        df,
        RsiBollingerRangeStrategy,
        cfg,
        param_grid={
            "window": [12, 16],
            "std_multiplier": [1.4, 1.8],
            "adx_max_threshold": [45.0],
            "rsi_period": [7],
            "rsi_oversold": [38.0],
            "rsi_overbought": [62.0],
        },
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df,
        RsiBollingerRangeStrategy(
            window=14,
            std_multiplier=1.4,
            rsi_period=7,
            rsi_oversold=38.0,
            rsi_overbought=62.0,
            adx_period=7,
            adx_max_threshold=45.0,
        ),
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.trend_regime_stats.empty

    jobs = [
        BacktestJob(
            job_id="RANGE-RSI-BB",
            market_data=df,
            strategy_name="rsi_bollinger_range",
            strategy_params={
                "window": 14,
                "std_multiplier": 1.4,
                "rsi_period": 7,
                "rsi_oversold": 38.0,
                "rsi_overbought": 62.0,
                "adx_period": 7,
                "adx_max_threshold": 45.0,
            },
            config=cfg,
        ),
        BacktestJob(
            job_id="RANGE-SR-BOX",
            market_data=df,
            strategy_name="sr_box_range",
            strategy_params={
                "lookback_period": 16,
                "touch_zone_pct": 0.25,
                "stoch_k_period": 10,
                "adx_period": 7,
                "adx_max_threshold": 45.0,
            },
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_range_workflow_example_executes_cleanly() -> None:
    out = run_range_example(max_bars=320)
    assert out["rsi_bb_lookahead"].status == ValidationStatus.PASS
    assert out["sr_box_lookahead"].status == ValidationStatus.PASS
    assert out["rsi_bb_result"].accounting_reconciliation.is_valid is True
    assert out["sr_box_result"].accounting_reconciliation.is_valid is True
