"""Integration tests for Pullback Trading strategies across Risk, Validation (Gate 04), and Parallel Runner."""

from __future__ import annotations

import pandas as pd

from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    InstrumentConfig,
    RiskConfig,
    SizingMode,
)
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.run_pullback_trading_example import run_pullback_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import (
    EmaRsiPullbackStrategy,
    LimitEmaPullbackStrategy,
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


def _make_pullback_regime_ohlc(n: int = 180) -> pd.DataFrame:
    times = pd.date_range("2025-07-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 2000.0
    for i in range(n):
        phase = i % 14
        if i < 100:
            # Uptrend with short pullbacks
            if i >= 24 and phase in (8, 9, 10):
                p -= 3.0
            else:
                p += 2.2
        else:
            # Downtrend with short rallies
            if phase in (8, 9, 10):
                p += 3.0
            else:
                p -= 2.2
        closes.append(p)

    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 1.8 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 1.8 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )


def test_pullback_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_pullback_regime_ohlc(130)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.15))
    vcfg = ValidationConfig(random_seed=31, sample_step=25, max_lookahead_samples=3)

    ema_rsi = EmaRsiPullbackStrategy(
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
    rep_vec = verify_no_lookahead(df, ema_rsi, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, ema_rsi, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    limit_pb = LimitEmaPullbackStrategy(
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
    )
    rep_lim = verify_no_lookahead(df, limit_pb, cfg, vcfg)
    assert rep_lim.status == ValidationStatus.PASS, rep_lim.messages


def test_pullback_dynamic_atr_sl_integrates_with_risk_based_sizing() -> None:
    df = _make_pullback_regime_ohlc(130)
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
            take_profit_pct=0.15,
            include_fees_in_risk=False,
        ),
    )
    strat = EmaRsiPullbackStrategy(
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
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    assert float(res.trades.iloc[0]["quantity"]) > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])


def test_pullback_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_pullback_regime_ohlc(180)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.15))

    wf = run_walk_forward(
        df,
        EmaRsiPullbackStrategy,
        cfg,
        param_grid={
            "fast_period": [8, 10],
            "slow_period": [24, 30],
            "rsi_period": [3],
            "rsi_dip_level": [35.0],
            "rsi_rally_level": [65.0],
            "adx_period": [7],
            "adx_min_threshold": [10.0],
        },
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df,
        EmaRsiPullbackStrategy(
            fast_period=10,
            slow_period=30,
            rsi_period=3,
            rsi_dip_level=35.0,
            rsi_rally_level=65.0,
            adx_period=7,
            adx_min_threshold=10.0,
        ),
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.trend_regime_stats.empty

    jobs = [
        BacktestJob(
            job_id="PB-EMA-RSI",
            market_data=df,
            strategy_name="ema_rsi_pullback",
            strategy_params={
                "fast_period": 10,
                "slow_period": 30,
                "rsi_period": 3,
                "rsi_dip_level": 35.0,
                "rsi_rally_level": 65.0,
                "adx_period": 7,
                "adx_min_threshold": 10.0,
            },
            config=cfg,
        ),
        BacktestJob(
            job_id="PB-LIMIT-EMA",
            market_data=df,
            strategy_name="limit_ema_pullback",
            strategy_params={
                "fast_period": 8,
                "slow_period": 24,
                "swing_period": 12,
                "adx_period": 7,
                "adx_min_threshold": 10.0,
                "atr_period": 7,
            },
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_pullback_workflow_example_executes_cleanly() -> None:
    out = run_pullback_example(max_bars=320)
    assert out["ema_rsi_lookahead"].status == ValidationStatus.PASS
    assert out["limit_pb_lookahead"].status == ValidationStatus.PASS
    assert out["ema_rsi_result"].accounting_reconciliation.is_valid is True
    assert out["limit_pb_result"].accounting_reconciliation.is_valid is True
