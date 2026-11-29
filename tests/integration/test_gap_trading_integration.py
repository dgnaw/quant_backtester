"""Integration tests for Gap Trading strategies across Risk, Validation (Gate 04), and Parallel Runner."""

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
from quant_backtester.examples.run_gap_trading_example import run_gap_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import GapAndGoStrategy, GapFadeStrategy, StrategyMode
from quant_backtester.validation import (
    MarketRegimeConfig,
    ValidationConfig,
    ValidationStatus,
    analyze_market_regimes,
    run_walk_forward,
    verify_no_lookahead,
)


def _make_gap_series(n: int = 180) -> pd.DataFrame:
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
        mod = i % 36
        if i >= 18 and mod == 10:
            # Moderate unfilled Gap Up fade setup
            o = prev_c + 4.0
            c = prev_c + 2.8
            h = o + 0.7
            l = c - 0.4
        elif i >= 18 and mod in (11, 12):
            o = prev_c
            c = prev_c - 1.8
            h = max(o, c) + 0.5
            l = min(o, c) - 0.6
        elif i >= 18 and mod == 22:
            # Breakaway Gap Up & Go setup
            o = prev_c + 4.5
            c = o + 5.0
            h = c + 0.5
            l = o - 0.4
            v = 3000.0
        elif i >= 18 and mod in (23, 24, 25):
            o = prev_c
            c = prev_c + 1.8
            h = max(o, c) + 0.6
            l = min(o, c) - 0.5
            v = 1400.0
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


def test_gap_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_gap_series(120)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))
    vcfg = ValidationConfig(random_seed=37, sample_step=25, max_lookahead_samples=3)

    fade = GapFadeStrategy(atr_period=7, min_gap_atr=0.5, max_gap_atr=3.5)
    rep_vec = verify_no_lookahead(df, fade, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, fade, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    go = GapAndGoStrategy(
        atr_period=7, min_gap_atr=0.8, min_body_ratio=0.4, volume_period=10, min_volume_ratio=1.2
    )
    rep_go = verify_no_lookahead(df, go, cfg, vcfg)
    assert rep_go.status == ValidationStatus.PASS, rep_go.messages


def test_gap_dynamic_atr_sl_integrates_with_risk_based_sizing() -> None:
    df = _make_gap_series(120)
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
    strat = GapFadeStrategy(atr_period=7, min_gap_atr=0.5, max_gap_atr=3.5, atr_sl_multiplier=1.5)
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    assert float(res.trades.iloc[0]["quantity"]) > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])


def test_gap_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_gap_series(180)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))

    wf = run_walk_forward(
        df,
        GapFadeStrategy,
        cfg,
        param_grid={
            "atr_period": [7],
            "min_gap_atr": [0.4, 0.7],
            "max_gap_atr": [3.5],
        },
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df, GapFadeStrategy(atr_period=7, min_gap_atr=0.5, max_gap_atr=3.5)
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.trend_regime_stats.empty

    jobs = [
        BacktestJob(
            job_id="GAP-FADE",
            market_data=df,
            strategy_name="gap_fade",
            strategy_params={"atr_period": 7, "min_gap_atr": 0.5, "max_gap_atr": 3.5},
            config=cfg,
        ),
        BacktestJob(
            job_id="GAP-AND-GO",
            market_data=df,
            strategy_name="gap_and_go",
            strategy_params={
                "atr_period": 7,
                "min_gap_atr": 0.8,
                "volume_period": 10,
                "min_volume_ratio": 1.2,
            },
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_gap_workflow_example_executes_cleanly() -> None:
    out = run_gap_example(max_bars=320)
    assert out["gap_fade_lookahead"].status == ValidationStatus.PASS
    assert out["gap_and_go_lookahead"].status == ValidationStatus.PASS
    assert out["gap_fade_result"].accounting_reconciliation.is_valid is True
    assert out["gap_and_go_result"].accounting_reconciliation.is_valid is True
