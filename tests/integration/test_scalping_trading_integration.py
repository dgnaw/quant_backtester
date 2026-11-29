"""Integration tests for Scalping strategies across Risk, Friction Stress, Validation (Gate 04), and Parallel Runner."""

from __future__ import annotations

import pandas as pd

from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    RiskConfig,
    SizingMode,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.run_scalping_trading_example import run_scalping_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import (
    StrategyMode,
    VwapEmaScalperStrategy,
    WickRejectionScalperStrategy,
)
from quant_backtester.validation import (
    MarketRegimeConfig,
    ValidationConfig,
    ValidationStatus,
    analyze_market_regimes,
    run_friction_stress_test,
    run_walk_forward,
    verify_no_lookahead,
)


def _make_scalping_series(n: int = 180) -> pd.DataFrame:
    times = pd.date_range("2025-09-01", periods=n, freq="5min", tz="UTC")
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    p = 2000.0
    for i in range(n):
        prev_c = p
        block = i % 60
        up_phase = (i // 60) % 2 == 0
        if up_phase:
            if block % 6 == 3:
                o = prev_c
                c = prev_c + 1.8
                l = prev_c - 3.2
                h = c + 0.3
            else:
                o = prev_c
                c = prev_c + 1.1
                l = min(o, c) - 1.0
                h = max(o, c) + 0.5
        else:
            if block % 6 == 3:
                o = prev_c
                c = prev_c - 1.8
                h = prev_c + 3.2
                l = c - 0.3
            else:
                o = prev_c
                c = prev_c - 1.1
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


def test_scalping_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_scalping_series(120)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.04, take_profit_pct=0.06))
    vcfg = ValidationConfig(random_seed=41, sample_step=25, max_lookahead_samples=3)

    vwap_s = VwapEmaScalperStrategy(
        vwap_period=12, fast_period=5, slow_period=13, atr_period=7, min_atr_pct=0.0005
    )
    rep_vec = verify_no_lookahead(df, vwap_s, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, vwap_s, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    wick_s = WickRejectionScalperStrategy(
        vwap_period=12, atr_period=7, rsi_period=3, min_atr_pct=0.0002, execution_style="LIMIT"
    )
    rep_wk = verify_no_lookahead(df, wick_s, cfg, vcfg)
    assert rep_wk.status == ValidationStatus.PASS, rep_wk.messages


def test_scalping_dynamic_atr_sl_and_friction_stress_test() -> None:
    df = _make_scalping_series(120)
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
        spread=SpreadConfig(spread_points=10.0),
        fee=FeeConfig(fee_rate_per_side=0.0001),
        slippage=SlippageConfig(slippage_price=0.02),
        risk=RiskConfig(
            default_sizing_mode=SizingMode.RISK_BASED,
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.03,
            take_profit_pct=0.05,
            include_fees_in_risk=False,
        ),
    )
    strat = VwapEmaScalperStrategy(
        vwap_period=12, fast_period=5, slow_period=13, atr_period=7, min_atr_pct=0.0004
    )
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    assert float(res.trades.iloc[0]["quantity"]) > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])

    stress = run_friction_stress_test(df, strat, cfg, multipliers=(0.0, 1.0, 2.0))
    assert len(stress.scenarios_df) == 3


def test_scalping_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_scalping_series(180)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.04, take_profit_pct=0.06))

    wf = run_walk_forward(
        df,
        VwapEmaScalperStrategy,
        cfg,
        param_grid={
            "vwap_period": [10, 14],
            "fast_period": [4, 6],
            "slow_period": [12],
            "atr_period": [7],
            "min_atr_pct": [0.0004],
        },
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df, VwapEmaScalperStrategy(vwap_period=12, fast_period=5, slow_period=13, atr_period=7)
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.trend_regime_stats.empty

    jobs = [
        BacktestJob(
            job_id="SCALP-VWAP",
            market_data=df,
            strategy_name="vwap_ema_scalper",
            strategy_params={"vwap_period": 12, "fast_period": 5, "slow_period": 13, "atr_period": 7},
            config=cfg,
        ),
        BacktestJob(
            job_id="SCALP-WICK",
            market_data=df,
            strategy_name="wick_rejection_scalper",
            strategy_params={"vwap_period": 12, "atr_period": 7, "rsi_period": 3, "execution_style": "LIMIT"},
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_scalping_workflow_example_executes_cleanly() -> None:
    out = run_scalping_example(max_bars=320)
    assert out["vwap_lookahead"].status == ValidationStatus.PASS
    assert out["wick_lookahead"].status == ValidationStatus.PASS
    assert out["vwap_result"].accounting_reconciliation.is_valid is True
    assert out["wick_result"].accounting_reconciliation.is_valid is True
