"""Integration tests for Momentum Trading strategies across Risk, Validation (Gate 04), and Parallel Runner."""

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
from quant_backtester.examples.run_momentum_trading_example import run_momentum_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import (
    MacdRocMomentumStrategy,
    StrategyMode,
    VolatilitySqueezeMomentumStrategy,
)
from quant_backtester.validation import (
    MarketRegimeConfig,
    ValidationConfig,
    ValidationStatus,
    analyze_market_regimes,
    run_walk_forward,
    verify_no_lookahead,
)


def _make_momentum_regime_ohlc(n: int = 180) -> pd.DataFrame:
    times = pd.date_range("2025-04-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    opens: list[float] = []
    p = 2000.0
    for i in range(n):
        prev_p = p
        block = i % 60
        if block < 20:
            p += 0.2 if i % 2 == 0 else -0.2
            o = prev_p
            h = max(o, p) + 3.0
            l = min(o, p) - 3.0
        elif block < 40:
            p += 5.0 if (i // 60) % 2 == 0 else -5.0
            o = prev_p
            h = max(o, p) + 2.0
            l = min(o, p) - 2.0
        else:
            p -= 1.5 if (i // 60) % 2 == 0 else -1.5
            o = prev_p
            h = max(o, p) + 2.0
            l = min(o, p) - 2.0
        opens.append(o)
        closes.append(p)
        highs.append(h)
        lows.append(l)

    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1200.0] * n,
        }
    )


def test_momentum_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_momentum_regime_ohlc(120)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.15))
    vcfg = ValidationConfig(random_seed=19, sample_step=25, max_lookahead_samples=3)

    macd_strat = MacdRocMomentumStrategy(
        fast_period=6,
        slow_period=14,
        signal_period=5,
        roc_period=6,
        roc_threshold=0.3,
        trend_ema_period=20,
        atr_period=7,
        atr_sl_multiplier=2.0,
    )
    rep_vec = verify_no_lookahead(df, macd_strat, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, macd_strat, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    sq_strat = VolatilitySqueezeMomentumStrategy(
        bb_period=10,
        atr_period=10,
        roc_period=5,
        roc_threshold=0.2,
        min_squeeze_bars=2,
        squeeze_lookback=6,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
    )
    rep_sq = verify_no_lookahead(df, sq_strat, cfg, vcfg)
    assert rep_sq.status == ValidationStatus.PASS, rep_sq.messages


def test_momentum_dynamic_atr_sl_integrates_with_risk_based_sizing() -> None:
    df = _make_momentum_regime_ohlc(120)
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
            take_profit_pct=0.20,
            include_fees_in_risk=False,
        ),
    )
    strat = MacdRocMomentumStrategy(
        fast_period=6,
        slow_period=14,
        signal_period=5,
        roc_period=5,
        roc_threshold=0.3,
        trend_ema_period=0,
        atr_period=7,
        atr_sl_multiplier=2.0,
    )
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    assert float(res.trades.iloc[0]["quantity"]) > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])


def test_momentum_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_momentum_regime_ohlc(180)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.20))

    wf = run_walk_forward(
        df,
        MacdRocMomentumStrategy,
        cfg,
        param_grid={
            "fast_period": [5, 7],
            "slow_period": [12, 16],
            "signal_period": [4],
            "roc_period": [5],
            "roc_threshold": [0.2],
            "trend_ema_period": [0],
        },
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df,
        MacdRocMomentumStrategy(
            fast_period=6,
            slow_period=14,
            signal_period=5,
            roc_period=5,
            roc_threshold=0.2,
            trend_ema_period=0,
        ),
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.vol_regime_stats.empty

    jobs = [
        BacktestJob(
            job_id="MOM-MACD",
            market_data=df,
            strategy_name="macd_momentum",
            strategy_params={
                "fast_period": 6,
                "slow_period": 14,
                "signal_period": 5,
                "roc_period": 5,
                "roc_threshold": 0.2,
                "trend_ema_period": 0,
            },
            config=cfg,
        ),
        BacktestJob(
            job_id="MOM-SQUEEZE",
            market_data=df,
            strategy_name="squeeze_momentum",
            strategy_params={
                "bb_period": 10,
                "atr_period": 10,
                "roc_period": 5,
                "min_squeeze_bars": 2,
                "squeeze_lookback": 6,
            },
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_momentum_workflow_example_executes_cleanly() -> None:
    out = run_momentum_example(max_bars=320)
    assert out["macd_lookahead"].status == ValidationStatus.PASS
    assert out["squeeze_lookahead"].status == ValidationStatus.PASS
    assert out["macd_result"].accounting_reconciliation.is_valid is True
    assert out["squeeze_result"].accounting_reconciliation.is_valid is True
