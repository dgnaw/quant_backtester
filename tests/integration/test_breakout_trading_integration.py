"""Integration tests for Breakout Trading strategies across Risk, Validation (Gate 04), and Parallel Runner."""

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
from quant_backtester.examples.run_breakout_trading_example import run_breakout_example
from quant_backtester.runtime import BacktestJob, ParallelBacktestRunner
from quant_backtester.strategies import (
    AtrVolumeBreakoutStrategy,
    PendingStopBreakoutStrategy,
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


def _make_breakout_regime_ohlc(n: int = 180) -> pd.DataFrame:
    times = pd.date_range("2025-06-01", periods=n, freq="1h", tz="UTC")
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []

    p = 2000.0
    for i in range(n):
        prev_p = p
        block = i % 60
        direction = 1.0 if (i // 60) % 2 == 0 else -1.0
        if block < 20:
            p = prev_p + (0.5 if i % 2 == 0 else -0.5)
            v = 1000.0
            pad = 1.0
        elif block == 20:
            p = prev_p + direction * 11.0
            v = 3200.0
            pad = 1.5
        elif block < 42:
            p = prev_p + direction * 2.0
            v = 1400.0
            pad = 1.2
        else:
            p = prev_p - direction * 0.8
            v = 1000.0
            pad = 1.0

        opens.append(prev_p)
        closes.append(p)
        highs.append(max(prev_p, p) + pad)
        lows.append(min(prev_p, p) - pad)
        vols.append(v)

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


def test_breakout_strategies_pass_anti_lookahead_in_all_modes() -> None:
    df = _make_breakout_regime_ohlc(120)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.20))
    vcfg = ValidationConfig(random_seed=23, sample_step=25, max_lookahead_samples=3)

    atr_vol = AtrVolumeBreakoutStrategy(
        lookback_period=12,
        atr_period=7,
        buffer_atr_mult=0.2,
        min_candle_atr=1.1,
        volume_period=10,
        min_volume_ratio=1.2,
        atr_sl_multiplier=2.0,
    )
    rep_vec = verify_no_lookahead(df, atr_vol, cfg, vcfg, run_mode=StrategyMode.VECTORIZED)
    rep_evt = verify_no_lookahead(df, atr_vol, cfg, vcfg, run_mode=StrategyMode.EVENT_DRIVEN)
    assert rep_vec.status == ValidationStatus.PASS, rep_vec.messages
    assert rep_evt.status == ValidationStatus.PASS, rep_evt.messages

    pend_stop = PendingStopBreakoutStrategy(
        box_period=10,
        atr_period=7,
        max_box_atr_mult=6.0,
        buffer_atr_mult=0.1,
        expire_after_bars=3,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
    )
    rep_pend = verify_no_lookahead(df, pend_stop, cfg, vcfg)
    assert rep_pend.status == ValidationStatus.PASS, rep_pend.messages


def test_breakout_dynamic_atr_sl_integrates_with_risk_based_sizing() -> None:
    df = _make_breakout_regime_ohlc(120)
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
    strat = AtrVolumeBreakoutStrategy(
        lookback_period=12,
        atr_period=7,
        buffer_atr_mult=0.2,
        min_candle_atr=1.0,
        volume_period=10,
        min_volume_ratio=1.1,
        atr_sl_multiplier=2.0,
    )
    res = BacktestEngine(cfg).run(df, strat)

    assert len(res.trades) >= 1
    assert res.accounting_reconciliation.is_valid is True
    assert float(res.trades.iloc[0]["quantity"]) > 0.01
    assert pd.notna(res.trades.iloc[0]["r_multiple"])


def test_breakout_walk_forward_regime_breakdown_and_parallel_parity() -> None:
    df = _make_breakout_regime_ohlc(180)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.20))

    wf = run_walk_forward(
        df,
        AtrVolumeBreakoutStrategy,
        cfg,
        param_grid={
            "lookback_period": [10, 14],
            "atr_period": [7],
            "min_candle_atr": [0.9, 1.2],
            "volume_period": [10],
            "min_volume_ratio": [1.0],
        },
        folds=2,
        train_bars=60,
        test_bars=60,
    )
    assert wf.status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert len(wf.folds) == 2

    base_res = BacktestEngine(cfg).run(
        df,
        AtrVolumeBreakoutStrategy(
            lookback_period=12, atr_period=7, min_candle_atr=1.0, volume_period=10, min_volume_ratio=1.1
        ),
    )
    reg_report = analyze_market_regimes(
        df, base_res, MarketRegimeConfig(trend_window=15, vol_window=15)
    )
    assert reg_report.status == ValidationStatus.PASS
    assert not reg_report.trend_regime_stats.empty

    jobs = [
        BacktestJob(
            job_id="BRK-ATR-VOL",
            market_data=df,
            strategy_name="atr_volume_breakout",
            strategy_params={
                "lookback_period": 12,
                "atr_period": 7,
                "min_candle_atr": 1.0,
                "volume_period": 10,
                "min_volume_ratio": 1.1,
            },
            config=cfg,
        ),
        BacktestJob(
            job_id="BRK-PENDING-STOP",
            market_data=df,
            strategy_name="pending_stop_breakout",
            strategy_params={
                "box_period": 10,
                "atr_period": 7,
                "max_box_atr_mult": 6.0,
                "expire_after_bars": 3,
            },
            config=cfg,
        ),
    ]
    runner = ParallelBacktestRunner(max_workers=2, backend="thread")
    seq = runner.run_sequential(jobs)
    par = runner.run(jobs)
    assert [r.result_fingerprint for r in par] == [r.result_fingerprint for r in seq]


def test_breakout_workflow_example_executes_cleanly() -> None:
    out = run_breakout_example(max_bars=320)
    assert out["atr_vol_lookahead"].status == ValidationStatus.PASS
    assert out["pending_stop_lookahead"].status == ValidationStatus.PASS
    assert out["atr_vol_result"].accounting_reconciliation.is_valid is True
    assert out["pending_stop_result"].accounting_reconciliation.is_valid is True
