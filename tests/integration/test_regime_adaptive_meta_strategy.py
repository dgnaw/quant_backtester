"""Integration tests for RegimeAdaptiveStrategy (Anti-Lookahead, Transition Policies, Walk-Forward OOS)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.run_regime_adaptive_example import run_regime_adaptive_example
from quant_backtester.regime import (
    CandidateStrategySpec,
    MarketRegime,
    RegimeAdaptiveStrategy,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyEntry,
    RegimePolicyMap,
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    TransitionPolicy,
    run_regime_adaptive_walk_forward,
)
from quant_backtester.validation import ValidationConfig, ValidationStatus, verify_no_lookahead


def _make_switching_market(n: int = 220) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 2000.0
    for i in range(n):
        if i < 75:
            p += 2.8 + (0.3 if i % 2 == 0 else -0.1)
        elif i < 145:
            p = 2210.0 + 18.0 * math.sin(2.0 * math.pi * (i - 75) / 14.0)
        else:
            p -= 2.8 + (0.3 if i % 2 == 0 else -0.1)
        closes.append(p)

    opens = [closes[max(0, i - 1)] for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 2.0 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 2.0 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )


def _build_explicit_policy() -> RegimePolicyMap:
    cands = [
        CandidateStrategySpec("trend_ema", "ema_trend", {"fast_period": 6, "slow_period": 16, "adx_threshold": 12.0}, "TREND"),
        CandidateStrategySpec(
            "range_rsi_bb",
            "rsi_bollinger_range",
            {"window": 12, "std_multiplier": 1.4, "rsi_period": 6, "rsi_oversold": 38.0, "rsi_overbought": 62.0, "adx_period": 7, "adx_max_threshold": 45.0},
            "RANGE",
        ),
    ]
    det_cfg = RegimeDetectorConfig(
        trend_window=14,
        vol_window=14,
        adx_period=7,
        min_vol_history=5,
        min_confirm_bars=2,
        granularity=RegimeGranularity.TREND_ONLY,
    )
    return RegimePolicyMap(
        policy_by_regime={
            MarketRegime.BULL_TREND.value: RegimePolicyEntry(
                regime=MarketRegime.BULL_TREND.value,
                selected_candidate_id="trend_ema",
                strategy_name="ema_trend",
                strategy_params=cands[0].params,
                family="TREND",
            ),
            MarketRegime.BEAR_TREND.value: RegimePolicyEntry(
                regime=MarketRegime.BEAR_TREND.value,
                selected_candidate_id="trend_ema",
                strategy_name="ema_trend",
                strategy_params=cands[0].params,
                family="TREND",
            ),
            MarketRegime.SIDEWAYS_RANGE.value: RegimePolicyEntry(
                regime=MarketRegime.SIDEWAYS_RANGE.value,
                selected_candidate_id="range_rsi_bb",
                strategy_name="rsi_bollinger_range",
                strategy_params=cands[1].params,
                family="RANGE",
            ),
        },
        candidates=cands,
        detector_config=det_cfg,
    )


def test_regime_adaptive_strategy_passes_anti_lookahead_and_is_deterministic() -> None:
    df = _make_switching_market(180)
    policy = _build_explicit_policy()
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.15))

    meta_strat = RegimeAdaptiveStrategy(
        policy_map=policy,
        transition_policy=TransitionPolicy.HOLD_UNTIL_EXIT,
    )
    res1 = BacktestEngine(cfg).run(df, meta_strat)
    assert res1.accounting_reconciliation.is_valid is True
    assert len(res1.trades) >= 1
    assert not meta_strat.decision_log_to_dataframe().empty

    # Determinism across repeated runs on the same instance
    res2 = BacktestEngine(cfg).run(df, meta_strat)
    assert res2.final_balance == pytest.approx(res1.final_balance)
    pd.testing.assert_frame_equal(res2.trades, res1.trades)

    # Gate 04 Anti-Lookahead verification (strictly causal)
    vcfg = ValidationConfig(random_seed=42, sample_step=35, max_lookahead_samples=3)
    rep = verify_no_lookahead(df, meta_strat, cfg, vcfg)
    assert rep.status == ValidationStatus.PASS, rep.messages


def test_transition_policy_close_on_switch_vs_hold_until_exit() -> None:
    df = _make_switching_market(200)
    policy = _build_explicit_policy()
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.08, take_profit_pct=0.25))

    strat_hold = RegimeAdaptiveStrategy(policy, transition_policy=TransitionPolicy.HOLD_UNTIL_EXIT)
    strat_close = RegimeAdaptiveStrategy(policy, transition_policy=TransitionPolicy.CLOSE_ON_SWITCH)

    res_hold = BacktestEngine(cfg).run(df, strat_hold)
    res_close = BacktestEngine(cfg).run(df, strat_close)

    assert res_hold.accounting_reconciliation.is_valid is True
    assert res_close.accounting_reconciliation.is_valid is True
    assert not strat_close.decision_log_to_dataframe().empty


def test_regime_adaptive_walk_forward_oos_and_benchmark_comparison() -> None:
    df = _make_switching_market(220)
    cands = [
        CandidateStrategySpec("trend_ema", "ema_trend", {"fast_period": 6, "slow_period": 16, "adx_threshold": 12.0}, "TREND"),
        CandidateStrategySpec(
            "range_rsi_bb",
            "rsi_bollinger_range",
            {"window": 12, "std_multiplier": 1.4, "rsi_period": 6, "rsi_oversold": 38.0, "rsi_overbought": 62.0, "adx_period": 7, "adx_max_threshold": 45.0},
            "RANGE",
        ),
    ]
    det_cfg = RegimeDetectorConfig(
        trend_window=14,
        vol_window=14,
        adx_period=7,
        min_vol_history=5,
        min_confirm_bars=2,
        granularity=RegimeGranularity.TREND_ONLY,
    )
    trn_cfg = RegimeTrainerConfig(min_trades_per_regime=1, min_score_to_trade=-50.0)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.06, take_profit_pct=0.15))

    wf = run_regime_adaptive_walk_forward(
        df,
        candidates=cands,
        engine_config=cfg,
        detector_config=det_cfg,
        trainer_config=trn_cfg,
        folds=2,
        train_bars=80,
        test_bars=60,
    )
    assert wf.status == ValidationStatus.PASS
    assert len(wf.folds) == 2
    assert not wf.stitched_oos_equity.empty
    assert "REGIME_ADAPTIVE_BOT" in set(wf.benchmark_single_strategies_df["strategy_id"])
    assert len(wf.benchmark_single_strategies_df) == 3  # Meta + 2 single candidates
    assert not wf.policy_evolution_df.empty


def test_regime_adaptive_example_executes_cleanly() -> None:
    out = run_regime_adaptive_example(max_bars=320, preset="core_7")
    assert out["lookahead_report"].status == ValidationStatus.PASS
    assert out["oos_result"].accounting_reconciliation.is_valid is True
    assert not out["policy_map"].to_dataframe().empty
