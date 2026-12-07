"""Unit tests for CausalRegimeDetector, Hysteresis, RegimeStrategyTrainer, and PolicyMap JSON persistence."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.regime import (
    CandidateStrategySpec,
    CausalRegimeDetector,
    MarketRegime,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyMap,
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    default_strategy_candidates,
)


def _make_multi_regime_ohlc() -> pd.DataFrame:
    """Create 210 bars: 70 Bull Trend -> 70 Sideways Oscillation -> 70 Bear Trend."""
    n = 210
    times = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 2000.0
    for i in range(n):
        if i < 70:
            p += 3.0 + (0.4 if i % 2 == 0 else -0.2)
        elif i < 140:
            p = 2210.0 + 16.0 * math.sin(2.0 * math.pi * (i - 70) / 14.0)
        else:
            p -= 3.2 + (0.3 if i % 2 == 0 else -0.1)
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


def test_causal_regime_detector_classifies_regimes_and_is_strictly_causal() -> None:
    df = _make_multi_regime_ohlc()
    det_cfg = RegimeDetectorConfig(
        trend_window=15,
        vol_window=15,
        trend_threshold=0.8,
        adx_period=7,
        adx_trend_threshold=18.0,
        vol_threshold_method="ROLLING_MEDIAN",
        vol_threshold_window=40,
        min_vol_history=5,
        min_confirm_bars=3,
        granularity=RegimeGranularity.COMBINED,
    )
    detector = CausalRegimeDetector(det_cfg)
    full_labeled = detector.detect_frame(df)

    # Verify distinct regimes are identified accurately
    assert "BULL" in str(full_labeled["stable_regime"].iloc[55])
    assert "SIDEWAYS" in str(full_labeled["stable_regime"].iloc[120])
    assert "BEAR" in str(full_labeled["stable_regime"].iloc[195])

    # Strict causality: truncating future bars (> t) or scaling future OHLC must NOT alter any bar <= t
    split_t = 115
    prefix_labeled = detector.detect_frame(df.iloc[: split_t + 1].copy())
    pd.testing.assert_series_equal(
        full_labeled["stable_regime"].iloc[: split_t + 1].reset_index(drop=True),
        prefix_labeled["stable_regime"].reset_index(drop=True),
    )

    pert_df = df.copy()
    for col in ("open", "high", "low", "close"):
        pert_df.loc[split_t + 1 :, col] = pert_df.loc[split_t + 1 :, col] * 1.5
    pert_labeled = detector.detect_frame(pert_df)
    pd.testing.assert_series_equal(
        full_labeled["stable_regime"].iloc[: split_t + 1].reset_index(drop=True),
        pert_labeled["stable_regime"].iloc[: split_t + 1].reset_index(drop=True),
    )

    # Incremental stepping must match detect_frame() exactly
    inc_state = detector.create_incremental_state()
    inc_regimes: list[str] = []
    for idx in range(len(df)):
        snap = detector.step_incremental(
            bar=df.iloc[idx],
            bar_index=idx,
            history_getter=lambda n, end=idx + 1: df.iloc[max(0, end - n) : end].copy().reset_index(drop=True),
            state=inc_state,
        )
        inc_regimes.append(snap.stable_regime)
    assert inc_regimes == full_labeled["stable_regime"].tolist()


def test_hysteresis_filters_single_bar_noise() -> None:
    df = _make_multi_regime_ohlc().iloc[:70].copy()
    det_no_hyst = CausalRegimeDetector(
        RegimeDetectorConfig(trend_window=10, vol_window=10, adx_period=7, min_vol_history=5, min_confirm_bars=1)
    )
    det_hyst = CausalRegimeDetector(
        RegimeDetectorConfig(trend_window=10, vol_window=10, adx_period=7, min_vol_history=5, min_confirm_bars=4)
    )
    res_no = det_no_hyst.detect_frame(df)
    res_hi = det_hyst.detect_frame(df)

    switches_no = int((res_no["stable_regime"] != res_no["stable_regime"].shift(1)).sum())
    switches_hi = int((res_hi["stable_regime"] != res_hi["stable_regime"].shift(1)).sum())
    assert switches_hi <= switches_no


def test_regime_strategy_trainer_policy_selection_cash_gate_and_json_persistence(tmp_path: Path) -> None:
    df = _make_multi_regime_ohlc()
    candidates = [
        CandidateStrategySpec("ema_trend_fast", "ema_trend", {"fast_period": 6, "slow_period": 18, "adx_threshold": 15.0}, "TREND"),
        CandidateStrategySpec("range_rsi_bb", "rsi_bollinger_range", {"window": 12, "std_multiplier": 1.4, "rsi_period": 6, "rsi_oversold": 38.0, "rsi_overbought": 62.0, "adx_period": 7, "adx_max_threshold": 45.0}, "RANGE"),
    ]
    det_cfg = RegimeDetectorConfig(
        trend_window=15,
        vol_window=15,
        adx_period=7,
        min_vol_history=5,
        min_confirm_bars=2,
        granularity=RegimeGranularity.TREND_ONLY,
    )
    trn_cfg = RegimeTrainerConfig(
        objective="COMPOSITE",
        min_trades_per_regime=1,
        min_score_to_trade=-50.0,
        allow_cash_regime=True,
    )
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.15))
    policy = RegimeStrategyTrainer(det_cfg, trn_cfg).fit(df, candidates=candidates, engine_config=cfg)

    assert set(policy.policy_by_regime.keys()) == {
        MarketRegime.BULL_TREND.value,
        MarketRegime.BEAR_TREND.value,
        MarketRegime.SIDEWAYS_RANGE.value,
    }
    assert not policy.training_table.empty

    # Save & reload JSON round-trip
    json_path = tmp_path / "trained_policy.json"
    policy.save(json_path)
    reloaded = RegimePolicyMap.load(json_path)
    assert reloaded.to_dict() == policy.to_dict()

    # Impossibly high min_score_to_trade must force CASH across all regimes
    cash_trainer = RegimeStrategyTrainer(
        det_cfg,
        RegimeTrainerConfig(min_score_to_trade=9999.0, allow_cash_regime=True),
    )
    cash_policy = cash_trainer.fit(df, candidates=candidates, engine_config=cfg)
    assert all(entry.is_cash for entry in cash_policy.policy_by_regime.values())

    # Presets verification
    assert len(default_strategy_candidates("core_7")) == 7
    assert len(default_strategy_candidates("all_15")) == 15
    assert len(default_strategy_candidates("xauusd_m15")) == 7


def test_trainer_entry_time_attribution_and_cash_gate_no_fallback_bypass() -> None:
    """Verify ENTRY_TIME attribution and that CASH gate rejection is never bypassed by fallback."""
    from quant_backtester.validation.regime_analysis import _aggregate_regime_stats

    times = pd.date_range("2025-01-01", periods=6, freq="1h", tz="UTC")
    merged = pd.DataFrame(
        {
            "_time_dt": times,
            "stable_regime": ["BULL_LOW_VOL", "BULL_LOW_VOL", "BULL_LOW_VOL", "BEAR_LOW_VOL", "BEAR_LOW_VOL", "BEAR_LOW_VOL"],
            "twr_return": [0.01, 0.01, 0.0, -0.005, 0.0, 0.0],
        }
    )
    # Trade entered in BULL_LOW_VOL and exited in BEAR_LOW_VOL
    trades = pd.DataFrame(
        [
            {
                "entry_time": times[1],
                "exit_time": times[4],
                "net_pnl": 150.0,
                "return_pct": 1.5,
            }
        ]
    )

    stats_entry = _aggregate_regime_stats(merged, trades, "stable_regime", trade_attribution="ENTRY_TIME")
    bull_row = stats_entry[stats_entry["regime"] == "BULL_LOW_VOL"].iloc[0]
    bear_row = stats_entry[stats_entry["regime"] == "BEAR_LOW_VOL"].iloc[0]
    assert int(bull_row["trades"]) == 1
    assert float(bull_row["net_pnl"]) == pytest.approx(150.0)
    assert int(bear_row["trades"]) == 0
    assert bull_row["trade_attribution_method"] == "ENTRY_TIME"

    # Under default min_score_to_trade >= 0.0 with allow_cash_regime=True,
    # no selected non-CASH regime may have negative train_return_pct or PF < 1.0,
    # and an explicit CASH rejection must not be bypassed by FALLBACK_FROM_*.
    df = _make_multi_regime_ohlc()
    candidates = [
        CandidateStrategySpec("ema_trend_fast", "ema_trend", {"fast_period": 6, "slow_period": 18, "adx_threshold": 15.0}, "TREND"),
        CandidateStrategySpec("range_rsi_bb", "rsi_bollinger_range", {"window": 12, "std_multiplier": 1.4, "rsi_period": 6, "rsi_oversold": 38.0, "rsi_overbought": 62.0, "adx_period": 7, "adx_max_threshold": 45.0}, "RANGE"),
    ]
    det_cfg = RegimeDetectorConfig(
        trend_window=15,
        vol_window=15,
        adx_period=7,
        min_vol_history=5,
        min_confirm_bars=2,
        granularity=RegimeGranularity.COMBINED,
    )
    trn_cfg = RegimeTrainerConfig(
        objective="COMPOSITE",
        min_trades_per_regime=1,
        min_score_to_trade=0.0,
        allow_cash_regime=True,
        fallback_to_trend_regime=True,
    )
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.15))
    policy = RegimeStrategyTrainer(det_cfg, trn_cfg).fit(df, candidates=candidates, engine_config=cfg)
    for entry in policy.policy_by_regime.values():
        if not entry.is_cash:
            assert entry.train_return_pct >= 0.0
            assert entry.score >= 0.0
            if entry.train_trades > 0:
                assert entry.train_profit_factor >= 1.0
