"""Unit tests for Weekly Regime Audit Report & Multi-Week AI Digest."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.regime import (
    CandidateStrategySpec,
    MarketRegime,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyEntry,
    RegimePolicyMap,
    TransitionPolicy,
    WeeklyReportConfig,
    generate_weekly_regime_report,
    list_saved_weekly_reports,
    summarize_multi_week_reports,
)


def _make_two_week_ohlc(n: int = 320) -> pd.DataFrame:
    times = pd.date_range("2026-11-15", periods=n, freq="1h", tz="UTC")
    closes: list[float] = []
    p = 3500.0
    for i in range(n):
        if i < 110:
            p += 2.2 + (0.4 if i % 2 == 0 else -0.2)
        elif i < 210:
            p = 3720.0 + 18.0 * math.sin(2.0 * math.pi * (i - 110) / 14.0)
        else:
            p -= 2.4 + (0.3 if i % 2 == 0 else -0.1)
        closes.append(p)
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


def _make_policy(*, all_cash: bool = False) -> RegimePolicyMap:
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
    if all_cash:
        pm = {
            reg: RegimePolicyEntry(regime=reg, selected_candidate_id=None, strategy_name=None, family="CASH", reason="CASH_BELOW_MIN_SCORE")
            for reg in (MarketRegime.BULL_TREND.value, MarketRegime.BEAR_TREND.value, MarketRegime.SIDEWAYS_RANGE.value)
        }
    else:
        pm = {
            MarketRegime.BULL_TREND.value: RegimePolicyEntry(
                regime=MarketRegime.BULL_TREND.value,
                selected_candidate_id="trend_ema",
                strategy_name="ema_trend",
                strategy_params=cands[0].params,
                family="TREND",
                train_return_pct=1.2,
                train_profit_factor=1.8,
            ),
            MarketRegime.BEAR_TREND.value: RegimePolicyEntry(
                regime=MarketRegime.BEAR_TREND.value,
                selected_candidate_id="trend_ema",
                strategy_name="ema_trend",
                strategy_params=cands[0].params,
                family="TREND",
                train_return_pct=1.1,
                train_profit_factor=1.7,
            ),
            MarketRegime.SIDEWAYS_RANGE.value: RegimePolicyEntry(
                regime=MarketRegime.SIDEWAYS_RANGE.value,
                selected_candidate_id="range_rsi_bb",
                strategy_name="rsi_bollinger_range",
                strategy_params=cands[1].params,
                family="RANGE",
                train_return_pct=0.8,
                train_profit_factor=1.5,
            ),
        }
    return RegimePolicyMap(policy_by_regime=pm, candidates=cands, detector_config=det_cfg)


def test_generate_weekly_report_five_pillars_and_persistence(tmp_path: Path) -> None:
    df = _make_two_week_ohlc(320)
    policy = _make_policy(all_cash=False)
    ecfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.02, take_profit_pct=0.05))
    rcfg = WeeklyReportConfig(
        days=5,
        warmup_bars=120,
        transition_policy=TransitionPolicy.HOLD_UNTIL_EXIT,
        counterfactual_preset="core_7",
        reports_dir=tmp_path,
        save_files=True,
    )

    rep = generate_weekly_regime_report(
        df,
        policy,
        dataset_id="sqlite:XAUUSD_H1",
        engine_config=ecfg,
        report_config=rcfg,
        counterfactual_candidates=policy.candidates,
    )

    assert rep.eval_bars > 0
    assert rep.summary_metrics["evaluation_bars"] == rep.eval_bars
    assert len(rep.per_regime_breakdown) >= 1
    assert len(rep.counterfactual_leaderboard) == 2
    assert rep.detector_health["total_bars"] == rep.eval_bars
    assert rep.json_path is not None and Path(rep.json_path).exists()
    assert rep.md_path is not None and Path(rep.md_path).exists()
    assert "# Báo Cáo Tuần Đánh Giá Regime" in rep.markdown

    saved = list_saved_weekly_reports(tmp_path)
    assert len(saved) == 1
    assert saved[0]["report_id"] == rep.report_id


def test_weekly_report_all_cash_flags_and_multi_week_digest(tmp_path: Path) -> None:
    df = _make_two_week_ohlc(320)
    cash_policy = _make_policy(all_cash=True)
    rcfg = WeeklyReportConfig(
        days=5,
        warmup_bars=120,
        reports_dir=tmp_path,
        save_files=True,
    )
    rep = generate_weekly_regime_report(
        df,
        cash_policy,
        dataset_id="sqlite:XAUUSD_M15",
        report_config=rcfg,
        counterfactual_candidates=cash_policy.candidates,
    )
    flag_codes = {f["code"] for f in rep.diagnostic_flags}
    assert "ZERO_TRADES_WEEK" in flag_codes
    assert "HIGH_CASH_SHARE" in flag_codes

    # Write 2 extra synthetic weekly JSONs to test 3-week readiness aggregation
    base_data = json.loads(Path(rep.json_path).read_text(encoding="utf-8"))
    for wk in ("2026-W46", "2026-W47"):
        clone = dict(base_data)
        clone["week_label"] = wk
        clone["report_id"] = f"weekly_regime_XAUUSD_M15_{wk}"
        (tmp_path / f"{clone['report_id']}.json").write_text(json.dumps(clone), encoding="utf-8")

    digest = summarize_multi_week_reports(tmp_path, limit=4)
    assert digest["weeks_count"] == 3
    assert digest["ready_for_tuning"] is True
    assert digest["recurring_flags"]["HIGH_CASH_SHARE"] == 3
    assert "Tổng Hợp Đa Tuần" in digest["ai_prompt_markdown"]
