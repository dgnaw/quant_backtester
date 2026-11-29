"""Out-of-Sample Walk-Forward Validation for Regime-Adaptive Meta-Strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from quant_backtester.analytics.drawdown import compute_drawdown_series
from quant_backtester.analytics.report import calculate_metrics
from quant_backtester.analytics.returns import compute_return_series
from quant_backtester.config import EngineConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.runtime.parallel import BacktestJob, ParallelBacktestRunner
from quant_backtester.validation.grid_runner import clone_config
from quant_backtester.validation.models import ValidationStatus
from quant_backtester.validation.train_test import _validate_time_series
from quant_backtester.validation.walk_forward import WalkForwardMode, _generate_fold_windows
from quant_backtester.validation.warmup_guard import extract_evaluation_window

from .adaptive_strategy import RegimeAdaptiveStrategy
from .models import (
    CandidateStrategySpec,
    RegimeDetectorConfig,
    RegimePolicyMap,
    TransitionPolicy,
)
from .trainer import RegimeStrategyTrainer, RegimeTrainerConfig, default_strategy_candidates


@dataclass
class RegimeWalkForwardFold:
    """Result of a single blind Out-of-Sample Walk-Forward fold for the Meta-Strategy."""

    fold_id: int
    train_start_index: int
    train_end_index: int
    test_start_index: int
    test_end_index: int
    policy_map: RegimePolicyMap
    oos_metrics: dict[str, Any]
    oos_returns_slice: pd.DataFrame
    oos_trades: pd.DataFrame


@dataclass
class RegimeWalkForwardResult:
    """Aggregated Out-of-Sample Walk-Forward report comparing Meta-Strategy vs single candidates."""

    status: ValidationStatus
    mode: WalkForwardMode
    folds: list[RegimeWalkForwardFold] = field(default_factory=list)
    folds_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    stitched_oos_equity: pd.DataFrame = field(default_factory=pd.DataFrame)
    stitched_oos_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    stitched_oos_metrics: dict[str, Any] = field(default_factory=dict)
    benchmark_single_strategies_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    policy_evolution_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    messages: list[str] = field(default_factory=list)


def run_regime_adaptive_walk_forward(
    market_data: pd.DataFrame,
    candidates: Sequence[CandidateStrategySpec] | None = None,
    engine_config: EngineConfig | None = None,
    *,
    detector_config: RegimeDetectorConfig | None = None,
    trainer_config: RegimeTrainerConfig | None = None,
    transition_policy: TransitionPolicy = TransitionPolicy.HOLD_UNTIL_EXIT,
    folds: int = 3,
    mode: WalkForwardMode | str = WalkForwardMode.ROLLING,
    train_bars: int | None = None,
    test_bars: int | None = None,
    embargo_bars: int = 0,
    compare_single_strategies: bool = True,
) -> RegimeWalkForwardResult:
    """Retrain RegimePolicyMap independently on each IS fold and stitch blind OOS performance."""
    df = _validate_time_series(market_data)
    eff_mode = mode if isinstance(mode, WalkForwardMode) else WalkForwardMode(str(mode).upper())
    eff_cfg = clone_config(engine_config)
    initial_capital = float(eff_cfg.account.initial_balance)
    cand_list = list(candidates) if candidates is not None else default_strategy_candidates("core_7")

    windows = _generate_fold_windows(
        len(df),
        folds=folds,
        mode=eff_mode,
        train_bars=train_bars,
        test_bars=test_bars,
        embargo_bars=embargo_bars,
    )
    if not windows:
        return RegimeWalkForwardResult(
            status=ValidationStatus.NOT_RUN,
            mode=eff_mode,
            messages=["NO_VALID_FOLDS: Không đủ dữ liệu để chia các cửa sổ Walk-Forward."],
        )

    trainer = RegimeStrategyTrainer(
        detector_config=detector_config,
        trainer_config=trainer_config,
    )

    fold_results: list[RegimeWalkForwardFold] = []
    policy_rows: list[dict[str, Any]] = []
    fold_summary_rows: list[dict[str, Any]] = []
    messages: list[str] = []

    oos_cfg = clone_config(eff_cfg, force_close_at_end=True)

    for fold_idx, (tr_s, tr_e, te_s, te_e) in enumerate(windows, start=1):
        train_slice = df.iloc[tr_s:tr_e].copy().reset_index(drop=True)
        policy_k = trainer.fit(train_slice, cand_list, eff_cfg)

        meta_strat = RegimeAdaptiveStrategy(
            policy_map=policy_k,
            transition_policy=transition_policy,
            record_decision_log=False,
        )
        wp = meta_strat.warmup_period
        prefix_start = max(0, te_s - wp)
        oos_full_slice = df.iloc[prefix_start:te_e].copy().reset_index(drop=True)
        trade_start = te_s - prefix_start
        if len(oos_full_slice) <= trade_start or len(oos_full_slice) < wp:
            messages.append(f"FOLD_{fold_idx}_SKIPPED: Không đủ dữ liệu warm-up cho OOS.")
            continue

        oos_res = BacktestEngine(oos_cfg).run(
            oos_full_slice, meta_strat, trade_start=trade_start
        )
        oos_win = extract_evaluation_window(oos_res, start_index=trade_start)
        ret_df = compute_return_series(
            oos_win.anchored_equity_df,
            ledger_df=oos_win.evaluation_ledger_df,
            initial_balance=oos_win.anchor_equity,
        )
        oos_slice = pd.DataFrame(
            {
                "time": ret_df["time"].iloc[1:].reset_index(drop=True),
                "twr_return": ret_df["twr_return"].iloc[1:].astype(float).reset_index(drop=True),
                "fold_id": fold_idx,
            }
        )
        oos_metrics = calculate_metrics(
            {
                "equity": oos_win.anchored_equity_df,
                "trades": oos_win.evaluation_trades_df,
                "ledger": oos_win.evaluation_ledger_df,
            },
            clone_config(oos_cfg),
        )

        fold_results.append(
            RegimeWalkForwardFold(
                fold_id=fold_idx,
                train_start_index=tr_s,
                train_end_index=tr_e,
                test_start_index=te_s,
                test_end_index=te_e,
                policy_map=policy_k,
                oos_metrics=oos_metrics,
                oos_returns_slice=oos_slice,
                oos_trades=oos_win.evaluation_trades_df.copy(),
            )
        )
        fold_summary_rows.append(
            {
                "fold_id": fold_idx,
                "train_bars": tr_e - tr_s,
                "test_bars": te_e - te_s,
                "oos_return_pct": float(oos_metrics.get("total_return_pct", 0.0)),
                "oos_max_drawdown_pct": float(oos_metrics.get("max_drawdown_pct", 0.0)),
                "oos_trades": int(oos_metrics.get("total_trades", 0) or 0),
                "oos_sharpe_annual": float(oos_metrics.get("sharpe_annual", 0.0) or 0.0),
            }
        )
        for reg, entry in sorted(policy_k.policy_by_regime.items()):
            policy_rows.append(
                {
                    "fold_id": fold_idx,
                    "regime": reg,
                    "selected_candidate_id": entry.selected_candidate_id or "CASH",
                    "strategy_name": entry.strategy_name or "CASH",
                    "score": entry.score,
                    "reason": entry.reason,
                }
            )

    if not fold_results:
        return RegimeWalkForwardResult(
            status=ValidationStatus.WARNING,
            mode=eff_mode,
            messages=messages or ["NO_COMPLETED_FOLDS"],
        )

    stitched_slices = pd.concat([f.oos_returns_slice for f in fold_results], ignore_index=True)
    stitched_times = pd.to_datetime(stitched_slices["time"])
    if not stitched_times.is_monotonic_increasing or stitched_times.duplicated().any():
        raise AssertionError("Chuỗi OOS ghép nối phải tăng dần theo thời gian và không trùng lặp.")

    twr = stitched_slices["twr_return"].to_numpy(dtype=float)
    wealth = np.cumprod(1.0 + twr)
    eq_vals = initial_capital * wealth
    stitched_eq_core = pd.DataFrame({"time": stitched_slices["time"], "equity": eq_vals})
    dd_df = compute_drawdown_series(stitched_eq_core, initial_balance=initial_capital)

    stitched_oos_equity = pd.DataFrame(
        {
            "time": stitched_slices["time"],
            "equity": eq_vals,
            "twr_return": twr,
            "wealth_index": wealth,
            "drawdown_pct": dd_df["drawdown_pct"].to_numpy(dtype=float),
            "fold_id": stitched_slices["fold_id"].to_numpy(dtype=int),
        }
    )

    non_empty_trades = [f.oos_trades for f in fold_results if not f.oos_trades.empty]
    stitched_trades = (
        pd.concat(non_empty_trades, ignore_index=True) if non_empty_trades else pd.DataFrame()
    )

    first_t = pd.Timestamp(stitched_times.iloc[0])
    delta = (
        pd.Timestamp(stitched_times.iloc[1]) - first_t
        if len(stitched_times) >= 2
        else pd.Timedelta(nanoseconds=1)
    )
    anchored = pd.concat(
        [pd.DataFrame([{"time": first_t - delta, "equity": initial_capital}]), stitched_eq_core],
        ignore_index=True,
    )
    stitched_metrics = calculate_metrics(
        {"equity": anchored, "trades": stitched_trades},
        clone_config(eff_cfg),
    )

    # Benchmark comparison against each individual candidate over the combined OOS window
    bench_rows: list[dict[str, Any]] = [
        {
            "strategy_id": "REGIME_ADAPTIVE_BOT",
            "family": "META",
            "oos_return_pct": float(stitched_metrics.get("total_return_pct", 0.0)),
            "oos_max_drawdown_pct": float(stitched_metrics.get("max_drawdown_pct", 0.0)),
            "oos_sharpe_annual": float(stitched_metrics.get("sharpe_annual", 0.0) or 0.0),
            "oos_trades": int(stitched_metrics.get("total_trades", 0) or 0),
        }
    ]
    if compare_single_strategies:
        oos_start_idx = fold_results[0].test_start_index
        oos_end_idx = fold_results[-1].test_end_index
        max_wp = max(trainer.detector.warmup_period, 60)
        b_prefix_start = max(0, oos_start_idx - max_wp)
        b_slice = df.iloc[b_prefix_start:oos_end_idx].copy().reset_index(drop=True)
        b_trade_start = oos_start_idx - b_prefix_start

        jobs = [
            BacktestJob(
                job_id=spec.candidate_id,
                market_data=b_slice,
                strategy_name=spec.strategy_name,
                strategy_params=dict(spec.params),
                config=oos_cfg,
                trade_start=b_trade_start,
            )
            for spec in cand_list
        ]
        spec_by_id = {c.candidate_id: c for c in cand_list}
        for jr in ParallelBacktestRunner(backend="thread").run(jobs):
            if not jr.success or jr.result is None:
                continue
            spec = spec_by_id[jr.job_id]
            ew = extract_evaluation_window(jr.result, start_index=b_trade_start)
            m = calculate_metrics(
                {"equity": ew.anchored_equity_df, "trades": ew.evaluation_trades_df, "ledger": ew.evaluation_ledger_df},
                clone_config(oos_cfg),
            )
            bench_rows.append(
                {
                    "strategy_id": spec.candidate_id,
                    "family": spec.family,
                    "oos_return_pct": float(m.get("total_return_pct", 0.0)),
                    "oos_max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0)),
                    "oos_sharpe_annual": float(m.get("sharpe_annual", 0.0) or 0.0),
                    "oos_trades": int(m.get("total_trades", 0) or 0),
                }
            )

    return RegimeWalkForwardResult(
        status=ValidationStatus.PASS,
        mode=eff_mode,
        folds=fold_results,
        folds_df=pd.DataFrame(fold_summary_rows),
        stitched_oos_equity=stitched_oos_equity,
        stitched_oos_trades=stitched_trades,
        stitched_oos_metrics=stitched_metrics,
        benchmark_single_strategies_df=pd.DataFrame(bench_rows),
        policy_evolution_df=pd.DataFrame(policy_rows),
        messages=messages,
    )
