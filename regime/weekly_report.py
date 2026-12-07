"""Weekly Regime Audit Report generator for continuous AI-assisted engine tuning."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from quant_backtester.analytics.returns import compute_return_series
from quant_backtester.config import EngineConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.results.serializer import sanitize_for_json
from quant_backtester.runtime.parallel import BacktestJob, ParallelBacktestRunner
from quant_backtester.validation.regime_analysis import _aggregate_regime_stats
from quant_backtester.validation.warmup_guard import (
    compute_evaluation_metrics,
    extract_evaluation_window,
)

from .adaptive_strategy import RegimeAdaptiveStrategy
from .detector import CausalRegimeDetector
from .models import CandidateStrategySpec, MarketRegime, RegimePolicyMap, TransitionPolicy
from .trainer import default_strategy_candidates


@dataclass(frozen=True)
class WeeklyReportConfig:
    """Configuration for generating a weekly forward-evaluation audit report."""

    days: int = 7
    warmup_bars: int = 250
    transition_policy: TransitionPolicy = TransitionPolicy.HOLD_UNTIL_EXIT
    counterfactual_preset: str = "all_15"  # core_7 | all_15
    reports_dir: Path | str | None = None
    save_files: bool = True
    max_workers: int | None = None
    backend: str = "thread"

    def __post_init__(self) -> None:
        if int(self.days) < 1:
            raise ValueError("days phải >= 1.")
        if int(self.warmup_bars) < 0:
            raise ValueError("warmup_bars phải >= 0.")


@dataclass
class WeeklyRegimeReport:
    """Structured weekly audit output (5 diagnostic pillars + AI flags + persisted paths)."""

    report_id: str
    dataset_id: str
    week_label: str
    eval_start: str
    eval_end: str
    eval_bars: int
    warmup_bars_used: int
    summary_metrics: dict[str, Any]
    is_vs_weekly: dict[str, Any]
    per_regime_breakdown: list[dict[str, Any]]
    cash_audit: dict[str, Any]
    counterfactual_leaderboard: list[dict[str, Any]]
    missed_opportunities: list[dict[str, Any]]
    detector_health: dict[str, Any]
    exit_diagnostics: dict[str, Any]
    diagnostic_flags: list[dict[str, Any]]
    markdown: str
    json_path: str | None = None
    md_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(
            {
                "report_id": self.report_id,
                "dataset_id": self.dataset_id,
                "week_label": self.week_label,
                "eval_start": self.eval_start,
                "eval_end": self.eval_end,
                "eval_bars": int(self.eval_bars),
                "warmup_bars_used": int(self.warmup_bars_used),
                "summary_metrics": self.summary_metrics,
                "is_vs_weekly": self.is_vs_weekly,
                "per_regime_breakdown": self.per_regime_breakdown,
                "cash_audit": self.cash_audit,
                "counterfactual_leaderboard": self.counterfactual_leaderboard,
                "missed_opportunities": self.missed_opportunities,
                "detector_health": self.detector_health,
                "exit_diagnostics": self.exit_diagnostics,
                "diagnostic_flags": self.diagnostic_flags,
                "json_path": self.json_path,
                "md_path": self.md_path,
                "metadata": self.metadata,
            }
        )


def _safe_slug(text: str) -> str:
    clean = re.sub(r"^sqlite:", "", str(text or "dataset"), flags=re.IGNORECASE)
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", clean).strip("_")
    return clean or "dataset"


def _compute_detector_health(regimes: list[str]) -> dict[str, Any]:
    if not regimes:
        return {
            "total_bars": 0,
            "switches": 0,
            "segments_count": 0,
            "avg_segment_bars": 0.0,
            "short_segments_le_3": 0,
            "whipsaw_rate_pct": 0.0,
            "unique_regimes_seen": 0,
        }
    seg_lengths: list[int] = []
    cur = regimes[0]
    run_len = 1
    for r in regimes[1:]:
        if r == cur:
            run_len += 1
        else:
            seg_lengths.append(run_len)
            cur = r
            run_len = 1
    seg_lengths.append(run_len)

    seg_count = len(seg_lengths)
    switches = max(0, seg_count - 1)
    short_segs = sum(1 for x in seg_lengths if x <= 3)
    whipsaw_pct = (short_segs / seg_count * 100.0) if seg_count > 0 else 0.0
    return {
        "total_bars": len(regimes),
        "switches": switches,
        "segments_count": seg_count,
        "avg_segment_bars": round(float(np.mean(seg_lengths)), 2),
        "short_segments_le_3": short_segs,
        "whipsaw_rate_pct": round(whipsaw_pct, 2),
        "unique_regimes_seen": len(set(regimes)),
    }


def _compute_exit_diagnostics(trades_df: pd.DataFrame) -> dict[str, Any]:
    if trades_df is None or trades_df.empty:
        return {
            "total_trades": 0,
            "by_reason": [],
            "stop_loss_rate_pct": 0.0,
            "take_profit_rate_pct": 0.0,
        }
    reason_col = "exit_reason" if "exit_reason" in trades_df.columns else "reason"
    reasons = (
        trades_df[reason_col].fillna("SIGNAL").astype(str).str.upper()
        if reason_col in trades_df.columns
        else pd.Series(["SIGNAL"] * len(trades_df))
    )
    pnls = pd.to_numeric(trades_df.get("net_pnl", 0.0), errors="coerce").fillna(0.0)
    work = pd.DataFrame({"reason": reasons, "net_pnl": pnls})

    total = len(work)
    rows: list[dict[str, Any]] = []
    sl_count = 0
    tp_count = 0
    for r_name, grp in work.groupby("reason", sort=True):
        cnt = int(len(grp))
        if "STOP_LOSS" in r_name or r_name == "SL":
            sl_count += cnt
        if "TAKE_PROFIT" in r_name or r_name == "TP":
            tp_count += cnt
        rows.append(
            {
                "reason": str(r_name),
                "count": cnt,
                "share_pct": round(cnt / total * 100.0, 2),
                "total_net_pnl": round(float(grp["net_pnl"].sum()), 4),
                "avg_net_pnl": round(float(grp["net_pnl"].mean()), 4),
            }
        )
    rows.sort(key=lambda x: x["count"], reverse=True)
    return {
        "total_trades": total,
        "by_reason": rows,
        "stop_loss_rate_pct": round(sl_count / total * 100.0, 2),
        "take_profit_rate_pct": round(tp_count / total * 100.0, 2),
    }


def _render_markdown(report_dict: dict[str, Any]) -> str:
    m = report_dict["summary_metrics"]
    ivw = report_dict["is_vs_weekly"]
    cash = report_dict["cash_audit"]
    det = report_dict["detector_health"]
    ex = report_dict["exit_diagnostics"]

    lines: list[str] = [
        f"# Báo Cáo Tuần Đánh Giá Regime: `{report_dict['dataset_id']}` ({report_dict['week_label']})",
        "",
        f"- **Mã báo cáo:** `{report_dict['report_id']}`",
        f"- **Cửa sổ đánh giá:** `{report_dict['eval_start']}` → `{report_dict['eval_end']}` ({report_dict['eval_bars']} nến, warm-up đệm: {report_dict['warmup_bars_used']} nến)",
        f"- **Tổng Return tuần:** `{float(m.get('total_return_pct', 0.0)):+.2f}%` | **Profit Factor:** `{float(m.get('profit_factor', 0.0)):.2f}` | **Win Rate:** `{float(m.get('win_rate_pct', 0.0)):.1f}%` | **Max DD:** `{float(m.get('max_drawdown_pct', 0.0)):.2f}%` | **Số lệnh:** `{int(m.get('total_trades', 0))}`",
        "",
        "## 1. Cờ Chẩn Đoán Tự Động (AI Diagnostic Flags)",
    ]
    flags = report_dict.get("diagnostic_flags") or []
    if not flags:
        lines.append("- Không phát hiện bất thường nghiêm trọng trong tuần này (`HEALTHY`).")
    else:
        for fl in flags:
            lines.append(f"- **[{fl['severity']}] `{fl['code']}`**: {fl['message']}")

    lines.extend(
        [
            "",
            "## 2. Đối Chiếu Kỳ Vọng Train (IS) vs Thực Tế Tuần (Forward OOS)",
            "| Chỉ số | Kỳ vọng IS (trung bình chế độ hoạt động) | Thực tế tuần (OOS) | Ghi chú |",
            "| :--- | :---: | :---: | :--- |",
            f"| Return % | `{ivw.get('expected_is_avg_return_pct', 0.0):+.2f}%` | `{ivw.get('weekly_oos_return_pct', 0.0):+.2f}%` | Chênh lệch: `{ivw.get('return_gap_pct', 0.0):+.2f}%` |",
            f"| Profit Factor | `{ivw.get('expected_is_avg_pf', 0.0):.2f}` | `{ivw.get('weekly_oos_pf', 0.0):.2f}` | Số chế độ active trong map: `{ivw.get('active_regimes_in_policy', 0)}/{ivw.get('total_regimes_in_policy', 0)}` |",
            "",
            "## 3. Phân Rã Theo Chế Độ Thị Trường & Kiểm Toán Cổng CASH",
            "| Chế độ | Thời gian (%) | Chiến lược trong Policy | Số lệnh | Return (%) | Net PnL ($) | PF |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in report_dict.get("per_regime_breakdown") or []:
        lines.append(
            f"| `{r['regime']}` | {r['time_share_pct']:.1f}% ({r['bars_count']}) | `{r['policy_strategy']}` | {r['trades']} | {r['regime_return_pct']:+.2f}% | {r['net_pnl']:+.2f} | {r['profit_factor']:.2f} |"
        )
    lines.append("")
    lines.append(
        f"- **Kiểm toán Cổng CASH:** Đứng ngoài `{cash['cash_bars']}/{report_dict['eval_bars']}` nến (**{cash['cash_time_share_pct']:.1f}%** thời gian), biên độ giá trong vùng CASH: `{cash['cash_price_move_pct']:+.2f}%`."
    )

    lines.extend(
        [
            "",
            "## 4. Đối Chiếu 15 Chiến Lược Trong Tuần (Counterfactual Leaderboard — Top 7)",
            "| Hạng | Chiến lược | Họ | Return tuần (%) | PF | Max DD (%) | Số lệnh |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for idx, c in enumerate((report_dict.get("counterfactual_leaderboard") or [])[:7], start=1):
        lines.append(
            f"| #{idx} | `{c['strategy_name']}` | `{c['family']}` | {c['total_return_pct']:+.2f}% | {c['profit_factor']:.2f} | {c['max_drawdown_pct']:.2f}% | {c['total_trades']} |"
        )

    missed = report_dict.get("missed_opportunities") or []
    if missed:
        lines.extend(
            [
                "",
                "### Cơ hội bỏ lỡ theo chế độ (Missed Opportunities)",
                "| Chế độ | Policy hiện tại (Return %) | Ứng viên tốt nhất tuần này (Return %) | Chênh lệch |",
                "| :--- | :--- | :--- | :---: |",
            ]
        )
        for mo in missed:
            lines.append(
                f"| `{mo['regime']}` | `{mo['policy_strategy']}` ({mo['policy_return_pct']:+.2f}%) | `{mo['best_alt_strategy']}` ({mo['best_alt_return_pct']:+.2f}%) | **+{mo['gap_pct']:.2f}%** |"
            )

    lines.extend(
        [
            "",
            "## 5. Sức Khỏe Detector & Lý Do Đóng Lệnh (SL / TP)",
            f"- **Detector:** `{det['switches']}` lần đổi chế độ, trung bình `{det['avg_segment_bars']}` nến/đoạn, tỷ lệ nhiễu ngắn (≤ 3 nến): **`{det['whipsaw_rate_pct']:.1f}%`**.",
            f"- **Đóng lệnh:** `{ex['total_trades']}` lệnh | Dính `STOP_LOSS`: **{ex['stop_loss_rate_pct']:.1f}%** | Chạm `TAKE_PROFIT`: **{ex['take_profit_rate_pct']:.1f}%**.",
        ]
    )
    if ex.get("by_reason"):
        lines.append("")
        lines.append("| Lý do đóng | Số lệnh | Tỷ trọng (%) | Tổng PnL ($) | PnL TB / lệnh ($) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for br in ex["by_reason"]:
            lines.append(
                f"| `{br['reason']}` | {br['count']} | {br['share_pct']:.1f}% | {br['total_net_pnl']:+.2f} | {br['avg_net_pnl']:+.2f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "*Ghi chú chống Overfitting: Chỉ tinh chỉnh tham số Engine/Trainer khi cùng một cờ chẩn đoán lặp lại trong 3–4 tuần liên tiếp, và luôn xác minh lại qua Walk-Forward OOS.*",
            "",
        ]
    )
    return "\n".join(lines)


def generate_weekly_regime_report(
    market_data: pd.DataFrame,
    policy_map: RegimePolicyMap,
    *,
    dataset_id: str = "dataset",
    engine_config: EngineConfig | None = None,
    report_config: WeeklyReportConfig | None = None,
    counterfactual_candidates: Sequence[CandidateStrategySpec] | None = None,
) -> WeeklyRegimeReport:
    """Run a 5-pillar weekly audit for `policy_map` strictly on the latest target week."""
    if market_data is None or market_data.empty:
        raise ValueError("market_data không được rỗng.")

    rcfg = report_config if report_config is not None else WeeklyReportConfig()
    ecfg = engine_config if engine_config is not None else EngineConfig()

    df = market_data.copy().reset_index(drop=True)
    times = pd.to_datetime(df["time"])
    end_ts = pd.Timestamp(times.iloc[-1])
    cutoff_ts = end_ts - pd.Timedelta(days=int(rcfg.days))

    eval_mask = times >= cutoff_ts
    eval_indices = np.flatnonzero(eval_mask.to_numpy())
    if len(eval_indices) < 10:
        # Fallback for short synthetic datasets: evaluate the last 30% of bars
        eval_start_global = max(1, int(len(df) * 0.70))
    else:
        eval_start_global = int(eval_indices[0])
        if eval_start_global == 0 and len(df) > 40:
            eval_start_global = max(1, int(len(df) * 0.50))

    slice_start = max(0, eval_start_global - int(rcfg.warmup_bars))
    work_df = df.iloc[slice_start:].copy().reset_index(drop=True)
    trade_start_idx = eval_start_global - slice_start
    warmup_used = trade_start_idx

    # 1. Run RegimeAdaptiveStrategy on work_df with trading strictly starting at trade_start_idx
    meta_strat = RegimeAdaptiveStrategy(
        policy_map=policy_map,
        transition_policy=rcfg.transition_policy,
        record_decision_log=True,
    )
    res = BacktestEngine(ecfg).run(work_df, meta_strat, trade_start=trade_start_idx)
    eval_win = extract_evaluation_window(res, start_index=trade_start_idx)
    weekly_metrics, _ = compute_evaluation_metrics(res, window=eval_win, config=ecfg)

    # 2. Detect regimes causally over work_df, then slice strictly to evaluation window
    det = CausalRegimeDetector(policy_map.detector_config)
    rdf_full = det.detect_frame(work_df)
    rdf_eval = rdf_full.iloc[trade_start_idx:].copy().reset_index(drop=True)
    rdf_eval["_time_dt"] = pd.to_datetime(rdf_eval["time"])

    # Per-regime stats using ENTRY_TIME attribution on the evaluation window
    ret_df = compute_return_series(
        eval_win.anchored_equity_df,
        ledger_df=eval_win.evaluation_ledger_df,
        initial_balance=float(eval_win.anchor_equity),
    )
    ret_df["_time_dt"] = pd.to_datetime(ret_df["time"])
    merged = pd.merge(
        rdf_eval[["_time_dt", "time", "stable_regime", "close"]],
        ret_df[["_time_dt", "twr_return"]],
        on="_time_dt",
        how="inner",
    )
    reg_stats_df = _aggregate_regime_stats(
        merged,
        eval_win.evaluation_trades_df,
        "stable_regime",
        trade_attribution="ENTRY_TIME",
    )

    per_regime_rows: list[dict[str, Any]] = []
    cash_bars = 0
    cash_closes: list[float] = []
    for _, row in reg_stats_df.iterrows():
        reg_name = str(row["regime"])
        p_entry = policy_map.policy_by_regime.get(reg_name)
        pol_strat = p_entry.strategy_name if (p_entry and p_entry.strategy_name) else "CASH"
        pf_val = float(row["profit_factor"])
        if not math.isfinite(pf_val):
            pf_val = 0.0
        b_cnt = int(row["bars_count"])
        if pol_strat == "CASH":
            cash_bars += b_cnt
            sub_c = merged.loc[merged["stable_regime"] == reg_name, "close"].astype(float).tolist()
            cash_closes.extend(sub_c)
        per_regime_rows.append(
            {
                "regime": reg_name,
                "bars_count": b_cnt,
                "time_share_pct": round(float(row["time_share_pct"]), 2),
                "policy_strategy": pol_strat,
                "trades": int(row["trades"]),
                "wins": int(row["wins"]),
                "losses": int(row["losses"]),
                "win_rate_pct": round(float(row["win_rate_pct"]), 2),
                "regime_return_pct": round(float(row["regime_return_pct"]), 4),
                "net_pnl": round(float(row["net_pnl"]), 4),
                "profit_factor": round(pf_val, 4),
                "max_drawdown_pct": round(float(row["max_drawdown_pct"]), 4),
            }
        )

    eval_bars = int(len(rdf_eval))
    cash_share_pct = round((cash_bars / eval_bars * 100.0) if eval_bars > 0 else 0.0, 2)
    cash_price_move_pct = (
        round((max(cash_closes) - min(cash_closes)) / min(cash_closes) * 100.0, 2)
        if len(cash_closes) >= 2 and min(cash_closes) > 0
        else 0.0
    )
    cash_audit = {
        "cash_bars": cash_bars,
        "cash_time_share_pct": cash_share_pct,
        "cash_price_move_pct": cash_price_move_pct,
    }

    # 3. Counterfactual leaderboard: run all candidate strategies strictly on the same week
    cand_list = (
        list(counterfactual_candidates)
        if counterfactual_candidates is not None
        else default_strategy_candidates(rcfg.counterfactual_preset)
    )
    jobs = [
        BacktestJob(
            job_id=spec.candidate_id,
            market_data=work_df,
            strategy_name=spec.strategy_name,
            strategy_params=dict(spec.params),
            config=ecfg,
            trade_start=trade_start_idx,
        )
        for spec in cand_list
    ]
    runner = ParallelBacktestRunner(
        max_workers=rcfg.max_workers,
        backend=rcfg.backend,
        fail_fast=False,
    )
    job_results = runner.run(jobs)
    spec_by_id = {c.candidate_id: c for c in cand_list}

    leaderboard: list[dict[str, Any]] = []
    alt_regime_returns: dict[str, list[tuple[str, float]]] = {}
    for jr in job_results:
        if not jr.success or jr.result is None:
            continue
        spec = spec_by_id[jr.job_id]
        c_win = extract_evaluation_window(jr.result, start_index=trade_start_idx)
        c_metrics, _ = compute_evaluation_metrics(jr.result, window=c_win, config=ecfg)
        c_pf = float(c_metrics.get("profit_factor", 0.0) or 0.0)
        if not math.isfinite(c_pf):
            c_pf = 0.0
        leaderboard.append(
            {
                "candidate_id": spec.candidate_id,
                "strategy_name": spec.strategy_name,
                "family": spec.family,
                "total_return_pct": round(float(c_metrics.get("total_return_pct", 0.0) or 0.0), 4),
                "profit_factor": round(c_pf, 4),
                "max_drawdown_pct": round(float(c_metrics.get("max_drawdown_pct", 0.0) or 0.0), 4),
                "total_trades": int(c_metrics.get("total_trades", 0) or 0),
            }
        )
        # Per-regime counterfactual return for missed-opportunity detection
        c_ret = compute_return_series(
            c_win.anchored_equity_df,
            ledger_df=c_win.evaluation_ledger_df,
            initial_balance=float(c_win.anchor_equity),
        )
        c_ret["_time_dt"] = pd.to_datetime(c_ret["time"])
        c_merged = pd.merge(
            rdf_eval[["_time_dt", "stable_regime"]],
            c_ret[["_time_dt", "twr_return"]],
            on="_time_dt",
            how="inner",
        )
        for reg_lbl, grp in c_merged.groupby("stable_regime"):
            arr = grp["twr_return"].astype(float).to_numpy()
            arr = arr[np.isfinite(arr)]
            r_pct = float((np.prod(1.0 + arr) - 1.0) * 100.0) if len(arr) > 0 else 0.0
            alt_regime_returns.setdefault(str(reg_lbl), []).append((spec.strategy_name, r_pct))

    leaderboard.sort(key=lambda x: (x["total_return_pct"], x["profit_factor"]), reverse=True)

    missed_opportunities: list[dict[str, Any]] = []
    for r in per_regime_rows:
        reg_name = r["regime"]
        if reg_name == MarketRegime.UNKNOWN.value:
            continue
        alts = alt_regime_returns.get(reg_name) or []
        if not alts:
            continue
        best_alt_name, best_alt_ret = max(alts, key=lambda pair: pair[1])
        gap = best_alt_ret - float(r["regime_return_pct"])
        if gap >= 0.5 and best_alt_name != r["policy_strategy"]:
            missed_opportunities.append(
                {
                    "regime": reg_name,
                    "policy_strategy": r["policy_strategy"],
                    "policy_return_pct": round(float(r["regime_return_pct"]), 4),
                    "best_alt_strategy": best_alt_name,
                    "best_alt_return_pct": round(float(best_alt_ret), 4),
                    "gap_pct": round(float(gap), 4),
                }
            )
    missed_opportunities.sort(key=lambda x: x["gap_pct"], reverse=True)

    # 4. Detector health & 5. Exit diagnostics
    detector_health = _compute_detector_health(rdf_eval["stable_regime"].astype(str).tolist())
    exit_diagnostics = _compute_exit_diagnostics(eval_win.evaluation_trades_df)

    # IS vs Weekly comparison
    active_entries = [e for e in policy_map.policy_by_regime.values() if not e.is_cash]
    exp_is_ret = float(np.mean([e.train_return_pct for e in active_entries])) if active_entries else 0.0
    exp_is_pf = float(np.mean([e.train_profit_factor for e in active_entries])) if active_entries else 0.0
    wk_ret = float(weekly_metrics.get("total_return_pct", 0.0) or 0.0)
    wk_pf = float(weekly_metrics.get("profit_factor", 0.0) or 0.0)
    if not math.isfinite(wk_pf):
        wk_pf = 0.0
    is_vs_weekly = {
        "active_regimes_in_policy": len(active_entries),
        "total_regimes_in_policy": len(policy_map.policy_by_regime),
        "expected_is_avg_return_pct": round(exp_is_ret, 4),
        "expected_is_avg_pf": round(exp_is_pf, 4),
        "weekly_oos_return_pct": round(wk_ret, 4),
        "weekly_oos_pf": round(wk_pf, 4),
        "return_gap_pct": round(wk_ret - exp_is_ret, 4),
    }

    # Diagnostic flags for AI
    flags: list[dict[str, Any]] = []
    total_trades = int(weekly_metrics.get("total_trades", 0) or 0)
    if total_trades == 0:
        flags.append(
            {
                "code": "ZERO_TRADES_WEEK",
                "severity": "WARN",
                "message": "Không có lệnh nào được thực thi trong tuần đánh giá. Kiểm tra cổng CASH hoặc điều kiện vào lệnh quá chặt.",
            }
        )
    if cash_share_pct >= 40.0:
        flags.append(
            {
                "code": "HIGH_CASH_SHARE",
                "severity": "WARN",
                "message": f"Tỷ lệ thời gian đứng ngoài CASH đạt {cash_share_pct:.1f}% (≥ 40%). Cân nhắc thử all_15 hoặc TREND_ONLY nếu tình trạng lặp lại 3–4 tuần.",
            }
        )
    if total_trades >= 3 and exit_diagnostics["stop_loss_rate_pct"] >= 65.0:
        flags.append(
            {
                "code": "HIGH_SL_HIT_RATE",
                "severity": "WARN",
                "message": f"{exit_diagnostics['stop_loss_rate_pct']:.1f}% lệnh đóng do chạm STOP_LOSS. Cân nhắc kiểm tra xem SL có quá sát nhiễu nến không.",
            }
        )
    if total_trades >= 5 and wk_pf < 0.8:
        flags.append(
            {
                "code": "LOW_PROFIT_FACTOR",
                "severity": "WARN",
                "message": f"Profit Factor tuần chỉ đạt {wk_pf:.2f} (< 0.80) trên {total_trades} lệnh (Return {wk_ret:+.2f}%). Cần theo dõi nếu lặp lại 2–3 tuần.",
            }
        )
    if total_trades >= 5 and exit_diagnostics["take_profit_rate_pct"] == 0.0 and exit_diagnostics["stop_loss_rate_pct"] >= 50.0:
        flags.append(
            {
                "code": "ZERO_TP_HIT_RATE",
                "severity": "WARN",
                "message": (
                    f"0.0% lệnh chạm TAKE_PROFIT trong khi {exit_diagnostics['stop_loss_rate_pct']:.1f}% chạm STOP_LOSS. "
                    "Mức TP hiện tại có thể đặt quá xa so với thời gian giữ lệnh thực tế của chiến lược."
                ),
            }
        )
    avg_win = float(weekly_metrics.get("avg_win", 0.0) or 0.0)
    avg_loss = abs(float(weekly_metrics.get("avg_loss", 0.0) or 0.0))
    if total_trades >= 5 and avg_win > 0.0 and avg_loss >= 2.5 * avg_win:
        flags.append(
            {
                "code": "PAYOFF_INVERSION",
                "severity": "WARN",
                "message": f"Lỗ trung bình ({avg_loss:.2f}$) lớn hơn {avg_loss / avg_win:.1f}× lãi trung bình ({avg_win:.2f}$): lệnh lãi đang bị cắt sớm bởi STRATEGY_EXIT trong khi lệnh thua chịu trọn SL.",
            }
        )
    if detector_health["segments_count"] >= 4 and detector_health["whipsaw_rate_pct"] >= 35.0:
        flags.append(
            {
                "code": "DETECTOR_WHIPSAW",
                "severity": "INFO",
                "message": f"Tỷ lệ đoạn chế độ ngắn (≤ 3 nến) đạt {detector_health['whipsaw_rate_pct']:.1f}%. Cân nhắc tăng min_confirm_bars (Hysteresis).",
            }
        )
    if missed_opportunities and missed_opportunities[0]["gap_pct"] >= 1.0:
        top_mo = missed_opportunities[0]
        flags.append(
            {
                "code": "MISSED_OPPORTUNITY",
                "severity": "INFO",
                "message": (
                    f"Ở chế độ {top_mo['regime']}, chiến lược {top_mo['best_alt_strategy']} đạt "
                    f"{top_mo['best_alt_return_pct']:+.2f}% (hơn {top_mo['policy_strategy']} +{top_mo['gap_pct']:.2f}%)."
                ),
            }
        )

    iso_cal = end_ts.isocalendar()
    week_label = f"{iso_cal.year}-W{iso_cal.week:02d}"
    report_id = f"weekly_regime_{_safe_slug(dataset_id)}_{week_label}"
    eval_start_str = pd.Timestamp(rdf_eval["time"].iloc[0]).isoformat()
    eval_end_str = pd.Timestamp(rdf_eval["time"].iloc[-1]).isoformat()

    report = WeeklyRegimeReport(
        report_id=report_id,
        dataset_id=dataset_id,
        week_label=week_label,
        eval_start=eval_start_str,
        eval_end=eval_end_str,
        eval_bars=eval_bars,
        warmup_bars_used=warmup_used,
        summary_metrics=sanitize_for_json(weekly_metrics),
        is_vs_weekly=is_vs_weekly,
        per_regime_breakdown=per_regime_rows,
        cash_audit=cash_audit,
        counterfactual_leaderboard=leaderboard,
        missed_opportunities=missed_opportunities,
        detector_health=detector_health,
        exit_diagnostics=exit_diagnostics,
        diagnostic_flags=flags,
        markdown="",
        metadata={
            "generated_at": pd.Timestamp.now("UTC").isoformat(),
            "days": int(rcfg.days),
            "transition_policy": rcfg.transition_policy.value,
            "counterfactual_preset": rcfg.counterfactual_preset,
            "policy_metadata": sanitize_for_json(policy_map.metadata),
        },
    )
    report.markdown = _render_markdown(report.to_dict())

    if rcfg.save_files:
        out_dir = (
            Path(rcfg.reports_dir)
            if rcfg.reports_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "weekly"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        j_path = out_dir / f"{report_id}.json"
        m_path = out_dir / f"{report_id}.md"
        report.json_path = str(j_path)
        report.md_path = str(m_path)
        payload_out = report.to_dict()
        payload_out["markdown"] = report.markdown
        j_path.write_text(json.dumps(payload_out, indent=2, ensure_ascii=False), encoding="utf-8")
        m_path.write_text(report.markdown, encoding="utf-8")

    return report


def list_saved_weekly_reports(reports_dir: Path | str) -> list[dict[str, Any]]:
    """Return metadata summaries of saved weekly reports sorted newest-first."""
    base = Path(reports_dir)
    if not base.exists():
        return []
    items: list[dict[str, Any]] = []
    for jf in sorted(base.glob("weekly_regime_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = data.get("summary_metrics") or {}
        items.append(
            {
                "report_id": data.get("report_id", jf.stem),
                "dataset_id": data.get("dataset_id", ""),
                "week_label": data.get("week_label", ""),
                "eval_start": data.get("eval_start", ""),
                "eval_end": data.get("eval_end", ""),
                "eval_bars": int(data.get("eval_bars", 0)),
                "total_return_pct": float(m.get("total_return_pct", 0.0) or 0.0),
                "profit_factor": float(m.get("profit_factor", 0.0) or 0.0),
                "max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0) or 0.0),
                "total_trades": int(m.get("total_trades", 0) or 0),
                "cash_time_share_pct": float((data.get("cash_audit") or {}).get("cash_time_share_pct", 0.0) or 0.0),
                "flags": [f.get("code") for f in (data.get("diagnostic_flags") or [])],
                "generated_at": (data.get("metadata") or {}).get("generated_at", ""),
                "json_path": str(jf),
                "md_path": str(jf.with_suffix(".md")),
            }
        )
    return items


def summarize_multi_week_reports(reports_dir: Path | str, limit: int = 4) -> dict[str, Any]:
    """Aggregate up to `limit` most recent weekly reports into an AI-ready review digest."""
    items = list_saved_weekly_reports(reports_dir)[: max(1, int(limit))]
    if not items:
        return {
            "weeks_count": 0,
            "ready_for_tuning": False,
            "recurring_flags": {},
            "weeks": [],
            "ai_prompt_markdown": "Chưa có báo cáo tuần nào được lưu.",
        }

    flag_counts: dict[str, int] = {}
    for it in items:
        for code in it.get("flags") or []:
            flag_counts[code] = flag_counts.get(code, 0) + 1

    recurring = {k: v for k, v in sorted(flag_counts.items(), key=lambda x: x[1], reverse=True) if v >= 2}
    ready = len(items) >= 3

    md_lines = [
        f"# Tổng Hợp Đa Tuần ({len(items)} tuần gần nhất) — Dành Cho AI Review Engine",
        "",
        f"- **Đủ mẫu để tinh chỉnh Engine (≥ 3 tuần):** `{'CÓ' if ready else 'CHƯA (nên tích lũy thêm)'}`",
        f"- **Cờ lặp lại nhiều tuần (≥ 2 lần):** `{recurring if recurring else 'Không có'}`",
        "",
        "| Tuần | Dataset | Return (%) | PF | Max DD (%) | Số lệnh | CASH (%) | Cờ chẩn đoán |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for it in items:
        f_str = ", ".join(it["flags"]) if it["flags"] else "HEALTHY"
        md_lines.append(
            f"| `{it['week_label']}` | `{it['dataset_id']}` | {it['total_return_pct']:+.2f}% | {it['profit_factor']:.2f} | {it['max_drawdown_pct']:.2f}% | {it['total_trades']} | {it['cash_time_share_pct']:.1f}% | `{f_str}` |"
        )
    md_lines.extend(
        [
            "",
            "### Yêu cầu phân tích cho AI",
            "1. Chỉ ra lỗi hệ thống lặp lại qua nhiều tuần (Detector, Trainer CASH Gate, Chiến lược, hay SL/TP).",
            "2. Đề xuất tối đa 1–2 thay đổi nhỏ có cơ sở định lượng rõ ràng.",
            "3. Chỉ định bài kiểm định Walk-Forward OOS tương ứng để xác minh bản mới thắng bản cũ.",
        ]
    )
    return {
        "weeks_count": len(items),
        "ready_for_tuning": ready,
        "recurring_flags": recurring,
        "weeks": items,
        "ai_prompt_markdown": "\n".join(md_lines),
    }
