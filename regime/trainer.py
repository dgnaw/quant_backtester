"""In-Sample Regime Strategy Trainer producing serializable RegimePolicyMap."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from quant_backtester.analytics.returns import compute_return_series
from quant_backtester.config import EngineConfig
from quant_backtester.runtime.parallel import BacktestJob, ParallelBacktestRunner
from quant_backtester.validation.regime_analysis import _aggregate_regime_stats

from .detector import CausalRegimeDetector
from .models import (
    CandidateStrategySpec,
    MarketRegime,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyEntry,
    RegimePolicyMap,
)


def default_strategy_candidates(preset: str = "core_7") -> list[CandidateStrategySpec]:
    """Return built-in candidate strategy presets spanning all 7 trading families."""
    key = str(preset).strip().lower()
    core_7 = [
        CandidateStrategySpec("trend_ema", "ema_trend", {"fast_period": 12, "slow_period": 36, "adx_threshold": 18.0}, "TREND"),
        CandidateStrategySpec("range_rsi_bb", "rsi_bollinger_range", {"window": 20, "std_multiplier": 1.8, "adx_max_threshold": 28.0}, "RANGE"),
        CandidateStrategySpec("momentum_macd", "macd_momentum", {"fast_period": 10, "slow_period": 24, "roc_threshold": 0.2}, "MOMENTUM"),
        CandidateStrategySpec("breakout_atr_vol", "atr_volume_breakout", {"lookback_period": 16, "min_candle_atr": 1.0, "min_volume_ratio": 1.0}, "BREAKOUT"),
        CandidateStrategySpec("pullback_ema_rsi", "ema_rsi_pullback", {"fast_period": 12, "slow_period": 36, "rsi_period": 3, "adx_min_threshold": 15.0}, "PULLBACK"),
        CandidateStrategySpec("gap_fade", "gap_fade", {"atr_period": 14, "min_gap_atr": 0.4, "max_gap_atr": 3.0}, "GAP"),
        CandidateStrategySpec("scalp_vwap_ema", "vwap_ema_scalper", {"vwap_period": 16, "fast_period": 5, "slow_period": 13, "min_atr_pct": 0.0003}, "SCALPING"),
    ]
    if key == "core_7":
        return core_7
    if key == "all_15":
        return core_7 + [
            CandidateStrategySpec("trend_donchian", "donchian_breakout", {"entry_period": 20, "exit_period": 10}, "TREND"),
            CandidateStrategySpec("range_bollinger", "mean_reversion", {"window": 20, "std_multiplier": 2.0}, "RANGE"),
            CandidateStrategySpec("range_sr_box", "sr_box_range", {"lookback_period": 20, "adx_max_threshold": 28.0}, "RANGE"),
            CandidateStrategySpec("momentum_squeeze", "squeeze_momentum", {"bb_period": 16, "min_squeeze_bars": 2}, "MOMENTUM"),
            CandidateStrategySpec("breakout_pending_stop", "pending_stop_breakout", {"box_period": 14, "expire_after_bars": 3}, "BREAKOUT"),
            CandidateStrategySpec("pullback_limit_ema", "limit_ema_pullback", {"fast_period": 12, "slow_period": 36, "expire_after_bars": 3}, "PULLBACK"),
            CandidateStrategySpec("gap_and_go", "gap_and_go", {"atr_period": 14, "min_gap_atr": 0.5}, "GAP"),
            CandidateStrategySpec("scalp_wick_limit", "wick_rejection_scalper", {"vwap_period": 16, "max_holding_bars": 3}, "SCALPING"),
        ]
    if key == "xauusd_m15":
        return [
            CandidateStrategySpec("trend_ema", "ema_trend", {"fast_period": 12, "slow_period": 36, "adx_threshold": 18.0}, "TREND"),
            CandidateStrategySpec("pullback_ema_rsi", "ema_rsi_pullback", {"fast_period": 12, "slow_period": 36, "rsi_period": 3, "adx_min_threshold": 15.0}, "PULLBACK"),
            CandidateStrategySpec("pullback_limit_ema", "limit_ema_pullback", {"fast_period": 12, "slow_period": 36, "expire_after_bars": 3}, "PULLBACK"),
            CandidateStrategySpec("breakout_atr_vol", "atr_volume_breakout", {"lookback_period": 16, "min_candle_atr": 1.0, "min_volume_ratio": 1.0}, "BREAKOUT"),
            CandidateStrategySpec("breakout_pending_stop", "pending_stop_breakout", {"box_period": 14, "expire_after_bars": 3}, "BREAKOUT"),
            CandidateStrategySpec("momentum_macd", "macd_momentum", {"fast_period": 10, "slow_period": 24, "roc_threshold": 0.2}, "MOMENTUM"),
            CandidateStrategySpec("range_rsi_bb", "rsi_bollinger_range", {"window": 20, "std_multiplier": 1.8, "adx_max_threshold": 28.0}, "RANGE"),
        ]
    raise ValueError(f"Preset '{preset}' không hợp lệ. Chọn 'core_7', 'all_15', hoặc 'xauusd_m15'.")


@dataclass(frozen=True)
class RegimeTrainerConfig:
    """Configuration for empirical in-sample strategy selection per market regime."""

    objective: str = "COMPOSITE"  # COMPOSITE | RETURN | PROFIT_FACTOR | SHARPE_PROXY
    min_trades_per_regime: int = 1
    min_score_to_trade: float = 0.0
    drawdown_penalty: float = 0.5
    allow_cash_regime: bool = True
    fallback_to_trend_regime: bool = True
    max_workers: int | None = None
    backend: str = "thread"

    def __post_init__(self) -> None:
        obj = str(self.objective).strip().upper()
        if obj not in {"COMPOSITE", "RETURN", "PROFIT_FACTOR", "SHARPE_PROXY"}:
            raise ValueError(f"objective '{self.objective}' không được hỗ trợ.")
        object.__setattr__(self, "objective", obj)
        if self.min_trades_per_regime < 0:
            raise ValueError("min_trades_per_regime phải >= 0.")


def _score_regime_row(row: Mapping[str, Any], cfg: RegimeTrainerConfig) -> float:
    ret_pct = float(row.get("regime_return_pct", 0.0) or 0.0)
    max_dd = abs(float(row.get("max_drawdown_pct", 0.0) or 0.0))
    pf = float(row.get("profit_factor", 0.0) or 0.0)
    if not math.isfinite(pf):
        pf = 3.0 if ret_pct > 0.0 else 0.0
    pf_capped = min(pf, 5.0)

    if cfg.objective == "RETURN":
        return ret_pct
    if cfg.objective == "PROFIT_FACTOR":
        return pf_capped - 1.0
    if cfg.objective == "SHARPE_PROXY":
        return ret_pct / max(max_dd, 0.5)
    # COMPOSITE: reward return & profit factor while penalizing drawdown
    pf_bonus = (pf_capped - 1.0) * 0.5 if pf_capped > 0.0 else 0.0
    return ret_pct - float(cfg.drawdown_penalty) * max_dd + pf_bonus


def _parent_trend_regime(combined_regime: str) -> str | None:
    if combined_regime.startswith("BULL_"):
        return MarketRegime.BULL_TREND.value
    if combined_regime.startswith("BEAR_"):
        return MarketRegime.BEAR_TREND.value
    if combined_regime.startswith("SIDEWAYS_"):
        return MarketRegime.SIDEWAYS_RANGE.value
    return None


class RegimeStrategyTrainer:
    """Evaluates candidate strategies in parallel on In-Sample data and builds a RegimePolicyMap."""

    def __init__(
        self,
        detector_config: RegimeDetectorConfig | None = None,
        trainer_config: RegimeTrainerConfig | None = None,
    ) -> None:
        self.detector_config = detector_config if detector_config is not None else RegimeDetectorConfig()
        self.trainer_config = trainer_config if trainer_config is not None else RegimeTrainerConfig()
        self.detector = CausalRegimeDetector(self.detector_config)

    def fit(
        self,
        train_data: pd.DataFrame,
        candidates: Sequence[CandidateStrategySpec] | None = None,
        engine_config: EngineConfig | None = None,
    ) -> RegimePolicyMap:
        """Train regime-to-strategy mapping strictly on `train_data` (In-Sample)."""
        if train_data is None or train_data.empty:
            raise ValueError("train_data không được rỗng.")

        cand_list = list(candidates) if candidates is not None else default_strategy_candidates("core_7")
        if not cand_list:
            raise ValueError("Danh sách candidates không được rỗng.")

        cfg = engine_config if engine_config is not None else EngineConfig()
        labeled = self.detector.detect_frame(train_data)
        labeled["_time_dt"] = pd.to_datetime(labeled["time"])

        # 1. Run all candidate strategies independently in parallel on train_data
        jobs = [
            BacktestJob(
                job_id=spec.candidate_id,
                market_data=train_data,
                strategy_name=spec.strategy_name,
                strategy_params=dict(spec.params),
                config=cfg,
            )
            for spec in cand_list
        ]
        runner = ParallelBacktestRunner(
            max_workers=self.trainer_config.max_workers,
            backend=self.trainer_config.backend,
            fail_fast=False,
        )
        job_results = runner.run(jobs)
        spec_by_id = {c.candidate_id: c for c in cand_list}

        # 2. Aggregate per-regime performance for each successful candidate
        eval_rows: list[dict[str, Any]] = []
        trend_eval_rows: list[dict[str, Any]] = []
        init_bal = float(cfg.account.initial_balance)

        for jr in job_results:
            if not jr.success or jr.result is None:
                continue
            spec = spec_by_id[jr.job_id]
            res = jr.result
            ret_df = compute_return_series(res.equity, ledger_df=res.ledger, initial_balance=init_bal)
            ret_df["_time_dt"] = pd.to_datetime(ret_df["time"])
            merged = pd.merge(
                labeled[["_time_dt", "time", "stable_regime", "trend_regime"]],
                ret_df[["_time_dt", "twr_return"]],
                on="_time_dt",
                how="inner",
            )

            # Use ENTRY_TIME attribution during training so the strategy that opens
            # a trade inside regime R owns its PnL & Profit Factor.
            reg_stats = _aggregate_regime_stats(merged, res.trades, "stable_regime", trade_attribution="ENTRY_TIME")
            for _, r in reg_stats.iterrows():
                reg_name = str(r["regime"])
                if reg_name == MarketRegime.UNKNOWN.value:
                    continue
                row_dict = dict(r)
                score = _score_regime_row(row_dict, self.trainer_config)
                eval_rows.append(
                    {
                        "regime": reg_name,
                        "candidate_id": spec.candidate_id,
                        "strategy_name": spec.strategy_name,
                        "family": spec.family,
                        "score": score,
                        "trades": int(r["trades"]),
                        "net_pnl": float(r["net_pnl"]),
                        "regime_return_pct": float(r["regime_return_pct"]),
                        "profit_factor": float(r["profit_factor"]) if math.isfinite(float(r["profit_factor"])) else 0.0,
                        "max_drawdown_pct": float(r["max_drawdown_pct"]),
                    }
                )

            t_stats = _aggregate_regime_stats(merged, res.trades, "trend_regime", trade_attribution="ENTRY_TIME")
            for _, r in t_stats.iterrows():
                t_name = str(r["regime"])
                if t_name == MarketRegime.UNKNOWN.value:
                    continue
                row_dict = dict(r)
                score = _score_regime_row(row_dict, self.trainer_config)
                trend_eval_rows.append(
                    {
                        "regime": t_name,
                        "candidate_id": spec.candidate_id,
                        "strategy_name": spec.strategy_name,
                        "family": spec.family,
                        "score": score,
                        "trades": int(r["trades"]),
                        "net_pnl": float(r["net_pnl"]),
                        "regime_return_pct": float(r["regime_return_pct"]),
                        "profit_factor": float(r["profit_factor"]) if math.isfinite(float(r["profit_factor"])) else 0.0,
                        "max_drawdown_pct": float(r["max_drawdown_pct"]),
                    }
                )

        training_table = pd.DataFrame(eval_rows)
        trend_table = pd.DataFrame(trend_eval_rows)

        # Determine target regime universe
        if self.detector_config.granularity == RegimeGranularity.TREND_ONLY:
            target_regimes = [
                MarketRegime.BULL_TREND.value,
                MarketRegime.BEAR_TREND.value,
                MarketRegime.SIDEWAYS_RANGE.value,
            ]
        else:
            target_regimes = [
                MarketRegime.BULL_LOW_VOL.value,
                MarketRegime.BULL_HIGH_VOL.value,
                MarketRegime.BEAR_LOW_VOL.value,
                MarketRegime.BEAR_HIGH_VOL.value,
                MarketRegime.SIDEWAYS_LOW_VOL.value,
                MarketRegime.SIDEWAYS_HIGH_VOL.value,
            ]

        policy_by_regime: dict[str, RegimePolicyEntry] = {}
        t_cfg = self.trainer_config

        def _pick_best(sub_df: pd.DataFrame) -> tuple[pd.Series | None, str]:
            """Return (best_row, status) where status is 'OK', 'INSUFFICIENT_TRADES', or 'CASH_REJECTED'."""
            if sub_df.empty:
                return None, "INSUFFICIENT_TRADES"
            qualified = sub_df[sub_df["trades"] >= int(t_cfg.min_trades_per_regime)]
            if qualified.empty:
                return None, "INSUFFICIENT_TRADES"
            if t_cfg.allow_cash_regime:
                min_score = float(t_cfg.min_score_to_trade)
                passing = qualified[qualified["score"] >= min_score]
                if min_score >= 0.0:
                    # When requiring non-negative edge, do not let pf_bonus push a net-losing
                    # candidate past the CASH gate.
                    passing = passing[
                        (passing["regime_return_pct"] >= 0.0)
                        & ((passing["trades"] == 0) | (passing["net_pnl"] > 0.0))
                    ]
                if passing.empty:
                    return None, "CASH_REJECTED"
                qualified = passing
            qualified = qualified.sort_values(
                by=["score", "regime_return_pct", "candidate_id"],
                ascending=[False, False, True],
            )
            return qualified.iloc[0], "OK"

        for reg in target_regimes:
            sub = training_table[training_table["regime"] == reg] if not training_table.empty else pd.DataFrame()
            best, status = _pick_best(sub)
            reason = "SELECTED_IN_SAMPLE"

            # Only fallback to parent trend regime when this sub-regime had insufficient
            # trade samples — NEVER bypass an explicit CASH gate rejection.
            if best is None and status == "INSUFFICIENT_TRADES" and t_cfg.fallback_to_trend_regime and not trend_table.empty:
                parent_t = _parent_trend_regime(reg)
                if parent_t is not None:
                    sub_parent = trend_table[trend_table["regime"] == parent_t]
                    best, parent_status = _pick_best(sub_parent)
                    if best is not None:
                        reason = f"FALLBACK_FROM_{parent_t}"
                    elif parent_status == "CASH_REJECTED":
                        status = "CASH_REJECTED"

            if best is None:
                cash_reason = "CASH_BELOW_MIN_SCORE" if status == "CASH_REJECTED" else "CASH_NO_QUALIFIED_STRATEGY"
                policy_by_regime[reg] = RegimePolicyEntry(
                    regime=reg,
                    selected_candidate_id=None,
                    strategy_name=None,
                    strategy_params={},
                    family="CASH",
                    score=0.0,
                    train_trades=0,
                    train_return_pct=0.0,
                    train_profit_factor=0.0,
                    train_max_drawdown_pct=0.0,
                    reason=cash_reason,
                )
            else:
                spec = spec_by_id[str(best["candidate_id"])]
                policy_by_regime[reg] = RegimePolicyEntry(
                    regime=reg,
                    selected_candidate_id=spec.candidate_id,
                    strategy_name=spec.strategy_name,
                    strategy_params=dict(spec.params),
                    family=spec.family,
                    score=float(best["score"]),
                    train_trades=int(best["trades"]),
                    train_return_pct=float(best["regime_return_pct"]),
                    train_profit_factor=float(best["profit_factor"]),
                    train_max_drawdown_pct=float(best["max_drawdown_pct"]),
                    reason=reason,
                )

        return RegimePolicyMap(
            policy_by_regime=policy_by_regime,
            candidates=cand_list,
            detector_config=self.detector_config,
            training_table=training_table,
            metadata={
                "train_bars": int(len(train_data)),
                "train_start": str(train_data["time"].iloc[0]),
                "train_end": str(train_data["time"].iloc[-1]),
                "objective": t_cfg.objective,
                "min_trades_per_regime": int(t_cfg.min_trades_per_regime),
                "min_score_to_trade": float(t_cfg.min_score_to_trade),
            },
        )
