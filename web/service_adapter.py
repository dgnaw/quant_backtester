"""Service adapter bridging Flask JSON payloads to quant_backtester core engines."""

from __future__ import annotations

import json
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure all 15 built-in strategies are imported and registered
import quant_backtester.strategies  # noqa: F401
from quant_backtester.analytics.drawdown import compute_drawdown_series
from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    FeeConfig,
    RiskConfig,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.engine import BacktestEngine, frame_to_signals
from quant_backtester.regime import (
    CausalRegimeDetector,
    RegimeAdaptiveStrategy,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyMap,
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    TransitionPolicy,
    WeeklyReportConfig,
    default_strategy_candidates,
    generate_weekly_regime_report,
    list_saved_weekly_reports,
    run_regime_adaptive_walk_forward,
    summarize_multi_week_reports,
)
from quant_backtester.results.serializer import sanitize_for_json
from quant_backtester.runtime.api import BacktestRequest, BacktestService
from quant_backtester.strategies.registry import StrategyRegistry
from quant_backtester.validation.lookahead import verify_no_lookahead
from quant_backtester.validation.walk_forward import WalkForwardMode
from quant_backtester.validation.warmup_guard import (
    compute_evaluation_metrics,
    extract_evaluation_window,
)

from .data_sources import DatasetStore
from .mt5_updater import run_mt5_update_bridge

_STRATEGY_FAMILIES: dict[str, tuple[str, str]] = {
    "ema_trend": ("TREND", "EMA Crossover + ADX Trend Following"),
    "donchian_breakout": ("TREND", "Donchian Channel Trend Breakout"),
    "mean_reversion": ("RANGE", "Z-Score Mean Reversion"),
    "rsi_bollinger_range": ("RANGE", "RSI + Bollinger Band Range"),
    "sr_box_range": ("RANGE", "Support / Resistance Box Range"),
    "macd_momentum": ("MOMENTUM", "MACD Histogram + ROC Momentum"),
    "squeeze_momentum": ("MOMENTUM", "Bollinger/Keltner Volatility Squeeze Momentum"),
    "atr_volume_breakout": ("BREAKOUT", "ATR Expansion + Volume Surge Breakout"),
    "pending_stop_breakout": ("BREAKOUT", "Pending Stop-Order Structure Breakout"),
    "ema_rsi_pullback": ("PULLBACK", "EMA Trend + RSI Pullback Continuation"),
    "limit_ema_pullback": ("PULLBACK", "Limit-Order EMA Pullback"),
    "gap_fade": ("GAP", "Opening Gap Mean-Reversion Fade"),
    "gap_and_go": ("GAP", "Opening Gap Continuation (Gap & Go)"),
    "vwap_ema_scalper": ("SCALPING", "Rolling VWAP + EMA Micro-Scalper"),
    "wick_rejection_scalper": ("SCALPING", "Candle Wick Rejection Micro-Scalper"),
}


def _ts_to_unix(val: Any) -> int:
    return int(pd.Timestamp(val).timestamp())


def _build_engine_config(raw: dict[str, Any] | None) -> EngineConfig:
    cfg = raw or {}
    sl_val = float(cfg["stop_loss_pct"]) if cfg.get("stop_loss_pct") not in (None, "") else 0.05
    tp_val = float(cfg["take_profit_pct"]) if cfg.get("take_profit_pct") not in (None, "") else 0.12
    return EngineConfig(
        account=AccountConfig(
            initial_balance=float(cfg.get("initial_balance", 10000.0)),
            leverage=float(cfg.get("leverage", 100.0)),
        ),
        risk=RiskConfig(
            stop_loss_pct=max(0.0, sl_val),
            take_profit_pct=max(0.0, tp_val),
        ),
        fee=FeeConfig(
            fee_rate_per_side=max(0.0, float(cfg.get("fee_rate", 0.0005))),
        ),
        slippage=SlippageConfig(
            slippage_rate=max(0.0, float(cfg.get("slippage_rate", 0.0002))),
        ),
        spread=SpreadConfig(
            spread_price=max(0.0, float(cfg.get("spread_pips", 0.0))),
        ),
        force_close_at_end=bool(cfg.get("force_close_at_end", True)),
    )


def _serialize_ohlcv(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        records.append(
            {
                "time": _ts_to_unix(row.time),
                "iso_time": pd.Timestamp(row.time).isoformat(),
                "open": round(float(row.open), 6),
                "high": round(float(row.high), 6),
                "low": round(float(row.low), 6),
                "close": round(float(row.close), 6),
                "volume": round(float(row.volume), 4),
            }
        )
    return records


def _serialize_equity_and_dd(equity_df: pd.DataFrame, initial_balance: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if equity_df is None or equity_df.empty:
        return [], []
    dd_df = compute_drawdown_series(equity_df, initial_balance=initial_balance)
    eq_series: list[dict[str, Any]] = []
    dd_series: list[dict[str, Any]] = []
    dd_vals = dd_df["drawdown_pct"].to_numpy(dtype=float) if "drawdown_pct" in dd_df.columns else np.zeros(len(equity_df))
    for i, row in enumerate(equity_df.itertuples(index=False)):
        t_unix = _ts_to_unix(row.time)
        eq_series.append({"time": t_unix, "value": round(float(row.equity), 4)})
        dd_val = float(dd_vals[i]) if i < len(dd_vals) and np.isfinite(dd_vals[i]) else 0.0
        dd_series.append({"time": t_unix, "value": round(-abs(dd_val), 4)})
    return eq_series, dd_series


def _serialize_trades_and_markers(trades_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if trades_df is None or trades_df.empty:
        return [], []
    trades: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    for idx, row in enumerate(trades_df.to_dict(orient="records"), start=1):
        side = str(row.get("direction") or row.get("side") or "LONG").upper()
        entry_t = row.get("entry_time")
        exit_t = row.get("exit_time")
        pnl = float(row.get("net_pnl", row.get("pnl", 0.0)) or 0.0)
        entry_px = float(row.get("entry_price", 0.0) or 0.0)
        exit_px = float(row.get("exit_price", 0.0) or 0.0)

        item = {
            "trade_no": idx,
            "side": side,
            "entry_time": pd.Timestamp(entry_t).isoformat() if pd.notna(entry_t) else None,
            "exit_time": pd.Timestamp(exit_t).isoformat() if pd.notna(exit_t) else None,
            "entry_price": round(entry_px, 6),
            "exit_price": round(exit_px, 6),
            "quantity": round(float(row.get("quantity", row.get("size", 0.0)) or 0.0), 6),
            "net_pnl": round(pnl, 4),
            "return_pct": round(float(row.get("return_pct", 0.0) or 0.0), 4),
            "exit_reason": str(row.get("exit_reason", row.get("reason", "")) or ""),
        }
        trades.append(item)

        if pd.notna(entry_t):
            is_long = side == "LONG"
            markers.append(
                {
                    "time": _ts_to_unix(entry_t),
                    "position": "belowBar" if is_long else "aboveBar",
                    "color": "#22C55E" if is_long else "#EF4444",
                    "shape": "arrowUp" if is_long else "arrowDown",
                    "text": f"{'L' if is_long else 'S'} #{idx}",
                }
            )
        if pd.notna(exit_t):
            markers.append(
                {
                    "time": _ts_to_unix(exit_t),
                    "position": "aboveBar" if side == "LONG" else "belowBar",
                    "color": "#38BDF8" if pnl >= 0 else "#F59E0B",
                    "shape": "circle",
                    "text": f"X #{idx} ({pnl:+.1f})",
                }
            )

    markers.sort(key=lambda m: m["time"])
    return trades, markers


class QuantWebAdapter:
    """Web service facade with file-backed JSON run history cache."""

    def __init__(
        self,
        dataset_store: DatasetStore | None = None,
        max_history: int = 50,
        history_dir: Path | str | None = None,
    ) -> None:
        self.datasets = dataset_store or DatasetStore()
        self._service = BacktestService()
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._history_by_id: dict[str, dict[str, Any]] = {}
        self._history_dir: Path = (
            Path(history_dir)
            if history_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "history"
        )
        self._load_persisted_history()

    def _load_persisted_history(self) -> None:
        if not self._history_dir.exists():
            return
        loaded: list[dict[str, Any]] = []
        for jf in self._history_dir.glob("RUN-*.json"):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("run_id"):
                    loaded.append(data)
            except Exception:
                continue
        loaded.sort(key=lambda x: str(x.get("created_at", "")))
        max_len = self._history.maxlen or 50
        for item in loaded[-max_len:]:
            self._history.append(item)
            self._history_by_id[str(item["run_id"])] = item

    def _record_history(self, run_type: str, title: str, summary: dict[str, Any], payload: dict[str, Any]) -> str:
        run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"
        entry = {
            "run_id": run_id,
            "run_type": run_type,
            "title": title,
            "created_at": pd.Timestamp.now("UTC").isoformat(),
            "summary": sanitize_for_json(summary),
            "payload": sanitize_for_json(payload),
        }
        if len(self._history) == self._history.maxlen and self._history:
            oldest = self._history[0]["run_id"]
            self._history_by_id.pop(oldest, None)
            try:
                (self._history_dir / f"{oldest}.json").unlink(missing_ok=True)
            except Exception:
                pass
        self._history.append(entry)
        self._history_by_id[run_id] = entry
        try:
            self._history_dir.mkdir(parents=True, exist_ok=True)
            (self._history_dir / f"{run_id}.json").write_text(
                json.dumps(entry, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
        return run_id

    def list_history(self) -> list[dict[str, Any]]:
        return [
            {
                "run_id": item["run_id"],
                "run_type": item["run_type"],
                "title": item["title"],
                "created_at": item["created_at"],
                "summary": item["summary"],
            }
            for item in reversed(self._history)
        ]

    def get_history_item(self, run_id: str) -> dict[str, Any]:
        if run_id not in self._history_by_id:
            raise KeyError(f"Không tìm thấy lần chạy '{run_id}'.")
        return self._history_by_id[run_id]

    def list_strategies_metadata(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name in StrategyRegistry.list_strategies():
            cls = StrategyRegistry.get_class(name)
            family, subtitle = _STRATEGY_FAMILIES.get(name, ("CUSTOM", cls.__name__))
            params_meta: list[dict[str, Any]] = []
            for p in getattr(cls, "parameters", ()):
                params_meta.append(
                    {
                        "name": p.name,
                        "type": p.param_type.__name__,
                        "default": p.default,
                        "min": p.min_value,
                        "max": p.max_value,
                        "choices": list(p.choices) if p.choices is not None else None,
                        "step": p.step,
                        "required": p.required,
                        "description": p.description,
                    }
                )
            try:
                inst = StrategyRegistry.get(name)
                warmup = int(inst.warmup_period)
            except Exception:
                warmup = 0
            out.append(
                {
                    "name": name,
                    "class_name": cls.__name__,
                    "family": family,
                    "subtitle": subtitle,
                    "mode": str(getattr(cls, "mode", "VECTORIZED").value),
                    "version": str(getattr(cls, "version", "1.0.0")),
                    "warmup_period": warmup,
                    "parameters": params_meta,
                }
            )
        return out

    def run_single_backtest(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        strategy_name = str(payload.get("strategy_name", "ema_trend"))
        raw_params = dict(payload.get("strategy_params") or {})
        run_lookahead = bool(payload.get("run_lookahead_audit", True))
        max_bars = payload.get("max_bars")

        df = self.datasets.load(dataset_id, max_bars=max_bars)
        cfg = _build_engine_config(payload.get("engine_config"))

        # Coerce parameter types using ParameterSchema if defined
        cls = StrategyRegistry.get_class(strategy_name)
        coerced_params = cls.validate_parameters(raw_params, coerce=True) if getattr(cls, "parameters", ()) else raw_params

        req = BacktestRequest(
            market_data=df,
            strategy=strategy_name,
            strategy_params=coerced_params,
            config=cfg,
        )
        resp = self._service.run(req, raise_on_error=True)
        res = resp.result
        assert res is not None

        candles = _serialize_ohlcv(df)
        eq_series, dd_series = _serialize_equity_and_dd(res.equity, cfg.account.initial_balance)
        trades, markers = _serialize_trades_and_markers(res.trades)

        lookahead_summary: dict[str, Any] = {"status": "NOT_RUN", "passed": None, "messages": []}
        if run_lookahead:
            strat_fresh = StrategyRegistry.get(strategy_name, **coerced_params)
            la = verify_no_lookahead(df, strat_fresh, cfg)
            lookahead_summary = {
                "status": la.status.value,
                "passed": la.status.value != "FAIL",
                "messages": list(la.messages[:5]),
            }

        metrics = sanitize_for_json(res.metrics or {})
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output = {
            "dataset_id": dataset_id,
            "strategy_name": strategy_name,
            "strategy_params": sanitize_for_json(coerced_params),
            "bars": len(df),
            "duration_ms": duration_ms,
            "metrics": metrics,
            "lookahead_audit": lookahead_summary,
            "candles": candles,
            "equity_series": eq_series,
            "drawdown_series": dd_series,
            "markers": markers,
            "trades": trades,
        }
        run_id = self._record_history(
            run_type="SINGLE_BACKTEST",
            title=f"{strategy_name} @ {dataset_id}",
            summary={
                "total_return_pct": metrics.get("total_return_pct", 0.0),
                "sharpe_annual": metrics.get("sharpe_annual", 0.0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0.0),
                "total_trades": metrics.get("total_trades", len(trades)),
                "lookahead_status": lookahead_summary["status"],
            },
            payload={k: v for k, v in output.items() if k != "candles"},
        )
        output["run_id"] = run_id
        return sanitize_for_json(output)

    def run_regime_detect(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        max_bars = payload.get("max_bars")
        df = self.datasets.load(dataset_id, max_bars=max_bars)

        det_raw = payload.get("detector_config") or {}
        det_cfg = RegimeDetectorConfig(
            trend_window=int(det_raw.get("trend_window", 20)),
            vol_window=int(det_raw.get("vol_window", 20)),
            adx_period=int(det_raw.get("adx_period", 14)),
            min_confirm_bars=int(det_raw.get("min_confirm_bars", 3)),
            granularity=RegimeGranularity(str(det_raw.get("granularity", "COMBINED")).upper()),
        )
        detector = CausalRegimeDetector(det_cfg)
        rdf = detector.detect_frame(df)

        counts = rdf["stable_regime"].value_counts().to_dict()
        regime_series = [
            {
                "time": _ts_to_unix(row.time),
                "stable_regime": str(row.stable_regime),
                "raw_regime": str(row.raw_regime),
                "trend_regime": str(row.trend_regime),
                "vol_regime": str(row.vol_regime),
                "trend_score": round(float(row.trend_score), 4) if pd.notna(row.trend_score) else 0.0,
                "adx": round(float(row.adx), 2) if pd.notna(row.adx) else 0.0,
            }
            for row in rdf.itertuples(index=False)
        ]
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "bars": len(df),
                "regime_counts": counts,
                "regime_series": regime_series,
                "candles": _serialize_ohlcv(df),
            }
        )

    def run_regime_train_and_backtest(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        max_bars = payload.get("max_bars")
        train_ratio = float(payload.get("train_ratio", 0.6))
        train_ratio = min(0.85, max(0.35, train_ratio))
        preset = str(payload.get("preset", "core_7"))
        transition_policy = TransitionPolicy(str(payload.get("transition_policy", "HOLD_UNTIL_EXIT")).upper())

        df = self.datasets.load(dataset_id, max_bars=max_bars)
        cfg = _build_engine_config(payload.get("engine_config"))

        det_raw = payload.get("detector_config") or {}
        det_cfg = RegimeDetectorConfig(
            trend_window=int(det_raw.get("trend_window", 20)),
            vol_window=int(det_raw.get("vol_window", 20)),
            adx_period=int(det_raw.get("adx_period", 14)),
            min_confirm_bars=int(det_raw.get("min_confirm_bars", 3)),
            granularity=RegimeGranularity(str(det_raw.get("granularity", "COMBINED")).upper()),
        )
        trn_raw = payload.get("trainer_config") or {}
        trn_cfg = RegimeTrainerConfig(
            objective=str(trn_raw.get("objective", "COMPOSITE")).upper(),
            min_trades_per_regime=int(trn_raw.get("min_trades_per_regime", 2)),
            min_score_to_trade=float(trn_raw.get("min_score_to_trade", 0.0)),
            allow_cash_regime=bool(trn_raw.get("allow_cash_regime", True)),
        )

        split_idx = int(len(df) * train_ratio)
        train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
        candidates = default_strategy_candidates(preset)

        trainer = RegimeStrategyTrainer(detector_config=det_cfg, trainer_config=trn_cfg)
        policy_map = trainer.fit(train_df, candidates, cfg)

        meta_strat = RegimeAdaptiveStrategy(
            policy_map=policy_map,
            transition_policy=transition_policy,
            record_decision_log=True,
        )
        oos_res = BacktestEngine(cfg).run(df, meta_strat, trade_start=split_idx)

        rdf = CausalRegimeDetector(det_cfg).detect_frame(df)
        regime_series = [
            {
                "time": _ts_to_unix(row.time),
                "stable_regime": str(row.stable_regime),
                "trend_regime": str(row.trend_regime),
                "vol_regime": str(row.vol_regime),
            }
            for row in rdf.itertuples(index=False)
        ]

        # Build score heatmap matrix from policy_map.training_table
        scores_by_regime: dict[str, dict[str, float]] = {}
        if policy_map.training_table is not None and not policy_map.training_table.empty:
            tt = policy_map.training_table
            if {"regime", "candidate_id", "score"}.issubset(tt.columns):
                for row in tt.itertuples(index=False):
                    reg_key = str(row.regime)
                    cid_key = str(row.candidate_id)
                    sc_val = float(row.score) if pd.notna(row.score) else 0.0
                    scores_by_regime.setdefault(reg_key, {})[cid_key] = round(sc_val, 4)

        score_rows: list[dict[str, Any]] = []
        for reg, entry in sorted(policy_map.policy_by_regime.items()):
            cand_scores = scores_by_regime.get(str(reg), {})
            score_rows.append(
                {
                    "regime": reg,
                    "selected_candidate_id": entry.selected_candidate_id or "CASH",
                    "strategy_name": entry.strategy_name or "CASH",
                    "score": round(float(entry.score), 4),
                    "reason": entry.reason,
                    "candidate_scores": cand_scores,
                }
            )

        oos_win = extract_evaluation_window(oos_res, start_index=split_idx)
        oos_metrics_raw, _ = compute_evaluation_metrics(oos_res, window=oos_win, config=cfg)
        eq_series, dd_series = _serialize_equity_and_dd(oos_win.evaluation_equity_df, oos_win.anchor_equity)
        trades, markers = _serialize_trades_and_markers(oos_win.evaluation_trades_df)
        metrics = sanitize_for_json(oos_metrics_raw or {})
        decision_log = meta_strat.decision_log[-250:]
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output = {
            "dataset_id": dataset_id,
            "preset": preset,
            "transition_policy": transition_policy.value,
            "train_bars": split_idx,
            "oos_bars": len(df) - split_idx,
            "split_time": _ts_to_unix(df["time"].iloc[split_idx]),
            "duration_ms": duration_ms,
            "policy_map": policy_map.to_dict(),
            "policy_summary": score_rows,
            "candidate_ids": [c.candidate_id for c in candidates],
            "oos_metrics": metrics,
            "candles": _serialize_ohlcv(df),
            "regime_series": regime_series,
            "equity_series": eq_series,
            "drawdown_series": dd_series,
            "markers": markers,
            "trades": trades,
            "decision_log": sanitize_for_json(decision_log),
        }
        run_id = self._record_history(
            run_type="REGIME_BOT",
            title=f"Regime Bot ({preset} / {transition_policy.value}) @ {dataset_id}",
            summary={
                "total_return_pct": metrics.get("total_return_pct", 0.0),
                "sharpe_annual": metrics.get("sharpe_annual", 0.0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0.0),
                "total_trades": metrics.get("total_trades", len(trades)),
                "regimes_mapped": len(policy_map.policy_by_regime),
            },
            payload={k: v for k, v in output.items() if k not in ("candles", "regime_series")},
        )
        output["run_id"] = run_id
        return sanitize_for_json(output)

    def run_walk_forward_validation(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        max_bars = payload.get("max_bars")
        preset = str(payload.get("preset", "core_7"))
        mode = WalkForwardMode(str(payload.get("mode", "ROLLING")).upper())
        folds = int(payload.get("folds", 3))
        train_bars = int(payload["train_bars"]) if payload.get("train_bars") else None
        test_bars = int(payload["test_bars"]) if payload.get("test_bars") else None
        transition_policy = TransitionPolicy(str(payload.get("transition_policy", "HOLD_UNTIL_EXIT")).upper())

        df = self.datasets.load(dataset_id, max_bars=max_bars)
        cfg = _build_engine_config(payload.get("engine_config"))

        det_raw = payload.get("detector_config") or {}
        det_cfg = RegimeDetectorConfig(
            trend_window=int(det_raw.get("trend_window", 16)),
            vol_window=int(det_raw.get("vol_window", 16)),
            adx_period=int(det_raw.get("adx_period", 10)),
            min_confirm_bars=int(det_raw.get("min_confirm_bars", 2)),
            granularity=RegimeGranularity(str(det_raw.get("granularity", "TREND_ONLY")).upper()),
        )
        trn_raw = payload.get("trainer_config") or {}
        trn_cfg = RegimeTrainerConfig(
            objective=str(trn_raw.get("objective", "COMPOSITE")).upper(),
            min_trades_per_regime=int(trn_raw.get("min_trades_per_regime", 1)),
            min_score_to_trade=float(trn_raw.get("min_score_to_trade", 0.0)),
            allow_cash_regime=bool(trn_raw.get("allow_cash_regime", True)),
        )

        candidates = default_strategy_candidates(preset)
        wf = run_regime_adaptive_walk_forward(
            df,
            candidates=candidates,
            engine_config=cfg,
            detector_config=det_cfg,
            trainer_config=trn_cfg,
            transition_policy=transition_policy,
            folds=folds,
            mode=mode,
            train_bars=train_bars,
            test_bars=test_bars,
            compare_single_strategies=True,
        )

        eq_series: list[dict[str, Any]] = []
        dd_series: list[dict[str, Any]] = []
        if wf.stitched_oos_equity is not None and not wf.stitched_oos_equity.empty:
            for row in wf.stitched_oos_equity.itertuples(index=False):
                t_u = _ts_to_unix(row.time)
                eq_series.append({"time": t_u, "value": round(float(row.equity), 4)})
                dd_series.append({"time": t_u, "value": round(-abs(float(row.drawdown_pct)), 4)})

        benchmarks = (
            wf.benchmark_single_strategies_df.sort_values("oos_return_pct", ascending=False).to_dict(orient="records")
            if wf.benchmark_single_strategies_df is not None and not wf.benchmark_single_strategies_df.empty
            else []
        )
        folds_list = wf.folds_df.to_dict(orient="records") if wf.folds_df is not None and not wf.folds_df.empty else []
        policy_evo = (
            wf.policy_evolution_df.to_dict(orient="records")
            if wf.policy_evolution_df is not None and not wf.policy_evolution_df.empty
            else []
        )
        stitched_metrics = sanitize_for_json(wf.stitched_oos_metrics or {})
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output = {
            "dataset_id": dataset_id,
            "status": wf.status.value,
            "mode": wf.mode.value,
            "preset": preset,
            "duration_ms": duration_ms,
            "messages": list(wf.messages),
            "stitched_oos_metrics": stitched_metrics,
            "stitched_oos_equity": eq_series,
            "stitched_oos_drawdown": dd_series,
            "folds": folds_list,
            "benchmarks": benchmarks,
            "policy_evolution": policy_evo,
        }
        run_id = self._record_history(
            run_type="WALK_FORWARD",
            title=f"Walk-Forward {mode.value} ({len(folds_list)} folds) @ {dataset_id}",
            summary={
                "status": wf.status.value,
                "total_return_pct": stitched_metrics.get("total_return_pct", 0.0),
                "sharpe_annual": stitched_metrics.get("sharpe_annual", 0.0),
                "max_drawdown_pct": stitched_metrics.get("max_drawdown_pct", 0.0),
                "folds_completed": len(folds_list),
            },
            payload=output,
        )
        output["run_id"] = run_id
        return sanitize_for_json(output)

    def scan_live_signal(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Scan the latest closed bar to produce an actionable manual trading signal."""
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id") or "synthetic_multi_regime_360")
        mode = str(payload.get("mode") or "POLICY_MAP").strip().upper()
        lookback_bars = max(150, min(1500, int(payload.get("lookback_bars") or 400)))
        refresh_mt5 = bool(payload.get("refresh_mt5", False))

        mt5_refresh: dict[str, Any] = {"attempted": False, "ok": None, "error": None, "summary": None}
        if refresh_mt5 and dataset_id.startswith("sqlite:"):
            table_name = dataset_id.split(":", 1)[1]
            report = run_mt5_update_bridge(
                project_root=self.datasets._root,
                db_path=self.datasets._sqlite_db_path(),
                tables=[table_name],
            )
            mt5_refresh = {
                "attempted": True,
                "ok": bool(report.get("ok", False)),
                "error": report.get("error"),
                "summary": report.get("summary"),
            }

        df_full = self.datasets.load(dataset_id)
        if df_full is None or df_full.empty:
            raise ValueError(f"Bộ dữ liệu '{dataset_id}' rỗng.")
        df = df_full.iloc[-lookback_bars:].copy().reset_index(drop=True)

        ec_raw = dict(payload.get("engine_config") or {})
        ec_raw.setdefault("stop_loss_pct", 0.005)
        ec_raw.setdefault("take_profit_pct", 0.0125)
        ec_raw.setdefault("fee_rate", 0.0001)
        ec_raw.setdefault("slippage_rate", 0.0001)
        ec_raw["force_close_at_end"] = False
        cfg = _build_engine_config(ec_raw)

        meta_strat: RegimeAdaptiveStrategy | None = None
        policy_map: RegimePolicyMap | None = None
        strategy_label = ""

        if mode == "POLICY_MAP":
            pm_raw = payload.get("policy_map")
            if not isinstance(pm_raw, dict) or "policy_by_regime" not in pm_raw:
                raise ValueError(
                    "Thiếu RegimePolicyMap hợp lệ. Hãy huấn luyện ở Tab Regime Auto-Bot hoặc tải file RegimePolicyMap (.json)."
                )
            policy_map = RegimePolicyMap.from_dict(pm_raw)
            transition_policy = TransitionPolicy(str(payload.get("transition_policy", "HOLD_UNTIL_EXIT")).upper())
            meta_strat = RegimeAdaptiveStrategy(
                policy_map=policy_map,
                transition_policy=transition_policy,
                record_decision_log=True,
            )
            strat: Any = meta_strat
            det_cfg = policy_map.detector_config
            strategy_label = "RegimeAdaptiveStrategy"
        elif mode == "SINGLE_STRATEGY":
            strat_name = str(payload.get("strategy_name") or "ema_trend")
            strat_params = dict(payload.get("strategy_params") or {})
            strat = StrategyRegistry.get(strat_name, **strat_params)
            det_cfg = RegimeDetectorConfig()
            strategy_label = strat_name
        else:
            raise ValueError(f"mode '{mode}' không hợp lệ. Chọn 'POLICY_MAP' hoặc 'SINGLE_STRATEGY'.")

        # Detect regimes over the recent window for context & ribbon
        rdf = CausalRegimeDetector(det_cfg).detect_frame(df)
        regime_by_idx = rdf["stable_regime"].astype(str).tolist()
        trend_by_idx = rdf["trend_regime"].astype(str).tolist()
        vol_by_idx = rdf["vol_regime"].astype(str).tolist()

        # Non-intrusively observe every Signal emitted during the replay
        # (supports both event-driven on_bar() and vectorized generate_signals() strategies).
        emitted_signals: list[dict[str, Any]] = []
        orig_on_bar = strat.on_bar
        orig_generate_signals = getattr(strat, "generate_signals", None)

        def _record_signal(s: Any, b_i: int, bar_time: Any, bar_close: float) -> None:
            if s is None:
                return
            st_name = str(s.signal_type.name).upper()
            if st_name == "FLAT":
                return
            s_meta = getattr(s, "metadata", None) or {}
            emitted_signals.append(
                {
                    "bar_index": int(b_i),
                    "time": pd.Timestamp(bar_time).isoformat(),
                    "unix_time": _ts_to_unix(bar_time),
                    "signal_type": st_name,
                    "price": round(float(bar_close), 6),
                    "regime": regime_by_idx[b_i] if 0 <= b_i < len(regime_by_idx) else "UNKNOWN",
                    "strategy": str(s_meta.get("strategy_name") or s_meta.get("candidate_id") or strategy_label),
                    "is_entry": bool(getattr(s, "is_entry", False)),
                    "is_exit": bool(getattr(s, "is_exit", False)),
                }
            )

        def _observed_on_bar(bar: pd.Series, context: Any) -> Any:
            out = orig_on_bar(bar, context)
            if out is not None:
                sigs = out if isinstance(out, list) else [out]
                for s in sigs:
                    _record_signal(s, int(context.bar_index), bar["time"], float(bar["close"]))
            return out

        def _observed_generate_signals(data_df: pd.DataFrame) -> Any:
            sig_out = orig_generate_signals(data_df)
            sig_list = sig_out if isinstance(sig_out, list) else frame_to_signals(sig_out, symbol=cfg.instrument.symbol)
            bars_df = sig_out.data if hasattr(sig_out, "data") else data_df
            warmup_bars = int(getattr(strat, "warmup_period", 0) or 0)
            for b_i, s in enumerate(sig_list):
                if b_i + 1 < warmup_bars:
                    continue
                if s is not None and b_i < len(bars_df):
                    _record_signal(
                        s,
                        b_i,
                        bars_df["time"].iloc[b_i],
                        float(bars_df["close"].iloc[b_i]),
                    )
            return sig_out

        strat.on_bar = _observed_on_bar
        if callable(orig_generate_signals):
            strat.generate_signals = _observed_generate_signals
        res = BacktestEngine(cfg).run(df, strat)

        # Filter out redundant EXIT_* signals emitted on FLAT bars by vectorized strategies:
        # keep all entry signals, and keep exit signals only when a trade actually exited on
        # that bar (or the previous bar) or in event-driven mode (RegimeAdaptiveStrategy).
        if mode == "SINGLE_STRATEGY" and emitted_signals:
            exit_bar_indices: set[int] = set()
            if isinstance(res.trades, pd.DataFrame) and not res.trades.empty and "exit_bar_index" in res.trades.columns:
                for val in res.trades["exit_bar_index"].dropna().tolist():
                    exit_bar_indices.add(int(val))
                    exit_bar_indices.add(int(val) - 1)
            filtered_sigs: list[dict[str, Any]] = []
            for s in emitted_signals:
                if s["is_entry"] or not s["is_exit"]:
                    filtered_sigs.append(s)
                elif s["bar_index"] in exit_bar_indices:
                    filtered_sigs.append(s)
            emitted_signals = filtered_sigs

        last_idx = len(df) - 1
        last_bar = df.iloc[last_idx]
        last_close = float(last_bar["close"])
        last_time_iso = pd.Timestamp(last_bar["time"]).isoformat()
        last_regime = regime_by_idx[last_idx]
        last_trend = trend_by_idx[last_idx]
        last_vol = vol_by_idx[last_idx]

        # Determine active strategy & policy reason at latest bar
        active_candidate = strategy_label
        active_strategy_name = strategy_label
        policy_reason = "SINGLE_STRATEGY"
        if policy_map is not None:
            p_entry = policy_map.policy_by_regime.get(last_regime)
            if p_entry is not None:
                active_candidate = p_entry.selected_candidate_id or "CASH"
                active_strategy_name = p_entry.strategy_name or "CASH"
                policy_reason = p_entry.reason
            else:
                active_candidate = "CASH"
                active_strategy_name = "CASH"
                policy_reason = "REGIME_NOT_MAPPED"

        # Inspect open position at end of window
        open_pos_info: dict[str, Any] | None = None
        if isinstance(res.open_positions, pd.DataFrame) and not res.open_positions.empty:
            op = res.open_positions.iloc[-1].to_dict()
            op_dir = str(op.get("direction") or op.get("side") or "LONG").upper()
            op_entry = float(op.get("entry_price") or op.get("avg_entry_price") or last_close)
            op_pnl_pct = (
                ((last_close - op_entry) / op_entry * 100.0)
                if op_dir == "LONG"
                else ((op_entry - last_close) / op_entry * 100.0)
            ) if op_entry > 0 else 0.0
            open_pos_info = {
                "side": op_dir,
                "entry_price": round(op_entry, 6),
                "entry_time": pd.Timestamp(op["entry_time"]).isoformat() if pd.notna(op.get("entry_time")) else None,
                "quantity": round(float(op.get("quantity") or 0.0), 6),
                "unrealized_pnl_pct": round(op_pnl_pct, 4),
            }

        # Determine actionable signal right now (latest closed bar)
        last_bar_sigs = [s for s in emitted_signals if s["bar_index"] == last_idx]
        last_sig = last_bar_sigs[-1] if last_bar_sigs else None

        action = "WAIT"
        action_label = "CHỜ TÍN HIỆU (ĐANG QUÉT)"
        direction = "FLAT"
        explanation = f"Thị trường ở chế độ {last_regime}. Chiến lược {active_strategy_name} chưa phát tín hiệu vào lệnh tại nến đóng gần nhất."

        if last_sig is not None:
            st_name = last_sig["signal_type"].upper()
            if st_name in {"BUY", "LONG", "ENTER_LONG"}:
                action = "BUY"
                action_label = "MUA NGAY (BUY / LONG)"
                direction = "LONG"
                explanation = f"Tín hiệu MUA mới vừa kích hoạt tại nến đóng {last_time_iso} bởi {last_sig['strategy']} trong chế độ {last_regime}."
            elif st_name in {"SELL", "SHORT", "ENTER_SHORT"}:
                action = "SELL"
                action_label = "BÁN NGAY (SELL / SHORT)"
                direction = "SHORT"
                explanation = f"Tín hiệu BÁN mới vừa kích hoạt tại nến đóng {last_time_iso} bởi {last_sig['strategy']} trong chế độ {last_regime}."
            elif last_sig["is_exit"] or "EXIT" in st_name or "CLOSE" in st_name:
                action = "EXIT"
                action_label = "ĐÓNG VỊ THẾ ĐANG GIỮ"
                direction = "FLAT"
                explanation = f"Tín hiệu THOÁT LỆNH ({st_name}) vừa kích hoạt tại nến đóng {last_time_iso}."
        elif open_pos_info is not None:
            direction = open_pos_info["side"]
            action = "HOLD_LONG" if direction == "LONG" else "HOLD_SHORT"
            action_label = "ĐANG GIỮ LỆNH MUA (LONG)" if direction == "LONG" else "ĐANG GIỮ LỆNH BÁN (SHORT)"
            explanation = (
                f"Đang có vị thế {direction} mở từ {open_pos_info['entry_price']:.2f} "
                f"(lãi/lỗ tạm tính {open_pos_info['unrealized_pnl_pct']:+.2f}%). Tiếp tục giữ theo SL/TP hoặc chờ tín hiệu thoát."
            )
        elif active_candidate == "CASH":
            action = "CASH"
            action_label = "ĐỨNG NGOÀI (CỔNG CASH)"
            direction = "FLAT"
            explanation = f"Chế độ {last_regime} bị khóa bởi cổng bảo vệ CASH ({policy_reason}). Khuyến nghị đứng ngoài, không giao dịch."

        # Build manual trade plan levels (Entry, SL, TP, R:R)
        sl_pct = float(cfg.risk.stop_loss_pct or 0.0)
        tp_pct = float(cfg.risk.take_profit_pct or 0.0)
        trade_plan: dict[str, Any] | None = None
        if direction in {"LONG", "SHORT"}:
            ref_px = open_pos_info["entry_price"] if (action.startswith("HOLD_") and open_pos_info) else last_close
            if direction == "LONG":
                sl_px = ref_px * (1.0 - sl_pct) if sl_pct > 0 else None
                tp_px = ref_px * (1.0 + tp_pct) if tp_pct > 0 else None
            else:
                sl_px = ref_px * (1.0 + sl_pct) if sl_pct > 0 else None
                tp_px = ref_px * (1.0 - tp_pct) if tp_pct > 0 else None
            trade_plan = {
                "direction": direction,
                "entry_price": round(ref_px, 6),
                "current_price": round(last_close, 6),
                "stop_loss_price": round(sl_px, 6) if sl_px is not None else None,
                "take_profit_price": round(tp_px, 6) if tp_px is not None else None,
                "stop_loss_pct": round(sl_pct * 100.0, 4),
                "take_profit_pct": round(tp_pct * 100.0, 4),
                "sl_distance": round(abs(ref_px - sl_px), 6) if sl_px is not None else None,
                "tp_distance": round(abs(tp_px - ref_px), 6) if tp_px is not None else None,
                "rr_ratio": round(tp_pct / sl_pct, 2) if (sl_pct > 0 and tp_pct > 0) else None,
            }

        # Slice chart payload to last 180 bars for crisp visualization
        chart_bars = min(180, len(df))
        df_chart = df.iloc[-chart_bars:].reset_index(drop=True)
        rdf_chart = rdf.iloc[-chart_bars:].reset_index(drop=True)
        chart_min_unix = _ts_to_unix(df_chart["time"].iloc[0])

        regime_series = [
            {
                "time": _ts_to_unix(row.time),
                "stable_regime": str(row.stable_regime),
                "trend_regime": str(row.trend_regime),
                "vol_regime": str(row.vol_regime),
            }
            for row in rdf_chart.itertuples(index=False)
        ]

        _, markers = _serialize_trades_and_markers(res.trades)
        chart_markers = [m for m in markers if m["time"] >= chart_min_unix]
        if last_sig is not None and last_sig["unix_time"] >= chart_min_unix and action in {"BUY", "SELL"}:
            is_buy = action == "BUY"
            chart_markers.append(
                {
                    "time": last_sig["unix_time"],
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#22C55E" if is_buy else "#EF4444",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": "LIVE BUY" if is_buy else "LIVE SELL",
                }
            )
            chart_markers.sort(key=lambda m: m["time"])

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "mode": mode,
                "bars_scanned": int(len(df)),
                "duration_ms": duration_ms,
                "mt5_refresh": mt5_refresh,
                "signal": {
                    "action": action,
                    "action_label": action_label,
                    "direction": direction,
                    "explanation": explanation,
                    "bar_time": last_time_iso,
                    "bar_close": round(last_close, 6),
                    "bar_high": round(float(last_bar["high"]), 6),
                    "bar_low": round(float(last_bar["low"]), 6),
                    "regime": last_regime,
                    "trend_regime": last_trend,
                    "vol_regime": last_vol,
                    "candidate_id": active_candidate,
                    "strategy_name": active_strategy_name,
                    "policy_reason": policy_reason,
                    "trade_plan": trade_plan,
                    "open_position": open_pos_info,
                },
                "recent_signals": list(reversed(emitted_signals[-15:])),
                "candles": _serialize_ohlcv(df_chart),
                "regime_series": regime_series,
                "markers": chart_markers,
            }
        )

    def _weekly_reports_dir(self) -> Path:
        return Path(__file__).resolve().parents[1] / "reports" / "weekly"

    def generate_weekly_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Generate and persist a Weekly Regime Audit Report (.json + .md)."""
        dataset_id = str(payload.get("dataset_id") or "synthetic_multi_regime_360")
        pm_raw = payload.get("policy_map")
        if not isinstance(pm_raw, dict) or "policy_by_regime" not in pm_raw:
            raise ValueError(
                "Thiếu RegimePolicyMap hợp lệ để xuất báo cáo tuần. Hãy chạy Regime Auto-Bot hoặc nạp file JSON trước."
            )

        refresh_mt5 = bool(payload.get("refresh_mt5", False))
        mt5_refresh: dict[str, Any] = {"attempted": False, "ok": None, "error": None, "summary": None}
        if refresh_mt5 and dataset_id.startswith("sqlite:"):
            table_name = dataset_id.split(":", 1)[1]
            rep = run_mt5_update_bridge(
                project_root=self.datasets._root,
                db_path=self.datasets._sqlite_db_path(),
                tables=[table_name],
            )
            mt5_refresh = {
                "attempted": True,
                "ok": bool(rep.get("ok", False)),
                "error": rep.get("error"),
                "summary": rep.get("summary"),
            }

        df = self.datasets.load(dataset_id)
        policy_map = RegimePolicyMap.from_dict(pm_raw)
        ec_raw = dict(payload.get("engine_config") or {})
        ec_raw.setdefault("fee_rate", 0.0001)
        ec_raw.setdefault("slippage_rate", 0.0001)
        ecfg = _build_engine_config(ec_raw)

        days = max(1, min(60, int(payload.get("days") or 7)))
        warmup_bars = max(0, min(1000, int(payload.get("warmup_bars") or 250)))
        preset = str(payload.get("counterfactual_preset") or "all_15")
        transition = TransitionPolicy(str(payload.get("transition_policy") or "HOLD_UNTIL_EXIT").upper())
        reports_dir = self._weekly_reports_dir()

        rcfg = WeeklyReportConfig(
            days=days,
            warmup_bars=warmup_bars,
            transition_policy=transition,
            counterfactual_preset=preset,
            reports_dir=reports_dir,
            save_files=True,
        )
        report = generate_weekly_regime_report(
            df,
            policy_map,
            dataset_id=dataset_id,
            engine_config=ecfg,
            report_config=rcfg,
        )
        out = report.to_dict()
        out["markdown"] = report.markdown
        out["mt5_refresh"] = mt5_refresh
        return sanitize_for_json(out)

    def list_weekly_reports(self, limit: int = 4) -> dict[str, Any]:
        reports_dir = self._weekly_reports_dir()
        return sanitize_for_json(
            {
                "reports_dir": str(reports_dir),
                "reports": list_saved_weekly_reports(reports_dir),
                "multi_week_digest": summarize_multi_week_reports(reports_dir, limit=limit),
            }
        )

    def get_weekly_report(self, report_id: str) -> dict[str, Any]:
        safe_id = Path(str(report_id)).name
        j_path = self._weekly_reports_dir() / f"{safe_id}.json"
        if not j_path.exists():
            raise KeyError(f"Không tìm thấy báo cáo tuần '{report_id}'.")
        import json

        data = json.loads(j_path.read_text(encoding="utf-8"))
        m_path = j_path.with_suffix(".md")
        if "markdown" not in data and m_path.exists():
            data["markdown"] = m_path.read_text(encoding="utf-8")
        return sanitize_for_json(data)
