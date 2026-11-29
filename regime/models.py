"""Data contracts, enums, and JSON-serializable policy models for Regime-Adaptive Meta-Strategy."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from quant_backtester.results.serializer import sanitize_for_json


class MarketRegime(Enum):
    """Standard causal market regime labels."""

    BULL_LOW_VOL = "BULL_LOW_VOL"
    BULL_HIGH_VOL = "BULL_HIGH_VOL"
    BEAR_LOW_VOL = "BEAR_LOW_VOL"
    BEAR_HIGH_VOL = "BEAR_HIGH_VOL"
    SIDEWAYS_LOW_VOL = "SIDEWAYS_LOW_VOL"
    SIDEWAYS_HIGH_VOL = "SIDEWAYS_HIGH_VOL"
    BULL_TREND = "BULL_TREND"
    BEAR_TREND = "BEAR_TREND"
    SIDEWAYS_RANGE = "SIDEWAYS_RANGE"
    UNKNOWN = "UNKNOWN"


class RegimeGranularity(Enum):
    """Granularity of regime labels used for policy routing."""

    COMBINED = "COMBINED"      # 6 regimes: BULL/BEAR/SIDEWAYS x LOW_VOL/HIGH_VOL
    TREND_ONLY = "TREND_ONLY"  # 3 regimes: BULL_TREND, BEAR_TREND, SIDEWAYS_RANGE


class TransitionPolicy(Enum):
    """Open-position handling policy when active market regime switches to a different strategy."""

    HOLD_UNTIL_EXIT = "HOLD_UNTIL_EXIT"
    CLOSE_ON_SWITCH = "CLOSE_ON_SWITCH"


@dataclass(frozen=True)
class RegimeDetectorConfig:
    """Configuration for causal multi-feature market regime detection."""

    trend_window: int = 20
    vol_window: int = 20
    trend_threshold: float = 0.85
    adx_period: int = 14
    adx_trend_threshold: float = 20.0
    use_adx_confirmation: bool = True
    vol_threshold_method: str = "ROLLING_MEDIAN"
    vol_threshold_window: int = 100
    vol_percentile: float = 0.5
    fixed_vol_threshold: float | None = None
    min_vol_history: int = 10
    min_confirm_bars: int = 3
    granularity: RegimeGranularity = RegimeGranularity.COMBINED

    def __post_init__(self) -> None:
        if isinstance(self.granularity, str):
            object.__setattr__(self, "granularity", RegimeGranularity(self.granularity.strip().upper()))
        method = str(self.vol_threshold_method).strip().upper()
        if method not in {"EXPANDING_MEDIAN", "ROLLING_MEDIAN", "ROLLING_PERCENTILE", "FIXED"}:
            raise ValueError(f"vol_threshold_method '{self.vol_threshold_method}' không được hỗ trợ.")
        object.__setattr__(self, "vol_threshold_method", method)
        if self.trend_window < 2 or self.vol_window < 2:
            raise ValueError("trend_window và vol_window phải >= 2.")
        if self.adx_period < 2:
            raise ValueError("adx_period phải >= 2.")
        if self.min_confirm_bars < 1:
            raise ValueError("min_confirm_bars phải >= 1.")
        if self.vol_threshold_window < 2:
            raise ValueError("vol_threshold_window phải >= 2.")
        if method == "FIXED" and (self.fixed_vol_threshold is None or float(self.fixed_vol_threshold) < 0.0):
            raise ValueError("vol_threshold_method='FIXED' yêu cầu fixed_vol_threshold >= 0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trend_window": int(self.trend_window),
            "vol_window": int(self.vol_window),
            "trend_threshold": float(self.trend_threshold),
            "adx_period": int(self.adx_period),
            "adx_trend_threshold": float(self.adx_trend_threshold),
            "use_adx_confirmation": bool(self.use_adx_confirmation),
            "vol_threshold_method": str(self.vol_threshold_method),
            "vol_threshold_window": int(self.vol_threshold_window),
            "vol_percentile": float(self.vol_percentile),
            "fixed_vol_threshold": (
                float(self.fixed_vol_threshold) if self.fixed_vol_threshold is not None else None
            ),
            "min_vol_history": int(self.min_vol_history),
            "min_confirm_bars": int(self.min_confirm_bars),
            "granularity": self.granularity.value,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RegimeDetectorConfig:
        return cls(
            trend_window=int(payload.get("trend_window", 20)),
            vol_window=int(payload.get("vol_window", 20)),
            trend_threshold=float(payload.get("trend_threshold", 0.85)),
            adx_period=int(payload.get("adx_period", 14)),
            adx_trend_threshold=float(payload.get("adx_trend_threshold", 20.0)),
            use_adx_confirmation=bool(payload.get("use_adx_confirmation", True)),
            vol_threshold_method=str(payload.get("vol_threshold_method", "ROLLING_MEDIAN")),
            vol_threshold_window=int(payload.get("vol_threshold_window", 100)),
            vol_percentile=float(payload.get("vol_percentile", 0.5)),
            fixed_vol_threshold=payload.get("fixed_vol_threshold"),
            min_vol_history=int(payload.get("min_vol_history", 10)),
            min_confirm_bars=int(payload.get("min_confirm_bars", 3)),
            granularity=RegimeGranularity(str(payload.get("granularity", "COMBINED")).upper()),
        )


@dataclass(frozen=True)
class RegimeSnapshot:
    """Immutable causal regime observation emitted at bar `bar_index`."""

    bar_index: int
    time: pd.Timestamp
    raw_regime: str
    stable_regime: str
    trend_regime: str
    vol_regime: str
    trend_score: float | None
    adx: float | None
    rolling_vol: float | None
    vol_threshold: float | None
    atr_pct: float | None
    confidence: float


@dataclass(frozen=True)
class CandidateStrategySpec:
    """Declarative specification of a candidate strategy evaluated during regime training."""

    candidate_id: str
    strategy_name: str
    params: dict[str, Any] = field(default_factory=dict)
    family: str = "GENERIC"

    def __post_init__(self) -> None:
        if not str(self.candidate_id).strip():
            raise ValueError("candidate_id không được để trống.")
        if not str(self.strategy_name).strip():
            raise ValueError("strategy_name không được để trống.")
        object.__setattr__(self, "params", dict(self.params or {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "strategy_name": self.strategy_name,
            "params": sanitize_for_json(self.params),
            "family": self.family,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CandidateStrategySpec:
        return cls(
            candidate_id=str(payload["candidate_id"]),
            strategy_name=str(payload["strategy_name"]),
            params=dict(payload.get("params") or {}),
            family=str(payload.get("family", "GENERIC")),
        )


@dataclass(frozen=True)
class RegimePolicyEntry:
    """Trained selection decision for a single market regime."""

    regime: str
    selected_candidate_id: str | None  # None means CASH / FLAT
    strategy_name: str | None = None
    strategy_params: dict[str, Any] = field(default_factory=dict)
    family: str = "CASH"
    score: float = 0.0
    train_trades: int = 0
    train_return_pct: float = 0.0
    train_profit_factor: float = 0.0
    train_max_drawdown_pct: float = 0.0
    reason: str = "SELECTED"

    def __post_init__(self) -> None:
        object.__setattr__(self, "strategy_params", dict(self.strategy_params or {}))

    @property
    def is_cash(self) -> bool:
        return self.selected_candidate_id is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "selected_candidate_id": self.selected_candidate_id,
            "strategy_name": self.strategy_name,
            "strategy_params": sanitize_for_json(self.strategy_params),
            "family": self.family,
            "score": sanitize_for_json(self.score),
            "train_trades": int(self.train_trades),
            "train_return_pct": sanitize_for_json(self.train_return_pct),
            "train_profit_factor": sanitize_for_json(self.train_profit_factor),
            "train_max_drawdown_pct": sanitize_for_json(self.train_max_drawdown_pct),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RegimePolicyEntry:
        sel = payload.get("selected_candidate_id")
        return cls(
            regime=str(payload["regime"]),
            selected_candidate_id=str(sel) if sel is not None else None,
            strategy_name=str(payload["strategy_name"]) if payload.get("strategy_name") is not None else None,
            strategy_params=dict(payload.get("strategy_params") or {}),
            family=str(payload.get("family", "CASH")),
            score=float(payload.get("score") or 0.0),
            train_trades=int(payload.get("train_trades") or 0),
            train_return_pct=float(payload.get("train_return_pct") or 0.0),
            train_profit_factor=float(payload.get("train_profit_factor") or 0.0),
            train_max_drawdown_pct=float(payload.get("train_max_drawdown_pct") or 0.0),
            reason=str(payload.get("reason", "SELECTED")),
        )


@dataclass
class RegimePolicyMap:
    """Trained Regime -> Strategy routing table with lossless JSON persistence."""

    policy_by_regime: dict[str, RegimePolicyEntry]
    candidates: list[CandidateStrategySpec]
    detector_config: RegimeDetectorConfig = field(default_factory=RegimeDetectorConfig)
    training_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_entry(self, regime: str) -> RegimePolicyEntry | None:
        return self.policy_by_regime.get(str(regime))

    def get_candidate(self, candidate_id: str | None) -> CandidateStrategySpec | None:
        if candidate_id is None:
            return None
        for spec in self.candidates:
            if spec.candidate_id == candidate_id:
                return spec
        return None

    def get_strategy_for(self, regime: str) -> CandidateStrategySpec | None:
        entry = self.get_entry(regime)
        if entry is None or entry.is_cash:
            return None
        return self.get_candidate(entry.selected_candidate_id)

    def to_dataframe(self) -> pd.DataFrame:
        rows = [entry.to_dict() for entry in self.policy_by_regime.values()]
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "detector_config": self.detector_config.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "policy_by_regime": {
                reg: entry.to_dict() for reg, entry in sorted(self.policy_by_regime.items())
            },
            "metadata": sanitize_for_json(self.metadata),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RegimePolicyMap:
        det_cfg = RegimeDetectorConfig.from_dict(payload.get("detector_config") or {})
        candidates = [CandidateStrategySpec.from_dict(c) for c in (payload.get("candidates") or [])]
        policy_by_regime = {
            str(reg): RegimePolicyEntry.from_dict(entry)
            for reg, entry in (payload.get("policy_by_regime") or {}).items()
        }
        return cls(
            policy_by_regime=policy_by_regime,
            candidates=candidates,
            detector_config=det_cfg,
            metadata=dict(payload.get("metadata") or {}),
        )

    @classmethod
    def from_json(cls, raw_json: str) -> RegimePolicyMap:
        return cls.from_dict(json.loads(raw_json))

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> RegimePolicyMap:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
