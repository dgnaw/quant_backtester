"""RegimeAdaptiveStrategy: Causal Meta-Strategy routing signals dynamically by detected market regime."""

from __future__ import annotations

from typing import Any, ClassVar, Mapping

import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.strategies.context import StrategyContext
from quant_backtester.strategies.registry import StrategyRegistry

from .detector import CausalRegimeDetector
from .models import RegimePolicyMap, TransitionPolicy


def _enrich_signal_metadata(
    sig: Signal,
    *,
    regime: str,
    candidate_id: str,
    strategy_name: str,
) -> Signal:
    merged_meta: dict[str, Any] = {}
    if sig.metadata:
        for k, v in sig.metadata.items():
            if isinstance(v, Mapping):
                merged_meta[k] = dict(v)
            else:
                merged_meta[k] = v
    merged_meta["regime"] = regime
    merged_meta["selected_candidate_id"] = candidate_id
    merged_meta["selected_strategy"] = strategy_name
    return Signal(
        time=sig.time,
        symbol=sig.symbol,
        signal_type=sig.signal_type,
        strength=sig.strength,
        metadata=merged_meta,
    )


class RegimeAdaptiveStrategy(Strategy):
    """Causal Meta-Strategy that selects and delegates to the trained strategy for each market regime.

    Works seamlessly inside `BacktestEngine`, `BacktestService`, `ParallelBacktestRunner`,
    and `verify_no_lookahead` without modifying the core engine.
    """

    name = "regime_adaptive"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN

    def __init__(
        self,
        policy_map: RegimePolicyMap | Mapping[str, Any] | str,
        transition_policy: TransitionPolicy | str = TransitionPolicy.HOLD_UNTIL_EXIT,
        record_decision_log: bool = True,
        **kwargs: Any,
    ) -> None:
        if isinstance(policy_map, RegimePolicyMap):
            resolved_map = policy_map
        elif isinstance(policy_map, str):
            resolved_map = RegimePolicyMap.from_json(policy_map)
        elif isinstance(policy_map, Mapping):
            resolved_map = RegimePolicyMap.from_dict(policy_map)
        else:
            raise TypeError(
                f"policy_map phải là RegimePolicyMap, dict hoặc JSON string, nhận {type(policy_map).__name__}."
            )

        t_pol = (
            transition_policy
            if isinstance(transition_policy, TransitionPolicy)
            else TransitionPolicy(str(transition_policy).strip().upper())
        )

        # Store serializable parameters so Strategy.get_parameters() / instantiate_fresh_strategy() works cleanly
        super().__init__(**kwargs)
        self._policy_map = resolved_map
        self._transition_policy = t_pol
        self._record_decision_log = bool(record_decision_log)
        object.__setattr__(
            self,
            "_parameters",
            {
                **self._parameters,
                "policy_map": resolved_map.to_dict(),
                "transition_policy": t_pol.value,
                "record_decision_log": bool(record_decision_log),
            },
        )
        self._detector = CausalRegimeDetector(resolved_map.detector_config)
        self._child_warmup = self._compute_max_child_warmup()
        self.reset()

    @property
    def policy_map(self) -> RegimePolicyMap:
        return self._policy_map

    @property
    def transition_policy(self) -> TransitionPolicy:
        return self._transition_policy

    @property
    def decision_log(self) -> list[dict[str, Any]]:
        return list(self.state.get("decision_log", []))

    def decision_log_to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.decision_log)

    def _compute_max_child_warmup(self) -> int:
        max_wp = 0
        for spec in self._policy_map.candidates:
            try:
                inst = StrategyRegistry.get(spec.strategy_name, **spec.params)
                max_wp = max(max_wp, int(inst.warmup_period))
            except Exception:
                continue
        return max_wp

    @property
    def warmup_period(self) -> int:
        return max(int(self._detector.warmup_period), int(self._child_warmup))

    def _initial_state(self) -> dict[str, Any]:
        return {
            "detector_state": self._detector.create_incremental_state() if hasattr(self, "_detector") else {},
            "child_strategies": {},
            "owner_candidate_id": None,
            "staged_owner_id": None,
            "decision_log": [],
        }

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "_detector"):
            self.state["detector_state"] = self._detector.create_incremental_state()
        self.state["child_strategies"] = {}
        self.state["owner_candidate_id"] = None
        self.state["staged_owner_id"] = None
        self.state["decision_log"] = []

    def _get_child_strategy(self, candidate_id: str) -> Strategy | None:
        children: dict[str, Strategy] = self.state["child_strategies"]
        if candidate_id in children:
            return children[candidate_id]
        spec = self._policy_map.get_candidate(candidate_id)
        if spec is None:
            return None
        inst = StrategyRegistry.get(spec.strategy_name, **spec.params)
        inst.reset()
        children[candidate_id] = inst
        return inst

    def _log_decision(
        self,
        *,
        bar_index: int,
        time: pd.Timestamp,
        stable_regime: str,
        target_candidate_id: str | None,
        owner_candidate_id: str | None,
        position_side: str,
        action: str,
    ) -> None:
        if not self._record_decision_log:
            return
        self.state["decision_log"].append(
            {
                "bar_index": int(bar_index),
                "time": time,
                "stable_regime": stable_regime,
                "target_candidate_id": target_candidate_id or "CASH",
                "owner_candidate_id": owner_candidate_id or "NONE",
                "position_side": position_side,
                "action": action,
            }
        )

    def _invoke_child(self, candidate_id: str, bar: pd.Series, context: StrategyContext) -> Signal | None:
        child = self._get_child_strategy(candidate_id)
        if child is None:
            return None
        emitted = child.on_bar(bar, context)
        if emitted is None:
            return None
        if isinstance(emitted, list):
            return emitted[0] if emitted else None
        return emitted

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        b_idx = context.bar_index
        pos = context.position
        st = self.state

        # Sync owner with actual live position in engine
        if pos.is_flat:
            st["owner_candidate_id"] = None
        elif st.get("owner_candidate_id") is None and st.get("staged_owner_id") is not None:
            st["owner_candidate_id"] = st["staged_owner_id"]

        snap = self._detector.step_incremental(
            bar=bar,
            bar_index=b_idx,
            history_getter=context.history,
            state=st["detector_state"],
        )
        if b_idx + 1 < self.warmup_period:
            return None

        regime = snap.stable_regime
        target_spec = self._policy_map.get_strategy_for(regime)
        target_id = target_spec.candidate_id if target_spec is not None else None
        owner_id = st.get("owner_candidate_id")
        ts = pd.Timestamp(bar["time"])
        pos_name = pos.side.name

        # Case 1: Open position exists
        if not pos.is_flat:
            if owner_id is not None and owner_id != target_id:
                if self._transition_policy == TransitionPolicy.CLOSE_ON_SWITCH:
                    exit_type = SignalType.EXIT_LONG if pos.side == PositionSide.LONG else SignalType.EXIT_SHORT
                    self._log_decision(
                        bar_index=b_idx,
                        time=ts,
                        stable_regime=regime,
                        target_candidate_id=target_id,
                        owner_candidate_id=owner_id,
                        position_side=pos_name,
                        action=f"CLOSE_ON_SWITCH_{exit_type.name}",
                    )
                    return Signal(
                        time=ts,
                        symbol=context.symbol,
                        signal_type=exit_type,
                        metadata={
                            "regime": regime,
                            "transition_policy": TransitionPolicy.CLOSE_ON_SWITCH.value,
                            "previous_candidate_id": owner_id,
                            "next_candidate_id": target_id or "CASH",
                        },
                    )

                # HOLD_UNTIL_EXIT: let the original owner manage exit of its own trade
                raw_sig = self._invoke_child(owner_id, bar, context)
                if raw_sig is not None and raw_sig.is_exit:
                    owner_spec = self._policy_map.get_candidate(owner_id)
                    self._log_decision(
                        bar_index=b_idx,
                        time=ts,
                        stable_regime=regime,
                        target_candidate_id=target_id,
                        owner_candidate_id=owner_id,
                        position_side=pos_name,
                        action=f"HOLD_OWNER_EXIT_{raw_sig.signal_type.name}",
                    )
                    return _enrich_signal_metadata(
                        raw_sig,
                        regime=regime,
                        candidate_id=owner_id,
                        strategy_name=owner_spec.strategy_name if owner_spec else owner_id,
                    )
                self._log_decision(
                    bar_index=b_idx,
                    time=ts,
                    stable_regime=regime,
                    target_candidate_id=target_id,
                    owner_candidate_id=owner_id,
                    position_side=pos_name,
                    action="HOLD_UNTIL_EXIT",
                )
                return None

            # Position belongs to the current target strategy (or unknown owner -> delegate to target)
            active_id = owner_id or target_id
            if active_id is None:
                return None
            raw_sig = self._invoke_child(active_id, bar, context)
            if raw_sig is not None:
                active_spec = self._policy_map.get_candidate(active_id)
                self._log_decision(
                    bar_index=b_idx,
                    time=ts,
                    stable_regime=regime,
                    target_candidate_id=target_id,
                    owner_candidate_id=active_id,
                    position_side=pos_name,
                    action=f"DELEGATE_{raw_sig.signal_type.name}",
                )
                return _enrich_signal_metadata(
                    raw_sig,
                    regime=regime,
                    candidate_id=active_id,
                    strategy_name=active_spec.strategy_name if active_spec else active_id,
                )
            self._log_decision(
                bar_index=b_idx,
                time=ts,
                stable_regime=regime,
                target_candidate_id=target_id,
                owner_candidate_id=active_id,
                position_side=pos_name,
                action="HOLD",
            )
            return None

        # Case 2: FLAT position
        if target_id is None or target_spec is None:
            self._log_decision(
                bar_index=b_idx,
                time=ts,
                stable_regime=regime,
                target_candidate_id=None,
                owner_candidate_id=None,
                position_side="FLAT",
                action="CASH_WAIT",
            )
            return None

        raw_sig = self._invoke_child(target_id, bar, context)
        if raw_sig is not None and raw_sig.is_entry:
            st["staged_owner_id"] = target_id
            self._log_decision(
                bar_index=b_idx,
                time=ts,
                stable_regime=regime,
                target_candidate_id=target_id,
                owner_candidate_id=target_id,
                position_side="FLAT",
                action=f"ENTRY_{raw_sig.signal_type.name}",
            )
            return _enrich_signal_metadata(
                raw_sig,
                regime=regime,
                candidate_id=target_id,
                strategy_name=target_spec.strategy_name,
            )

        self._log_decision(
            bar_index=b_idx,
            time=ts,
            stable_regime=regime,
            target_candidate_id=target_id,
            owner_candidate_id=None,
            position_side="FLAT",
            action="SCAN",
        )
        return None
