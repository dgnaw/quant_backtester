"""Read-only event hooks for Order, Fill, Trade, and Equity lifecycle transitions (J2)."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

import pandas as pd

from .logging import StructuredLogger

_STD_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrderEventPayload:
    """Read-only snapshot emitted when an Order transitions state."""

    run_id: str
    event_type: str
    order_id: str
    symbol: str
    side: str
    order_type: str
    status: str
    quantity: float
    units: float
    bar_index: int
    time: pd.Timestamp
    origin: str
    reason: str
    limit_price: float | None = None
    stop_price: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Freeze metadata mapping so hook listeners cannot mutate internal Order or sibling state
        object.__setattr__(
            self, "metadata", MappingProxyType(copy.deepcopy(dict(self.metadata)))
        )


@dataclass(frozen=True)
class FillEventPayload:
    """Read-only snapshot emitted immediately after a Fill is committed."""

    run_id: str
    fill_id: str
    order_id: str
    symbol: str
    side: str
    price: float
    quantity: float
    units: float
    fee: float
    slippage: float
    bar_index: int
    time: pd.Timestamp
    reason: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "metadata", MappingProxyType(copy.deepcopy(dict(self.metadata)))
        )


@dataclass(frozen=True)
class TradeEventPayload:
    """Read-only snapshot emitted when a closed TradeRecord is finalized."""

    run_id: str
    trade_id: str
    position_id: str
    symbol: str
    direction: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: float
    units: float
    gross_pnl: float
    net_pnl: float
    total_fee: float
    return_pct: float
    r_multiple: float | None
    reason: str


@dataclass(frozen=True)
class EquityEventPayload:
    """Read-only snapshot emitted at each Mark-to-Market equity snapshot."""

    run_id: str
    bar_index: int
    time: pd.Timestamp
    balance: float
    equity: float
    unrealized_pnl: float
    used_margin: float
    free_margin: float
    open_positions: int
    drawdown_pct: float


class EventHookSubscriber:
    """Optional class-based subscriber interface for BacktestEventHooks."""

    def on_order(self, payload: OrderEventPayload) -> None:
        """Called on Order lifecycle events."""

    def on_fill(self, payload: FillEventPayload) -> None:
        """Called when a Fill is committed."""

    def on_trade(self, payload: TradeEventPayload) -> None:
        """Called when a closed Trade is recorded."""

    def on_equity(self, payload: EquityEventPayload) -> None:
        """Called at each bar's Mark-to-Market equity snapshot."""


OrderHookFn = Callable[[OrderEventPayload], None]
FillHookFn = Callable[[FillEventPayload], None]
TradeHookFn = Callable[[TradeEventPayload], None]
EquityHookFn = Callable[[EquityEventPayload], None]


class BacktestEventHooks:
    """Registry and fault-isolated dispatcher for Order, Fill, Trade, and Equity hooks."""

    def __init__(
        self,
        *,
        fail_fast: bool = False,
        logger: StructuredLogger | None = None,
    ) -> None:
        self.fail_fast = bool(fail_fast)
        self.logger = logger
        self._order_callbacks: list[OrderHookFn] = []
        self._fill_callbacks: list[FillHookFn] = []
        self._trade_callbacks: list[TradeHookFn] = []
        self._equity_callbacks: list[EquityHookFn] = []
        self.errors: list[dict[str, Any]] = []

    @property
    def has_listeners(self) -> bool:
        return bool(
            self._order_callbacks
            or self._fill_callbacks
            or self._trade_callbacks
            or self._equity_callbacks
        )

    @property
    def has_order_listeners(self) -> bool:
        return bool(self._order_callbacks)

    @property
    def has_fill_listeners(self) -> bool:
        return bool(self._fill_callbacks)

    @property
    def has_trade_listeners(self) -> bool:
        return bool(self._trade_callbacks)

    @property
    def has_equity_listeners(self) -> bool:
        return bool(self._equity_callbacks)

    def on_order(self, callback: OrderHookFn) -> OrderHookFn:
        if not callable(callback):
            raise TypeError("on_order callback must be callable.")
        self._order_callbacks.append(callback)
        return callback

    def on_fill(self, callback: FillHookFn) -> FillHookFn:
        if not callable(callback):
            raise TypeError("on_fill callback must be callable.")
        self._fill_callbacks.append(callback)
        return callback

    def on_trade(self, callback: TradeHookFn) -> TradeHookFn:
        if not callable(callback):
            raise TypeError("on_trade callback must be callable.")
        self._trade_callbacks.append(callback)
        return callback

    def on_equity(self, callback: EquityHookFn) -> EquityHookFn:
        if not callable(callback):
            raise TypeError("on_equity callback must be callable.")
        self._equity_callbacks.append(callback)
        return callback

    def subscribe(self, subscriber: EventHookSubscriber) -> EventHookSubscriber:
        """Register an EventHookSubscriber's overridden methods."""
        if not isinstance(subscriber, EventHookSubscriber):
            raise TypeError("subscriber must inherit from EventHookSubscriber.")
        if subscriber.__class__.on_order is not EventHookSubscriber.on_order:
            self.on_order(subscriber.on_order)
        if subscriber.__class__.on_fill is not EventHookSubscriber.on_fill:
            self.on_fill(subscriber.on_fill)
        if subscriber.__class__.on_trade is not EventHookSubscriber.on_trade:
            self.on_trade(subscriber.on_trade)
        if subscriber.__class__.on_equity is not EventHookSubscriber.on_equity:
            self.on_equity(subscriber.on_equity)
        return subscriber

    def _dispatch(self, hook_name: str, callbacks: list[Callable[[Any], None]], payload: Any) -> None:
        for cb in callbacks:
            try:
                cb(payload)
            except Exception as exc:
                if self.fail_fast:
                    raise
                cb_name = getattr(cb, "__qualname__", getattr(cb, "__name__", repr(cb)))
                err_info = {
                    "hook": hook_name,
                    "callback": cb_name,
                    "error": repr(exc),
                }
                self.errors.append(err_info)
                run_id = getattr(payload, "run_id", None)
                if self.logger is not None:
                    self.logger.error(
                        "HOOK_ERROR",
                        f"Hook '{hook_name}' callback '{cb_name}' raised {exc!r}",
                        run_id=run_id,
                        hook=hook_name,
                        callback=cb_name,
                        error=repr(exc),
                    )
                else:
                    _STD_LOGGER.error(
                        "Hook '%s' callback '%s' raised %r", hook_name, cb_name, exc
                    )

    def emit_order(self, payload: OrderEventPayload) -> None:
        if self._order_callbacks:
            self._dispatch("on_order", self._order_callbacks, payload)

    def emit_fill(self, payload: FillEventPayload) -> None:
        if self._fill_callbacks:
            self._dispatch("on_fill", self._fill_callbacks, payload)

    def emit_trade(self, payload: TradeEventPayload) -> None:
        if self._trade_callbacks:
            self._dispatch("on_trade", self._trade_callbacks, payload)

    def emit_equity(self, payload: EquityEventPayload) -> None:
        if self._equity_callbacks:
            self._dispatch("on_equity", self._equity_callbacks, payload)
