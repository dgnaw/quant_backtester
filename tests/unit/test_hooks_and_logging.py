"""Unit tests for Group J2 (Event Hooks) and J3 (Structured Logging)."""

from __future__ import annotations

import io
import json
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.runtime.hooks import (
    BacktestEventHooks,
    EquityEventPayload,
    EventHookSubscriber,
    FillEventPayload,
    OrderEventPayload,
    TradeEventPayload,
)
from quant_backtester.runtime.logging import LogLevel, StructuredLogger
from quant_backtester.strategies.base import Strategy, StrategyMode


def _make_bars(n: int = 10) -> pd.DataFrame:
    times = pd.date_range("2025-02-01", periods=n, freq="1h", tz="UTC")
    closes = [2000.0 + i * 3.0 for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.5 for c in closes],
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": closes,
            "volume": [500.0] * n,
        }
    )


class _HookTestStrategy(Strategy):
    name = "hook_test_strategy"
    mode = StrategyMode.EVENT_DRIVEN

    def on_bar(self, bar: pd.Series, context) -> Signal | None:
        if context.bar_index == 1 and context.position.is_flat:
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.LONG)
        if context.bar_index == 4 and context.position.is_long:
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
        return None


class _CollectorSubscriber(EventHookSubscriber):
    def __init__(self) -> None:
        self.orders: list[OrderEventPayload] = []
        self.fills: list[FillEventPayload] = []
        self.trades: list[TradeEventPayload] = []
        self.equities: list[EquityEventPayload] = []

    def on_order(self, payload: OrderEventPayload) -> None:
        self.orders.append(payload)

    def on_fill(self, payload: FillEventPayload) -> None:
        self.fills.append(payload)

    def on_trade(self, payload: TradeEventPayload) -> None:
        self.trades.append(payload)

    def on_equity(self, payload: EquityEventPayload) -> None:
        self.equities.append(payload)


# =============================================================================
# J2: Event Hooks (Order, Fill, Trade, Equity)
# =============================================================================


def test_event_hooks_emit_all_lifecycle_events_and_protect_immutability() -> None:
    df = _make_bars(10)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))

    hooks = BacktestEventHooks()
    subscriber = hooks.subscribe(_CollectorSubscriber())

    # Verify payload immutability and metadata detachment inside callback
    frozen_checks: list[bool] = []

    @hooks.on_fill
    def _inspect_fill_immutability(payload: FillEventPayload) -> None:
        with pytest.raises(FrozenInstanceError):
            payload.price = 1.0  # type: ignore[misc]
        with pytest.raises(TypeError):
            payload.metadata["mutated_by_listener"] = True  # type: ignore[index]
        frozen_checks.append(True)

    engine = BacktestEngine(cfg, hooks=hooks)
    res = engine.run(df, _HookTestStrategy(), run_id="RUN-HOOK-01")

    assert len(frozen_checks) == 2
    assert len(subscriber.fills) == 2
    assert "mutated_by_listener" not in subscriber.fills[0].metadata
    assert len(subscriber.trades) == 1
    assert subscriber.trades[0].trade_id == res.trades.iloc[0]["trade_id"]
    assert subscriber.trades[0].net_pnl == pytest.approx(float(res.trades.iloc[0]["net_pnl"]))

    order_statuses = [ev.status for ev in subscriber.orders]
    assert order_statuses.count("PENDING") == 2
    assert order_statuses.count("FILLED") == 2

    assert len(subscriber.equities) == len(df)
    assert subscriber.equities[-1].equity == pytest.approx(res.final_equity)
    assert all(ev.run_id == "RUN-HOOK-01" for ev in subscriber.equities)


def test_event_hooks_fault_isolation_vs_fail_fast() -> None:
    df = _make_bars(8)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))

    baseline = BacktestEngine(cfg).run(df, _HookTestStrategy())

    logger = StructuredLogger(level=LogLevel.INFO, capture_in_memory=True)
    safe_hooks = BacktestEventHooks(fail_fast=False, logger=logger)
    healthy_trades: list[str] = []

    @safe_hooks.on_order
    def _broken_order_listener(_payload: OrderEventPayload) -> None:
        raise RuntimeError("listener crashed intentionally")

    @safe_hooks.on_trade
    def _healthy_trade_listener(payload: TradeEventPayload) -> None:
        healthy_trades.append(payload.trade_id)

    res = BacktestEngine(cfg, hooks=safe_hooks, logger=logger).run(df, _HookTestStrategy())
    assert res.final_balance == pytest.approx(baseline.final_balance)
    assert len(res.trades) == len(baseline.trades)
    assert len(healthy_trades) == 1
    assert len(safe_hooks.errors) >= 1
    assert any(r.event == "HOOK_ERROR" and r.level == "ERROR" for r in logger.records)

    # fail_fast=True must propagate listener error immediately
    strict_hooks = BacktestEventHooks(fail_fast=True)
    strict_hooks.on_equity(lambda _p: (_ for _ in ()).throw(ValueError("strict failure")))
    with pytest.raises(ValueError, match="strict failure"):
        BacktestEngine(cfg, hooks=strict_hooks).run(df, _HookTestStrategy())


def test_event_hooks_work_with_custom_immediate_execution_model() -> None:
    df = _make_bars(8)
    hooks = BacktestEventHooks()
    sub = hooks.subscribe(_CollectorSubscriber())
    engine = BacktestEngine(EngineConfig(), execution_model="immediate", hooks=hooks)
    res = engine.run(df, _HookTestStrategy())

    assert len(res.trades) == 1
    assert len(sub.fills) == 2
    assert len(sub.trades) == 1
    assert len(sub.equities) == len(df)


# =============================================================================
# J3: Structured Logging & Log Levels
# =============================================================================


def test_structured_logger_json_stream_and_level_filtering() -> None:
    df = _make_bars(8)
    stream = io.StringIO()
    logger = StructuredLogger(
        name="test.j3",
        level=LogLevel.DEBUG,
        run_id="RUN-JSON-99",
        json_stream=stream,
        capture_in_memory=True,
    )
    # Test NaN sanitization on custom log context
    logger.info("CUSTOM_METRIC", "Testing NaN safety", sharpe=float("nan"), inf_val=float("inf"))

    engine = BacktestEngine(
        EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10)),
        logger=logger,
    )
    engine.run(df, _HookTestStrategy())

    lines = [ln for ln in stream.getvalue().splitlines() if ln.strip()]
    assert len(lines) == len(logger.records)
    parsed = [json.loads(ln) for ln in lines]

    events = [item["event"] for item in parsed]
    assert "CUSTOM_METRIC" in events
    assert "RUN_START" in events
    assert "ORDER_SUBMITTED" in events
    assert "ORDER_FILLED" in events
    assert "TRADE_CLOSED" in events
    assert "RUN_COMPLETE" in events
    assert parsed[0]["context"]["sharpe"] is None
    assert parsed[0]["context"]["inf_val"] is None

    # Level filtering: WARNING suppresses INFO/DEBUG events
    warn_logger = StructuredLogger(level=LogLevel.WARNING, capture_in_memory=True)
    BacktestEngine(EngineConfig(), logger=warn_logger).run(df, _HookTestStrategy())
    assert all(r.level in ("WARNING", "ERROR", "CRITICAL") for r in warn_logger.records)
