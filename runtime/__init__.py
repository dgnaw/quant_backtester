"""Runtime extensibility layer: Hooks, Structured Logging, Parallel Runner, and Headless API (J2, J3, J5, J6)."""

from .api import (
    BacktestRequest,
    BacktestResponse,
    BacktestService,
    run_headless_backtest,
)
from .hooks import (
    BacktestEventHooks,
    EquityEventPayload,
    EventHookSubscriber,
    FillEventPayload,
    OrderEventPayload,
    TradeEventPayload,
)
from .logging import (
    JsonLogFormatter,
    LogLevel,
    LogRecordEntry,
    MemoryLogHandler,
    StructuredLogger,
)
from .parallel import (
    BacktestJob,
    BacktestJobResult,
    ParallelBacktestRunner,
    compute_backtest_result_hash,
)

__all__ = [
    "OrderEventPayload",
    "FillEventPayload",
    "TradeEventPayload",
    "EquityEventPayload",
    "EventHookSubscriber",
    "BacktestEventHooks",
    "LogLevel",
    "LogRecordEntry",
    "JsonLogFormatter",
    "MemoryLogHandler",
    "StructuredLogger",
    "BacktestJob",
    "BacktestJobResult",
    "ParallelBacktestRunner",
    "compute_backtest_result_hash",
    "BacktestRequest",
    "BacktestResponse",
    "BacktestService",
    "run_headless_backtest",
]
