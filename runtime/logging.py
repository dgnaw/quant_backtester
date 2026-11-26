"""Structured logging with JSON formatting and in-memory capture for Backtest runs (J3)."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, TextIO

import pandas as pd


class LogLevel(Enum):
    """Supported structured log severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

    def to_python_level(self) -> int:
        return getattr(logging, self.value)

    @classmethod
    def coerce(cls, value: LogLevel | str | int) -> LogLevel:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            upper = value.strip().upper()
            if upper == "WARN":
                upper = "WARNING"
            return cls(upper)
        if isinstance(value, int):
            if value >= logging.CRITICAL:
                return cls.CRITICAL
            if value >= logging.ERROR:
                return cls.ERROR
            if value >= logging.WARNING:
                return cls.WARNING
            if value >= logging.INFO:
                return cls.INFO
            return cls.DEBUG
        raise TypeError(f"Unsupported log level: {value!r}")


def _sanitize_json_value(value: Any) -> Any:
    """Convert arbitrary Python/Pandas values into strict RFC-8259 JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json_value(v) for v in value]
    # Handle numpy scalar types without hard-importing numpy if unnecessary
    if hasattr(value, "item") and callable(value.item):
        try:
            return _sanitize_json_value(value.item())
        except Exception:
            return str(value)
    return str(value)


@dataclass(frozen=True)
class LogRecordEntry:
    """Immutable structured log record captured during a backtest run."""

    timestamp: str
    level: str
    logger: str
    event: str
    message: str
    run_id: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "logger": self.logger,
            "event": self.event,
            "message": self.message,
            "run_id": self.run_id,
            "context": _sanitize_json_value(self.context),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


class JsonLogFormatter(logging.Formatter):
    """Formats standard Python LogRecords into single-line structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        event = str(getattr(record, "structured_event", "LOG"))
        run_id = getattr(record, "structured_run_id", None)
        raw_context = getattr(record, "structured_context", {}) or {}
        entry = LogRecordEntry(
            timestamp=ts,
            level=record.levelname,
            logger=record.name,
            event=event,
            message=record.getMessage(),
            run_id=str(run_id) if run_id is not None else None,
            context=_sanitize_json_value(dict(raw_context)),
        )
        return entry.to_json()


class MemoryLogHandler(logging.Handler):
    """Thread-safe in-memory handler storing structured LogRecordEntry objects."""

    def __init__(self, level: int = logging.NOTSET) -> None:
        super().__init__(level=level)
        self._records: list[LogRecordEntry] = []

    @property
    def records(self) -> list[LogRecordEntry]:
        with self.lock:  # type: ignore[union-attr]
            return list(self._records)

    def emit(self, record: logging.LogRecord) -> None:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        event = str(getattr(record, "structured_event", "LOG"))
        run_id = getattr(record, "structured_run_id", None)
        raw_context = getattr(record, "structured_context", {}) or {}
        entry = LogRecordEntry(
            timestamp=ts,
            level=record.levelname,
            logger=record.name,
            event=event,
            message=record.getMessage(),
            run_id=str(run_id) if run_id is not None else None,
            context=_sanitize_json_value(dict(raw_context)),
        )
        with self.lock:  # type: ignore[union-attr]
            self._records.append(entry)

    def clear(self) -> None:
        with self.lock:  # type: ignore[union-attr]
            self._records.clear()

    def filter_by_event(self, event: str) -> list[LogRecordEntry]:
        return [r for r in self.records if r.event == event]


class StructuredLogger:
    """Isolated structured logger for BacktestEngine and headless services."""

    def __init__(
        self,
        name: str = "quant_backtester",
        level: LogLevel | str | int = LogLevel.INFO,
        *,
        run_id: str | None = None,
        json_stream: TextIO | None = None,
        capture_in_memory: bool = True,
    ) -> None:
        self.name = name
        self._level = LogLevel.coerce(level)
        self.run_id = run_id

        # Create an isolated Logger instance so parallel runs never clash on global handlers
        self._logger = logging.Logger(name, level=self._level.to_python_level())
        self._logger.propagate = False

        self.memory_handler: MemoryLogHandler | None = None
        if capture_in_memory:
            self.memory_handler = MemoryLogHandler()
            self._logger.addHandler(self.memory_handler)

        self.stream_handler: logging.StreamHandler | None = None
        if json_stream is not None:
            self.stream_handler = logging.StreamHandler(json_stream)
            self.stream_handler.setFormatter(JsonLogFormatter())
            self._logger.addHandler(self.stream_handler)

    @property
    def level(self) -> LogLevel:
        return self._level

    def set_level(self, level: LogLevel | str | int) -> None:
        self._level = LogLevel.coerce(level)
        self._logger.setLevel(self._level.to_python_level())

    def add_handler(self, handler: logging.Handler) -> None:
        self._logger.addHandler(handler)

    @property
    def records(self) -> list[LogRecordEntry]:
        if self.memory_handler is None:
            return []
        return self.memory_handler.records

    def clear(self) -> None:
        if self.memory_handler is not None:
            self.memory_handler.clear()

    def is_enabled_for(self, level: LogLevel | str | int) -> bool:
        coerced = LogLevel.coerce(level)
        return self._logger.isEnabledFor(coerced.to_python_level())

    def log(
        self,
        level: LogLevel | str | int,
        event: str,
        message: str,
        *,
        run_id: str | None = None,
        **context: Any,
    ) -> None:
        coerced = LogLevel.coerce(level)
        py_level = coerced.to_python_level()
        if not self._logger.isEnabledFor(py_level):
            return
        effective_run_id = run_id if run_id is not None else self.run_id
        self._logger.log(
            py_level,
            message,
            extra={
                "structured_event": event,
                "structured_run_id": effective_run_id,
                "structured_context": context,
            },
        )

    def debug(self, event: str, message: str, *, run_id: str | None = None, **context: Any) -> None:
        self.log(LogLevel.DEBUG, event, message, run_id=run_id, **context)

    def info(self, event: str, message: str, *, run_id: str | None = None, **context: Any) -> None:
        self.log(LogLevel.INFO, event, message, run_id=run_id, **context)

    def warning(self, event: str, message: str, *, run_id: str | None = None, **context: Any) -> None:
        self.log(LogLevel.WARNING, event, message, run_id=run_id, **context)

    def error(self, event: str, message: str, *, run_id: str | None = None, **context: Any) -> None:
        self.log(LogLevel.ERROR, event, message, run_id=run_id, **context)

    def critical(self, event: str, message: str, *, run_id: str | None = None, **context: Any) -> None:
        self.log(LogLevel.CRITICAL, event, message, run_id=run_id, **context)
