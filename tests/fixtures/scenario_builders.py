"""Test helpers dựng nhanh dữ liệu OHLCV và Strategy kịch bản cho Group I."""
from __future__ import annotations

from typing import Any, ClassVar
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.strategies.base import Strategy, StrategyMode


class ScriptedSignalStrategy(Strategy):
    """Strategy EVENT_DRIVEN phát tín hiệu theo chỉ số nến (bar_index -> Signal | list[Signal])."""

    name = "scripted_signal_strategy"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN

    def __init__(self, signals_by_bar: dict[int, Signal | list[Signal]], warmup: int = 0):
        super().__init__()
        self.signals_by_bar = dict(signals_by_bar)
        self._warmup = int(warmup)

    @property
    def warmup_period(self) -> int:
        return self._warmup

    def on_bar(self, bar: pd.Series, context) -> Signal | list[Signal] | None:
        return self.signals_by_bar.get(context.bar_index)


def make_signal(
    time: pd.Timestamp,
    symbol: str,
    signal_type: SignalType,
    **directives: Any,
) -> Signal:
    clean = {k: v for k, v in directives.items() if v is not None}
    meta = {"directives": clean} if clean else None
    return Signal(time=time, symbol=symbol, signal_type=signal_type, metadata=meta)


def make_bars_from_rows(
    rows: list[tuple[float, float, float, float]],
    *,
    start: str = "2026-01-01 00:00:00",
    freq: str = "15min",
    tz: str = "UTC",
) -> pd.DataFrame:
    times = pd.date_range(start, periods=len(rows), freq=freq, tz=tz)
    return pd.DataFrame(
        [
            {
                "time": t,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": 100.0,
            }
            for t, (o, h, l, c) in zip(times, rows)
        ]
    )
