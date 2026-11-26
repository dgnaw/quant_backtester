"""Chiến lược ví dụ RSI Mean Reversion (hỗ trợ StrategyMode.BOTH) cho tài liệu Group I."""
from __future__ import annotations

from typing import ClassVar
import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide
from quant_backtester.strategies.base import Strategy, StrategyMode, StrategySignals
from quant_backtester.strategies.context import StrategyContext
from quant_backtester.strategies.parameters import Parameter


def _wilder_rsi(closes: pd.Series, period: int) -> pd.Series:
    delta = closes.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)
    return rsi


class RSIMeanReversionExample(Strategy):
    """Chiến lược RSI Mean Reversion mẫu: vào Long khi RSI < oversold, Short khi RSI > overbought."""

    name = "rsi_mean_reversion_example"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(name="period", param_type=int, default=14, min_value=2, max_value=200, step=1, optimizable=True),
        Parameter(name="oversold", param_type=float, default=30.0, min_value=1.0, max_value=49.0, step=5.0, optimizable=True),
        Parameter(name="overbought", param_type=float, default=70.0, min_value=51.0, max_value=99.0, step=5.0, optimizable=True),
    )

    def __init__(self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0, **kwargs):
        super().__init__(period=period, oversold=oversold, overbought=overbought, **kwargs)

    @property
    def warmup_period(self) -> int:
        return int(self.period) + 1

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        rsi = _wilder_rsi(df["close"], int(self.period))
        df["rsi"] = rsi
        df["entry_signal"] = 0
        df.loc[rsi < float(self.oversold), "entry_signal"] = 1
        df.loc[rsi > float(self.overbought), "entry_signal"] = -1
        df["exit_long_signal"] = rsi.notna() & (rsi >= 50.0)
        df["exit_short_signal"] = rsi.notna() & (rsi <= 50.0)
        return StrategySignals(df)

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        hist = context.history(self.warmup_period)
        if len(hist) < self.warmup_period:
            return None
        rsi_val = float(_wilder_rsi(hist["close"], int(self.period)).iloc[-1])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG) if rsi_val >= 50.0 else None
        if pos.side == PositionSide.SHORT:
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT) if rsi_val <= 50.0 else None
        if rsi_val < float(self.oversold):
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG)
        if rsi_val > float(self.overbought):
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT)
        return None
