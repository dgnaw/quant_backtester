"""Donchian Channel Breakout (Turtle-style) Strategy with Chandelier ATR Trailing Exit."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode
from .context import StrategyContext
from .indicators import true_range
from .parameters import Parameter


class DonchianBreakoutStrategy(Strategy):
    """Turtle-inspired Donchian Channel Breakout trend-following strategy.

    Uses fixed-window `O(entry_period)` history lookups for Donchian bounds and
    `O(1)` incremental Wilder ATR state updates for fast execution on large datasets.
    """

    name = "donchian_breakout"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="entry_period",
            param_type=int,
            default=20,
            min_value=3,
            max_value=250,
            step=5,
            optimizable=True,
            description="Chu kỳ kênh Donchian vào lệnh (phá đỉnh/đáy N nến trước)",
        ),
        Parameter(
            name="exit_period",
            param_type=int,
            default=10,
            min_value=2,
            max_value=150,
            step=2,
            optimizable=True,
            description="Chu kỳ kênh Donchian thoát lệnh (<= entry_period)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ tính ATR cho Stop Loss và Chandelier Exit",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=2.0,
            min_value=0.0,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Stop Loss bảo vệ ban đầu (0.0 để tắt)",
        ),
        Parameter(
            name="chandelier_multiplier",
            param_type=float,
            default=3.0,
            min_value=0.0,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Chandelier Trailing Stop (0.0 để tắt)",
        ),
        Parameter(
            name="reverse_signals",
            param_type=bool,
            default=False,
            optimizable=False,
            description="Phát trực tiếp tín hiệu ngược chiều khi phá kênh entry ngược lại",
        ),
    )

    def __init__(
        self,
        entry_period: int = 20,
        exit_period: int = 10,
        atr_period: int = 14,
        atr_sl_multiplier: float = 2.0,
        chandelier_multiplier: float = 3.0,
        reverse_signals: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            entry_period=entry_period,
            exit_period=exit_period,
            atr_period=atr_period,
            atr_sl_multiplier=atr_sl_multiplier,
            chandelier_multiplier=chandelier_multiplier,
            reverse_signals=reverse_signals,
            **kwargs,
        )
        if int(self.exit_period) > int(self.entry_period):
            raise ValueError(
                f"exit_period ({self.exit_period}) không được lớn hơn entry_period ({self.entry_period})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "active_side": "FLAT",
            "highest_high": None,
            "lowest_low": None,
            "last_bar_index": -999,
            "atr_rma": float("nan"),
            "prev_close": float("nan"),
        }

    @property
    def warmup_period(self) -> int:
        need_atr = float(self.atr_sl_multiplier) > 0.0 or float(self.chandelier_multiplier) > 0.0
        atr_bars = int(self.atr_period) if need_atr else 1
        return max(int(self.entry_period) + 1, atr_bars)

    def _sync_position_extremes(self, bar: pd.Series, context: StrategyContext) -> None:
        pos = context.position
        high_p = float(bar["high"])
        low_p = float(bar["low"])

        if pos.is_flat:
            self.state["active_side"] = "FLAT"
            self.state["highest_high"] = None
            self.state["lowest_low"] = None
            return

        if pos.side == PositionSide.LONG:
            if self.state.get("active_side") != "LONG" or self.state.get("highest_high") is None:
                self.state["active_side"] = "LONG"
                self.state["highest_high"] = max(high_p, float(pos.entry_price))
                self.state["lowest_low"] = None
            else:
                self.state["highest_high"] = max(float(self.state["highest_high"]), high_p)
        elif pos.side == PositionSide.SHORT:
            if self.state.get("active_side") != "SHORT" or self.state.get("lowest_low") is None:
                self.state["active_side"] = "SHORT"
                self.state["lowest_low"] = min(low_p, float(pos.entry_price))
                self.state["highest_high"] = None
            else:
                self.state["lowest_low"] = min(float(self.state["lowest_low"]), low_p)

    def _update_incremental_atr(self, bar: pd.Series, context: StrategyContext) -> float:
        need_atr = float(self.atr_sl_multiplier) > 0.0 or float(self.chandelier_multiplier) > 0.0
        if not need_atr:
            return float("nan")

        b_idx = context.bar_index
        st = self.state
        if st.get("last_bar_index") == b_idx - 1 and not math.isnan(float(st.get("atr_rma", float("nan")))):
            high_p = float(bar["high"])
            low_p = float(bar["low"])
            close_p = float(bar["close"])
            prev_c = float(st["prev_close"])
            tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            alpha = 1.0 / float(self.atr_period)
            atr_val = (1.0 - alpha) * float(st["atr_rma"]) + alpha * tr_t
            st["atr_rma"] = atr_val
            st["prev_close"] = close_p
            st["last_bar_index"] = b_idx
            return atr_val

        # Initial seed on first eligible bar
        seed_hist = context.history(b_idx + 1)
        tr_s = true_range(seed_hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()
        atr_val = float(atr_s.iloc[-1])
        st["atr_rma"] = atr_val
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return atr_val if b_idx + 1 >= int(self.atr_period) else float("nan")

    def _build_entry_metadata(self, close_price: float, atr_val: float, is_long: bool) -> dict[str, Any]:
        mult = float(self.atr_sl_multiplier)
        if mult <= 0.0 or math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 0.0:
            return {}
        sl_price = close_price - mult * atr_val if is_long else close_price + mult * atr_val
        if sl_price <= 0.0 or not math.isfinite(sl_price):
            return {}
        return {"directives": {"stop_loss_price": float(sl_price)}}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        self._sync_position_extremes(bar, context)

        if context.bar_index + 1 < self.warmup_period:
            return None

        atr_val = self._update_incremental_atr(bar, context)
        need_atr = float(self.atr_sl_multiplier) > 0.0 or float(self.chandelier_multiplier) > 0.0
        if need_atr and (math.isnan(atr_val) or not math.isfinite(atr_val)):
            return None

        # Only fetch the bounded `entry_period + 1` window (prior `entry_period` bars + current bar)
        en_p = int(self.entry_period)
        ex_p = int(self.exit_period)
        win = context.history(en_p + 1)
        if len(win) < en_p + 1:
            return None

        prior_highs = win["high"].to_numpy(dtype=float)[:-1]
        prior_lows = win["low"].to_numpy(dtype=float)[:-1]

        upper_entry = float(prior_highs[-en_p:].max())
        lower_entry = float(prior_lows[-en_p:].min())
        upper_exit = float(prior_highs[-ex_p:].max())
        lower_exit = float(prior_lows[-ex_p:].min())

        close_price = float(bar["close"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if bool(self.reverse_signals) and close_price < lower_entry:
                meta = self._build_entry_metadata(close_price, atr_val, is_long=False)
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

            hit_exit_channel = close_price < lower_exit
            hit_chandelier = False
            if (
                float(self.chandelier_multiplier) > 0.0
                and self.state.get("highest_high") is not None
                and math.isfinite(atr_val)
            ):
                trail_stop = float(self.state["highest_high"]) - float(self.chandelier_multiplier) * atr_val
                hit_chandelier = close_price <= trail_stop

            if hit_exit_channel or hit_chandelier:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if bool(self.reverse_signals) and close_price > upper_entry:
                meta = self._build_entry_metadata(close_price, atr_val, is_long=True)
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

            hit_exit_channel = close_price > upper_exit
            hit_chandelier = False
            if (
                float(self.chandelier_multiplier) > 0.0
                and self.state.get("lowest_low") is not None
                and math.isfinite(atr_val)
            ):
                trail_stop = float(self.state["lowest_low"]) + float(self.chandelier_multiplier) * atr_val
                hit_chandelier = close_price >= trail_stop

            if hit_exit_channel or hit_chandelier:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if close_price > upper_entry:
            meta = self._build_entry_metadata(close_price, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)
        if close_price < lower_entry:
            meta = self._build_entry_metadata(close_price, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)
        return None
