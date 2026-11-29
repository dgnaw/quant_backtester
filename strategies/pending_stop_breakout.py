"""Consolidation Box Pending Stop-Order Breakout Strategy (OrderType.STOP_MARKET)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import pandas as pd

from quant_backtester.models.order import OrderType, TimeInForce
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode
from .context import StrategyContext
from .indicators import true_range
from .parameters import Parameter


class PendingStopBreakoutStrategy(Strategy):
    """Breakout strategy that stages pending `STOP_MARKET` trap orders around tight consolidation boxes.

    - Detects tight consolidation when `box_height <= max_box_atr_mult * ATR` over the
      last `box_period` closed bars.
    - Emits a pending `STOP_MARKET` order with `stop_price = box_high + buffer_atr_mult * ATR`
      (when `close >= box_mid`) or `stop_price = box_low - buffer_atr_mult * ATR` (when
      `close < box_mid`), expiring automatically after `expire_after_bars` bars if untriggered.
    - Manages filled breakouts via ATR Trailing Stop and Failed-Breakout Exit (closing back
      beyond the consolidation midpoint).
    """

    name = "pending_stop_breakout"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="box_period",
            param_type=int,
            default=16,
            min_value=4,
            max_value=200,
            step=4,
            optimizable=True,
            description="Chu kỳ hộp tích lũy để đặt bẫy lệnh STOP_MARKET",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR đo độ nén và SL/Trailing",
        ),
        Parameter(
            name="max_box_atr_mult",
            param_type=float,
            default=5.0,
            min_value=0.5,
            max_value=30.0,
            step=0.5,
            optimizable=True,
            description="Chiều cao hộp tối đa theo bội số ATR để xác nhận trạng thái nén",
        ),
        Parameter(
            name="buffer_atr_mult",
            param_type=float,
            default=0.15,
            min_value=0.0,
            max_value=3.0,
            step=0.05,
            optimizable=True,
            description="Độ đệm ATR đặt stop_price phía ngoài biên hộp",
        ),
        Parameter(
            name="expire_after_bars",
            param_type=int,
            default=3,
            min_value=1,
            max_value=20,
            step=1,
            optimizable=True,
            description="Số nến tồn tại của lệnh chờ STOP_MARKET trước khi tự hủy (EXPIRED)",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Stop Loss bảo vệ tính từ stop_price",
        ),
        Parameter(
            name="atr_tp_multiplier",
            param_type=float,
            default=0.0,
            min_value=0.0,
            max_value=30.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Take Profit (0.0 để gồng theo Trailing Stop)",
        ),
        Parameter(
            name="trailing_atr_multiplier",
            param_type=float,
            default=2.0,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Trailing Stop sau khi khớp lệnh phá vỡ (0.0 để tắt)",
        ),
    )

    def __init__(
        self,
        box_period: int = 16,
        atr_period: int = 14,
        max_box_atr_mult: float = 5.0,
        buffer_atr_mult: float = 0.15,
        expire_after_bars: int = 3,
        atr_sl_multiplier: float = 1.5,
        atr_tp_multiplier: float = 0.0,
        trailing_atr_multiplier: float = 2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            box_period=box_period,
            atr_period=atr_period,
            max_box_atr_mult=max_box_atr_mult,
            buffer_atr_mult=buffer_atr_mult,
            expire_after_bars=expire_after_bars,
            atr_sl_multiplier=atr_sl_multiplier,
            atr_tp_multiplier=atr_tp_multiplier,
            trailing_atr_multiplier=trailing_atr_multiplier,
            **kwargs,
        )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "last_bar_index": -999,
            "pending_until_bar": -1,
            "active_side": "FLAT",
            "failure_level": None,
            "highest_high": None,
            "lowest_low": None,
            "staged_failure_level": None,
        }

    @property
    def warmup_period(self) -> int:
        return max(int(self.box_period), int(self.atr_period))

    def _update_atr(self, bar: pd.Series, context: StrategyContext) -> float:
        b_idx = context.bar_index
        st = self.state
        if st.get("last_bar_index") == b_idx - 1 and not math.isnan(float(st.get("atr_val", float("nan")))):
            high_p = float(bar["high"])
            low_p = float(bar["low"])
            close_p = float(bar["close"])
            prev_c = float(st["prev_close"])
            tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            alpha = 1.0 / float(self.atr_period)
            atr_v = (1.0 - alpha) * float(st["atr_val"]) + alpha * tr_t
            st["atr_val"] = atr_v
            st["prev_close"] = close_p
            st["last_bar_index"] = b_idx
            return atr_v

        hist = context.history(b_idx + 1)
        tr_s = true_range(hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()
        atr_v = float(atr_s.iloc[-1])
        st["atr_val"] = atr_v
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return atr_v if b_idx + 1 >= int(self.atr_period) else float("nan")

    def _sync_position_state(self, bar: pd.Series, context: StrategyContext) -> None:
        pos = context.position
        st = self.state
        high_p = float(bar["high"])
        low_p = float(bar["low"])

        if pos.is_flat:
            st["active_side"] = "FLAT"
            st["highest_high"] = None
            st["lowest_low"] = None
            st["failure_level"] = None
            return

        # Position just opened via STOP_MARKET fill
        st["pending_until_bar"] = -1
        if pos.side == PositionSide.LONG:
            if st.get("active_side") != "LONG":
                st["active_side"] = "LONG"
                st["highest_high"] = max(high_p, float(pos.entry_price))
                st["lowest_low"] = None
                st["failure_level"] = st.get("staged_failure_level")
            else:
                st["highest_high"] = max(float(st["highest_high"]), high_p)
        elif pos.side == PositionSide.SHORT:
            if st.get("active_side") != "SHORT":
                st["active_side"] = "SHORT"
                st["lowest_low"] = min(low_p, float(pos.entry_price))
                st["highest_high"] = None
                st["failure_level"] = st.get("staged_failure_level")
            else:
                st["lowest_low"] = min(float(st["lowest_low"]), low_p)

    def _build_stop_directives(
        self,
        *,
        is_long: bool,
        stop_price: float,
        atr_val: float,
    ) -> dict[str, Any]:
        directives: dict[str, Any] = {
            "order_type": OrderType.STOP_MARKET,
            "stop_price": float(stop_price),
            "time_in_force": TimeInForce.GTC,
            "expire_after_bars": int(self.expire_after_bars),
        }
        sl_mult = float(self.atr_sl_multiplier)
        if sl_mult > 0.0 and atr_val > 0.0 and math.isfinite(atr_val):
            sl_p = stop_price - sl_mult * atr_val if is_long else stop_price + sl_mult * atr_val
            if sl_p > 0.0 and math.isfinite(sl_p):
                directives["stop_loss_price"] = float(sl_p)
        tp_mult = float(self.atr_tp_multiplier)
        if tp_mult > 0.0 and atr_val > 0.0 and math.isfinite(atr_val):
            tp_p = stop_price + tp_mult * atr_val if is_long else stop_price - tp_mult * atr_val
            if tp_p > 0.0 and math.isfinite(tp_p):
                directives["take_profit_price"] = float(tp_p)
        return {"directives": directives}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        self._sync_position_state(bar, context)
        b_idx = context.bar_index
        if b_idx + 1 < self.warmup_period:
            return None

        atr_val = self._update_atr(bar, context)
        if math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 1e-12:
            return None

        close_p = float(bar["close"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position
        st = self.state

        # Manage open breakout position: Failed-Breakout Exit or ATR Trailing Stop
        if pos.side == PositionSide.LONG:
            fail_lvl = st.get("failure_level")
            hit_fail = fail_lvl is not None and close_p <= float(fail_lvl)
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("highest_high") is not None:
                trail_stop = float(st["highest_high"]) - float(self.trailing_atr_multiplier) * atr_val
                hit_trail = close_p <= trail_stop
            if hit_fail or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            fail_lvl = st.get("failure_level")
            hit_fail = fail_lvl is not None and close_p >= float(fail_lvl)
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("lowest_low") is not None:
                trail_stop = float(st["lowest_low"]) + float(self.trailing_atr_multiplier) * atr_val
                hit_trail = close_p >= trail_stop
            if hit_fail or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        # Do not overwrite an active pending STOP_MARKET order before its natural expiry window
        if b_idx <= int(st.get("pending_until_bar", -1)):
            return None

        bp = int(self.box_period)
        win = context.history(bp)
        if len(win) < bp:
            return None

        box_high = float(win["high"].max())
        box_low = float(win["low"].min())
        box_mid = 0.5 * (box_high + box_low)
        box_height = box_high - box_low
        if box_height <= 0.0:
            return None

        # Consolidation compression guard
        if (box_height / atr_val) > float(self.max_box_atr_mult):
            return None

        buf = float(self.buffer_atr_mult)
        st["pending_until_bar"] = b_idx + int(self.expire_after_bars)
        st["staged_failure_level"] = box_mid

        if close_p >= box_mid:
            stop_p = box_high + buf * atr_val
            meta = self._build_stop_directives(is_long=True, stop_price=stop_p, atr_val=atr_val)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        stop_p = max(1e-6, box_low - buf * atr_val)
        meta = self._build_stop_directives(is_long=False, stop_price=stop_p, atr_val=atr_val)
        return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)
