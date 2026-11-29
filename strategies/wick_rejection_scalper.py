"""Order-Book Wick Rejection & Limit Maker Scalper Strategy (EVENT_DRIVEN)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.order import OrderType, TimeInForce
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode
from .context import StrategyContext
from .indicators import rsi, true_range
from .parameters import Parameter


class WickRejectionScalperStrategy(Strategy):
    """Microstructure Pinbar / Wick-Rejection scalper with optional 1-bar LIMIT maker entry and strict Time Stop.

    - Detects liquidity-sweep wick rejection (`bull_pinbar` / `bear_pinbar`) at short-term
      RSI extremes or outer Rolling VWAP bands, guarded by `min_atr_pct`.
    - Supports `execution_style = "LIMIT"` (places a 1-bar passive `OrderType.LIMIT` order
      retesting the rejected wick for zero slippage) or `"MARKET"`.
    - Enforces a strict `max_holding_bars` Time Stop alongside tight wick-tip SL and ATR TP.
    """

    name = "wick_rejection_scalper"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="vwap_period",
            param_type=int,
            default=20,
            min_value=3,
            max_value=200,
            step=5,
            optimizable=True,
            description="Chu kỳ Rolling VWAP xác định biên quá mua/quá bán",
        ),
        Parameter(
            name="vwap_std_mult",
            param_type=float,
            default=1.5,
            min_value=0.5,
            max_value=4.0,
            step=0.25,
            optimizable=True,
            description="Hệ số độ lệch chuẩn dải VWAP",
        ),
        Parameter(
            name="rsi_period",
            param_type=int,
            default=3,
            min_value=2,
            max_value=30,
            step=1,
            optimizable=True,
            description="Chu kỳ RSI cực ngắn xác nhận quá bán/quá mua",
        ),
        Parameter(
            name="rsi_oversold",
            param_type=float,
            default=30.0,
            min_value=1.0,
            max_value=49.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá bán RSI cho bull pinbar",
        ),
        Parameter(
            name="rsi_overbought",
            param_type=float,
            default=70.0,
            min_value=51.0,
            max_value=99.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá mua RSI cho bear pinbar",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR đo biến động và SL/TP",
        ),
        Parameter(
            name="min_atr_pct",
            param_type=float,
            default=0.0005,
            min_value=0.0,
            max_value=0.2,
            step=0.0005,
            optimizable=False,
            description="Ngưỡng ATR/close tối thiểu chống nhiễu Spread",
        ),
        Parameter(
            name="execution_style",
            param_type=str,
            default="LIMIT",
            choices=("MARKET", "LIMIT"),
            optimizable=False,
            description="Kiểu khớp lệnh: LIMIT (đón test lại râu nến 1 bar, 0 slippage) hoặc MARKET",
        ),
        Parameter(
            name="limit_pullback_atr",
            param_type=float,
            default=0.25,
            min_value=0.05,
            max_value=2.0,
            step=0.05,
            optimizable=True,
            description="Khoảng lùi ATR từ giá đóng cửa để đặt lệnh LIMIT retest râu nến",
        ),
        Parameter(
            name="sl_wick_buffer_atr",
            param_type=float,
            default=0.2,
            min_value=0.0,
            max_value=5.0,
            step=0.1,
            optimizable=True,
            description="Đệm ATR dưới chóp râu nến làm Stop Loss",
        ),
        Parameter(
            name="tp_atr_mult",
            param_type=float,
            default=1.2,
            min_value=0.2,
            max_value=10.0,
            step=0.2,
            optimizable=True,
            description="Mục tiêu Take Profit ngắn theo bội số ATR",
        ),
        Parameter(
            name="max_holding_bars",
            param_type=int,
            default=3,
            min_value=1,
            max_value=20,
            step=1,
            optimizable=True,
            description="Số nến giữ lệnh tối đa (Strict Time Stop cho Scalping)",
        ),
    )

    def __init__(
        self,
        vwap_period: int = 20,
        vwap_std_mult: float = 1.5,
        rsi_period: int = 3,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        atr_period: int = 14,
        min_atr_pct: float = 0.0005,
        execution_style: str = "LIMIT",
        limit_pullback_atr: float = 0.25,
        sl_wick_buffer_atr: float = 0.2,
        tp_atr_mult: float = 1.2,
        max_holding_bars: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            vwap_period=vwap_period,
            vwap_std_mult=vwap_std_mult,
            rsi_period=rsi_period,
            rsi_oversold=rsi_oversold,
            rsi_overbought=rsi_overbought,
            atr_period=atr_period,
            min_atr_pct=min_atr_pct,
            execution_style=execution_style,
            limit_pullback_atr=limit_pullback_atr,
            sl_wick_buffer_atr=sl_wick_buffer_atr,
            tp_atr_mult=tp_atr_mult,
            max_holding_bars=max_holding_bars,
            **kwargs,
        )
        if float(self.rsi_oversold) >= float(self.rsi_overbought):
            raise ValueError(
                f"rsi_oversold ({self.rsi_oversold}) phải nhỏ hơn rsi_overbought ({self.rsi_overbought})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "last_bar_index": -999,
            "active_side": "FLAT",
            "bars_held": 0,
        }

    @property
    def warmup_period(self) -> int:
        return max(int(self.vwap_period), int(self.atr_period), int(self.rsi_period) + 1)

    def _sync_position_state(self, context: StrategyContext) -> None:
        pos = context.position
        st = self.state
        if pos.is_flat:
            st["active_side"] = "FLAT"
            st["bars_held"] = 0
            return
        side_str = "LONG" if pos.side == PositionSide.LONG else "SHORT"
        if st.get("active_side") != side_str:
            st["active_side"] = side_str
            st["bars_held"] = 1
        else:
            st["bars_held"] = int(st.get("bars_held", 0)) + 1

    def _seed_or_step_indicators(self, bar: pd.Series, context: StrategyContext) -> tuple[float, float]:
        b_idx = context.bar_index
        st = self.state
        if st.get("last_bar_index") == b_idx - 1:
            close_p = float(bar["close"])
            high_p = float(bar["high"])
            low_p = float(bar["low"])
            prev_c = float(st["prev_close"])

            tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            a_atr = 1.0 / float(self.atr_period)
            atr_v = (1.0 - a_atr) * float(st["atr_val"]) + a_atr * tr_t

            diff = close_p - prev_c
            g_t = diff if diff > 0.0 else 0.0
            l_t = -diff if diff < 0.0 else 0.0
            a_rsi = 1.0 / float(self.rsi_period)
            avg_g = (1.0 - a_rsi) * float(st["rsi_avg_gain"]) + a_rsi * g_t
            avg_l = (1.0 - a_rsi) * float(st["rsi_avg_loss"]) + a_rsi * l_t
            st["rsi_avg_gain"] = avg_g
            st["rsi_avg_loss"] = avg_l
            if avg_g <= 1e-12 and avg_l <= 1e-12:
                rsi_v = 50.0
            elif avg_l <= 1e-12:
                rsi_v = 100.0
            else:
                rsi_v = 100.0 - (100.0 / (1.0 + (avg_g / avg_l)))

            st["atr_val"] = atr_v
            st["rsi_val"] = rsi_v
            st["prev_close"] = close_p
            st["last_bar_index"] = b_idx
            return atr_v, rsi_v

        hist = context.history(b_idx + 1)
        closes = hist["close"].astype(float)
        tr_s = true_range(hist)
        atr_v = float(tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean().iloc[-1])

        delta = closes.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        gain.iloc[0] = np.nan
        loss.iloc[0] = np.nan
        a_rsi = 1.0 / float(self.rsi_period)
        st["rsi_avg_gain"] = float(gain.ewm(alpha=a_rsi, adjust=False, min_periods=1).mean().iloc[-1])
        st["rsi_avg_loss"] = float(loss.ewm(alpha=a_rsi, adjust=False, min_periods=1).mean().iloc[-1])
        rsi_v = float(rsi(closes, period=int(self.rsi_period)).iloc[-1])

        st["atr_val"] = atr_v
        st["rsi_val"] = rsi_v
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return atr_v, rsi_v

    def _build_entry_metadata(
        self,
        *,
        is_long: bool,
        close_p: float,
        high_p: float,
        low_p: float,
        atr_val: float,
    ) -> dict[str, Any]:
        directives: dict[str, Any] = {}
        ref_price = close_p
        if self.execution_style == "LIMIT":
            lim_off = float(self.limit_pullback_atr) * atr_val
            lim_p = (close_p - lim_off) if is_long else (close_p + lim_off)
            if lim_p > 0.0 and math.isfinite(lim_p):
                directives["order_type"] = OrderType.LIMIT
                directives["limit_price"] = float(lim_p)
                directives["time_in_force"] = TimeInForce.GTC
                directives["expire_after_bars"] = 1
                ref_price = lim_p

        buf = float(self.sl_wick_buffer_atr) * atr_val
        if is_long:
            sl_p = min(low_p - buf, ref_price - 0.5 * atr_val)
            tp_p = ref_price + float(self.tp_atr_mult) * atr_val
        else:
            sl_p = max(high_p + buf, ref_price + 0.5 * atr_val)
            tp_p = ref_price - float(self.tp_atr_mult) * atr_val

        if sl_p > 0.0 and math.isfinite(sl_p):
            directives["stop_loss_price"] = float(sl_p)
        if tp_p > 0.0 and math.isfinite(tp_p):
            directives["take_profit_price"] = float(tp_p)
        return {"directives": directives} if directives else {}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        self._sync_position_state(context)
        if context.bar_index + 1 < self.warmup_period:
            return None

        atr_val, rsi_val = self._seed_or_step_indicators(bar, context)
        if math.isnan(atr_val) or math.isnan(rsi_val) or atr_val <= 1e-12:
            return None

        ts = pd.Timestamp(bar["time"])
        pos = context.position

        # Strict Time Stop for Scalping
        if pos.side == PositionSide.LONG:
            if int(self.state.get("bars_held", 0)) >= int(self.max_holding_bars):
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if int(self.state.get("bars_held", 0)) >= int(self.max_holding_bars):
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        close_p = float(bar["close"])

        if (atr_val / max(abs(close_p), 1e-12)) < float(self.min_atr_pct):
            return None

        # Candle microstructure pinbar check
        c_range = high_p - low_p
        if c_range < 0.8 * atr_val or c_range <= 1e-12:
            return None
        upper_wick = high_p - max(open_p, close_p)
        lower_wick = min(open_p, close_p) - low_p
        clv = max(0.0, min(1.0, (close_p - low_p) / c_range))

        bull_pin = (lower_wick >= 0.55 * c_range) and (clv >= 0.65)
        bear_pin = (upper_wick >= 0.55 * c_range) and (clv <= 0.35)
        if not (bull_pin or bear_pin):
            return None

        # Bounded Rolling VWAP bands check
        vp = int(self.vwap_period)
        win = context.history(vp)
        if len(win) < vp:
            return None
        tp_arr = (
            win["high"].to_numpy(dtype=float)
            + win["low"].to_numpy(dtype=float)
            + win["close"].to_numpy(dtype=float)
        ) / 3.0
        if "volume" in win.columns:
            vol_arr = win["volume"].to_numpy(dtype=float)
            sum_v = float(vol_arr.sum())
            vwap_val = float((tp_arr * vol_arr).sum() / sum_v) if sum_v > 1e-12 else float(tp_arr.mean())
        else:
            vwap_val = float(tp_arr.mean())
        tp_std = float(pd.Series(tp_arr).std(ddof=1))
        vwap_upper = vwap_val + float(self.vwap_std_mult) * tp_std
        vwap_lower = vwap_val - float(self.vwap_std_mult) * tp_std

        if bull_pin and (rsi_val <= float(self.rsi_oversold) or low_p <= vwap_lower):
            meta = self._build_entry_metadata(
                is_long=True, close_p=close_p, high_p=high_p, low_p=low_p, atr_val=atr_val
            )
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if bear_pin and (rsi_val >= float(self.rsi_overbought) or high_p >= vwap_upper):
            meta = self._build_entry_metadata(
                is_long=False, close_p=close_p, high_p=high_p, low_p=low_p, atr_val=atr_val
            )
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
