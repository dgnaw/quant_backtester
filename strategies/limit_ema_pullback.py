"""Dynamic EMA Limit-Order Retracement Pullback Strategy (OrderType.LIMIT)."""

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
from .indicators import true_range
from .parameters import Parameter


class LimitEmaPullbackStrategy(Strategy):
    """Pullback-in-trend strategy placing passive `OrderType.LIMIT` orders at the dynamic EMA value zone.

    - Confirms trend alignment (`EMA_fast > EMA_slow` for uptrend, symmetric for downtrend),
      `ADX >= adx_min_threshold`, and healthy pullback depth `[min_pullback_atr, max_pullback_atr]`.
    - Stages a passive `OrderType.LIMIT` order near `EMA_fast -/+ limit_offset_atr * ATR`
      with `TimeInForce.GTC` and `expire_after_bars`, achieving zero slippage on intrabar fills
      in `StandardExecutionModel` and automatically expiring if price runs away without retracing.
    - Manages filled trades via trend-structure exit (`close < EMA_slow` for LONG) and
      ATR Trailing Stop, with initial protective SL and swing-extreme Take Profit.
    """

    name = "limit_ema_pullback"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="fast_period",
            param_type=int,
            default=20,
            min_value=2,
            max_value=150,
            step=2,
            optimizable=True,
            description="Chu kỳ EMA nhanh định vùng đặt lệnh chờ LIMIT",
        ),
        Parameter(
            name="slow_period",
            param_type=int,
            default=50,
            min_value=5,
            max_value=300,
            step=5,
            optimizable=True,
            description="Chu kỳ EMA chậm định xu hướng chính (> fast_period)",
        ),
        Parameter(
            name="swing_period",
            param_type=int,
            default=20,
            min_value=4,
            max_value=200,
            step=4,
            optimizable=True,
            description="Chu kỳ đo đỉnh/đáy gần nhất để tính độ sâu nhịp hồi và Take Profit",
        ),
        Parameter(
            name="adx_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ ADX xác nhận xu hướng",
        ),
        Parameter(
            name="adx_min_threshold",
            param_type=float,
            default=18.0,
            min_value=0.0,
            max_value=60.0,
            step=2.5,
            optimizable=True,
            description="Ngưỡng ADX tối thiểu (0.0 để tắt bộ lọc ADX)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR cho độ lệch Limit, SL và Trailing Stop",
        ),
        Parameter(
            name="min_pullback_atr",
            param_type=float,
            default=0.0,
            min_value=0.0,
            max_value=10.0,
            step=0.25,
            optimizable=True,
            description="Độ sâu nhịp hồi tối thiểu (đơn vị ATR)",
        ),
        Parameter(
            name="max_pullback_atr",
            param_type=float,
            default=3.0,
            min_value=0.25,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Độ sâu nhịp hồi tối đa (đơn vị ATR) tránh bắt dao rơi",
        ),
        Parameter(
            name="limit_offset_atr",
            param_type=float,
            default=0.25,
            min_value=0.0,
            max_value=5.0,
            step=0.1,
            optimizable=True,
            description="Khoảng lùi ATR từ EMA nhanh cho giá đặt lệnh LIMIT",
        ),
        Parameter(
            name="expire_after_bars",
            param_type=int,
            default=3,
            min_value=1,
            max_value=20,
            step=1,
            optimizable=True,
            description="Số nến tồn tại của lệnh chờ LIMIT trước khi tự hủy (EXPIRED)",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Stop Loss bảo vệ tính từ limit_price",
        ),
        Parameter(
            name="trailing_atr_multiplier",
            param_type=float,
            default=2.0,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Trailing Stop sau khi khớp lệnh (0.0 để tắt)",
        ),
    )

    def __init__(
        self,
        fast_period: int = 20,
        slow_period: int = 50,
        swing_period: int = 20,
        adx_period: int = 14,
        adx_min_threshold: float = 18.0,
        atr_period: int = 14,
        min_pullback_atr: float = 0.0,
        max_pullback_atr: float = 3.0,
        limit_offset_atr: float = 0.25,
        expire_after_bars: int = 3,
        atr_sl_multiplier: float = 1.5,
        trailing_atr_multiplier: float = 2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            fast_period=fast_period,
            slow_period=slow_period,
            swing_period=swing_period,
            adx_period=adx_period,
            adx_min_threshold=adx_min_threshold,
            atr_period=atr_period,
            min_pullback_atr=min_pullback_atr,
            max_pullback_atr=max_pullback_atr,
            limit_offset_atr=limit_offset_atr,
            expire_after_bars=expire_after_bars,
            atr_sl_multiplier=atr_sl_multiplier,
            trailing_atr_multiplier=trailing_atr_multiplier,
            **kwargs,
        )
        if int(self.fast_period) >= int(self.slow_period):
            raise ValueError(
                f"fast_period ({self.fast_period}) phải nhỏ hơn slow_period ({self.slow_period})."
            )
        if float(self.min_pullback_atr) >= float(self.max_pullback_atr):
            raise ValueError(
                f"min_pullback_atr ({self.min_pullback_atr}) phải nhỏ hơn max_pullback_atr ({self.max_pullback_atr})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "last_bar_index": -999,
            "pending_until_bar": -1,
            "active_side": "FLAT",
            "highest_high": None,
            "lowest_low": None,
        }

    @property
    def warmup_period(self) -> int:
        wp = max(int(self.slow_period), int(self.swing_period), int(self.atr_period))
        if float(self.adx_min_threshold) > 0.0:
            wp = max(wp, int(self.adx_period) * 2)
        return wp

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        st = self.state
        closes = hist["close"].astype(float)
        ef_s = closes.ewm(span=int(self.fast_period), adjust=False, min_periods=1).mean()
        es_s = closes.ewm(span=int(self.slow_period), adjust=False, min_periods=1).mean()
        tr_s = true_range(hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()

        st["last_bar_index"] = bar_index
        st["ema_fast"] = float(ef_s.iloc[-1])
        st["ema_slow"] = float(es_s.iloc[-1])
        st["atr_val"] = float(atr_s.iloc[-1])
        st["prev_high"] = float(hist["high"].iloc[-1])
        st["prev_low"] = float(hist["low"].iloc[-1])
        st["prev_close"] = float(closes.iloc[-1])

        if float(self.adx_min_threshold) > 0.0:
            p = int(self.adx_period)
            alpha = 1.0 / float(p)
            high = hist["high"].astype(float)
            low = hist["low"].astype(float)
            up_move = high.diff()
            down_move = -low.diff()
            plus_dm = pd.Series(
                np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
                index=hist.index,
                dtype=float,
            )
            minus_dm = pd.Series(
                np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
                index=hist.index,
                dtype=float,
            )
            plus_dm.iloc[0] = np.nan
            minus_dm.iloc[0] = np.nan

            adx_atr_full = tr_s.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            adx_atr_valid = tr_s.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
            sm_plus = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            sm_minus = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            sm_plus_v = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
            sm_minus_v = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=p).mean()

            with np.errstate(divide="ignore", invalid="ignore"):
                p_di = pd.Series(
                    np.where(
                        adx_atr_valid.notna() & (adx_atr_valid > 1e-12),
                        100.0 * (sm_plus_v / adx_atr_valid),
                        np.where(adx_atr_valid.notna(), 0.0, np.nan),
                    ),
                    index=hist.index,
                    dtype=float,
                )
                m_di = pd.Series(
                    np.where(
                        adx_atr_valid.notna() & (adx_atr_valid > 1e-12),
                        100.0 * (sm_minus_v / adx_atr_valid),
                        np.where(adx_atr_valid.notna(), 0.0, np.nan),
                    ),
                    index=hist.index,
                    dtype=float,
                )
                di_sum = p_di + m_di
                dx = pd.Series(
                    np.where(
                        di_sum.notna() & (di_sum > 1e-12),
                        100.0 * ((p_di - m_di).abs() / di_sum),
                        np.where(di_sum.notna(), 0.0, np.nan),
                    ),
                    index=hist.index,
                    dtype=float,
                )
            adx_s = dx.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            adx_valid = dx.ewm(alpha=alpha, adjust=False, min_periods=p).mean()

            st["adx_atr"] = float(adx_atr_full.iloc[-1])
            st["sm_plus"] = float(sm_plus.iloc[-1])
            st["sm_minus"] = float(sm_minus.iloc[-1])
            st["adx_rma"] = float(adx_s.iloc[-1]) if pd.notna(adx_s.iloc[-1]) else float("nan")
            st["dx_count"] = int(dx.notna().sum())
            st["adx_val"] = float(adx_valid.iloc[-1]) if pd.notna(adx_valid.iloc[-1]) else float("nan")
        else:
            st["adx_val"] = float("nan")

    def _step_incremental_state(self, bar: pd.Series, bar_index: int) -> None:
        st = self.state
        close_p = float(bar["close"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        prev_close = float(st["prev_close"])
        prev_high = float(st["prev_high"])
        prev_low = float(st["prev_low"])

        a_fast = 2.0 / (float(self.fast_period) + 1.0)
        a_slow = 2.0 / (float(self.slow_period) + 1.0)
        st["ema_fast"] = (1.0 - a_fast) * float(st["ema_fast"]) + a_fast * close_p
        st["ema_slow"] = (1.0 - a_slow) * float(st["ema_slow"]) + a_slow * close_p

        tr_t = max(high_p - low_p, abs(high_p - prev_close), abs(low_p - prev_close))
        a_atr = 1.0 / float(self.atr_period)
        st["atr_val"] = (1.0 - a_atr) * float(st["atr_val"]) + a_atr * tr_t

        if float(self.adx_min_threshold) > 0.0:
            p = int(self.adx_period)
            a_adx = 1.0 / float(p)
            up_m = high_p - prev_high
            dn_m = prev_low - low_p
            pdm = up_m if (up_m > dn_m and up_m > 0.0) else 0.0
            mdm = dn_m if (dn_m > up_m and dn_m > 0.0) else 0.0

            adx_atr = (1.0 - a_adx) * float(st["adx_atr"]) + a_adx * tr_t
            sm_plus = (1.0 - a_adx) * float(st["sm_plus"]) + a_adx * pdm
            sm_minus = (1.0 - a_adx) * float(st["sm_minus"]) + a_adx * mdm
            st["adx_atr"] = adx_atr
            st["sm_plus"] = sm_plus
            st["sm_minus"] = sm_minus

            if bar_index >= p:
                p_di = 100.0 * (sm_plus / adx_atr) if adx_atr > 1e-12 else 0.0
                m_di = 100.0 * (sm_minus / adx_atr) if adx_atr > 1e-12 else 0.0
                di_s = p_di + m_di
                dx_t = 100.0 * (abs(p_di - m_di) / di_s) if di_s > 1e-12 else 0.0
                prev_rma = float(st["adx_rma"])
                adx_rma = dx_t if math.isnan(prev_rma) else ((1.0 - a_adx) * prev_rma + a_adx * dx_t)
                dx_cnt = int(st["dx_count"]) + 1
                st["adx_rma"] = adx_rma
                st["dx_count"] = dx_cnt
                st["adx_val"] = adx_rma if dx_cnt >= p else float("nan")

        st["prev_high"] = high_p
        st["prev_low"] = low_p
        st["prev_close"] = close_p
        st["last_bar_index"] = bar_index

    def _sync_position_state(self, bar: pd.Series, context: StrategyContext) -> None:
        pos = context.position
        st = self.state
        high_p = float(bar["high"])
        low_p = float(bar["low"])

        if pos.is_flat:
            st["active_side"] = "FLAT"
            st["highest_high"] = None
            st["lowest_low"] = None
            return

        st["pending_until_bar"] = -1
        if pos.side == PositionSide.LONG:
            if st.get("active_side") != "LONG":
                st["active_side"] = "LONG"
                st["highest_high"] = max(high_p, float(pos.entry_price))
                st["lowest_low"] = None
            else:
                st["highest_high"] = max(float(st["highest_high"]), high_p)
        elif pos.side == PositionSide.SHORT:
            if st.get("active_side") != "SHORT":
                st["active_side"] = "SHORT"
                st["lowest_low"] = min(low_p, float(pos.entry_price))
                st["highest_high"] = None
            else:
                st["lowest_low"] = min(float(st["lowest_low"]), low_p)

    def _build_limit_directives(
        self,
        *,
        is_long: bool,
        limit_price: float,
        atr_val: float,
        tp_target: float,
    ) -> dict[str, Any]:
        directives: dict[str, Any] = {
            "order_type": OrderType.LIMIT,
            "limit_price": float(limit_price),
            "time_in_force": TimeInForce.GTC,
            "expire_after_bars": int(self.expire_after_bars),
        }
        sl_mult = float(self.atr_sl_multiplier)
        if sl_mult > 0.0 and atr_val > 0.0 and math.isfinite(atr_val):
            sl_p = limit_price - sl_mult * atr_val if is_long else limit_price + sl_mult * atr_val
            if sl_p > 0.0 and math.isfinite(sl_p):
                directives["stop_loss_price"] = float(sl_p)

        if is_long and tp_target > limit_price and math.isfinite(tp_target):
            directives["take_profit_price"] = float(tp_target)
        elif (not is_long) and 0.0 < tp_target < limit_price and math.isfinite(tp_target):
            directives["take_profit_price"] = float(tp_target)

        return {"directives": directives}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        self._sync_position_state(bar, context)
        b_idx = context.bar_index
        if b_idx + 1 < self.warmup_period:
            return None

        if self.state.get("last_bar_index") == b_idx - 1:
            self._step_incremental_state(bar, b_idx)
        else:
            hist = context.history(b_idx + 1)
            self._seed_incremental_state(hist, b_idx)

        st = self.state
        ef = float(st["ema_fast"])
        es = float(st["ema_slow"])
        atr_val = float(st["atr_val"])
        if math.isnan(ef) or math.isnan(es) or math.isnan(atr_val) or atr_val <= 1e-12:
            return None

        close_p = float(bar["close"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        # Position management: Trend Structure Exit or ATR Trailing Stop
        if pos.side == PositionSide.LONG:
            hit_struct = close_p < es
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("highest_high") is not None:
                trail_stop = float(st["highest_high"]) - float(self.trailing_atr_multiplier) * atr_val
                hit_trail = close_p <= trail_stop
            if hit_struct or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            hit_struct = close_p > es
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("lowest_low") is not None:
                trail_stop = float(st["lowest_low"]) + float(self.trailing_atr_multiplier) * atr_val
                hit_trail = close_p >= trail_stop
            if hit_struct or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        # Avoid overwriting an active pending LIMIT order before expiry
        if b_idx <= int(st.get("pending_until_bar", -1)):
            return None

        if float(self.adx_min_threshold) > 0.0:
            adx_val = float(st.get("adx_val", float("nan")))
            if math.isnan(adx_val) or adx_val < float(self.adx_min_threshold):
                return None

        sp = int(self.swing_period)
        win = context.history(sp)
        if len(win) < sp:
            return None
        rolling_high = float(win["high"].max())
        rolling_low = float(win["low"].min())

        min_pb = float(self.min_pullback_atr)
        max_pb = float(self.max_pullback_atr)
        off = float(self.limit_offset_atr)

        # Uptrend passive BUY LIMIT pullback trap
        if ef > es and close_p > es:
            drawback_atr = (rolling_high - close_p) / atr_val
            if min_pb <= drawback_atr <= max_pb:
                # Place passive limit below current close near EMA fast value zone
                limit_p = min(ef - off * atr_val, close_p - max(0.05, off * 0.5) * atr_val)
                if limit_p > 0.0:
                    st["pending_until_bar"] = b_idx + int(self.expire_after_bars)
                    meta = self._build_limit_directives(
                        is_long=True,
                        limit_price=limit_p,
                        atr_val=atr_val,
                        tp_target=rolling_high,
                    )
                    return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        # Downtrend passive SELL LIMIT pullback trap
        if ef < es and close_p < es:
            bounce_atr = (close_p - rolling_low) / atr_val
            if min_pb <= bounce_atr <= max_pb:
                limit_p = max(ef + off * atr_val, close_p + max(0.05, off * 0.5) * atr_val)
                st["pending_until_bar"] = b_idx + int(self.expire_after_bars)
                meta = self._build_limit_directives(
                    is_long=False,
                    limit_price=limit_p,
                    atr_val=atr_val,
                    tp_target=rolling_low,
                )
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
