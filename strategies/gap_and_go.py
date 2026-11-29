"""Breakaway Gap & Go Continuation Strategy (EVENT_DRIVEN)."""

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


class GapAndGoStrategy(Strategy):
    """Breakaway Gap-and-Go continuation strategy with Gap Invalidation Abort, ATR Trailing, and Time Stop.

    - LONG (Gap Up & Go): `gap_atr >= min_gap_atr`, bullish close (`close > open`) with
      body ratio `(close - open) / (high - low) >= min_body_ratio`, and volume surge
      `volume_ratio >= min_volume_ratio`.
    - SHORT (Gap Down & Go): symmetric downward breakaway gap.
    - Exits immediately if price closes back across `gap_anchor = prev_close` (Gap Invalidation),
      hits Chandelier/ATR Trailing Stop, or reaches `max_holding_bars`.
    """

    name = "gap_and_go"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR nền trước nến Gap (prev_atr)",
        ),
        Parameter(
            name="min_gap_atr",
            param_type=float,
            default=0.6,
            min_value=0.05,
            max_value=10.0,
            step=0.1,
            optimizable=True,
            description="Độ lớn Gap tối thiểu theo prev_atr để kích hoạt Gap & Go",
        ),
        Parameter(
            name="min_body_ratio",
            param_type=float,
            default=0.4,
            min_value=0.0,
            max_value=0.95,
            step=0.1,
            optimizable=True,
            description="Tỷ lệ thân nến tối thiểu |close - open| / (high - low) xác nhận phe tạo Gap áp đảo",
        ),
        Parameter(
            name="volume_period",
            param_type=int,
            default=20,
            min_value=2,
            max_value=200,
            step=5,
            optimizable=False,
            description="Chu kỳ trung bình khối lượng (Volume SMA)",
        ),
        Parameter(
            name="min_volume_ratio",
            param_type=float,
            default=1.1,
            min_value=0.0,
            max_value=10.0,
            step=0.2,
            optimizable=True,
            description="Tỷ lệ đột biến khối lượng tối thiểu so với SMA (0.0 để tắt)",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân prev_atr làm Stop Loss ban đầu",
        ),
        Parameter(
            name="trailing_atr_multiplier",
            param_type=float,
            default=2.0,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Trailing Stop động (0.0 để tắt)",
        ),
        Parameter(
            name="max_holding_bars",
            param_type=int,
            default=16,
            min_value=1,
            max_value=200,
            step=4,
            optimizable=True,
            description="Số nến nắm giữ tối đa (Time Stop)",
        ),
    )

    def __init__(
        self,
        atr_period: int = 14,
        min_gap_atr: float = 0.6,
        min_body_ratio: float = 0.4,
        volume_period: int = 20,
        min_volume_ratio: float = 1.1,
        atr_sl_multiplier: float = 1.5,
        trailing_atr_multiplier: float = 2.0,
        max_holding_bars: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            atr_period=atr_period,
            min_gap_atr=min_gap_atr,
            min_body_ratio=min_body_ratio,
            volume_period=volume_period,
            min_volume_ratio=min_volume_ratio,
            atr_sl_multiplier=atr_sl_multiplier,
            trailing_atr_multiplier=trailing_atr_multiplier,
            max_holding_bars=max_holding_bars,
            **kwargs,
        )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "last_bar_index": -999,
            "active_side": "FLAT",
            "bars_held": 0,
            "gap_anchor": None,
            "staged_gap_anchor": None,
            "highest_high": None,
            "lowest_low": None,
        }

    @property
    def warmup_period(self) -> int:
        wp = int(self.atr_period) + 1
        if float(self.min_volume_ratio) > 0.0:
            wp = max(wp, int(self.volume_period))
        return wp

    def _sync_position_state(self, bar: pd.Series, context: StrategyContext) -> None:
        pos = context.position
        st = self.state
        high_p = float(bar["high"])
        low_p = float(bar["low"])

        if pos.is_flat:
            st["active_side"] = "FLAT"
            st["bars_held"] = 0
            st["gap_anchor"] = None
            st["highest_high"] = None
            st["lowest_low"] = None
            return

        if pos.side == PositionSide.LONG:
            if st.get("active_side") != "LONG":
                st["active_side"] = "LONG"
                st["bars_held"] = 1
                st["gap_anchor"] = st.get("staged_gap_anchor")
                st["highest_high"] = max(high_p, float(pos.entry_price))
                st["lowest_low"] = None
            else:
                st["bars_held"] = int(st.get("bars_held", 0)) + 1
                st["highest_high"] = max(float(st["highest_high"]), high_p)
        elif pos.side == PositionSide.SHORT:
            if st.get("active_side") != "SHORT":
                st["active_side"] = "SHORT"
                st["bars_held"] = 1
                st["gap_anchor"] = st.get("staged_gap_anchor")
                st["lowest_low"] = min(low_p, float(pos.entry_price))
                st["highest_high"] = None
            else:
                st["bars_held"] = int(st.get("bars_held", 0)) + 1
                st["lowest_low"] = min(float(st["lowest_low"]), low_p)

    def _seed_or_step_atr(self, bar: pd.Series, context: StrategyContext) -> tuple[float, float, float]:
        b_idx = context.bar_index
        st = self.state
        if st.get("last_bar_index") == b_idx - 1:
            prev_c = float(st["prev_close"])
            prev_atr = float(st["curr_atr"])
            high_p = float(bar["high"])
            low_p = float(bar["low"])
            close_p = float(bar["close"])
            tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            alpha = 1.0 / float(self.atr_period)
            curr_atr = (1.0 - alpha) * prev_atr + alpha * tr_t
            st["curr_atr"] = curr_atr
            st["prev_close"] = close_p
            st["last_bar_index"] = b_idx
            return prev_c, prev_atr, curr_atr

        hist = context.history(b_idx + 1)
        tr_s = true_range(hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()
        curr_atr = float(atr_s.iloc[-1])
        prev_atr = float(atr_s.iloc[-2]) if len(hist) >= 2 else float("nan")
        prev_c = float(hist["close"].iloc[-2]) if len(hist) >= 2 else float("nan")
        st["curr_atr"] = curr_atr
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return prev_c, (prev_atr if b_idx >= int(self.atr_period) else float("nan")), curr_atr

    def _build_entry_metadata(self, close_p: float, prev_atr: float, is_long: bool) -> dict[str, Any]:
        mult = float(self.atr_sl_multiplier)
        if mult <= 0.0 or math.isnan(prev_atr) or not math.isfinite(prev_atr) or prev_atr <= 0.0:
            return {}
        sl_p = close_p - mult * prev_atr if is_long else close_p + mult * prev_atr
        if sl_p <= 0.0 or not math.isfinite(sl_p):
            return {}
        return {"directives": {"stop_loss_price": float(sl_p)}}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        self._sync_position_state(bar, context)
        if context.bar_index + 1 < self.warmup_period:
            return None

        prev_c, prev_atr, curr_atr = self._seed_or_step_atr(bar, context)
        if math.isnan(prev_c) or math.isnan(prev_atr) or prev_atr <= 1e-12:
            return None

        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        close_p = float(bar["close"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position
        st = self.state

        # Manage open Gap & Go position
        if pos.side == PositionSide.LONG:
            anchor = st.get("gap_anchor")
            hit_inval = anchor is not None and close_p <= float(anchor)
            hit_time = int(st.get("bars_held", 0)) >= int(self.max_holding_bars)
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("highest_high") is not None:
                trail_stop = float(st["highest_high"]) - float(self.trailing_atr_multiplier) * curr_atr
                hit_trail = close_p <= trail_stop
            if hit_inval or hit_time or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            anchor = st.get("gap_anchor")
            hit_inval = anchor is not None and close_p >= float(anchor)
            hit_time = int(st.get("bars_held", 0)) >= int(self.max_holding_bars)
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("lowest_low") is not None:
                trail_stop = float(st["lowest_low"]) + float(self.trailing_atr_multiplier) * curr_atr
                hit_trail = close_p >= trail_stop
            if hit_inval or hit_time or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        # Flat position: check breakaway gap + body ratio + volume surge
        gap_atr = (open_p - prev_c) / prev_atr
        min_g = float(self.min_gap_atr)
        if abs(gap_atr) < min_g:
            return None

        candle_span = high_p - low_p
        body_ratio = (abs(close_p - open_p) / candle_span) if candle_span > 1e-12 else 0.0
        if body_ratio < float(self.min_body_ratio):
            return None

        if float(self.min_volume_ratio) > 0.0:
            vp = int(self.volume_period)
            win = context.history(vp)
            if "volume" in win.columns:
                if len(win) < vp:
                    return None
                vols = win["volume"].to_numpy(dtype=float)
                avg_vol = float(vols.mean())
                vol_ratio = (float(vols[-1]) / avg_vol) if avg_vol > 1e-12 else 1.0
                if vol_ratio < float(self.min_volume_ratio):
                    return None

        if gap_atr >= min_g and close_p > open_p:
            st["staged_gap_anchor"] = prev_c
            meta = self._build_entry_metadata(close_p, prev_atr, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if gap_atr <= -min_g and close_p < open_p:
            st["staged_gap_anchor"] = prev_c
            meta = self._build_entry_metadata(close_p, prev_atr, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
