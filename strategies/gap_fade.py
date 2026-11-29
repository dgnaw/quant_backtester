"""Unfilled Gap Exhaustion Fade (Gap Fill) Strategy (StrategyMode.BOTH)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import gap_metrics, true_range
from .parameters import Parameter


class GapFadeStrategy(Strategy):
    """Causal Gap-Fill / Gap-Fade strategy targeting unfilled moderate opening gaps.

    - SHORT (Fade Gap Up): Unfilled upward gap (`low > prev_close`) with
      `min_gap_atr <= gap_atr <= max_gap_atr` and optional rejection candle (`close < open`).
      Sets `take_profit_price = prev_close` (gap fill target) and protective SL above `high`.
    - LONG (Fade Gap Down): Unfilled downward gap (`high < prev_close`) with
      `min_gap_atr <= -gap_atr <= max_gap_atr` and optional rejection candle (`close > open`).
      Sets `take_profit_price = prev_close` and protective SL below `low`.
    - Supports `StrategyMode.BOTH` with O(1) incremental Wilder ATR updates and exact
      parity between `VECTORIZED` and `EVENT_DRIVEN` modes.
    """

    name = "gap_fade"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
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
            default=0.5,
            min_value=0.05,
            max_value=10.0,
            step=0.1,
            optimizable=True,
            description="Độ lớn Gap tối thiểu tính theo bội số prev_atr",
        ),
        Parameter(
            name="max_gap_atr",
            param_type=float,
            default=3.0,
            min_value=0.2,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Độ lớn Gap tối đa theo prev_atr (bỏ qua breakaway gap quá lớn)",
        ),
        Parameter(
            name="require_rejection_candle",
            param_type=bool,
            default=True,
            optimizable=False,
            description="Yêu cầu nến nhảy Gap đóng cửa từ chối (Gap Up -> close < open; Gap Down -> close > open)",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân prev_atr đệm ngoài đỉnh/đáy nến Gap làm Stop Loss (0.0 dùng RiskConfig)",
        ),
    )

    def __init__(
        self,
        atr_period: int = 14,
        min_gap_atr: float = 0.5,
        max_gap_atr: float = 3.0,
        require_rejection_candle: bool = True,
        atr_sl_multiplier: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            atr_period=atr_period,
            min_gap_atr=min_gap_atr,
            max_gap_atr=max_gap_atr,
            require_rejection_candle=require_rejection_candle,
            atr_sl_multiplier=atr_sl_multiplier,
            **kwargs,
        )
        if float(self.min_gap_atr) >= float(self.max_gap_atr):
            raise ValueError(
                f"min_gap_atr ({self.min_gap_atr}) phải nhỏ hơn max_gap_atr ({self.max_gap_atr})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {"last_bar_index": -999}

    @property
    def warmup_period(self) -> int:
        return int(self.atr_period) + 1

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        opens = df["open"].astype(float)
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)
        closes = df["close"].astype(float)

        gm = gap_metrics(df, atr_period=int(self.atr_period))
        for col in ("prev_close", "prev_atr", "gap_atr", "unfilled_gap_up", "unfilled_gap_down"):
            df[col] = gm[col]

        min_g = float(self.min_gap_atr)
        max_g = float(self.max_gap_atr)
        valid = df["gap_atr"].notna() & df["prev_close"].notna() & df["prev_atr"].notna()

        if bool(self.require_rejection_candle):
            rej_up = closes < opens
            rej_down = closes > opens
        else:
            rej_up = pd.Series(True, index=df.index, dtype=bool)
            rej_down = pd.Series(True, index=df.index, dtype=bool)

        short_entry = (
            valid
            & df["unfilled_gap_up"]
            & (df["gap_atr"] >= min_g)
            & (df["gap_atr"] <= max_g)
            & rej_up
        )
        long_entry = (
            valid
            & df["unfilled_gap_down"]
            & (-df["gap_atr"] >= min_g)
            & (-df["gap_atr"] <= max_g)
            & rej_down
        )

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        # Exit on opposite exhaustion gap (primary exits handled by protective TP=prev_close & SL)
        df["exit_long_signal"] = short_entry
        df["exit_short_signal"] = long_entry

        tp_col = pd.Series(np.nan, index=df.index, dtype=float)
        tp_col.loc[long_entry] = df.loc[long_entry, "prev_close"].astype(float)
        tp_col.loc[short_entry] = df.loc[short_entry, "prev_close"].astype(float)
        df["take_profit_price"] = tp_col.where(tp_col > 0.0, np.nan)

        if float(self.atr_sl_multiplier) > 0.0:
            mult = float(self.atr_sl_multiplier)
            sl_col = pd.Series(np.nan, index=df.index, dtype=float)
            sl_col.loc[long_entry] = lows.loc[long_entry] - mult * df.loc[long_entry, "prev_atr"].astype(float)
            sl_col.loc[short_entry] = highs.loc[short_entry] + mult * df.loc[short_entry, "prev_atr"].astype(float)
            df["stop_loss_price"] = sl_col.where(sl_col > 0.0, np.nan)

        return StrategySignals(df)

    def _build_entry_metadata(
        self,
        *,
        is_long: bool,
        high_p: float,
        low_p: float,
        prev_close: float,
        prev_atr: float,
    ) -> dict[str, Any]:
        directives: dict[str, Any] = {}
        if prev_close > 0.0 and math.isfinite(prev_close):
            directives["take_profit_price"] = float(prev_close)
        mult = float(self.atr_sl_multiplier)
        if mult > 0.0 and prev_atr > 0.0 and math.isfinite(prev_atr):
            sl_p = (low_p - mult * prev_atr) if is_long else (high_p + mult * prev_atr)
            if sl_p > 0.0 and math.isfinite(sl_p):
                directives["stop_loss_price"] = float(sl_p)
        return {"directives": directives} if directives else {}

    def _seed_or_step_atr(self, bar: pd.Series, context: StrategyContext) -> tuple[float, float]:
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
            return prev_c, prev_atr

        hist = context.history(b_idx + 1)
        tr_s = true_range(hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()
        curr_atr = float(atr_s.iloc[-1])
        prev_atr = float(atr_s.iloc[-2]) if len(hist) >= 2 else float("nan")
        prev_c = float(hist["close"].iloc[-2]) if len(hist) >= 2 else float("nan")
        st["curr_atr"] = curr_atr
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return prev_c, (prev_atr if b_idx >= int(self.atr_period) else float("nan"))

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        if context.bar_index + 1 < self.warmup_period:
            return None

        prev_c, prev_atr = self._seed_or_step_atr(bar, context)
        if math.isnan(prev_c) or math.isnan(prev_atr) or prev_atr <= 1e-12:
            return None

        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        close_p = float(bar["close"])
        ts = pd.Timestamp(bar["time"])

        gap_diff = open_p - prev_c
        gap_atr = gap_diff / prev_atr
        unfilled_up = gap_diff > 0.0 and low_p > prev_c
        unfilled_down = gap_diff < 0.0 and high_p < prev_c

        min_g = float(self.min_gap_atr)
        max_g = float(self.max_gap_atr)
        req_rej = bool(self.require_rejection_candle)

        short_entry = unfilled_up and (min_g <= gap_atr <= max_g) and ((not req_rej) or close_p < open_p)
        long_entry = unfilled_down and (min_g <= -gap_atr <= max_g) and ((not req_rej) or close_p > open_p)

        pos = context.position
        if pos.side == PositionSide.LONG:
            if short_entry:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None
        if pos.side == PositionSide.SHORT:
            if long_entry:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if long_entry:
            meta = self._build_entry_metadata(
                is_long=True, high_p=high_p, low_p=low_p, prev_close=prev_c, prev_atr=prev_atr
            )
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if short_entry:
            meta = self._build_entry_metadata(
                is_long=False, high_p=high_p, low_p=low_p, prev_close=prev_c, prev_atr=prev_atr
            )
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
