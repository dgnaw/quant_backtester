"""VWAP & Fast EMA Micro-Burst Scalper Strategy (StrategyMode.BOTH)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import atr, candle_microstructure, ema, rolling_vwap_bands, true_range
from .parameters import Parameter


class VwapEmaScalperStrategy(Strategy):
    """High-frequency micro-flow scalper combining Rolling VWAP, Fast/Slow EMA, and CLV pressure.

    - Friction Guard: Blocks trades when `ATR / close < min_atr_pct` (insufficient volatility
      to overcome spread and commission).
    - LONG Scalp: `close > VWAP`, `EMA(fast) > EMA(slow)`, candle touches near `EMA(fast)`
      (`low <= EMA(fast) + touch_atr_mult * ATR`), and closes strong (`CLV >= min_clv`).
    - SHORT Scalp: Symmetric bearish micro-flow rejection below VWAP.
    - Tight ATR SL/TP attached via `directives`, plus immediate exit if price closes back
      across `EMA(slow)` or `VWAP`.
    - Supports `StrategyMode.BOTH` with O(1) incremental EMA/ATR updates and exact parity.
    """

    name = "vwap_ema_scalper"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="vwap_period",
            param_type=int,
            default=20,
            min_value=3,
            max_value=200,
            step=5,
            optimizable=True,
            description="Chu kỳ tính Rolling VWAP",
        ),
        Parameter(
            name="fast_period",
            param_type=int,
            default=5,
            min_value=2,
            max_value=50,
            step=1,
            optimizable=True,
            description="Chu kỳ EMA cực nhanh",
        ),
        Parameter(
            name="slow_period",
            param_type=int,
            default=13,
            min_value=3,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ EMA xu hướng vi mô (> fast_period)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR đo biến động tối thiểu và SL/TP",
        ),
        Parameter(
            name="min_atr_pct",
            param_type=float,
            default=0.0005,
            min_value=0.0,
            max_value=0.2,
            step=0.0005,
            optimizable=True,
            description="Ngưỡng biến động ATR/close tối thiểu để vượt qua Spread + Fee",
        ),
        Parameter(
            name="min_clv",
            param_type=float,
            default=0.65,
            min_value=0.5,
            max_value=1.0,
            step=0.05,
            optimizable=True,
            description="Ngưỡng Close Location Value xác nhận áp lực đóng nến sát đỉnh/đáy",
        ),
        Parameter(
            name="touch_atr_mult",
            param_type=float,
            default=0.3,
            min_value=0.0,
            max_value=3.0,
            step=0.1,
            optimizable=False,
            description="Biên độ chạm nhẹ gần EMA nhanh (bội số ATR)",
        ),
        Parameter(
            name="sl_atr_mult",
            param_type=float,
            default=1.0,
            min_value=0.0,
            max_value=10.0,
            step=0.25,
            optimizable=True,
            description="Hệ số nhân ATR cho Stop Loss siêu ngắn",
        ),
        Parameter(
            name="tp_atr_mult",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.25,
            optimizable=True,
            description="Hệ số nhân ATR cho Take Profit ngắn",
        ),
    )

    def __init__(
        self,
        vwap_period: int = 20,
        fast_period: int = 5,
        slow_period: int = 13,
        atr_period: int = 14,
        min_atr_pct: float = 0.0005,
        min_clv: float = 0.65,
        touch_atr_mult: float = 0.3,
        sl_atr_mult: float = 1.0,
        tp_atr_mult: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            vwap_period=vwap_period,
            fast_period=fast_period,
            slow_period=slow_period,
            atr_period=atr_period,
            min_atr_pct=min_atr_pct,
            min_clv=min_clv,
            touch_atr_mult=touch_atr_mult,
            sl_atr_mult=sl_atr_mult,
            tp_atr_mult=tp_atr_mult,
            **kwargs,
        )
        if int(self.fast_period) >= int(self.slow_period):
            raise ValueError(
                f"fast_period ({self.fast_period}) phải nhỏ hơn slow_period ({self.slow_period})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {"last_bar_index": -999}

    @property
    def warmup_period(self) -> int:
        return max(int(self.vwap_period), int(self.slow_period), int(self.atr_period))

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        closes = df["close"].astype(float)
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)

        vb = rolling_vwap_bands(df, period=int(self.vwap_period), std_multiplier=1.5, atr_period=int(self.atr_period))
        micro = candle_microstructure(df, atr_period=int(self.atr_period))
        df["vwap"] = vb["vwap"]
        df["ema_fast"] = ema(closes, period=int(self.fast_period))
        df["ema_slow"] = ema(closes, period=int(self.slow_period))
        df["atr"] = atr(df, period=int(self.atr_period))
        df["clv"] = micro["clv"]

        valid = df["vwap"].notna() & df["ema_fast"].notna() & df["ema_slow"].notna() & df["atr"].notna() & (df["atr"] > 0.0)
        vol_ok = (df["atr"] / closes.abs().clip(lower=1e-12)) >= float(self.min_atr_pct)
        touch = float(self.touch_atr_mult) * df["atr"]
        clv_min = float(self.min_clv)

        long_entry = (
            valid
            & vol_ok
            & (closes > df["vwap"])
            & (df["ema_fast"] > df["ema_slow"])
            & (lows <= df["ema_fast"] + touch)
            & (df["clv"] >= clv_min)
        )
        short_entry = (
            valid
            & vol_ok
            & (closes < df["vwap"])
            & (df["ema_fast"] < df["ema_slow"])
            & (highs >= df["ema_fast"] - touch)
            & (df["clv"] <= 1.0 - clv_min)
        )

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        df["exit_long_signal"] = (
            (df["ema_slow"].notna() & (closes < df["ema_slow"]))
            | (df["vwap"].notna() & (closes < df["vwap"]))
        )
        df["exit_short_signal"] = (
            (df["ema_slow"].notna() & (closes > df["ema_slow"]))
            | (df["vwap"].notna() & (closes > df["vwap"]))
        )

        if float(self.sl_atr_mult) > 0.0:
            sl_m = float(self.sl_atr_mult)
            sl_col = pd.Series(np.nan, index=df.index, dtype=float)
            sl_col.loc[long_entry] = closes.loc[long_entry] - sl_m * df.loc[long_entry, "atr"]
            sl_col.loc[short_entry] = closes.loc[short_entry] + sl_m * df.loc[short_entry, "atr"]
            df["stop_loss_price"] = sl_col.where(sl_col > 0.0, np.nan)

        if float(self.tp_atr_mult) > 0.0:
            tp_m = float(self.tp_atr_mult)
            tp_col = pd.Series(np.nan, index=df.index, dtype=float)
            tp_col.loc[long_entry] = closes.loc[long_entry] + tp_m * df.loc[long_entry, "atr"]
            tp_col.loc[short_entry] = closes.loc[short_entry] - tp_m * df.loc[short_entry, "atr"]
            df["take_profit_price"] = tp_col.where(tp_col > 0.0, np.nan)

        return StrategySignals(df)

    def _build_entry_metadata(self, close_p: float, atr_val: float, is_long: bool) -> dict[str, Any]:
        if math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 0.0:
            return {}
        directives: dict[str, Any] = {}
        sl_m = float(self.sl_atr_mult)
        if sl_m > 0.0:
            sl_p = close_p - sl_m * atr_val if is_long else close_p + sl_m * atr_val
            if sl_p > 0.0 and math.isfinite(sl_p):
                directives["stop_loss_price"] = float(sl_p)
        tp_m = float(self.tp_atr_mult)
        if tp_m > 0.0:
            tp_p = close_p + tp_m * atr_val if is_long else close_p - tp_m * atr_val
            if tp_p > 0.0 and math.isfinite(tp_p):
                directives["take_profit_price"] = float(tp_p)
        return {"directives": directives} if directives else {}

    def _seed_or_step_state(self, bar: pd.Series, context: StrategyContext) -> tuple[float, float, float]:
        b_idx = context.bar_index
        st = self.state
        if st.get("last_bar_index") == b_idx - 1:
            close_p = float(bar["close"])
            high_p = float(bar["high"])
            low_p = float(bar["low"])
            prev_c = float(st["prev_close"])
            a_f = 2.0 / (float(self.fast_period) + 1.0)
            a_s = 2.0 / (float(self.slow_period) + 1.0)
            a_a = 1.0 / float(self.atr_period)
            ef = (1.0 - a_f) * float(st["ema_fast"]) + a_f * close_p
            es = (1.0 - a_s) * float(st["ema_slow"]) + a_s * close_p
            tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            av = (1.0 - a_a) * float(st["atr_val"]) + a_a * tr_t
            st["ema_fast"] = ef
            st["ema_slow"] = es
            st["atr_val"] = av
            st["prev_close"] = close_p
            st["last_bar_index"] = b_idx
            return ef, es, av

        hist = context.history(b_idx + 1)
        closes = hist["close"].astype(float)
        ef = float(closes.ewm(span=int(self.fast_period), adjust=False, min_periods=1).mean().iloc[-1])
        es = float(closes.ewm(span=int(self.slow_period), adjust=False, min_periods=1).mean().iloc[-1])
        tr_s = true_range(hist)
        av = float(tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean().iloc[-1])
        st["ema_fast"] = ef
        st["ema_slow"] = es
        st["atr_val"] = av
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return ef, es, av

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        if context.bar_index + 1 < self.warmup_period:
            return None

        ef, es, atr_val = self._seed_or_step_state(bar, context)
        if math.isnan(ef) or math.isnan(es) or math.isnan(atr_val) or atr_val <= 1e-12:
            return None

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

        close_p = float(bar["close"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if close_p < es or close_p < vwap_val:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if close_p > es or close_p > vwap_val:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if (atr_val / max(abs(close_p), 1e-12)) < float(self.min_atr_pct):
            return None

        c_range = high_p - low_p
        clv = ((close_p - low_p) / c_range) if c_range > 1e-12 else 0.5
        clv = max(0.0, min(1.0, clv))
        touch = float(self.touch_atr_mult) * atr_val
        clv_min = float(self.min_clv)

        if close_p > vwap_val and ef > es and low_p <= ef + touch and clv >= clv_min:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if close_p < vwap_val and ef < es and high_p >= ef - touch and clv <= (1.0 - clv_min):
            meta = self._build_entry_metadata(close_p, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
