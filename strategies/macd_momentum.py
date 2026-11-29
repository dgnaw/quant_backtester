"""MACD Histogram & ROC Impulse Momentum Strategy (StrategyMode.BOTH)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import atr, ema, macd, roc, true_range
from .parameters import Parameter


class MacdRocMomentumStrategy(Strategy):
    """Impulse momentum strategy combining MACD Histogram acceleration, ROC velocity, and optional EMA baseline.

    - Enters LONG when `histogram > 0`, `histogram > prev_histogram`, `ROC >= roc_threshold`,
      and (if enabled) `close > EMA(trend_ema_period)`.
    - Enters SHORT symmetrically when `histogram < 0`, `histogram < prev_histogram`,
      `ROC <= -roc_threshold`, and `close < EMA(trend_ema_period)`.
    - Exits promptly upon momentum deceleration (`histogram <= 0` or `ROC <= 0` for LONG;
      `histogram >= 0` or `ROC >= 0` for SHORT).
    - Supports `StrategyMode.BOTH` with O(1) incremental EMA/MACD/ATR state updates in
      `EVENT_DRIVEN` mode and exact parity with `VECTORIZED` mode.
    """

    name = "macd_momentum"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="fast_period",
            param_type=int,
            default=12,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ EMA nhanh của MACD",
        ),
        Parameter(
            name="slow_period",
            param_type=int,
            default=26,
            min_value=5,
            max_value=250,
            step=4,
            optimizable=True,
            description="Chu kỳ EMA chậm của MACD (> fast_period)",
        ),
        Parameter(
            name="signal_period",
            param_type=int,
            default=9,
            min_value=2,
            max_value=50,
            step=1,
            optimizable=True,
            description="Chu kỳ đường tín hiệu MACD",
        ),
        Parameter(
            name="roc_period",
            param_type=int,
            default=10,
            min_value=1,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ tính Rate of Change (%)",
        ),
        Parameter(
            name="roc_threshold",
            param_type=float,
            default=0.3,
            min_value=0.0,
            max_value=20.0,
            step=0.1,
            optimizable=True,
            description="Ngưỡng vận tốc ROC (%) tối thiểu để xác nhận xung lượng",
        ),
        Parameter(
            name="trend_ema_period",
            param_type=int,
            default=50,
            min_value=0,
            max_value=300,
            step=10,
            optimizable=True,
            description="Chu kỳ EMA lọc xu hướng nền (0 để tắt bộ lọc)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ tính ATR cho SL/TP động",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=2.0,
            min_value=0.0,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR làm Stop Loss ban đầu (0.0 dùng RiskConfig)",
        ),
        Parameter(
            name="atr_tp_multiplier",
            param_type=float,
            default=0.0,
            min_value=0.0,
            max_value=30.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR làm Take Profit (0.0 để thoát theo suy giảm động lượng)",
        ),
    )

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        roc_period: int = 10,
        roc_threshold: float = 0.3,
        trend_ema_period: int = 50,
        atr_period: int = 14,
        atr_sl_multiplier: float = 2.0,
        atr_tp_multiplier: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            fast_period=fast_period,
            slow_period=slow_period,
            signal_period=signal_period,
            roc_period=roc_period,
            roc_threshold=roc_threshold,
            trend_ema_period=trend_ema_period,
            atr_period=atr_period,
            atr_sl_multiplier=atr_sl_multiplier,
            atr_tp_multiplier=atr_tp_multiplier,
            **kwargs,
        )
        if int(self.fast_period) >= int(self.slow_period):
            raise ValueError(
                f"fast_period ({self.fast_period}) phải nhỏ hơn slow_period ({self.slow_period})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {"last_bar_index": -999}

    def _uses_atr(self) -> bool:
        return float(self.atr_sl_multiplier) > 0.0 or float(self.atr_tp_multiplier) > 0.0

    @property
    def warmup_period(self) -> int:
        wp = max(int(self.slow_period) + int(self.signal_period), int(self.roc_period) + 1)
        if int(self.trend_ema_period) > 0:
            wp = max(wp, int(self.trend_ema_period))
        if self._uses_atr():
            wp = max(wp, int(self.atr_period))
        return wp

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        closes = df["close"].astype(float)

        macd_df = macd(
            closes,
            fast_period=int(self.fast_period),
            slow_period=int(self.slow_period),
            signal_period=int(self.signal_period),
        )
        df["macd_line"] = macd_df["macd_line"]
        df["signal_line"] = macd_df["signal_line"]
        df["macd_hist"] = macd_df["histogram"]
        df["prev_macd_hist"] = df["macd_hist"].shift(1)
        df["roc"] = roc(closes, period=int(self.roc_period))

        if int(self.trend_ema_period) > 0:
            df["trend_ema"] = ema(closes, period=int(self.trend_ema_period))
            long_trend_ok = df["trend_ema"].notna() & (closes > df["trend_ema"])
            short_trend_ok = df["trend_ema"].notna() & (closes < df["trend_ema"])
        else:
            df["trend_ema"] = np.nan
            long_trend_ok = pd.Series(True, index=df.index, dtype=bool)
            short_trend_ok = pd.Series(True, index=df.index, dtype=bool)

        if self._uses_atr():
            df["atr"] = atr(df, period=int(self.atr_period))
        else:
            df["atr"] = np.nan

        valid = df["macd_hist"].notna() & df["prev_macd_hist"].notna() & df["roc"].notna()
        thresh = float(self.roc_threshold)

        long_entry = (
            valid
            & long_trend_ok
            & (df["macd_hist"] > 0.0)
            & (df["macd_hist"] > df["prev_macd_hist"])
            & (df["roc"] >= thresh)
        )
        short_entry = (
            valid
            & short_trend_ok
            & (df["macd_hist"] < 0.0)
            & (df["macd_hist"] < df["prev_macd_hist"])
            & (df["roc"] <= -thresh)
        )

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        df["exit_long_signal"] = (
            (df["macd_hist"].notna() & (df["macd_hist"] <= 0.0))
            | (df["roc"].notna() & (df["roc"] <= 0.0))
        )
        df["exit_short_signal"] = (
            (df["macd_hist"].notna() & (df["macd_hist"] >= 0.0))
            | (df["roc"].notna() & (df["roc"] >= 0.0))
        )

        if self._uses_atr():
            valid_atr = df["atr"].notna() & (df["atr"] > 0.0)
            if float(self.atr_sl_multiplier) > 0.0:
                sl_mult = float(self.atr_sl_multiplier)
                sl_col = pd.Series(np.nan, index=df.index, dtype=float)
                l_mask = long_entry & valid_atr
                s_mask = short_entry & valid_atr
                sl_col.loc[l_mask] = closes.loc[l_mask] - sl_mult * df.loc[l_mask, "atr"].astype(float)
                sl_col.loc[s_mask] = closes.loc[s_mask] + sl_mult * df.loc[s_mask, "atr"].astype(float)
                df["stop_loss_price"] = sl_col.where(sl_col > 0.0, np.nan)
            if float(self.atr_tp_multiplier) > 0.0:
                tp_mult = float(self.atr_tp_multiplier)
                tp_col = pd.Series(np.nan, index=df.index, dtype=float)
                l_mask = long_entry & valid_atr
                s_mask = short_entry & valid_atr
                tp_col.loc[l_mask] = closes.loc[l_mask] + tp_mult * df.loc[l_mask, "atr"].astype(float)
                tp_col.loc[s_mask] = closes.loc[s_mask] - tp_mult * df.loc[s_mask, "atr"].astype(float)
                df["take_profit_price"] = tp_col.where(tp_col > 0.0, np.nan)

        return StrategySignals(df)

    def _build_entry_metadata(self, close_price: float, atr_val: float, is_long: bool) -> dict[str, Any]:
        if not self._uses_atr() or math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 0.0:
            return {}
        directives: dict[str, Any] = {}
        sl_mult = float(self.atr_sl_multiplier)
        if sl_mult > 0.0:
            sl_p = close_price - sl_mult * atr_val if is_long else close_price + sl_mult * atr_val
            if sl_p > 0.0 and math.isfinite(sl_p):
                directives["stop_loss_price"] = float(sl_p)
        tp_mult = float(self.atr_tp_multiplier)
        if tp_mult > 0.0:
            tp_p = close_price + tp_mult * atr_val if is_long else close_price - tp_mult * atr_val
            if tp_p > 0.0 and math.isfinite(tp_p):
                directives["take_profit_price"] = float(tp_p)
        return {"directives": directives} if directives else {}

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        st = self.state
        closes = hist["close"].astype(float)
        ef_s = closes.ewm(span=int(self.fast_period), adjust=False, min_periods=1).mean()
        es_s = closes.ewm(span=int(self.slow_period), adjust=False, min_periods=1).mean()
        macd_df = macd(
            closes,
            fast_period=int(self.fast_period),
            slow_period=int(self.slow_period),
            signal_period=int(self.signal_period),
        )
        sig_full = macd_df["macd_line"].ewm(
            span=int(self.signal_period), adjust=False, min_periods=1
        ).mean()

        st["last_bar_index"] = bar_index
        st["ema_fast"] = float(ef_s.iloc[-1])
        st["ema_slow"] = float(es_s.iloc[-1])
        st["signal_ema"] = float(sig_full.iloc[-1]) if pd.notna(sig_full.iloc[-1]) else float("nan")
        st["macd_count"] = int(macd_df["macd_line"].notna().sum())
        st["curr_hist"] = float(macd_df["histogram"].iloc[-1]) if pd.notna(macd_df["histogram"].iloc[-1]) else float("nan")
        st["prev_hist"] = (
            float(macd_df["histogram"].iloc[-2])
            if len(hist) >= 2 and pd.notna(macd_df["histogram"].iloc[-2])
            else float("nan")
        )
        st["prev_close"] = float(closes.iloc[-1])

        if int(self.trend_ema_period) > 0:
            t_ema = closes.ewm(span=int(self.trend_ema_period), adjust=False, min_periods=1).mean()
            st["trend_ema"] = float(t_ema.iloc[-1])
        else:
            st["trend_ema"] = float("nan")

        if self._uses_atr():
            tr_s = true_range(hist)
            st["sl_atr"] = float(
                tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean().iloc[-1]
            )
        else:
            st["sl_atr"] = float("nan")

    def _step_incremental_state(self, bar: pd.Series, bar_index: int) -> None:
        st = self.state
        close_p = float(bar["close"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        prev_close = float(st["prev_close"])

        a_fast = 2.0 / (float(self.fast_period) + 1.0)
        a_slow = 2.0 / (float(self.slow_period) + 1.0)
        ef = (1.0 - a_fast) * float(st["ema_fast"]) + a_fast * close_p
        es = (1.0 - a_slow) * float(st["ema_slow"]) + a_slow * close_p
        st["ema_fast"] = ef
        st["ema_slow"] = es

        st["prev_hist"] = float(st["curr_hist"])
        if bar_index + 1 >= int(self.slow_period):
            m_line = ef - es
            a_sig = 2.0 / (float(self.signal_period) + 1.0)
            prev_sig = float(st["signal_ema"])
            sig_val = m_line if math.isnan(prev_sig) else ((1.0 - a_sig) * prev_sig + a_sig * m_line)
            m_cnt = int(st["macd_count"]) + 1
            st["signal_ema"] = sig_val
            st["macd_count"] = m_cnt
            st["curr_hist"] = (m_line - sig_val) if m_cnt >= int(self.signal_period) else float("nan")
        else:
            st["curr_hist"] = float("nan")

        if int(self.trend_ema_period) > 0:
            a_tr = 2.0 / (float(self.trend_ema_period) + 1.0)
            st["trend_ema"] = (1.0 - a_tr) * float(st["trend_ema"]) + a_tr * close_p

        if self._uses_atr():
            tr_t = max(high_p - low_p, abs(high_p - prev_close), abs(low_p - prev_close))
            a_atr = 1.0 / float(self.atr_period)
            st["sl_atr"] = (1.0 - a_atr) * float(st["sl_atr"]) + a_atr * tr_t

        st["prev_close"] = close_p
        st["last_bar_index"] = bar_index

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        b_idx = context.bar_index
        if b_idx + 1 < self.warmup_period:
            return None

        if self.state.get("last_bar_index") == b_idx - 1:
            self._step_incremental_state(bar, b_idx)
        else:
            hist = context.history(b_idx + 1)
            self._seed_incremental_state(hist, b_idx)

        curr_h = float(self.state["curr_hist"])
        prev_h = float(self.state["prev_hist"])
        if math.isnan(curr_h) or math.isnan(prev_h):
            return None

        # Bounded O(roc_period) lookup for ROC
        rp = int(self.roc_period)
        roc_win = context.history(rp + 1)
        if len(roc_win) < rp + 1:
            return None
        ref_close = float(roc_win["close"].iloc[0])
        close_p = float(bar["close"])
        if abs(ref_close) <= 1e-12:
            return None
        roc_val = 100.0 * ((close_p - ref_close) / ref_close)

        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if curr_h <= 0.0 or roc_val <= 0.0:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if curr_h >= 0.0 or roc_val >= 0.0:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if int(self.trend_ema_period) > 0:
            t_ema = float(self.state["trend_ema"])
            long_trend_ok = (not math.isnan(t_ema)) and (close_p > t_ema)
            short_trend_ok = (not math.isnan(t_ema)) and (close_p < t_ema)
        else:
            long_trend_ok = True
            short_trend_ok = True

        thresh = float(self.roc_threshold)
        atr_val = float(self.state.get("sl_atr", float("nan")))

        if long_trend_ok and curr_h > 0.0 and curr_h > prev_h and roc_val >= thresh:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if short_trend_ok and curr_h < 0.0 and curr_h < prev_h and roc_val <= -thresh:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
