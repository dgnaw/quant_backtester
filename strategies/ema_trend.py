"""Dual EMA Crossover + ADX Trend Filter Strategy with optional ATR dynamic Stop Loss."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import adx, atr, ema, true_range
from .parameters import Parameter


class EmaTrendStrategy(Strategy):
    """Dual EMA trend-following strategy with causal ADX trend filter and ATR stop-loss.

    Supports `StrategyMode.BOTH` (`VECTORIZED` and `EVENT_DRIVEN`) with exact
    signal and directive equivalence across both execution modes and O(1) per-bar
    incremental state updates in `EVENT_DRIVEN` mode.
    """

    name = "ema_trend"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="fast_period",
            param_type=int,
            default=20,
            min_value=2,
            max_value=200,
            step=2,
            optimizable=True,
            description="Chu kỳ EMA nhanh",
        ),
        Parameter(
            name="slow_period",
            param_type=int,
            default=50,
            min_value=5,
            max_value=500,
            step=5,
            optimizable=True,
            description="Chu kỳ EMA chậm (phải lớn hơn fast_period)",
        ),
        Parameter(
            name="adx_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ tính ADX lọc độ mạnh xu hướng",
        ),
        Parameter(
            name="adx_threshold",
            param_type=float,
            default=20.0,
            min_value=0.0,
            max_value=60.0,
            step=2.5,
            optimizable=True,
            description="Ngưỡng ADX tối thiểu cho phép vào lệnh (0.0 để tắt bộ lọc ADX)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ tính ATR cho Stop Loss động",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=0.0,
            min_value=0.0,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR để gắn stop_loss_price động khi vào lệnh (0.0 dùng RiskConfig)",
        ),
        Parameter(
            name="reverse_signals",
            param_type=bool,
            default=False,
            optimizable=False,
            description="Phát trực tiếp tín hiệu ngược chiều khi đang giữ lệnh (kết hợp ReversePolicy.REVERSE)",
        ),
    )

    def __init__(
        self,
        fast_period: int = 20,
        slow_period: int = 50,
        adx_period: int = 14,
        adx_threshold: float = 20.0,
        atr_period: int = 14,
        atr_sl_multiplier: float = 0.0,
        reverse_signals: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            fast_period=fast_period,
            slow_period=slow_period,
            adx_period=adx_period,
            adx_threshold=adx_threshold,
            atr_period=atr_period,
            atr_sl_multiplier=atr_sl_multiplier,
            reverse_signals=reverse_signals,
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
        wp = int(self.slow_period) + 1
        if float(self.adx_threshold) > 0.0:
            wp = max(wp, int(self.adx_period) * 2)
        if float(self.atr_sl_multiplier) > 0.0:
            wp = max(wp, int(self.atr_period))
        return wp

    def _compute_indicator_frame(self, market_data: pd.DataFrame) -> pd.DataFrame:
        df = market_data.copy()
        df["ema_fast"] = ema(df["close"], int(self.fast_period))
        df["ema_slow"] = ema(df["close"], int(self.slow_period))
        df["ema_diff"] = df["ema_fast"] - df["ema_slow"]
        df["prev_ema_diff"] = df["ema_diff"].shift(1)

        if float(self.adx_threshold) > 0.0:
            adx_df = adx(df, int(self.adx_period))
            df["adx"] = adx_df["adx"]
        else:
            df["adx"] = np.nan

        if float(self.atr_sl_multiplier) > 0.0:
            df["atr"] = atr(df, int(self.atr_period))
        else:
            df["atr"] = np.nan

        return df

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = self._compute_indicator_frame(market_data)

        diff = df["ema_diff"]
        prev_diff = df["prev_ema_diff"]
        cross_up = prev_diff.notna() & diff.notna() & (prev_diff <= 0.0) & (diff > 0.0)
        cross_down = prev_diff.notna() & diff.notna() & (prev_diff >= 0.0) & (diff < 0.0)

        if float(self.adx_threshold) > 0.0:
            trend_ok = df["adx"].notna() & (df["adx"] >= float(self.adx_threshold))
        else:
            trend_ok = pd.Series(True, index=df.index, dtype=bool)

        long_entry = cross_up & trend_ok
        short_entry = cross_down & trend_ok

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        if bool(self.reverse_signals):
            df["exit_long_signal"] = diff.notna() & (diff < 0.0) & (~short_entry)
            df["exit_short_signal"] = diff.notna() & (diff > 0.0) & (~long_entry)
        else:
            df["exit_long_signal"] = diff.notna() & (diff < 0.0)
            df["exit_short_signal"] = diff.notna() & (diff > 0.0)

        if float(self.atr_sl_multiplier) > 0.0:
            mult = float(self.atr_sl_multiplier)
            sl_col = pd.Series(np.nan, index=df.index, dtype=float)
            valid_atr = df["atr"].notna() & (df["atr"] > 0.0)
            long_sl_mask = long_entry & valid_atr
            short_sl_mask = short_entry & valid_atr
            sl_col.loc[long_sl_mask] = (
                df.loc[long_sl_mask, "close"].astype(float)
                - mult * df.loc[long_sl_mask, "atr"].astype(float)
            )
            sl_col.loc[short_sl_mask] = (
                df.loc[short_sl_mask, "close"].astype(float)
                + mult * df.loc[short_sl_mask, "atr"].astype(float)
            )
            sl_col = sl_col.where(sl_col > 0.0, np.nan)
            df["stop_loss_price"] = sl_col

        return StrategySignals(df)

    def _build_entry_metadata(self, close_price: float, atr_val: float, is_long: bool) -> dict[str, Any]:
        mult = float(self.atr_sl_multiplier)
        if mult <= 0.0 or pd.isna(atr_val) or not math.isfinite(float(atr_val)) or float(atr_val) <= 0.0:
            return {}
        sl_price = (
            close_price - mult * float(atr_val)
            if is_long
            else close_price + mult * float(atr_val)
        )
        if sl_price <= 0.0 or not math.isfinite(sl_price):
            return {}
        return {"directives": {"stop_loss_price": float(sl_price)}}

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        closes = hist["close"].astype(float)
        ef_s = closes.ewm(span=int(self.fast_period), adjust=False, min_periods=1).mean()
        es_s = closes.ewm(span=int(self.slow_period), adjust=False, min_periods=1).mean()

        st = self.state
        st["last_bar_index"] = bar_index
        st["ema_fast"] = float(ef_s.iloc[-1])
        st["ema_slow"] = float(es_s.iloc[-1])
        st["curr_diff"] = float(ef_s.iloc[-1] - es_s.iloc[-1])
        st["prev_diff"] = float(ef_s.iloc[-2] - es_s.iloc[-2]) if len(hist) >= 2 else float("nan")
        st["prev_high"] = float(hist["high"].iloc[-1])
        st["prev_low"] = float(hist["low"].iloc[-1])
        st["prev_close"] = float(closes.iloc[-1])

        if float(self.atr_sl_multiplier) > 0.0:
            tr_s = true_range(hist)
            atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()
            st["sl_atr"] = float(atr_s.iloc[-1])
        else:
            st["sl_atr"] = float("nan")

        if float(self.adx_threshold) > 0.0:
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

            tr_s = true_range(hist)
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
        ef = (1.0 - a_fast) * float(st["ema_fast"]) + a_fast * close_p
        es = (1.0 - a_slow) * float(st["ema_slow"]) + a_slow * close_p

        st["prev_diff"] = float(st["curr_diff"])
        st["ema_fast"] = ef
        st["ema_slow"] = es
        st["curr_diff"] = ef - es

        tr_t = max(high_p - low_p, abs(high_p - prev_close), abs(low_p - prev_close))

        if float(self.atr_sl_multiplier) > 0.0:
            a_sl = 1.0 / float(self.atr_period)
            st["sl_atr"] = (1.0 - a_sl) * float(st["sl_atr"]) + a_sl * tr_t

        if float(self.adx_threshold) > 0.0:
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

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        b_idx = context.bar_index
        if b_idx + 1 < self.warmup_period:
            return None

        if self.state.get("last_bar_index") == b_idx - 1:
            self._step_incremental_state(bar, b_idx)
        else:
            hist = context.history(b_idx + 1)
            self._seed_incremental_state(hist, b_idx)

        curr_d = float(self.state["curr_diff"])
        prev_d = float(self.state["prev_diff"])
        if math.isnan(curr_d) or math.isnan(prev_d):
            return None

        cross_up = prev_d <= 0.0 and curr_d > 0.0
        cross_down = prev_d >= 0.0 and curr_d < 0.0

        if float(self.adx_threshold) > 0.0:
            adx_val = float(self.state["adx_val"])
            trend_ok = (not math.isnan(adx_val)) and adx_val >= float(self.adx_threshold)
        else:
            trend_ok = True

        long_entry = cross_up and trend_ok
        short_entry = cross_down and trend_ok

        close_price = float(bar["close"])
        atr_val = float(self.state.get("sl_atr", float("nan")))
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if bool(self.reverse_signals) and short_entry:
                meta = self._build_entry_metadata(close_price, atr_val, is_long=False)
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)
            if curr_d < 0.0:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if bool(self.reverse_signals) and long_entry:
                meta = self._build_entry_metadata(close_price, atr_val, is_long=True)
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)
            if curr_d > 0.0:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if long_entry:
            meta = self._build_entry_metadata(close_price, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)
        if short_entry:
            meta = self._build_entry_metadata(close_price, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)
        return None
