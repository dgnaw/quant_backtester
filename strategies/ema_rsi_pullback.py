"""EMA Trend + Short-Term RSI Dip Pullback Strategy (StrategyMode.BOTH)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import adx, atr, ema, rsi, true_range
from .parameters import Parameter


class EmaRsiPullbackStrategy(Strategy):
    """Connors/Short-RSI style pullback-in-trend strategy.

    - Macro Trend Filter: Uptrend requires `EMA(fast) > EMA(slow)` and `close > EMA(slow)`
      (plus optional `ADX >= adx_min_threshold`); downtrend is symmetric.
    - Micro Pullback Entry: Buys short-term dips (`close <= EMA(fast)` and `RSI_short <= rsi_dip_level`)
      only in uptrends; sells short-term rallies (`close >= EMA(fast)` and `RSI_short >= rsi_rally_level`)
      only in downtrends.
    - Exits when the impulse resumes (`close >= prev_high` or `RSI_short >= rsi_exit_long` for LONG;
      symmetric for SHORT) OR if trend structure breaks (`close < EMA(slow)` for LONG).
    - Supports `StrategyMode.BOTH` with O(1) incremental state updates and exact mode parity.
    """

    name = "ema_rsi_pullback"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="fast_period",
            param_type=int,
            default=20,
            min_value=2,
            max_value=150,
            step=2,
            optimizable=True,
            description="Chu kỳ EMA nhanh định vùng giá trị pullback",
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
            name="rsi_period",
            param_type=int,
            default=3,
            min_value=2,
            max_value=30,
            step=1,
            optimizable=True,
            description="Chu kỳ RSI ngắn hạn bắt nhịp hồi (dip/rally)",
        ),
        Parameter(
            name="rsi_dip_level",
            param_type=float,
            default=25.0,
            min_value=1.0,
            max_value=49.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá bán RSI ngắn hạn để mua pullback trong xu hướng tăng",
        ),
        Parameter(
            name="rsi_rally_level",
            param_type=float,
            default=75.0,
            min_value=51.0,
            max_value=99.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá mua RSI ngắn hạn để bán pullback trong xu hướng giảm",
        ),
        Parameter(
            name="rsi_exit_long",
            param_type=float,
            default=70.0,
            min_value=50.0,
            max_value=99.0,
            step=5.0,
            optimizable=False,
            description="Ngưỡng RSI chốt lời cho vị thế LONG",
        ),
        Parameter(
            name="rsi_exit_short",
            param_type=float,
            default=30.0,
            min_value=1.0,
            max_value=50.0,
            step=5.0,
            optimizable=False,
            description="Ngưỡng RSI chốt lời cho vị thế SHORT",
        ),
        Parameter(
            name="adx_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ ADX xác nhận có xu hướng",
        ),
        Parameter(
            name="adx_min_threshold",
            param_type=float,
            default=18.0,
            min_value=0.0,
            max_value=60.0,
            step=2.5,
            optimizable=True,
            description="Ngưỡng ADX tối thiểu để xác nhận xu hướng (0.0 để tắt bộ lọc ADX)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR cho Stop Loss động",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR làm Stop Loss bảo vệ ban đầu (0.0 dùng RiskConfig)",
        ),
    )

    def __init__(
        self,
        fast_period: int = 20,
        slow_period: int = 50,
        rsi_period: int = 3,
        rsi_dip_level: float = 25.0,
        rsi_rally_level: float = 75.0,
        rsi_exit_long: float = 70.0,
        rsi_exit_short: float = 30.0,
        adx_period: int = 14,
        adx_min_threshold: float = 18.0,
        atr_period: int = 14,
        atr_sl_multiplier: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            fast_period=fast_period,
            slow_period=slow_period,
            rsi_period=rsi_period,
            rsi_dip_level=rsi_dip_level,
            rsi_rally_level=rsi_rally_level,
            rsi_exit_long=rsi_exit_long,
            rsi_exit_short=rsi_exit_short,
            adx_period=adx_period,
            adx_min_threshold=adx_min_threshold,
            atr_period=atr_period,
            atr_sl_multiplier=atr_sl_multiplier,
            **kwargs,
        )
        if int(self.fast_period) >= int(self.slow_period):
            raise ValueError(
                f"fast_period ({self.fast_period}) phải nhỏ hơn slow_period ({self.slow_period})."
            )
        if float(self.rsi_dip_level) >= float(self.rsi_rally_level):
            raise ValueError(
                f"rsi_dip_level ({self.rsi_dip_level}) phải nhỏ hơn rsi_rally_level ({self.rsi_rally_level})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {"last_bar_index": -999}

    @property
    def warmup_period(self) -> int:
        wp = max(int(self.slow_period), int(self.rsi_period) + 1)
        if float(self.adx_min_threshold) > 0.0:
            wp = max(wp, int(self.adx_period) * 2)
        if float(self.atr_sl_multiplier) > 0.0:
            wp = max(wp, int(self.atr_period))
        return wp

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        closes = df["close"].astype(float)
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)

        df["ema_fast"] = ema(closes, period=int(self.fast_period))
        df["ema_slow"] = ema(closes, period=int(self.slow_period))
        df["rsi_short"] = rsi(closes, period=int(self.rsi_period))
        df["prev_high"] = highs.shift(1)
        df["prev_low"] = lows.shift(1)

        if float(self.adx_min_threshold) > 0.0:
            df["adx"] = adx(df, period=int(self.adx_period))["adx"]
            adx_ok = df["adx"].notna() & (df["adx"] >= float(self.adx_min_threshold))
        else:
            df["adx"] = np.nan
            adx_ok = pd.Series(True, index=df.index, dtype=bool)

        if float(self.atr_sl_multiplier) > 0.0:
            df["atr"] = atr(df, period=int(self.atr_period))
        else:
            df["atr"] = np.nan

        valid = df["ema_fast"].notna() & df["ema_slow"].notna() & df["rsi_short"].notna()
        trend_up = valid & (df["ema_fast"] > df["ema_slow"]) & (closes > df["ema_slow"])
        trend_down = valid & (df["ema_fast"] < df["ema_slow"]) & (closes < df["ema_slow"])

        long_entry = trend_up & adx_ok & (closes <= df["ema_fast"]) & (df["rsi_short"] <= float(self.rsi_dip_level))
        short_entry = trend_down & adx_ok & (closes >= df["ema_fast"]) & (df["rsi_short"] >= float(self.rsi_rally_level))

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        df["exit_long_signal"] = (
            (df["prev_high"].notna() & (closes >= df["prev_high"]))
            | (df["rsi_short"].notna() & (df["rsi_short"] >= float(self.rsi_exit_long)))
            | (df["ema_slow"].notna() & (closes < df["ema_slow"]))
        )
        df["exit_short_signal"] = (
            (df["prev_low"].notna() & (closes <= df["prev_low"]))
            | (df["rsi_short"].notna() & (df["rsi_short"] <= float(self.rsi_exit_short)))
            | (df["ema_slow"].notna() & (closes > df["ema_slow"]))
        )

        if float(self.atr_sl_multiplier) > 0.0:
            mult = float(self.atr_sl_multiplier)
            sl_col = pd.Series(np.nan, index=df.index, dtype=float)
            valid_atr = df["atr"].notna() & (df["atr"] > 0.0)
            l_mask = long_entry & valid_atr
            s_mask = short_entry & valid_atr
            sl_col.loc[l_mask] = closes.loc[l_mask] - mult * df.loc[l_mask, "atr"].astype(float)
            sl_col.loc[s_mask] = closes.loc[s_mask] + mult * df.loc[s_mask, "atr"].astype(float)
            df["stop_loss_price"] = sl_col.where(sl_col > 0.0, np.nan)

        return StrategySignals(df)

    def _build_entry_metadata(self, close_price: float, atr_val: float, is_long: bool) -> dict[str, Any]:
        mult = float(self.atr_sl_multiplier)
        if mult <= 0.0 or math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 0.0:
            return {}
        sl_p = close_price - mult * atr_val if is_long else close_price + mult * atr_val
        if sl_p <= 0.0 or not math.isfinite(sl_p):
            return {}
        return {"directives": {"stop_loss_price": float(sl_p)}}

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        st = self.state
        closes = hist["close"].astype(float)
        ef_s = closes.ewm(span=int(self.fast_period), adjust=False, min_periods=1).mean()
        es_s = closes.ewm(span=int(self.slow_period), adjust=False, min_periods=1).mean()

        st["last_bar_index"] = bar_index
        st["ema_fast"] = float(ef_s.iloc[-1])
        st["ema_slow"] = float(es_s.iloc[-1])
        st["prev_high_bar"] = float(hist["high"].iloc[-2]) if len(hist) >= 2 else float("nan")
        st["prev_low_bar"] = float(hist["low"].iloc[-2]) if len(hist) >= 2 else float("nan")
        st["prev_high"] = float(hist["high"].iloc[-1])
        st["prev_low"] = float(hist["low"].iloc[-1])
        st["prev_close"] = float(closes.iloc[-1])

        delta = closes.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        gain.iloc[0] = np.nan
        loss.iloc[0] = np.nan
        a_rsi = 1.0 / float(self.rsi_period)
        st["rsi_avg_gain"] = float(gain.ewm(alpha=a_rsi, adjust=False, min_periods=1).mean().iloc[-1])
        st["rsi_avg_loss"] = float(loss.ewm(alpha=a_rsi, adjust=False, min_periods=1).mean().iloc[-1])
        st["rsi_count"] = int(gain.notna().sum())
        st["rsi_val"] = float(rsi(closes, period=int(self.rsi_period)).iloc[-1])

        if float(self.atr_sl_multiplier) > 0.0:
            tr_s = true_range(hist)
            st["sl_atr"] = float(
                tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean().iloc[-1]
            )
        else:
            st["sl_atr"] = float("nan")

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

        st["prev_high_bar"] = prev_high
        st["prev_low_bar"] = prev_low

        a_fast = 2.0 / (float(self.fast_period) + 1.0)
        a_slow = 2.0 / (float(self.slow_period) + 1.0)
        st["ema_fast"] = (1.0 - a_fast) * float(st["ema_fast"]) + a_fast * close_p
        st["ema_slow"] = (1.0 - a_slow) * float(st["ema_slow"]) + a_slow * close_p

        diff = close_p - prev_close
        g_t = diff if diff > 0.0 else 0.0
        l_t = -diff if diff < 0.0 else 0.0
        a_rsi = 1.0 / float(self.rsi_period)
        avg_g = (1.0 - a_rsi) * float(st["rsi_avg_gain"]) + a_rsi * g_t
        avg_l = (1.0 - a_rsi) * float(st["rsi_avg_loss"]) + a_rsi * l_t
        st["rsi_avg_gain"] = avg_g
        st["rsi_avg_loss"] = avg_l
        st["rsi_count"] = int(st["rsi_count"]) + 1
        if int(st["rsi_count"]) >= int(self.rsi_period):
            if avg_g <= 1e-12 and avg_l <= 1e-12:
                st["rsi_val"] = 50.0
            elif avg_l <= 1e-12:
                st["rsi_val"] = 100.0
            else:
                st["rsi_val"] = 100.0 - (100.0 / (1.0 + (avg_g / avg_l)))
        else:
            st["rsi_val"] = float("nan")

        tr_t = max(high_p - low_p, abs(high_p - prev_close), abs(low_p - prev_close))
        if float(self.atr_sl_multiplier) > 0.0:
            a_sl = 1.0 / float(self.atr_period)
            st["sl_atr"] = (1.0 - a_sl) * float(st["sl_atr"]) + a_sl * tr_t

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

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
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
        rsi_val = float(st["rsi_val"])
        if math.isnan(ef) or math.isnan(es) or math.isnan(rsi_val):
            return None

        close_p = float(bar["close"])
        prev_h = float(st["prev_high_bar"])
        prev_l = float(st["prev_low_bar"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if (not math.isnan(prev_h) and close_p >= prev_h) or rsi_val >= float(self.rsi_exit_long) or close_p < es:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if (not math.isnan(prev_l) and close_p <= prev_l) or rsi_val <= float(self.rsi_exit_short) or close_p > es:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if float(self.adx_min_threshold) > 0.0:
            adx_val = float(st.get("adx_val", float("nan")))
            if math.isnan(adx_val) or adx_val < float(self.adx_min_threshold):
                return None

        atr_val = float(st.get("sl_atr", float("nan")))

        if ef > es and close_p > es and close_p <= ef and rsi_val <= float(self.rsi_dip_level):
            meta = self._build_entry_metadata(close_p, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if ef < es and close_p < es and close_p >= ef and rsi_val >= float(self.rsi_rally_level):
            meta = self._build_entry_metadata(close_p, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
