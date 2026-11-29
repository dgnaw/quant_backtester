"""ADX-Filtered RSI & Bollinger Bands Range Fade Strategy (StrategyMode.BOTH)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import adx, atr, bollinger_bands, rsi, true_range
from .parameters import Parameter


class RsiBollingerRangeStrategy(Strategy):
    """Range-trading fade strategy combining Bollinger Bands, RSI, and an ADX regime guard.

    - Only opens new positions when `ADX < adx_max_threshold` (confirming sideways /
      non-trending market conditions).
    - Enters LONG when `close <= lower_band` and `RSI <= rsi_oversold`; enters SHORT
      when `close >= upper_band` and `RSI >= rsi_overbought`.
    - Exits when price reverts to the Bollinger middle band, RSI returns to neutral (50),
      or ADX breaks above `adx_exit_threshold` (regime shift into trend).
    - Supports `StrategyMode.BOTH` with O(1) incremental Wilder state updates in
      `EVENT_DRIVEN` mode and exact parity with `VECTORIZED` mode.
    """

    name = "rsi_bollinger_range"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="window",
            param_type=int,
            default=20,
            min_value=3,
            max_value=200,
            step=2,
            optimizable=True,
            description="Chu kỳ tính Bollinger Bands",
        ),
        Parameter(
            name="std_multiplier",
            param_type=float,
            default=2.0,
            min_value=0.5,
            max_value=5.0,
            step=0.25,
            optimizable=True,
            description="Hệ số nhân độ lệch chuẩn Bollinger Bands",
        ),
        Parameter(
            name="rsi_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ tính Wilder RSI",
        ),
        Parameter(
            name="rsi_oversold",
            param_type=float,
            default=30.0,
            min_value=5.0,
            max_value=49.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá bán RSI cho tín hiệu LONG",
        ),
        Parameter(
            name="rsi_overbought",
            param_type=float,
            default=70.0,
            min_value=51.0,
            max_value=95.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá mua RSI cho tín hiệu SHORT",
        ),
        Parameter(
            name="adx_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ tính ADX lọc chế độ đi ngang",
        ),
        Parameter(
            name="adx_max_threshold",
            param_type=float,
            default=25.0,
            min_value=0.0,
            max_value=100.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng ADX tối đa cho phép mở lệnh range (0.0 để tắt bộ lọc ADX)",
        ),
        Parameter(
            name="adx_exit_threshold",
            param_type=float,
            default=0.0,
            min_value=0.0,
            max_value=100.0,
            step=5.0,
            optimizable=False,
            description="Ngưỡng ADX thoát khẩn cấp khi thị trường phá biên vào sóng Trend (0.0 để tắt)",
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
            default=1.5,
            min_value=0.0,
            max_value=20.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Stop Loss bảo vệ ban đầu (0.0 dùng RiskConfig)",
        ),
    )

    def __init__(
        self,
        window: int = 20,
        std_multiplier: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        adx_period: int = 14,
        adx_max_threshold: float = 25.0,
        adx_exit_threshold: float = 0.0,
        atr_period: int = 14,
        atr_sl_multiplier: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            window=window,
            std_multiplier=std_multiplier,
            rsi_period=rsi_period,
            rsi_oversold=rsi_oversold,
            rsi_overbought=rsi_overbought,
            adx_period=adx_period,
            adx_max_threshold=adx_max_threshold,
            adx_exit_threshold=adx_exit_threshold,
            atr_period=atr_period,
            atr_sl_multiplier=atr_sl_multiplier,
            **kwargs,
        )
        if float(self.rsi_oversold) >= float(self.rsi_overbought):
            raise ValueError(
                f"rsi_oversold ({self.rsi_oversold}) phải nhỏ hơn rsi_overbought ({self.rsi_overbought})."
            )
        if (
            float(self.adx_exit_threshold) > 0.0
            and float(self.adx_max_threshold) > 0.0
            and float(self.adx_exit_threshold) < float(self.adx_max_threshold)
        ):
            raise ValueError(
                f"adx_exit_threshold ({self.adx_exit_threshold}) phải >= adx_max_threshold ({self.adx_max_threshold})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {"last_bar_index": -999}

    @property
    def warmup_period(self) -> int:
        wp = max(int(self.window), int(self.rsi_period) + 1)
        if float(self.adx_max_threshold) > 0.0 or float(self.adx_exit_threshold) > 0.0:
            wp = max(wp, int(self.adx_period) * 2)
        if float(self.atr_sl_multiplier) > 0.0:
            wp = max(wp, int(self.atr_period))
        return wp

    def _uses_adx(self) -> bool:
        return float(self.adx_max_threshold) > 0.0 or float(self.adx_exit_threshold) > 0.0

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        closes = df["close"].astype(float)

        bb = bollinger_bands(closes, period=int(self.window), std_multiplier=float(self.std_multiplier))
        df["bb_middle"] = bb["middle"]
        df["bb_upper"] = bb["upper"]
        df["bb_lower"] = bb["lower"]
        df["rsi"] = rsi(closes, period=int(self.rsi_period))

        if self._uses_adx():
            df["adx"] = adx(df, period=int(self.adx_period))["adx"]
        else:
            df["adx"] = np.nan

        if float(self.atr_sl_multiplier) > 0.0:
            df["atr"] = atr(df, period=int(self.atr_period))
        else:
            df["atr"] = np.nan

        if float(self.adx_max_threshold) > 0.0:
            range_ok = df["adx"].notna() & (df["adx"] < float(self.adx_max_threshold))
        else:
            range_ok = pd.Series(True, index=df.index, dtype=bool)

        if float(self.adx_exit_threshold) > 0.0:
            emergency_exit = df["adx"].notna() & (df["adx"] >= float(self.adx_exit_threshold))
        else:
            emergency_exit = pd.Series(False, index=df.index, dtype=bool)

        valid_ind = df["bb_lower"].notna() & df["bb_upper"].notna() & df["rsi"].notna()
        long_entry = valid_ind & range_ok & (closes <= df["bb_lower"]) & (df["rsi"] <= float(self.rsi_oversold))
        short_entry = valid_ind & range_ok & (closes >= df["bb_upper"]) & (df["rsi"] >= float(self.rsi_overbought))

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        df["exit_long_signal"] = (
            (df["bb_middle"].notna() & (closes >= df["bb_middle"]))
            | (df["rsi"].notna() & (df["rsi"] >= 50.0))
            | emergency_exit
        )
        df["exit_short_signal"] = (
            (df["bb_middle"].notna() & (closes <= df["bb_middle"]))
            | (df["rsi"].notna() & (df["rsi"] <= 50.0))
            | emergency_exit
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
        sl_price = close_price - mult * atr_val if is_long else close_price + mult * atr_val
        if sl_price <= 0.0 or not math.isfinite(sl_price):
            return {}
        return {"directives": {"stop_loss_price": float(sl_price)}}

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        st = self.state
        closes = hist["close"].astype(float)
        st["last_bar_index"] = bar_index
        st["prev_high"] = float(hist["high"].iloc[-1])
        st["prev_low"] = float(hist["low"].iloc[-1])
        st["prev_close"] = float(closes.iloc[-1])

        # Seed RSI Wilder state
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

        if self._uses_adx():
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

        # Step Wilder RSI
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

        if self._uses_adx():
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

        # Bounded O(window) lookup for Bollinger Bands
        bb_win = context.history(int(self.window))
        if len(bb_win) < int(self.window):
            return None
        closes = bb_win["close"].astype(float)
        middle = float(closes.mean())
        std = float(closes.std(ddof=1))
        upper = middle + float(self.std_multiplier) * std
        lower = middle - float(self.std_multiplier) * std

        rsi_val = float(self.state["rsi_val"])
        if math.isnan(rsi_val):
            return None

        adx_val = float(self.state.get("adx_val", float("nan")))
        if float(self.adx_max_threshold) > 0.0:
            range_ok = (not math.isnan(adx_val)) and (adx_val < float(self.adx_max_threshold))
        else:
            range_ok = True

        if float(self.adx_exit_threshold) > 0.0:
            emergency_exit = (not math.isnan(adx_val)) and (adx_val >= float(self.adx_exit_threshold))
        else:
            emergency_exit = False

        close_price = float(bar["close"])
        atr_val = float(self.state.get("sl_atr", float("nan")))
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if close_price >= middle or rsi_val >= 50.0 or emergency_exit:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if close_price <= middle or rsi_val <= 50.0 or emergency_exit:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        if range_ok:
            if close_price <= lower and rsi_val <= float(self.rsi_oversold):
                meta = self._build_entry_metadata(close_price, atr_val, is_long=True)
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)
            if close_price >= upper and rsi_val >= float(self.rsi_overbought):
                meta = self._build_entry_metadata(close_price, atr_val, is_long=False)
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)
        return None
