"""Support / Resistance Box Range Bounce Strategy with Stochastic Confirmation & Breakout Abort."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode
from .context import StrategyContext
from .indicators import true_range
from .parameters import Parameter


class SupportResistanceBoxStrategy(Strategy):
    """Causal Support/Resistance Box range-trading strategy.

    - Defines the active trading range using prior `lookback_period` High (resistance)
      and Low (support) with `shift=1` (strictly causal).
    - Requires box width within `[min_box_width_pct, max_box_width_pct]` and
      `ADX < adx_max_threshold` (sideways guard).
    - Enters LONG on support bounce (`low <= support + touch_zone * height` and
      `close > support`) confirmed by Stochastic `%K <= stoch_oversold`.
    - Enters SHORT on resistance rejection (`high >= resistance - touch_zone * height`
      and `close < resistance`) confirmed by Stochastic `%K >= stoch_overbought`.
    - Protects capital with an external box Stop Loss (`support -/+ atr_sl_multiplier * ATR`),
      takes profit at `MIDDLE` or `OPPOSITE` boundary, and triggers `Breakout Abort`
      immediately if price closes outside the entry box.
    """

    name = "sr_box_range"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="lookback_period",
            param_type=int,
            default=24,
            min_value=5,
            max_value=250,
            step=4,
            optimizable=True,
            description="Chu kỳ xác định hộp Hỗ trợ / Kháng cự (shift=1)",
        ),
        Parameter(
            name="touch_zone_pct",
            param_type=float,
            default=0.20,
            min_value=0.01,
            max_value=0.45,
            step=0.05,
            optimizable=True,
            description="Tỷ lệ vùng đệm quanh biên hỗ trợ/kháng cự so với chiều cao hộp",
        ),
        Parameter(
            name="stoch_k_period",
            param_type=int,
            default=14,
            min_value=3,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ Stochastic %K xác nhận quá bán / quá mua",
        ),
        Parameter(
            name="stoch_oversold",
            param_type=float,
            default=25.0,
            min_value=5.0,
            max_value=49.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá bán %K cho tín hiệu LONG bounce",
        ),
        Parameter(
            name="stoch_overbought",
            param_type=float,
            default=75.0,
            min_value=51.0,
            max_value=95.0,
            step=5.0,
            optimizable=True,
            description="Ngưỡng quá mua %K cho tín hiệu SHORT rejection",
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
            description="Ngưỡng ADX tối đa cho phép giao dịch hộp (0.0 để tắt bộ lọc)",
        ),
        Parameter(
            name="min_box_width_pct",
            param_type=float,
            default=0.002,
            min_value=0.0,
            max_value=0.5,
            step=0.002,
            optimizable=False,
            description="Độ rộng hộp tối thiểu (% so với giá giữa) để tránh nhiễu",
        ),
        Parameter(
            name="max_box_width_pct",
            param_type=float,
            default=0.15,
            min_value=0.005,
            max_value=1.0,
            step=0.02,
            optimizable=False,
            description="Độ rộng hộp tối đa (% so với giá giữa)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ tính ATR cho Stop Loss ngoài biên hộp",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.0,
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR đệm bên ngoài hỗ trợ/kháng cự làm Stop Loss (0.0 để tắt)",
        ),
        Parameter(
            name="target_mode",
            param_type=str,
            default="MIDDLE",
            choices=("MIDDLE", "OPPOSITE"),
            optimizable=False,
            description="Mục tiêu chốt lời: trục giữa hộp (MIDDLE) hoặc biên đối diện (OPPOSITE)",
        ),
    )

    def __init__(
        self,
        lookback_period: int = 24,
        touch_zone_pct: float = 0.20,
        stoch_k_period: int = 14,
        stoch_oversold: float = 25.0,
        stoch_overbought: float = 75.0,
        adx_period: int = 14,
        adx_max_threshold: float = 25.0,
        min_box_width_pct: float = 0.002,
        max_box_width_pct: float = 0.15,
        atr_period: int = 14,
        atr_sl_multiplier: float = 1.0,
        target_mode: str = "MIDDLE",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lookback_period=lookback_period,
            touch_zone_pct=touch_zone_pct,
            stoch_k_period=stoch_k_period,
            stoch_oversold=stoch_oversold,
            stoch_overbought=stoch_overbought,
            adx_period=adx_period,
            adx_max_threshold=adx_max_threshold,
            min_box_width_pct=min_box_width_pct,
            max_box_width_pct=max_box_width_pct,
            atr_period=atr_period,
            atr_sl_multiplier=atr_sl_multiplier,
            target_mode=target_mode,
            **kwargs,
        )
        if float(self.stoch_oversold) >= float(self.stoch_overbought):
            raise ValueError(
                f"stoch_oversold ({self.stoch_oversold}) phải nhỏ hơn stoch_overbought ({self.stoch_overbought})."
            )
        if float(self.min_box_width_pct) >= float(self.max_box_width_pct):
            raise ValueError(
                f"min_box_width_pct ({self.min_box_width_pct}) phải nhỏ hơn max_box_width_pct ({self.max_box_width_pct})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "last_bar_index": -999,
            "entry_support": None,
            "entry_resistance": None,
        }

    @property
    def warmup_period(self) -> int:
        wp = max(int(self.lookback_period) + 1, int(self.stoch_k_period))
        if float(self.adx_max_threshold) > 0.0:
            wp = max(wp, int(self.adx_period) * 2)
        if float(self.atr_sl_multiplier) > 0.0:
            wp = max(wp, int(self.atr_period))
        return wp

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        st = self.state
        st["last_bar_index"] = bar_index
        st["prev_high"] = float(hist["high"].iloc[-1])
        st["prev_low"] = float(hist["low"].iloc[-1])
        st["prev_close"] = float(hist["close"].iloc[-1])

        if float(self.atr_sl_multiplier) > 0.0:
            tr_s = true_range(hist)
            st["sl_atr"] = float(
                tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean().iloc[-1]
            )
        else:
            st["sl_atr"] = float("nan")

        if float(self.adx_max_threshold) > 0.0:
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

        tr_t = max(high_p - low_p, abs(high_p - prev_close), abs(low_p - prev_close))
        if float(self.atr_sl_multiplier) > 0.0:
            a_sl = 1.0 / float(self.atr_period)
            st["sl_atr"] = (1.0 - a_sl) * float(st["sl_atr"]) + a_sl * tr_t

        if float(self.adx_max_threshold) > 0.0:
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

    def _build_entry_metadata(
        self,
        *,
        is_long: bool,
        close_price: float,
        support: float,
        resistance: float,
        middle: float,
        box_height: float,
        atr_val: float,
    ) -> dict[str, Any]:
        directives: dict[str, Any] = {}
        mult = float(self.atr_sl_multiplier)
        if mult > 0.0 and not math.isnan(atr_val) and math.isfinite(atr_val) and atr_val > 0.0:
            sl_price = (support - mult * atr_val) if is_long else (resistance + mult * atr_val)
            if sl_price > 0.0 and math.isfinite(sl_price):
                directives["stop_loss_price"] = float(sl_price)

        tz = float(self.touch_zone_pct)
        if is_long:
            tp_price = middle if self.target_mode == "MIDDLE" else (resistance - tz * box_height)
            if tp_price > close_price and math.isfinite(tp_price):
                directives["take_profit_price"] = float(tp_price)
        else:
            tp_price = middle if self.target_mode == "MIDDLE" else (support + tz * box_height)
            if tp_price > 0.0 and tp_price < close_price and math.isfinite(tp_price):
                directives["take_profit_price"] = float(tp_price)

        return {"directives": directives} if directives else {}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        b_idx = context.bar_index
        pos = context.position
        if pos.is_flat:
            self.state["entry_support"] = None
            self.state["entry_resistance"] = None

        if b_idx + 1 < self.warmup_period:
            return None

        if self.state.get("last_bar_index") == b_idx - 1:
            self._step_incremental_state(bar, b_idx)
        else:
            hist = context.history(b_idx + 1)
            self._seed_incremental_state(hist, b_idx)

        lb = int(self.lookback_period)
        sk = int(self.stoch_k_period)
        win_len = max(lb + 1, sk)
        win = context.history(win_len)
        if len(win) < lb + 1 or len(win) < sk:
            return None

        highs = win["high"].to_numpy(dtype=float)
        lows = win["low"].to_numpy(dtype=float)

        # Causal box from prior `lookback_period` bars (excluding current bar)
        prior_highs = highs[-(lb + 1) : -1]
        prior_lows = lows[-(lb + 1) : -1]
        resistance = float(prior_highs.max())
        support = float(prior_lows.min())
        middle = 0.5 * (resistance + support)
        box_height = resistance - support
        box_width_pct = (box_height / abs(middle)) if abs(middle) > 1e-12 else 0.0

        # Stochastic %K on last `stoch_k_period` bars (including current closed bar)
        sk_high = float(highs[-sk:].max())
        sk_low = float(lows[-sk:].min())
        sk_denom = sk_high - sk_low
        close_p = float(bar["close"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        percent_k = (
            100.0 * ((close_p - sk_low) / sk_denom) if sk_denom > 1e-12 else 50.0
        )
        percent_k = max(0.0, min(100.0, percent_k))

        ts = pd.Timestamp(bar["time"])
        tz = float(self.touch_zone_pct)

        # Manage open position: Breakout Abort or Target Hit
        if pos.side == PositionSide.LONG:
            ent_sup = self.state.get("entry_support")
            if ent_sup is not None and close_p < float(ent_sup):
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            target_level = middle if self.target_mode == "MIDDLE" else (resistance - tz * box_height)
            if close_p >= target_level:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            ent_res = self.state.get("entry_resistance")
            if ent_res is not None and close_p > float(ent_res):
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            target_level = middle if self.target_mode == "MIDDLE" else (support + tz * box_height)
            if close_p <= target_level:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        # Flat position: validate box geometry and sideways ADX guard
        if box_height <= 0.0 or not (float(self.min_box_width_pct) <= box_width_pct <= float(self.max_box_width_pct)):
            return None

        if float(self.adx_max_threshold) > 0.0:
            adx_val = float(self.state.get("adx_val", float("nan")))
            if math.isnan(adx_val) or adx_val >= float(self.adx_max_threshold):
                return None

        atr_val = float(self.state.get("sl_atr", float("nan")))
        zone_size = tz * box_height

        # Support bounce LONG
        if low_p <= support + zone_size and close_p > support and percent_k <= float(self.stoch_oversold):
            self.state["entry_support"] = support
            self.state["entry_resistance"] = resistance
            meta = self._build_entry_metadata(
                is_long=True,
                close_price=close_p,
                support=support,
                resistance=resistance,
                middle=middle,
                box_height=box_height,
                atr_val=atr_val,
            )
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        # Resistance rejection SHORT
        if high_p >= resistance - zone_size and close_p < resistance and percent_k >= float(self.stoch_overbought):
            self.state["entry_support"] = support
            self.state["entry_resistance"] = resistance
            meta = self._build_entry_metadata(
                is_long=False,
                close_price=close_p,
                support=support,
                resistance=resistance,
                middle=middle,
                box_height=box_height,
                atr_val=atr_val,
            )
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
