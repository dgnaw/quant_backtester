"""Volatility Squeeze Breakout & Momentum Decay Strategy (EVENT_DRIVEN)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode
from .context import StrategyContext
from .indicators import true_range, volatility_squeeze
from .parameters import Parameter


class VolatilitySqueezeMomentumStrategy(Strategy):
    """Bollinger-inside-Keltner Volatility Squeeze breakout momentum strategy.

    - Tracks causal squeeze compression (`bb_upper < kc_upper` and `bb_lower > kc_lower`)
      over a recent lookback window.
    - Enters LONG when a recent squeeze releases with `close > bb_upper` and
      `ROC >= roc_threshold` (positive impulse); enters SHORT symmetrically when
      `close < bb_lower` and `ROC <= -roc_threshold`.
    - Exits via Momentum Peak Decay (`momentum_decay_bars` consecutive bars of waning
      momentum oscillator), Chandelier/ATR Trailing Stop, or `max_holding_bars` Time Stop.
    """

    name = "squeeze_momentum"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="bb_period",
            param_type=int,
            default=20,
            min_value=4,
            max_value=100,
            step=2,
            optimizable=True,
            description="Chu kỳ Bollinger Bands & Keltner EMA",
        ),
        Parameter(
            name="bb_std_mult",
            param_type=float,
            default=2.0,
            min_value=0.5,
            max_value=4.0,
            step=0.25,
            optimizable=True,
            description="Hệ số độ lệch chuẩn Bollinger Bands",
        ),
        Parameter(
            name="kc_atr_mult",
            param_type=float,
            default=1.5,
            min_value=0.5,
            max_value=4.0,
            step=0.25,
            optimizable=True,
            description="Hệ số nhân ATR của Keltner Channels",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ ATR cho Keltner, SL ban đầu và Trailing Stop",
        ),
        Parameter(
            name="roc_period",
            param_type=int,
            default=8,
            min_value=1,
            max_value=60,
            step=2,
            optimizable=True,
            description="Chu kỳ ROC (%) xác nhận xung lượng bùng nổ",
        ),
        Parameter(
            name="roc_threshold",
            param_type=float,
            default=0.2,
            min_value=0.0,
            max_value=20.0,
            step=0.1,
            optimizable=True,
            description="Ngưỡng ROC (%) tối thiểu khi bung biên",
        ),
        Parameter(
            name="min_squeeze_bars",
            param_type=int,
            default=3,
            min_value=1,
            max_value=50,
            step=1,
            optimizable=True,
            description="Số nến nén tối thiểu trong cửa sổ gần nhất trước khi bùng nổ",
        ),
        Parameter(
            name="squeeze_lookback",
            param_type=int,
            default=6,
            min_value=1,
            max_value=30,
            step=1,
            optimizable=False,
            description="Cửa sổ nến trước đó để đếm trạng thái nén biến động",
        ),
        Parameter(
            name="atr_sl_multiplier",
            param_type=float,
            default=1.5,
            min_value=0.0,
            max_value=15.0,
            step=0.5,
            optimizable=True,
            description="Hệ số nhân ATR cho Stop Loss bảo vệ ban đầu (0.0 để tắt)",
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
            name="momentum_decay_bars",
            param_type=int,
            default=2,
            min_value=1,
            max_value=20,
            step=1,
            optimizable=True,
            description="Số nến liên tiếp xung lượng suy yếu để kích hoạt thoát lệnh",
        ),
        Parameter(
            name="max_holding_bars",
            param_type=int,
            default=20,
            min_value=1,
            max_value=500,
            step=5,
            optimizable=True,
            description="Số nến nắm giữ tối đa (Time Stop) cho nhịp xung lượng",
        ),
    )

    def __init__(
        self,
        bb_period: int = 20,
        bb_std_mult: float = 2.0,
        kc_atr_mult: float = 1.5,
        atr_period: int = 14,
        roc_period: int = 8,
        roc_threshold: float = 0.2,
        min_squeeze_bars: int = 3,
        squeeze_lookback: int = 6,
        atr_sl_multiplier: float = 1.5,
        trailing_atr_multiplier: float = 2.0,
        momentum_decay_bars: int = 2,
        max_holding_bars: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            bb_period=bb_period,
            bb_std_mult=bb_std_mult,
            kc_atr_mult=kc_atr_mult,
            atr_period=atr_period,
            roc_period=roc_period,
            roc_threshold=roc_threshold,
            min_squeeze_bars=min_squeeze_bars,
            squeeze_lookback=squeeze_lookback,
            atr_sl_multiplier=atr_sl_multiplier,
            trailing_atr_multiplier=trailing_atr_multiplier,
            momentum_decay_bars=momentum_decay_bars,
            max_holding_bars=max_holding_bars,
            **kwargs,
        )
        if int(self.min_squeeze_bars) > int(self.squeeze_lookback):
            raise ValueError(
                f"min_squeeze_bars ({self.min_squeeze_bars}) không được lớn hơn squeeze_lookback ({self.squeeze_lookback})."
            )

    def _initial_state(self) -> dict[str, Any]:
        return {
            "last_bar_index": -999,
            "squeeze_flags": [],
            "active_side": "FLAT",
            "bars_held": 0,
            "decay_count": 0,
            "prev_mom": float("nan"),
            "highest_high": None,
            "lowest_low": None,
        }

    @property
    def warmup_period(self) -> int:
        return max(
            int(self.bb_period) + int(self.squeeze_lookback),
            int(self.atr_period) + int(self.squeeze_lookback),
            int(self.roc_period) + 1,
        )

    def _sync_position_state(self, bar: pd.Series, context: StrategyContext) -> None:
        pos = context.position
        st = self.state
        high_p = float(bar["high"])
        low_p = float(bar["low"])

        if pos.is_flat:
            st["active_side"] = "FLAT"
            st["bars_held"] = 0
            st["decay_count"] = 0
            st["highest_high"] = None
            st["lowest_low"] = None
            return

        if pos.side == PositionSide.LONG:
            if st.get("active_side") != "LONG":
                st["active_side"] = "LONG"
                st["bars_held"] = 1
                st["decay_count"] = 0
                st["highest_high"] = max(high_p, float(pos.entry_price))
                st["lowest_low"] = None
            else:
                st["bars_held"] = int(st.get("bars_held", 0)) + 1
                st["highest_high"] = max(float(st["highest_high"]), high_p)
        elif pos.side == PositionSide.SHORT:
            if st.get("active_side") != "SHORT":
                st["active_side"] = "SHORT"
                st["bars_held"] = 1
                st["decay_count"] = 0
                st["lowest_low"] = min(low_p, float(pos.entry_price))
                st["highest_high"] = None
            else:
                st["bars_held"] = int(st.get("bars_held", 0)) + 1
                st["lowest_low"] = min(float(st["lowest_low"]), low_p)

    def _seed_incremental_state(self, hist: pd.DataFrame, bar_index: int) -> None:
        st = self.state
        closes = hist["close"].astype(float)
        sq = volatility_squeeze(
            hist,
            bb_period=int(self.bb_period),
            bb_mult=float(self.bb_std_mult),
            kc_ema_period=int(self.bb_period),
            kc_atr_period=int(self.atr_period),
            kc_mult=float(self.kc_atr_mult),
        )
        ema_kc = closes.ewm(span=int(self.bb_period), adjust=False, min_periods=1).mean()
        tr_s = true_range(hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()

        lb = int(self.squeeze_lookback)
        flags = [bool(x) for x in sq["squeeze_on"].iloc[-(lb + 1) :].tolist()]

        st["last_bar_index"] = bar_index
        st["ema_kc"] = float(ema_kc.iloc[-1])
        st["atr_val"] = float(atr_s.iloc[-1])
        st["prev_close"] = float(closes.iloc[-1])
        st["squeeze_flags"] = flags
        st["curr_mom"] = float(sq["momentum_osc"].iloc[-1]) if pd.notna(sq["momentum_osc"].iloc[-1]) else float("nan")
        st["prev_mom"] = (
            float(sq["momentum_osc"].iloc[-2])
            if len(hist) >= 2 and pd.notna(sq["momentum_osc"].iloc[-2])
            else float("nan")
        )
        st["bb_upper"] = float(sq["bb_upper"].iloc[-1]) if pd.notna(sq["bb_upper"].iloc[-1]) else float("nan")
        st["bb_lower"] = float(sq["bb_lower"].iloc[-1]) if pd.notna(sq["bb_lower"].iloc[-1]) else float("nan")

    def _step_incremental_state(self, bar: pd.Series, context: StrategyContext) -> None:
        st = self.state
        b_idx = context.bar_index
        close_p = float(bar["close"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        prev_c = float(st["prev_close"])

        bp = int(self.bb_period)
        a_kc = 2.0 / (float(bp) + 1.0)
        ema_kc = (1.0 - a_kc) * float(st["ema_kc"]) + a_kc * close_p
        tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
        a_atr = 1.0 / float(self.atr_period)
        atr_val = (1.0 - a_atr) * float(st["atr_val"]) + a_atr * tr_t

        win = context.history(bp)
        closes = win["close"].astype(float)
        bb_mid = float(closes.mean())
        bb_std = float(closes.std(ddof=1))
        bb_upper = bb_mid + float(self.bb_std_mult) * bb_std
        bb_lower = bb_mid - float(self.bb_std_mult) * bb_std

        kc_upper = ema_kc + float(self.kc_atr_mult) * atr_val
        kc_lower = ema_kc - float(self.kc_atr_mult) * atr_val
        is_sq = (bb_upper < kc_upper) and (bb_lower > kc_lower)

        dc_mid = 0.5 * (float(win["high"].max()) + float(win["low"].min()))
        curr_mom = close_p - 0.5 * (dc_mid + ema_kc)

        flags: list[bool] = list(st.get("squeeze_flags", []))
        flags.append(is_sq)
        max_len = int(self.squeeze_lookback) + 1
        if len(flags) > max_len:
            flags = flags[-max_len:]

        st["prev_mom"] = float(st.get("curr_mom", float("nan")))
        st["curr_mom"] = curr_mom
        st["ema_kc"] = ema_kc
        st["atr_val"] = atr_val
        st["bb_upper"] = bb_upper
        st["bb_lower"] = bb_lower
        st["squeeze_flags"] = flags
        st["prev_close"] = close_p
        st["last_bar_index"] = b_idx

    def _build_entry_metadata(self, close_price: float, atr_val: float, is_long: bool) -> dict[str, Any]:
        mult = float(self.atr_sl_multiplier)
        if mult <= 0.0 or math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 0.0:
            return {}
        sl_p = close_price - mult * atr_val if is_long else close_price + mult * atr_val
        if sl_p <= 0.0 or not math.isfinite(sl_p):
            return {}
        return {"directives": {"stop_loss_price": float(sl_p)}}

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        self._sync_position_state(bar, context)
        b_idx = context.bar_index
        if b_idx + 1 < self.warmup_period:
            return None

        if self.state.get("last_bar_index") == b_idx - 1:
            self._step_incremental_state(bar, context)
        else:
            hist = context.history(b_idx + 1)
            self._seed_incremental_state(hist, b_idx)

        st = self.state
        curr_mom = float(st["curr_mom"])
        prev_mom = float(st["prev_mom"])
        atr_val = float(st["atr_val"])
        bb_upper = float(st["bb_upper"])
        bb_lower = float(st["bb_lower"])
        if math.isnan(curr_mom) or math.isnan(bb_upper) or math.isnan(atr_val):
            return None

        close_p = float(bar["close"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        # Position management: Momentum Decay, Trailing ATR Stop, and Time Stop
        if pos.side == PositionSide.LONG:
            if not math.isnan(prev_mom) and curr_mom < prev_mom:
                st["decay_count"] = int(st.get("decay_count", 0)) + 1
            else:
                st["decay_count"] = 0

            hit_decay = int(st["decay_count"]) >= int(self.momentum_decay_bars) or curr_mom <= 0.0
            hit_time = int(st.get("bars_held", 0)) >= int(self.max_holding_bars)
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("highest_high") is not None:
                trail_stop = float(st["highest_high"]) - float(self.trailing_atr_multiplier) * atr_val
                hit_trail = close_p <= trail_stop

            if hit_decay or hit_time or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if not math.isnan(prev_mom) and curr_mom > prev_mom:
                st["decay_count"] = int(st.get("decay_count", 0)) + 1
            else:
                st["decay_count"] = 0

            hit_decay = int(st["decay_count"]) >= int(self.momentum_decay_bars) or curr_mom >= 0.0
            hit_time = int(st.get("bars_held", 0)) >= int(self.max_holding_bars)
            hit_trail = False
            if float(self.trailing_atr_multiplier) > 0.0 and st.get("lowest_low") is not None:
                trail_stop = float(st["lowest_low"]) + float(self.trailing_atr_multiplier) * atr_val
                hit_trail = close_p >= trail_stop

            if hit_decay or hit_time or hit_trail:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        # Flat position: check recent squeeze release + Bollinger breakout + ROC velocity
        flags: list[bool] = list(st.get("squeeze_flags", []))
        prior_flags = flags[:-1] if len(flags) > 1 else []
        recent_squeeze_count = sum(1 for f in prior_flags[-int(self.squeeze_lookback) :] if f)
        if recent_squeeze_count < int(self.min_squeeze_bars):
            return None

        rp = int(self.roc_period)
        roc_win = context.history(rp + 1)
        if len(roc_win) < rp + 1:
            return None
        ref_close = float(roc_win["close"].iloc[0])
        if abs(ref_close) <= 1e-12:
            return None
        roc_val = 100.0 * ((close_p - ref_close) / ref_close)

        thresh = float(self.roc_threshold)
        if close_p > bb_upper and curr_mom > 0.0 and roc_val >= thresh:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if close_p < bb_lower and curr_mom < 0.0 and roc_val <= -thresh:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
