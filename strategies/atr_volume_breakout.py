"""ATR Range & Volume Expansion Breakout Strategy (StrategyMode.BOTH)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide

from .base import Strategy, StrategyMode, StrategySignals
from .context import StrategyContext
from .indicators import breakout_range_bands, true_range, volume_surge_ratio
from .parameters import Parameter


class AtrVolumeBreakoutStrategy(Strategy):
    """True-breakout strategy combining ATR trigger buffers, wide-range candle expansion, and volume confirmation.

    - Enters LONG when `close > box_high + buffer_atr_mult * ATR`, candle range
      `(high - low) >= min_candle_atr * ATR`, and `volume_surge_ratio >= min_volume_ratio`.
    - Enters SHORT symmetrically when `close < box_low - buffer_atr_mult * ATR` with the
      same range-expansion and volume-surge confirmations.
    - Exits immediately on Failed Breakout (`close <= box_mid` for LONG; `close >= box_mid`
      for SHORT), alongside optional ATR-based protective `stop_loss_price` and `take_profit_price`.
    - Supports `StrategyMode.BOTH` with O(1) incremental Wilder ATR updates in `EVENT_DRIVEN`
      mode and exact parity with `VECTORIZED` mode.
    """

    name = "atr_volume_breakout"
    version = "1.0.0"
    mode: ClassVar[StrategyMode] = StrategyMode.BOTH
    parameters: ClassVar[tuple[Parameter, ...]] = (
        Parameter(
            name="lookback_period",
            param_type=int,
            default=20,
            min_value=3,
            max_value=250,
            step=5,
            optimizable=True,
            description="Chu kỳ vùng tích lũy đỉnh/đáy (shift=1)",
        ),
        Parameter(
            name="atr_period",
            param_type=int,
            default=14,
            min_value=2,
            max_value=100,
            step=2,
            optimizable=False,
            description="Chu kỳ Wilder ATR cho đệm phá vỡ và SL/TP",
        ),
        Parameter(
            name="buffer_atr_mult",
            param_type=float,
            default=0.25,
            min_value=0.0,
            max_value=5.0,
            step=0.1,
            optimizable=True,
            description="Độ đệm ATR cộng thêm ngoài đỉnh/đáy để lọc phá vỡ giả",
        ),
        Parameter(
            name="min_candle_atr",
            param_type=float,
            default=1.1,
            min_value=0.0,
            max_value=10.0,
            step=0.2,
            optimizable=True,
            description="Biên độ nến phá vỡ tối thiểu theo bội số ATR (0.0 để tắt)",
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
            default=1.0,
            min_value=0.0,
            max_value=10.0,
            step=0.2,
            optimizable=True,
            description="Tỷ lệ đột biến khối lượng tối thiểu so với SMA (0.0 để tắt)",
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
            description="Hệ số nhân ATR làm Take Profit (0.0 để gồng đến khi Failed Breakout)",
        ),
    )

    def __init__(
        self,
        lookback_period: int = 20,
        atr_period: int = 14,
        buffer_atr_mult: float = 0.25,
        min_candle_atr: float = 1.1,
        volume_period: int = 20,
        min_volume_ratio: float = 1.0,
        atr_sl_multiplier: float = 2.0,
        atr_tp_multiplier: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lookback_period=lookback_period,
            atr_period=atr_period,
            buffer_atr_mult=buffer_atr_mult,
            min_candle_atr=min_candle_atr,
            volume_period=volume_period,
            min_volume_ratio=min_volume_ratio,
            atr_sl_multiplier=atr_sl_multiplier,
            atr_tp_multiplier=atr_tp_multiplier,
            **kwargs,
        )

    def _initial_state(self) -> dict[str, Any]:
        return {"last_bar_index": -999}

    @property
    def warmup_period(self) -> int:
        wp = max(int(self.lookback_period) + 1, int(self.atr_period))
        if float(self.min_volume_ratio) > 0.0:
            wp = max(wp, int(self.volume_period))
        return wp

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        closes = df["close"].astype(float)

        bands = breakout_range_bands(
            df,
            lookback_period=int(self.lookback_period),
            atr_period=int(self.atr_period),
            buffer_atr_mult=float(self.buffer_atr_mult),
            shift=1,
        )
        for col in ("box_high", "box_low", "box_mid", "atr", "upper_trigger", "lower_trigger", "candle_atr_ratio"):
            df[col] = bands[col]

        if float(self.min_volume_ratio) > 0.0:
            df["vol_ratio"] = volume_surge_ratio(df, period=int(self.volume_period))
            vol_ok = df["vol_ratio"].notna() & (df["vol_ratio"] >= float(self.min_volume_ratio))
        else:
            df["vol_ratio"] = 1.0
            vol_ok = pd.Series(True, index=df.index, dtype=bool)

        if float(self.min_candle_atr) > 0.0:
            candle_ok = df["candle_atr_ratio"].notna() & (
                df["candle_atr_ratio"] >= float(self.min_candle_atr)
            )
        else:
            candle_ok = pd.Series(True, index=df.index, dtype=bool)

        valid = df["upper_trigger"].notna() & df["lower_trigger"].notna() & df["atr"].notna()
        long_entry = valid & candle_ok & vol_ok & (closes > df["upper_trigger"])
        short_entry = valid & candle_ok & vol_ok & (closes < df["lower_trigger"])

        df["entry_signal"] = 0
        df.loc[long_entry, "entry_signal"] = 1
        df.loc[short_entry, "entry_signal"] = -1

        df["exit_long_signal"] = df["box_mid"].notna() & (closes <= df["box_mid"])
        df["exit_short_signal"] = df["box_mid"].notna() & (closes >= df["box_mid"])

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
        if math.isnan(atr_val) or not math.isfinite(atr_val) or atr_val <= 0.0:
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

    def _update_atr(self, bar: pd.Series, context: StrategyContext) -> float:
        b_idx = context.bar_index
        st = self.state
        if st.get("last_bar_index") == b_idx - 1 and not math.isnan(float(st.get("atr_val", float("nan")))):
            high_p = float(bar["high"])
            low_p = float(bar["low"])
            close_p = float(bar["close"])
            prev_c = float(st["prev_close"])
            tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            alpha = 1.0 / float(self.atr_period)
            atr_v = (1.0 - alpha) * float(st["atr_val"]) + alpha * tr_t
            st["atr_val"] = atr_v
            st["prev_close"] = close_p
            st["last_bar_index"] = b_idx
            return atr_v

        hist = context.history(b_idx + 1)
        tr_s = true_range(hist)
        atr_s = tr_s.ewm(alpha=1.0 / float(self.atr_period), adjust=False, min_periods=1).mean()
        atr_v = float(atr_s.iloc[-1])
        st["atr_val"] = atr_v
        st["prev_close"] = float(bar["close"])
        st["last_bar_index"] = b_idx
        return atr_v if b_idx + 1 >= int(self.atr_period) else float("nan")

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        if context.bar_index + 1 < self.warmup_period:
            return None

        atr_val = self._update_atr(bar, context)
        if math.isnan(atr_val) or not math.isfinite(atr_val):
            return None

        lb = int(self.lookback_period)
        vp = int(self.volume_period)
        win_len = max(lb + 1, vp if float(self.min_volume_ratio) > 0.0 else 1)
        win = context.history(win_len)
        if len(win) < lb + 1:
            return None

        prior_highs = win["high"].to_numpy(dtype=float)[-(lb + 1) : -1]
        prior_lows = win["low"].to_numpy(dtype=float)[-(lb + 1) : -1]
        box_high = float(prior_highs.max())
        box_low = float(prior_lows.min())
        box_mid = 0.5 * (box_high + box_low)

        close_p = float(bar["close"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        ts = pd.Timestamp(bar["time"])
        pos = context.position

        if pos.side == PositionSide.LONG:
            if close_p <= box_mid:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
            return None

        if pos.side == PositionSide.SHORT:
            if close_p >= box_mid:
                return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.EXIT_SHORT)
            return None

        # Candle range expansion filter
        if float(self.min_candle_atr) > 0.0:
            if atr_val <= 1e-12 or ((high_p - low_p) / atr_val) < float(self.min_candle_atr):
                return None

        # Volume surge filter
        if float(self.min_volume_ratio) > 0.0 and "volume" in win.columns:
            if len(win) < vp:
                return None
            vols = win["volume"].to_numpy(dtype=float)[-vp:]
            avg_vol = float(vols.mean())
            vol_ratio = (float(vols[-1]) / avg_vol) if avg_vol > 1e-12 else 1.0
            if vol_ratio < float(self.min_volume_ratio):
                return None

        buf = float(self.buffer_atr_mult)
        upper_trigger = box_high + buf * atr_val
        lower_trigger = box_low - buf * atr_val

        if close_p > upper_trigger:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=True)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.LONG, metadata=meta)

        if close_p < lower_trigger:
            meta = self._build_entry_metadata(close_p, atr_val, is_long=False)
            return Signal(time=ts, symbol=context.symbol, signal_type=SignalType.SHORT, metadata=meta)

        return None
