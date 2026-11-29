"""Causal multi-feature Market Regime Detector with anti-whipsaw hysteresis."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any

import numpy as np
import pandas as pd

from quant_backtester.strategies.indicators import adx, atr, true_range

from .models import (
    MarketRegime,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimeSnapshot,
)


def _short_trend(trend_label: str) -> str:
    if trend_label == MarketRegime.BULL_TREND.value:
        return "BULL"
    if trend_label == MarketRegime.BEAR_TREND.value:
        return "BEAR"
    if trend_label == MarketRegime.SIDEWAYS_RANGE.value:
        return "SIDEWAYS"
    return "UNKNOWN"


class BaseRegimeDetector(ABC):
    """Pluggable interface for causal market regime detectors."""

    @property
    @abstractmethod
    def warmup_period(self) -> int:
        """Minimum number of bars required before emitting non-UNKNOWN regimes."""

    @abstractmethod
    def detect_frame(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Classify every bar causally and return labeled regime DataFrame."""


class CausalRegimeDetector(BaseRegimeDetector):
    """Rule-based causal regime detector combining normalized trend_score, Wilder ADX, and rolling volatility.

    Applies a causal hysteresis filter (`min_confirm_bars`) so transient 1-2 bar noise
    never causes premature strategy switching.
    """

    def __init__(self, config: RegimeDetectorConfig | None = None) -> None:
        self.config = config if config is not None else RegimeDetectorConfig()

    @property
    def warmup_period(self) -> int:
        cfg = self.config
        wp = max(int(cfg.trend_window) + 1, int(cfg.vol_window) + 1)
        if cfg.use_adx_confirmation:
            wp = max(wp, int(cfg.adx_period) * 2)
        if cfg.vol_threshold_method != "FIXED":
            wp = max(wp, int(cfg.vol_window) + int(cfg.min_vol_history))
        return wp

    def _classify_point(
        self,
        *,
        trend_score: float,
        adx_val: float,
        rolling_vol: float,
        vol_thresh: float,
    ) -> tuple[str, str, str, float]:
        cfg = self.config

        # 1. Trend classification
        if math.isnan(trend_score) or not math.isfinite(trend_score):
            t_lbl = MarketRegime.UNKNOWN.value
            trend_conf = 0.0
        else:
            adx_ok = True
            if cfg.use_adx_confirmation:
                if math.isnan(adx_val) or not math.isfinite(adx_val):
                    adx_ok = False
                else:
                    adx_ok = adx_val >= float(cfg.adx_trend_threshold)

            if trend_score > float(cfg.trend_threshold) and adx_ok:
                t_lbl = MarketRegime.BULL_TREND.value
                trend_conf = min(1.0, abs(trend_score) / max(float(cfg.trend_threshold) * 2.0, 1e-6))
            elif trend_score < -float(cfg.trend_threshold) and adx_ok:
                t_lbl = MarketRegime.BEAR_TREND.value
                trend_conf = min(1.0, abs(trend_score) / max(float(cfg.trend_threshold) * 2.0, 1e-6))
            elif cfg.use_adx_confirmation and (math.isnan(adx_val) or not math.isfinite(adx_val)):
                t_lbl = MarketRegime.UNKNOWN.value
                trend_conf = 0.0
            else:
                t_lbl = MarketRegime.SIDEWAYS_RANGE.value
                trend_conf = max(
                    0.2,
                    1.0 - min(1.0, abs(trend_score) / max(float(cfg.trend_threshold), 1e-6)),
                )

        # 2. Volatility classification
        if (
            math.isnan(rolling_vol)
            or math.isnan(vol_thresh)
            or not (math.isfinite(rolling_vol) and math.isfinite(vol_thresh))
        ):
            v_lbl = "UNKNOWN"
        elif rolling_vol > vol_thresh:
            v_lbl = "HIGH_VOL"
        else:
            v_lbl = "LOW_VOL"

        # 3. Granularity mapping
        if cfg.granularity == RegimeGranularity.TREND_ONLY:
            raw_reg = t_lbl
        else:
            if t_lbl != MarketRegime.UNKNOWN.value and v_lbl != "UNKNOWN":
                raw_reg = f"{_short_trend(t_lbl)}_{v_lbl}"
            else:
                raw_reg = MarketRegime.UNKNOWN.value

        return t_lbl, v_lbl, raw_reg, float(max(0.0, min(1.0, trend_conf)))

    def detect_frame(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Vectorized causal regime classification with hysteresis state machine."""
        cols = [
            "time",
            "close",
            "trend_score",
            "adx",
            "rolling_vol",
            "vol_threshold",
            "atr_pct",
            "trend_regime",
            "vol_regime",
            "raw_regime",
            "stable_regime",
            "confidence",
        ]
        if market_data is None or market_data.empty:
            return pd.DataFrame(columns=cols)

        required = {"time", "high", "low", "close"}
        missing = required.difference(market_data.columns)
        if missing:
            raise ValueError(f"market_data thiếu cột bắt buộc để nhận diện regime: {sorted(missing)}")

        cfg = self.config
        df = market_data[["time", "high", "low", "close"]].copy().reset_index(drop=True)
        closes = df["close"].astype(float)
        if (closes <= 0.0).any() or not np.all(np.isfinite(closes.to_numpy())):
            raise ValueError("Cột 'close' phải chứa giá trị dương hữu hạn.")

        log_ret = np.log(closes / closes.shift(1))
        L = int(cfg.trend_window)
        V = int(cfg.vol_window)

        roll_sum = log_ret.rolling(window=L, min_periods=L).sum()
        roll_std = log_ret.rolling(window=L, min_periods=L).std(ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            trend_score_s = pd.Series(
                np.where(
                    roll_std.notna() & (roll_std > 1e-12),
                    roll_sum / (roll_std * math.sqrt(float(L))),
                    np.where(roll_sum.notna(), 0.0, np.nan),
                ),
                index=df.index,
                dtype=float,
            )

        rolling_vol_s = log_ret.rolling(window=V, min_periods=V).std(ddof=1)
        min_hist = max(1, int(cfg.min_vol_history))
        if cfg.vol_threshold_method == "FIXED":
            vol_thresh_s = pd.Series(float(cfg.fixed_vol_threshold), index=df.index, dtype=float)
        elif cfg.vol_threshold_method == "EXPANDING_MEDIAN":
            vol_thresh_s = rolling_vol_s.expanding(min_periods=min_hist).median()
        elif cfg.vol_threshold_method == "ROLLING_MEDIAN":
            vol_thresh_s = rolling_vol_s.rolling(
                window=int(cfg.vol_threshold_window), min_periods=min_hist
            ).median()
        else:
            vol_thresh_s = rolling_vol_s.rolling(
                window=int(cfg.vol_threshold_window), min_periods=min_hist
            ).quantile(float(cfg.vol_percentile))

        adx_s = adx(df, period=int(cfg.adx_period))["adx"]
        atr_s = atr(df, period=int(cfg.adx_period))
        atr_pct_s = atr_s / closes.abs().clip(lower=1e-12)

        ts_arr = trend_score_s.to_numpy(dtype=float)
        adx_arr = adx_s.to_numpy(dtype=float)
        rv_arr = rolling_vol_s.to_numpy(dtype=float)
        vt_arr = vol_thresh_s.to_numpy(dtype=float)

        trend_labels: list[str] = []
        vol_labels: list[str] = []
        raw_labels: list[str] = []
        stable_labels: list[str] = []
        confidences: list[float] = []

        stable_reg = MarketRegime.UNKNOWN.value
        pending_reg: str | None = None
        pending_cnt = 0
        min_conf = int(cfg.min_confirm_bars)

        for i in range(len(df)):
            t_lbl, v_lbl, raw_reg, conf = self._classify_point(
                trend_score=float(ts_arr[i]),
                adx_val=float(adx_arr[i]),
                rolling_vol=float(rv_arr[i]),
                vol_thresh=float(vt_arr[i]),
            )

            if raw_reg == MarketRegime.UNKNOWN.value:
                pass
            elif stable_reg == MarketRegime.UNKNOWN.value:
                stable_reg = raw_reg
                pending_reg = None
                pending_cnt = 0
            elif raw_reg == stable_reg:
                pending_reg = None
                pending_cnt = 0
            else:
                if raw_reg == pending_reg:
                    pending_cnt += 1
                else:
                    pending_reg = raw_reg
                    pending_cnt = 1
                if pending_cnt >= min_conf:
                    stable_reg = raw_reg
                    pending_reg = None
                    pending_cnt = 0

            trend_labels.append(t_lbl)
            vol_labels.append(v_lbl)
            raw_labels.append(raw_reg)
            stable_labels.append(stable_reg)
            confidences.append(conf)

        return pd.DataFrame(
            {
                "time": df["time"],
                "close": closes,
                "trend_score": trend_score_s,
                "adx": adx_s,
                "rolling_vol": rolling_vol_s,
                "vol_threshold": vol_thresh_s,
                "atr_pct": atr_pct_s,
                "trend_regime": trend_labels,
                "vol_regime": vol_labels,
                "raw_regime": raw_labels,
                "stable_regime": stable_labels,
                "confidence": confidences,
            }
        )

    def create_incremental_state(self) -> dict[str, Any]:
        """Initialize state container for fast O(1) per-bar causal regime stepping."""
        return {
            "last_bar_index": -999,
            "stable_regime": MarketRegime.UNKNOWN.value,
            "pending_regime": None,
            "pending_count": 0,
            "log_returns": [],
            "vol_history": [],
        }

    def step_incremental(
        self,
        bar: pd.Series,
        bar_index: int,
        history_getter,
        state: dict[str, Any],
    ) -> RegimeSnapshot:
        """Update regime state causally at `bar_index` with O(1) incremental Wilder ADX/ATR.

        If `state` is unseeded or non-contiguous, seeds once from the causal prefix
        `[0 .. bar_index]` so results match `detect_frame()` exactly.
        """
        cfg = self.config
        ts = pd.Timestamp(bar["time"])

        if state.get("last_bar_index") != bar_index - 1:
            # Seed from causal prefix [0 .. bar_index] once
            prefix = history_getter(bar_index + 1)
            labeled = self.detect_frame(prefix)
            row = labeled.iloc[-1]

            closes = prefix["close"].astype(float)
            log_rets = np.log(closes / closes.shift(1)).dropna().tolist()
            max_ret_keep = max(int(cfg.trend_window), int(cfg.vol_window)) + 5
            state["log_returns"] = log_rets[-max_ret_keep:]

            valid_vols = labeled["rolling_vol"].dropna().tolist()
            if cfg.vol_threshold_method == "EXPANDING_MEDIAN":
                state["vol_history"] = valid_vols
            else:
                state["vol_history"] = valid_vols[-int(cfg.vol_threshold_window) :]

            # Reconstruct exact hysteresis trailing state from raw_regime tail
            stable_reg = MarketRegime.UNKNOWN.value
            pend_reg: str | None = None
            pend_cnt = 0
            min_conf = int(cfg.min_confirm_bars)
            for rr in labeled["raw_regime"].tolist():
                if rr == MarketRegime.UNKNOWN.value:
                    continue
                if stable_reg == MarketRegime.UNKNOWN.value:
                    stable_reg = rr
                    pend_reg = None
                    pend_cnt = 0
                elif rr == stable_reg:
                    pend_reg = None
                    pend_cnt = 0
                else:
                    if rr == pend_reg:
                        pend_cnt += 1
                    else:
                        pend_reg = rr
                        pend_cnt = 1
                    if pend_cnt >= min_conf:
                        stable_reg = rr
                        pend_reg = None
                        pend_cnt = 0

            state["stable_regime"] = stable_reg
            state["pending_regime"] = pend_reg
            state["pending_count"] = pend_cnt

            # Seed Wilder ADX / ATR internal accumulators
            p = int(cfg.adx_period)
            alpha = 1.0 / float(p)
            high_s = prefix["high"].astype(float)
            low_s = prefix["low"].astype(float)
            up_m = high_s.diff()
            dn_m = -low_s.diff()
            pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0.0), up_m, 0.0), index=prefix.index, dtype=float)
            mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0.0), dn_m, 0.0), index=prefix.index, dtype=float)
            if len(prefix) > 0:
                pdm.iloc[0] = np.nan
                mdm.iloc[0] = np.nan
            tr_s = true_range(prefix)
            atr_full = tr_s.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            atr_valid = tr_s.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
            sm_p_full = pdm.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            sm_m_full = mdm.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
            sm_p_v = pdm.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
            sm_m_v = mdm.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
            with np.errstate(divide="ignore", invalid="ignore"):
                p_di = pd.Series(
                    np.where(atr_valid.notna() & (atr_valid > 1e-12), 100.0 * (sm_p_v / atr_valid), np.where(atr_valid.notna(), 0.0, np.nan)),
                    index=prefix.index,
                    dtype=float,
                )
                m_di = pd.Series(
                    np.where(atr_valid.notna() & (atr_valid > 1e-12), 100.0 * (sm_m_v / atr_valid), np.where(atr_valid.notna(), 0.0, np.nan)),
                    index=prefix.index,
                    dtype=float,
                )
                di_sum = p_di + m_di
                dx = pd.Series(
                    np.where(di_sum.notna() & (di_sum > 1e-12), 100.0 * ((p_di - m_di).abs() / di_sum), np.where(di_sum.notna(), 0.0, np.nan)),
                    index=prefix.index,
                    dtype=float,
                )
            adx_full = dx.ewm(alpha=alpha, adjust=False, min_periods=1).mean()

            state["adx_atr"] = float(atr_full.iloc[-1])
            state["sm_plus"] = float(sm_p_full.iloc[-1]) if pd.notna(sm_p_full.iloc[-1]) else 0.0
            state["sm_minus"] = float(sm_m_full.iloc[-1]) if pd.notna(sm_m_full.iloc[-1]) else 0.0
            state["adx_rma"] = float(adx_full.iloc[-1]) if pd.notna(adx_full.iloc[-1]) else float("nan")
            state["dx_count"] = int(dx.notna().sum())
            state["prev_high"] = float(bar["high"])
            state["prev_low"] = float(bar["low"])
            state["prev_close"] = float(bar["close"])
            state["last_bar_index"] = bar_index

            return RegimeSnapshot(
                bar_index=bar_index,
                time=ts,
                raw_regime=str(row["raw_regime"]),
                stable_regime=str(row["stable_regime"]),
                trend_regime=str(row["trend_regime"]),
                vol_regime=str(row["vol_regime"]),
                trend_score=float(row["trend_score"]) if pd.notna(row["trend_score"]) else None,
                adx=float(row["adx"]) if pd.notna(row["adx"]) else None,
                rolling_vol=float(row["rolling_vol"]) if pd.notna(row["rolling_vol"]) else None,
                vol_threshold=float(row["vol_threshold"]) if pd.notna(row["vol_threshold"]) else None,
                atr_pct=float(row["atr_pct"]) if pd.notna(row["atr_pct"]) else None,
                confidence=float(row["confidence"]),
            )

        # Fast O(1) incremental step
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        close_p = float(bar["close"])
        prev_h = float(state["prev_high"])
        prev_l = float(state["prev_low"])
        prev_c = float(state["prev_close"])

        lr = math.log(close_p / prev_c) if (close_p > 0.0 and prev_c > 0.0) else float("nan")
        rets: list[float] = state["log_returns"]
        rets.append(lr)
        max_ret_keep = max(int(cfg.trend_window), int(cfg.vol_window)) + 5
        if len(rets) > max_ret_keep:
            del rets[:-max_ret_keep]

        L = int(cfg.trend_window)
        V = int(cfg.vol_window)

        if len(rets) >= L:
            arr_l = np.asarray(rets[-L:], dtype=float)
            std_l = float(np.std(arr_l, ddof=1))
            sum_l = float(np.sum(arr_l))
            t_score = (sum_l / (std_l * math.sqrt(float(L)))) if std_l > 1e-12 else 0.0
        else:
            t_score = float("nan")

        if len(rets) >= V:
            arr_v = np.asarray(rets[-V:], dtype=float)
            rv = float(np.std(arr_v, ddof=1))
            vh: list[float] = state["vol_history"]
            vh.append(rv)
            if cfg.vol_threshold_method != "EXPANDING_MEDIAN" and len(vh) > int(cfg.vol_threshold_window):
                del vh[: -int(cfg.vol_threshold_window)]
        else:
            rv = float("nan")
            vh = state["vol_history"]

        min_hist = max(1, int(cfg.min_vol_history))
        if cfg.vol_threshold_method == "FIXED":
            vt = float(cfg.fixed_vol_threshold)
        elif len(vh) >= min_hist:
            if cfg.vol_threshold_method in ("EXPANDING_MEDIAN", "ROLLING_MEDIAN"):
                vt = float(np.median(vh))
            else:
                vt = float(np.quantile(vh, float(cfg.vol_percentile)))
        else:
            vt = float("nan")

        # Step Wilder ADX / ATR
        p = int(cfg.adx_period)
        alpha = 1.0 / float(p)
        tr_t = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
        up_m = high_p - prev_h
        dn_m = prev_l - low_p
        pdm = up_m if (up_m > dn_m and up_m > 0.0) else 0.0
        mdm = dn_m if (dn_m > up_m and dn_m > 0.0) else 0.0

        adx_atr = (1.0 - alpha) * float(state["adx_atr"]) + alpha * tr_t
        sm_p = (1.0 - alpha) * float(state["sm_plus"]) + alpha * pdm
        sm_m = (1.0 - alpha) * float(state["sm_minus"]) + alpha * mdm
        state["adx_atr"] = adx_atr
        state["sm_plus"] = sm_p
        state["sm_minus"] = sm_m

        adx_val = float("nan")
        if bar_index >= p:
            p_di = 100.0 * (sm_p / adx_atr) if adx_atr > 1e-12 else 0.0
            m_di = 100.0 * (sm_m / adx_atr) if adx_atr > 1e-12 else 0.0
            di_s = p_di + m_di
            dx_t = 100.0 * (abs(p_di - m_di) / di_s) if di_s > 1e-12 else 0.0
            prev_rma = float(state["adx_rma"])
            adx_rma = dx_t if math.isnan(prev_rma) else ((1.0 - alpha) * prev_rma + alpha * dx_t)
            dx_cnt = int(state["dx_count"]) + 1
            state["adx_rma"] = adx_rma
            state["dx_count"] = dx_cnt
            if dx_cnt >= p:
                adx_val = adx_rma

        atr_pct = (adx_atr / max(abs(close_p), 1e-12)) if bar_index + 1 >= p else float("nan")

        t_lbl, v_lbl, raw_reg, conf = self._classify_point(
            trend_score=t_score,
            adx_val=adx_val,
            rolling_vol=rv,
            vol_thresh=vt,
        )

        stable_reg = str(state["stable_regime"])
        pend_reg = state["pending_regime"]
        pend_cnt = int(state["pending_count"])
        min_conf = int(cfg.min_confirm_bars)

        if raw_reg == MarketRegime.UNKNOWN.value:
            pass
        elif stable_reg == MarketRegime.UNKNOWN.value:
            stable_reg = raw_reg
            pend_reg = None
            pend_cnt = 0
        elif raw_reg == stable_reg:
            pend_reg = None
            pend_cnt = 0
        else:
            if raw_reg == pend_reg:
                pend_cnt += 1
            else:
                pend_reg = raw_reg
                pend_cnt = 1
            if pend_cnt >= min_conf:
                stable_reg = raw_reg
                pend_reg = None
                pend_cnt = 0

        state["stable_regime"] = stable_reg
        state["pending_regime"] = pend_reg
        state["pending_count"] = pend_cnt
        state["prev_high"] = high_p
        state["prev_low"] = low_p
        state["prev_close"] = close_p
        state["last_bar_index"] = bar_index

        return RegimeSnapshot(
            bar_index=bar_index,
            time=ts,
            raw_regime=raw_reg,
            stable_regime=stable_reg,
            trend_regime=t_lbl,
            vol_regime=v_lbl,
            trend_score=None if math.isnan(t_score) else t_score,
            adx=None if math.isnan(adx_val) else adx_val,
            rolling_vol=None if math.isnan(rv) else rv,
            vol_threshold=None if math.isnan(vt) else vt,
            atr_pct=None if math.isnan(atr_pct) else atr_pct,
            confidence=conf,
        )
