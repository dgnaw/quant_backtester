"""Service adapter bridging Flask JSON payloads to quant_backtester core engines."""

from __future__ import annotations

import json
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure all 15 built-in strategies are imported and registered
import quant_backtester.strategies  # noqa: F401
from quant_backtester.analytics.drawdown import compute_drawdown_series
from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    FeeConfig,
    RiskConfig,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.engine import BacktestEngine, frame_to_signals
from quant_backtester.regime import (
    CausalRegimeDetector,
    RegimeAdaptiveStrategy,
    RegimeDetectorConfig,
    RegimeGranularity,
    RegimePolicyMap,
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    TransitionPolicy,
    WeeklyReportConfig,
    default_strategy_candidates,
    generate_weekly_regime_report,
    list_saved_weekly_reports,
    run_regime_adaptive_walk_forward,
    summarize_multi_week_reports,
)
from quant_backtester.results.serializer import sanitize_for_json
from quant_backtester.runtime.api import BacktestRequest, BacktestService
from quant_backtester.strategies.registry import StrategyRegistry
from quant_backtester.validation.lookahead import verify_no_lookahead
from quant_backtester.validation.walk_forward import WalkForwardMode
from quant_backtester.validation.warmup_guard import (
    compute_evaluation_metrics,
    extract_evaluation_window,
)

from .cloud_signal import format_telegram_signal_message, send_telegram_message
from .data_sources import DatasetStore
from .mt5_updater import run_mt5_update_bridge
from .news_service import XauNewsService
from ..live_bot.runner import AutoBotRunner

_STRATEGY_FAMILIES: dict[str, tuple[str, str]] = {
    "ema_trend": ("TREND", "EMA Crossover + ADX Trend Following"),
    "donchian_breakout": ("TREND", "Donchian Channel Trend Breakout"),
    "mean_reversion": ("RANGE", "Z-Score Mean Reversion"),
    "rsi_bollinger_range": ("RANGE", "RSI + Bollinger Band Range"),
    "sr_box_range": ("RANGE", "Support / Resistance Box Range"),
    "macd_momentum": ("MOMENTUM", "MACD Histogram + ROC Momentum"),
    "squeeze_momentum": ("MOMENTUM", "Bollinger/Keltner Volatility Squeeze Momentum"),
    "atr_volume_breakout": ("BREAKOUT", "ATR Expansion + Volume Surge Breakout"),
    "pending_stop_breakout": ("BREAKOUT", "Pending Stop-Order Structure Breakout"),
    "ema_rsi_pullback": ("PULLBACK", "EMA Trend + RSI Pullback Continuation"),
    "limit_ema_pullback": ("PULLBACK", "Limit-Order EMA Pullback"),
    "gap_fade": ("GAP", "Opening Gap Mean-Reversion Fade"),
    "gap_and_go": ("GAP", "Opening Gap Continuation (Gap & Go)"),
    "vwap_ema_scalper": ("SCALPING", "Rolling VWAP + EMA Micro-Scalper"),
    "wick_rejection_scalper": ("SCALPING", "Candle Wick Rejection Micro-Scalper"),
}


_STRATEGY_EXPLANATIONS: dict[str, str] = {
    "ema_trend": "Giao cắt EMA nhanh/chậm kết hợp ADX xác nhận sức mạnh xu hướng.",
    "donchian_breakout": "Giá phá vỡ đỉnh/đáy kênh Donchian 20 nến để đi theo sóng mới.",
    "mean_reversion": "Giá lệch quá xa đường trung bình (Z-Score / Bollinger) nên đánh hồi quy về trục giữa.",
    "rsi_bollinger_range": "Giá chạm biên Bollinger kết hợp RSI quá mua/quá bán khi thị trường đi ngang (ADX thấp).",
    "sr_box_range": "Giá phản ứng tại biên Hỗ trợ/Kháng cự của hộp tích lũy khi ADX yếu.",
    "macd_momentum": "MACD Histogram và tốc độ biến động (ROC) đồng thuận mở sóng xung lượng.",
    "squeeze_momentum": "Thị trường thoát pha nén biến động (Bollinger trong Keltner) bung sóng theo hướng xung lượng.",
    "atr_volume_breakout": "Nến phá vỡ đỉnh/đáy 16 nến có thân lớn (≥ 1×ATR) kèm khối lượng tăng xác nhận.",
    "pending_stop_breakout": "Đặt lệnh chờ Stop ngoài biên hộp cấu trúc 14 nến để đón pha phá vỡ thực sự.",
    "ema_rsi_pullback": "Thuận xu hướng EMA + ADX, chờ nhịp hồi ngắn hạn (RSI 3 nến cực trị) để vào giá tốt.",
    "limit_ema_pullback": "Thuận xu hướng EMA chính, đặt lệnh chờ Limit đón giá hồi về đúng đường EMA nhanh.",
    "gap_fade": "Đánh ngược chiều lấp khoảng trống giá mở cửa (Opening Gap) theo biên độ ATR.",
    "gap_and_go": "Đánh tiếp diễn theo hướng khoảng trống giá mở cửa khi xung lực mạnh.",
    "vwap_ema_scalper": "Lướt sóng ngắn dựa trên giao cắt EMA nhanh quanh trục Rolling VWAP.",
    "wick_rejection_scalper": "Bắt nến rút râu từ chối giá quanh trục VWAP, chốt nhanh trong vài nến.",
}


def _build_signal_analysis(
    df: pd.DataFrame,
    *,
    action: str,
    direction: str,
    regime: str,
    trend_regime: str,
    vol_regime: str,
    strategy_name: str,
    policy_entry: Any | None,
    trade_plan: dict[str, Any] | None,
    open_pos_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute causal indicators at the latest closed bar and build a structured reasoning table."""
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    opn = df["open"].astype(float)
    vol = df["volume"].astype(float) if "volume" in df.columns else pd.Series(np.zeros(len(df)))

    last_close = float(close.iloc[-1])
    last_open = float(opn.iloc[-1])
    last_high = float(high.iloc[-1])
    last_low = float(low.iloc[-1])

    ema12 = float(close.ewm(span=12, adjust=False).mean().iloc[-1])
    ema36 = float(close.ewm(span=36, adjust=False).mean().iloc[-1])
    ema_gap_pct = ((ema12 - ema36) / ema36 * 100.0) if ema36 > 0 else 0.0

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi14 = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr_series = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    atr14 = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else max(last_high - last_low, 1e-6)
    atr_pct = (atr14 / last_close * 100.0) if last_close > 0 else 0.0
    body_size = abs(last_close - last_open)
    body_atr = (body_size / atr14) if atr14 > 0 else 0.0

    # ADX(14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_series.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr_series.replace(0.0, np.nan))
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    adx_series = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    adx14 = float(adx_series.iloc[-1]) if pd.notna(adx_series.iloc[-1]) else 0.0

    # Bollinger(20, 2.0)
    bb_mid_s = close.rolling(20, min_periods=5).mean()
    bb_std_s = close.rolling(20, min_periods=5).std(ddof=0)
    bb_mid = float(bb_mid_s.iloc[-1]) if pd.notna(bb_mid_s.iloc[-1]) else last_close
    bb_std = float(bb_std_s.iloc[-1]) if pd.notna(bb_std_s.iloc[-1]) else 0.0
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_pos_pct = ((last_close - bb_lower) / (bb_upper - bb_lower) * 100.0) if (bb_upper > bb_lower) else 50.0

    # Volume ratio vs 20-bar average
    vol_avg = float(vol.rolling(20, min_periods=5).mean().iloc[-1]) if len(vol) >= 5 else 0.0
    last_vol = float(vol.iloc[-1]) if len(vol) else 0.0
    vol_ratio = (last_vol / vol_avg) if vol_avg > 0 else 1.0

    indicators = {
        "close": round(last_close, 4),
        "ema12": round(ema12, 4),
        "ema36": round(ema36, 4),
        "ema_gap_pct": round(ema_gap_pct, 3),
        "rsi14": round(rsi14, 2),
        "adx14": round(adx14, 2),
        "atr14": round(atr14, 4),
        "atr_pct": round(atr_pct, 3),
        "body_atr": round(body_atr, 2),
        "bb_upper": round(bb_upper, 4),
        "bb_mid": round(bb_mid, 4),
        "bb_lower": round(bb_lower, 4),
        "bb_pos_pct": round(bb_pos_pct, 1),
        "vol_ratio": round(vol_ratio, 2),
    }

    reasons: list[dict[str, Any]] = []

    # 1. Regime & Trend alignment
    ema_bias = "Tăng (EMA12 > EMA36)" if ema12 >= ema36 else "Giảm (EMA12 < EMA36)"
    adx_strength = "Mạnh" if adx14 >= 25 else ("Trung bình" if adx14 >= 18 else "Yếu / Đi ngang")
    trend_aligned = (direction == "LONG" and ema12 >= ema36) or (direction == "SHORT" and ema12 <= ema36)
    reasons.append(
        {
            "title": "Bối cảnh thị trường & Xu hướng",
            "value": f"{regime} · ADX {adx14:.1f}",
            "status": "PASS" if (direction == "FLAT" or trend_aligned) else "WARN",
            "detail": (
                f"Trạng thái: {trend_regime} / {vol_regime}. {ema_bias} (lệch {ema_gap_pct:+.2f}%), "
                f"sức mạnh xu hướng {adx_strength} (ADX={adx14:.1f})."
                + (
                    " Lệnh đi ngược EMA chính — cần bám sát SL."
                    if (direction in {"LONG", "SHORT"} and not trend_aligned)
                    else ""
                )
            ),
        }
    )

    # 2. Strategy Trigger explanation
    strat_desc = _STRATEGY_EXPLANATIONS.get(strategy_name, "Tín hiệu tổng hợp từ chiến lược đang kích hoạt.")
    if action == "CASH":
        reasons.append(
            {
                "title": "Cơ chế kích hoạt",
                "value": "CỔNG CASH (KHÓA)",
                "status": "WARN",
                "detail": f"Chế độ {regime} không có chiến lược đạt chuẩn lãi ròng khi huấn luyện → hệ thống khóa giao dịch để bảo vệ vốn.",
            }
        )
    else:
        reasons.append(
            {
                "title": "Logic chiến lược kích hoạt",
                "value": strategy_name,
                "status": "PASS" if action in {"BUY", "SELL"} else "INFO",
                "detail": strat_desc,
            }
        )

    # 3. Historical reliability from PolicyMap (if applicable)
    if policy_entry is not None and not getattr(policy_entry, "is_cash", True):
        pf_is = float(getattr(policy_entry, "train_profit_factor", 0.0) or 0.0)
        ret_is = float(getattr(policy_entry, "train_return_pct", 0.0) or 0.0)
        tr_is = int(getattr(policy_entry, "train_trades", 0) or 0)
        reasons.append(
            {
                "title": "Độ tin cậy lúc Train (PolicyMap)",
                "value": f"PF {pf_is:.2f} · {tr_is} lệnh",
                "status": "PASS" if (pf_is >= 1.3 and tr_is >= 10) else ("WARN" if tr_is < 8 else "INFO"),
                "detail": f"Trong giai đoạn học ở chế độ {regime}, chiến lược đạt Return {ret_is:+.2f}%, Profit Factor {pf_is:.2f} trên {tr_is} lệnh ({getattr(policy_entry, 'reason', '')}).",
            }
        )

    # 4. Momentum, Volatility & Volume confirmation
    rsi_zone = "Quá mua (>70)" if rsi14 >= 70 else ("Quá bán (<30)" if rsi14 <= 30 else "Trung tính")
    vol_note = "Khối lượng bùng nổ" if vol_ratio >= 1.3 else ("Khối lượng trung bình" if vol_ratio >= 0.8 else "Khối lượng thấp")
    reasons.append(
        {
            "title": "Động lượng, Biên độ & Khối lượng",
            "value": f"RSI {rsi14:.1f} · Vol {vol_ratio:.2f}×",
            "status": "PASS" if vol_ratio >= 1.0 else "INFO",
            "detail": (
                f"RSI(14) = {rsi14:.1f} ({rsi_zone}), vị trí trong Bollinger = {bb_pos_pct:.0f}%. "
                f"ATR(14) = {atr14:.2f} ({atr_pct:.2f}%), thân nến = {body_atr:.2f}×ATR, {vol_note} ({vol_ratio:.2f}× TB 20 nến)."
            ),
        }
    )

    # 5. Risk & SL/TP safety check vs ATR
    if trade_plan is not None and trade_plan.get("sl_distance") is not None and atr14 > 0:
        sl_in_atr = float(trade_plan["sl_distance"]) / atr14
        rr = trade_plan.get("rr_ratio")
        sl_ok = sl_in_atr >= 1.0
        reasons.append(
            {
                "title": "Đánh giá an toàn SL / TP theo ATR",
                "value": f"SL = {sl_in_atr:.2f}×ATR" + (f" · R:R 1:{rr:.1f}" if rr else ""),
                "status": "PASS" if sl_ok else "WARN",
                "detail": (
                    f"Khoảng cách SL ({trade_plan['sl_distance']:.2f}) bằng {sl_in_atr:.2f} lần ATR(14) hiện tại ({atr14:.2f}). "
                    + (
                        "Độ rộng SL hợp lý, đủ tránh nhiễu râu nến bình thường."
                        if sl_ok
                        else "Cảnh báo: SL nhỏ hơn 1×ATR — khá sát râu nến hiện tại, dễ bị quét SL nếu giá giật."
                    )
                ),
            }
        )

    # Final concise conclusion
    if action == "BUY":
        conclusion = (
            f"KẾT LUẬN MUA (LONG): {strategy_name} xác nhận điểm vào mua trong pha {regime} "
            f"(Close {last_close:.2f}, ADX {adx14:.1f}, RSI {rsi14:.1f}, Vol {vol_ratio:.2f}×). "
            + ("Xu hướng EMA đồng thuận." if trend_aligned else "Lưu ý lệnh đánh hồi/ngược EMA, tuân thủ chặt SL.")
        )
    elif action == "SELL":
        conclusion = (
            f"KẾT LUẬN BÁN (SHORT): {strategy_name} xác nhận điểm vào bán trong pha {regime} "
            f"(Close {last_close:.2f}, ADX {adx14:.1f}, RSI {rsi14:.1f}, Vol {vol_ratio:.2f}×). "
            + ("Xu hướng EMA đồng thuận." if trend_aligned else "Lưu ý lệnh đánh hồi/ngược EMA, cộng dư nhẹ spread khi đặt SL.")
        )
    elif action in {"HOLD_LONG", "HOLD_SHORT"} and open_pos_info:
        side_vn = "MUA (LONG)" if action == "HOLD_LONG" else "BÁN (SHORT)"
        conclusion = (
            f"ĐANG GIỮ LỆNH {side_vn}: Vị thế mở tại {open_pos_info['entry_price']:.2f} "
            f"(tạm tính {open_pos_info['unrealized_pnl_pct']:+.2f}%). Chiến lược {strategy_name} chưa phát tín hiệu thoát — tiếp tục giữ theo SL/TP."
        )
    elif action == "EXIT":
        conclusion = f"KẾT LUẬN THOÁT LỆNH: {strategy_name} vừa phát tín hiệu đóng vị thế tại {last_close:.2f} — nên chốt lệnh đang giữ."
    elif action == "CASH":
        conclusion = f"KẾT LUẬN ĐỨNG NGOÀI: Thị trường đang ở {regime} (bị khóa bởi cổng CASH). Giữ nguyên tiền mặt, chờ đổi chế độ."
    else:
        conclusion = f"CHỜ XÁC NHẬN: {strategy_name} đang theo dõi chế độ {regime} (Close {last_close:.2f}, RSI {rsi14:.1f}, ADX {adx14:.1f}) nhưng chưa hội tụ đủ điều kiện vào lệnh."

    return {
        "indicators": indicators,
        "reasons": reasons,
        "conclusion": conclusion,
    }


def _ts_to_unix(val: Any) -> int:
    return int(pd.Timestamp(val).timestamp())


def _build_engine_config(raw: dict[str, Any] | None) -> EngineConfig:
    cfg = raw or {}
    sl_val = float(cfg["stop_loss_pct"]) if cfg.get("stop_loss_pct") not in (None, "") else 0.05
    tp_val = float(cfg["take_profit_pct"]) if cfg.get("take_profit_pct") not in (None, "") else 0.12
    use_atr = bool(cfg.get("use_atr_sl_tp", False))
    atr_period = int(cfg["atr_period"]) if cfg.get("atr_period") not in (None, "") else 14
    atr_sl_mult = float(cfg["atr_sl_multiplier"]) if cfg.get("atr_sl_multiplier") not in (None, "") else 1.5
    atr_tp_mult = float(cfg["atr_tp_multiplier"]) if cfg.get("atr_tp_multiplier") not in (None, "") else 3.0
    min_sl = float(cfg["min_sl_pct"]) if cfg.get("min_sl_pct") not in (None, "") else 0.0025
    max_sl = float(cfg["max_sl_pct"]) if cfg.get("max_sl_pct") not in (None, "") else 0.012
    raw_mhb = cfg.get("max_holding_bars")
    if raw_mhb in (None, ""):
        max_holding_bars: int | None = None
    else:
        mhb_int = int(raw_mhb)
        max_holding_bars = mhb_int if mhb_int > 0 else None

    return EngineConfig(
        account=AccountConfig(
            initial_balance=float(cfg.get("initial_balance", 10000.0)),
            leverage=float(cfg.get("leverage", 100.0)),
        ),
        risk=RiskConfig(
            stop_loss_pct=max(0.0, sl_val),
            take_profit_pct=max(0.0, tp_val),
            use_atr_sl_tp=use_atr,
            atr_period=max(1, atr_period),
            atr_sl_multiplier=max(0.1, atr_sl_mult),
            atr_tp_multiplier=max(0.1, atr_tp_mult),
            min_sl_pct=max(0.0001, min_sl),
            max_sl_pct=max(min_sl, max_sl),
            max_holding_bars=max_holding_bars,
        ),
        fee=FeeConfig(
            fee_rate_per_side=max(0.0, float(cfg.get("fee_rate", 0.0005))),
        ),
        slippage=SlippageConfig(
            slippage_rate=max(0.0, float(cfg.get("slippage_rate", 0.0002))),
        ),
        spread=SpreadConfig(
            spread_price=max(0.0, float(cfg.get("spread_pips", 0.0))),
        ),
        force_close_at_end=bool(cfg.get("force_close_at_end", True)),
    )


def _serialize_ohlcv(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        records.append(
            {
                "time": _ts_to_unix(row.time),
                "iso_time": pd.Timestamp(row.time).isoformat(),
                "open": round(float(row.open), 6),
                "high": round(float(row.high), 6),
                "low": round(float(row.low), 6),
                "close": round(float(row.close), 6),
                "volume": round(float(row.volume), 4),
            }
        )
    return records


def _serialize_equity_and_dd(equity_df: pd.DataFrame, initial_balance: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if equity_df is None or equity_df.empty:
        return [], []
    dd_df = compute_drawdown_series(equity_df, initial_balance=initial_balance)
    eq_series: list[dict[str, Any]] = []
    dd_series: list[dict[str, Any]] = []
    dd_vals = dd_df["drawdown_pct"].to_numpy(dtype=float) if "drawdown_pct" in dd_df.columns else np.zeros(len(equity_df))
    for i, row in enumerate(equity_df.itertuples(index=False)):
        t_unix = _ts_to_unix(row.time)
        eq_series.append({"time": t_unix, "value": round(float(row.equity), 4)})
        dd_val = float(dd_vals[i]) if i < len(dd_vals) and np.isfinite(dd_vals[i]) else 0.0
        dd_series.append({"time": t_unix, "value": round(-abs(dd_val), 4)})
    return eq_series, dd_series


def _serialize_trades_and_markers(trades_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if trades_df is None or trades_df.empty:
        return [], []
    trades: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    for idx, row in enumerate(trades_df.to_dict(orient="records"), start=1):
        side = str(row.get("direction") or row.get("side") or "LONG").upper()
        entry_t = row.get("entry_time")
        exit_t = row.get("exit_time")
        pnl = float(row.get("net_pnl", row.get("pnl", 0.0)) or 0.0)
        entry_px = float(row.get("entry_price", 0.0) or 0.0)
        exit_px = float(row.get("exit_price", 0.0) or 0.0)

        item = {
            "trade_no": idx,
            "side": side,
            "entry_time": pd.Timestamp(entry_t).isoformat() if pd.notna(entry_t) else None,
            "exit_time": pd.Timestamp(exit_t).isoformat() if pd.notna(exit_t) else None,
            "entry_price": round(entry_px, 6),
            "exit_price": round(exit_px, 6),
            "quantity": round(float(row.get("quantity", row.get("size", 0.0)) or 0.0), 6),
            "net_pnl": round(pnl, 4),
            "return_pct": round(float(row.get("return_pct", 0.0) or 0.0), 4),
            "exit_reason": str(row.get("exit_reason", row.get("reason", "")) or ""),
        }
        trades.append(item)

        if pd.notna(entry_t):
            is_long = side == "LONG"
            markers.append(
                {
                    "time": _ts_to_unix(entry_t),
                    "position": "belowBar" if is_long else "aboveBar",
                    "color": "#22C55E" if is_long else "#EF4444",
                    "shape": "arrowUp" if is_long else "arrowDown",
                    "text": f"{'L' if is_long else 'S'} #{idx}",
                }
            )
        if pd.notna(exit_t):
            markers.append(
                {
                    "time": _ts_to_unix(exit_t),
                    "position": "aboveBar" if side == "LONG" else "belowBar",
                    "color": "#38BDF8" if pnl >= 0 else "#F59E0B",
                    "shape": "circle",
                    "text": f"X #{idx} ({pnl:+.1f})",
                }
            )

    markers.sort(key=lambda m: m["time"])
    return trades, markers


class QuantWebAdapter:
    """Web service facade with file-backed JSON run history cache."""

    def __init__(
        self,
        dataset_store: DatasetStore | None = None,
        max_history: int = 50,
        history_dir: Path | str | None = None,
        policies_dir: Path | str | None = None,
        news_dir: Path | str | None = None,
        weekly_dir: Path | str | None = None,
        bot_dir: Path | str | None = None,
    ) -> None:
        self.datasets = dataset_store or DatasetStore()
        self._service = BacktestService()
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._history_by_id: dict[str, dict[str, Any]] = {}
        self._history_dir: Path = (
            Path(history_dir)
            if history_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "history"
        )
        self._policies_dir: Path = (
            Path(policies_dir)
            if policies_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "policies"
        )
        self._weekly_dir: Path = (
            Path(weekly_dir)
            if weekly_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "weekly"
        )
        self._bot_dir: Path = (
            Path(bot_dir)
            if bot_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "bot"
        )
        self.news = XauNewsService(news_dir=news_dir)
        self.bot = AutoBotRunner(self, bot_dir=self._bot_dir)
        self._load_persisted_history()

    def _load_persisted_history(self) -> None:
        if not self._history_dir.exists():
            return
        loaded: list[dict[str, Any]] = []
        for jf in self._history_dir.glob("RUN-*.json"):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("run_id"):
                    loaded.append(data)
            except Exception:
                continue
        loaded.sort(key=lambda x: str(x.get("created_at", "")))
        max_len = self._history.maxlen or 50
        for item in loaded[-max_len:]:
            self._history.append(item)
            self._history_by_id[str(item["run_id"])] = item

    def _record_history(self, run_type: str, title: str, summary: dict[str, Any], payload: dict[str, Any]) -> str:
        run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"
        entry = {
            "run_id": run_id,
            "run_type": run_type,
            "title": title,
            "created_at": pd.Timestamp.now("UTC").isoformat(),
            "summary": sanitize_for_json(summary),
            "payload": sanitize_for_json(payload),
        }
        if len(self._history) == self._history.maxlen and self._history:
            oldest = self._history[0]["run_id"]
            self._history_by_id.pop(oldest, None)
            try:
                (self._history_dir / f"{oldest}.json").unlink(missing_ok=True)
            except Exception:
                pass
        self._history.append(entry)
        self._history_by_id[run_id] = entry
        try:
            self._history_dir.mkdir(parents=True, exist_ok=True)
            (self._history_dir / f"{run_id}.json").write_text(
                json.dumps(entry, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
        return run_id

    def list_history(self) -> list[dict[str, Any]]:
        return [
            {
                "run_id": item["run_id"],
                "run_type": item["run_type"],
                "title": item["title"],
                "created_at": item["created_at"],
                "summary": item["summary"],
            }
            for item in reversed(self._history)
        ]

    def get_history_item(self, run_id: str) -> dict[str, Any]:
        if run_id not in self._history_by_id:
            raise KeyError(f"Không tìm thấy lần chạy '{run_id}'.")
        return self._history_by_id[run_id]

    def delete_history_item(self, run_id: str) -> bool:
        safe_id = Path(str(run_id)).name
        if safe_id not in self._history_by_id:
            j_path = self._history_dir / f"{safe_id}.json"
            if not j_path.exists():
                raise KeyError(f"Không tìm thấy lần chạy '{run_id}'.")
            j_path.unlink(missing_ok=True)
            return True
        self._history_by_id.pop(safe_id, None)
        max_len = self._history.maxlen or 50
        self._history = deque((item for item in self._history if item.get("run_id") != safe_id), maxlen=max_len)
        try:
            (self._history_dir / f"{safe_id}.json").unlink(missing_ok=True)
        except Exception:
            pass
        return True

    def clear_history(self) -> int:
        count = len(self._history_by_id)
        self._history.clear()
        self._history_by_id.clear()
        file_deleted = 0
        if self._history_dir.exists():
            for jf in self._history_dir.glob("RUN-*.json"):
                try:
                    jf.unlink(missing_ok=True)
                    file_deleted += 1
                except Exception:
                    pass
        return max(count, file_deleted)

    def list_strategies_metadata(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name in StrategyRegistry.list_strategies():
            cls = StrategyRegistry.get_class(name)
            family, subtitle = _STRATEGY_FAMILIES.get(name, ("CUSTOM", cls.__name__))
            params_meta: list[dict[str, Any]] = []
            for p in getattr(cls, "parameters", ()):
                params_meta.append(
                    {
                        "name": p.name,
                        "type": p.param_type.__name__,
                        "default": p.default,
                        "min": p.min_value,
                        "max": p.max_value,
                        "choices": list(p.choices) if p.choices is not None else None,
                        "step": p.step,
                        "required": p.required,
                        "description": p.description,
                    }
                )
            try:
                inst = StrategyRegistry.get(name)
                warmup = int(inst.warmup_period)
            except Exception:
                warmup = 0
            out.append(
                {
                    "name": name,
                    "class_name": cls.__name__,
                    "family": family,
                    "subtitle": subtitle,
                    "mode": str(getattr(cls, "mode", "VECTORIZED").value),
                    "version": str(getattr(cls, "version", "1.0.0")),
                    "warmup_period": warmup,
                    "parameters": params_meta,
                }
            )
        return out

    def run_single_backtest(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        strategy_name = str(payload.get("strategy_name", "ema_trend"))
        raw_params = dict(payload.get("strategy_params") or {})
        run_lookahead = bool(payload.get("run_lookahead_audit", True))
        max_bars = payload.get("max_bars")

        df = self.datasets.load(dataset_id, max_bars=max_bars)
        cfg = _build_engine_config(payload.get("engine_config"))

        # Coerce parameter types using ParameterSchema if defined
        cls = StrategyRegistry.get_class(strategy_name)
        coerced_params = cls.validate_parameters(raw_params, coerce=True) if getattr(cls, "parameters", ()) else raw_params

        req = BacktestRequest(
            market_data=df,
            strategy=strategy_name,
            strategy_params=coerced_params,
            config=cfg,
        )
        resp = self._service.run(req, raise_on_error=True)
        res = resp.result
        assert res is not None

        candles = _serialize_ohlcv(df)
        eq_series, dd_series = _serialize_equity_and_dd(res.equity, cfg.account.initial_balance)
        trades, markers = _serialize_trades_and_markers(res.trades)

        lookahead_summary: dict[str, Any] = {"status": "NOT_RUN", "passed": None, "messages": []}
        if run_lookahead:
            strat_fresh = StrategyRegistry.get(strategy_name, **coerced_params)
            la = verify_no_lookahead(df, strat_fresh, cfg)
            lookahead_summary = {
                "status": la.status.value,
                "passed": la.status.value != "FAIL",
                "messages": list(la.messages[:5]),
            }

        metrics = sanitize_for_json(res.metrics or {})
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output = {
            "dataset_id": dataset_id,
            "strategy_name": strategy_name,
            "strategy_params": sanitize_for_json(coerced_params),
            "bars": len(df),
            "duration_ms": duration_ms,
            "metrics": metrics,
            "lookahead_audit": lookahead_summary,
            "candles": candles,
            "equity_series": eq_series,
            "drawdown_series": dd_series,
            "markers": markers,
            "trades": trades,
        }
        run_id = self._record_history(
            run_type="SINGLE_BACKTEST",
            title=f"{strategy_name} @ {dataset_id}",
            summary={
                "total_return_pct": metrics.get("total_return_pct", 0.0),
                "sharpe_annual": metrics.get("sharpe_annual", 0.0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0.0),
                "total_trades": metrics.get("total_trades", len(trades)),
                "lookahead_status": lookahead_summary["status"],
            },
            payload={k: v for k, v in output.items() if k != "candles"},
        )
        output["run_id"] = run_id
        return sanitize_for_json(output)

    def run_regime_detect(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        max_bars = payload.get("max_bars")
        df = self.datasets.load(dataset_id, max_bars=max_bars)

        det_raw = payload.get("detector_config") or {}
        det_cfg = RegimeDetectorConfig(
            trend_window=int(det_raw.get("trend_window", 20)),
            vol_window=int(det_raw.get("vol_window", 20)),
            adx_period=int(det_raw.get("adx_period", 14)),
            min_confirm_bars=int(det_raw.get("min_confirm_bars", 3)),
            granularity=RegimeGranularity(str(det_raw.get("granularity", "COMBINED")).upper()),
        )
        detector = CausalRegimeDetector(det_cfg)
        rdf = detector.detect_frame(df)

        counts = rdf["stable_regime"].value_counts().to_dict()
        regime_series = [
            {
                "time": _ts_to_unix(row.time),
                "stable_regime": str(row.stable_regime),
                "raw_regime": str(row.raw_regime),
                "trend_regime": str(row.trend_regime),
                "vol_regime": str(row.vol_regime),
                "trend_score": round(float(row.trend_score), 4) if pd.notna(row.trend_score) else 0.0,
                "adx": round(float(row.adx), 2) if pd.notna(row.adx) else 0.0,
            }
            for row in rdf.itertuples(index=False)
        ]
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "bars": len(df),
                "regime_counts": counts,
                "regime_series": regime_series,
                "candles": _serialize_ohlcv(df),
            }
        )

    def run_regime_train_and_backtest(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        max_bars = payload.get("max_bars")
        train_ratio = float(payload.get("train_ratio", 0.6))
        train_ratio = min(0.85, max(0.35, train_ratio))
        preset = str(payload.get("preset", "core_7"))
        transition_policy = TransitionPolicy(str(payload.get("transition_policy", "HOLD_UNTIL_EXIT")).upper())

        df = self.datasets.load(dataset_id, max_bars=max_bars)
        cfg = _build_engine_config(payload.get("engine_config"))

        det_raw = payload.get("detector_config") or {}
        det_cfg = RegimeDetectorConfig(
            trend_window=int(det_raw.get("trend_window", 20)),
            vol_window=int(det_raw.get("vol_window", 20)),
            adx_period=int(det_raw.get("adx_period", 14)),
            min_confirm_bars=int(det_raw.get("min_confirm_bars", 3)),
            granularity=RegimeGranularity(str(det_raw.get("granularity", "COMBINED")).upper()),
        )
        trn_raw = payload.get("trainer_config") or {}
        trn_cfg = RegimeTrainerConfig(
            objective=str(trn_raw.get("objective", "COMPOSITE")).upper(),
            min_trades_per_regime=int(trn_raw.get("min_trades_per_regime", 2)),
            min_score_to_trade=float(trn_raw.get("min_score_to_trade", 0.0)),
            allow_cash_regime=bool(trn_raw.get("allow_cash_regime", True)),
        )

        split_idx = int(len(df) * train_ratio)
        train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
        candidates = default_strategy_candidates(preset)

        trainer = RegimeStrategyTrainer(detector_config=det_cfg, trainer_config=trn_cfg)
        policy_map = trainer.fit(train_df, candidates, cfg)

        enable_meta_labeling = bool(payload.get("enable_meta_labeling", False))
        raw_meta_prob = payload.get("meta_min_prob", 0.50)
        meta_min_prob = float(raw_meta_prob) if raw_meta_prob not in (None, "") else 0.50
        meta_min_prob = min(0.85, max(0.30, meta_min_prob))

        meta_strat = RegimeAdaptiveStrategy(
            policy_map=policy_map,
            transition_policy=transition_policy,
            record_decision_log=True,
        )
        run_strategy: Any = meta_strat
        meta_labeling_info: dict[str, Any] = {"enabled": False}

        if enable_meta_labeling:
            from ..ml.meta_labeling import (
                MetaFilteredStrategy,
                MetaLabelConfig,
                train_meta_label_model,
            )

            train_primary = RegimeAdaptiveStrategy(
                policy_map=policy_map,
                transition_policy=transition_policy,
                record_decision_log=False,
            )
            meta_cfg = MetaLabelConfig(
                min_prob=meta_min_prob,
                l2_reg=2.0,
                min_samples=15,
                sl_pct=cfg.risk.stop_loss_pct,
                tp_pct=cfg.risk.take_profit_pct,
                use_atr_barriers=cfg.risk.use_atr_sl_tp,
                atr_period=cfg.risk.atr_period,
                atr_sl_mult=cfg.risk.atr_sl_multiplier,
                atr_tp_mult=cfg.risk.atr_tp_multiplier,
                min_sl_pct=cfg.risk.min_sl_pct,
                max_sl_pct=cfg.risk.max_sl_pct,
                max_holding_bars=cfg.risk.max_holding_bars or 24,
            )
            ml_model, diag = train_meta_label_model(train_df, train_primary, config=meta_cfg)
            policy_map.metadata["meta_model"] = ml_model.to_dict()
            policy_map.metadata["meta_min_prob"] = meta_min_prob
            wrapped_strat = MetaFilteredStrategy(meta_strat, model=ml_model, min_prob=meta_min_prob)
            run_strategy = wrapped_strat

        oos_res = BacktestEngine(cfg).run(df, run_strategy, trade_start=split_idx)

        if enable_meta_labeling:
            meta_labeling_info = {
                "enabled": True,
                "min_prob": meta_min_prob,
                "diagnostics": diag,
                "blocked_oos_signals": len(wrapped_strat.last_filtered_events),
            }

        rdf = CausalRegimeDetector(det_cfg).detect_frame(df)
        regime_series = [
            {
                "time": _ts_to_unix(row.time),
                "stable_regime": str(row.stable_regime),
                "trend_regime": str(row.trend_regime),
                "vol_regime": str(row.vol_regime),
            }
            for row in rdf.itertuples(index=False)
        ]

        # Build score heatmap matrix from policy_map.training_table
        scores_by_regime: dict[str, dict[str, float]] = {}
        if policy_map.training_table is not None and not policy_map.training_table.empty:
            tt = policy_map.training_table
            if {"regime", "candidate_id", "score"}.issubset(tt.columns):
                for row in tt.itertuples(index=False):
                    reg_key = str(row.regime)
                    cid_key = str(row.candidate_id)
                    sc_val = float(row.score) if pd.notna(row.score) else 0.0
                    scores_by_regime.setdefault(reg_key, {})[cid_key] = round(sc_val, 4)

        score_rows: list[dict[str, Any]] = []
        for reg, entry in sorted(policy_map.policy_by_regime.items()):
            cand_scores = scores_by_regime.get(str(reg), {})
            score_rows.append(
                {
                    "regime": reg,
                    "selected_candidate_id": entry.selected_candidate_id or "CASH",
                    "strategy_name": entry.strategy_name or "CASH",
                    "score": round(float(entry.score), 4),
                    "reason": entry.reason,
                    "candidate_scores": cand_scores,
                }
            )

        oos_win = extract_evaluation_window(oos_res, start_index=split_idx)
        oos_metrics_raw, _ = compute_evaluation_metrics(oos_res, window=oos_win, config=cfg)
        eq_series, dd_series = _serialize_equity_and_dd(oos_win.evaluation_equity_df, oos_win.anchor_equity)
        trades, markers = _serialize_trades_and_markers(oos_win.evaluation_trades_df)
        metrics = sanitize_for_json(oos_metrics_raw or {})
        decision_log = meta_strat.decision_log[-250:]
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output = {
            "dataset_id": dataset_id,
            "preset": preset,
            "transition_policy": transition_policy.value,
            "train_bars": split_idx,
            "oos_bars": len(df) - split_idx,
            "split_time": _ts_to_unix(df["time"].iloc[split_idx]),
            "duration_ms": duration_ms,
            "policy_map": policy_map.to_dict(),
            "policy_summary": score_rows,
            "candidate_ids": [c.candidate_id for c in candidates],
            "meta_labeling": meta_labeling_info,
            "oos_metrics": metrics,
            "candles": _serialize_ohlcv(df),
            "regime_series": regime_series,
            "equity_series": eq_series,
            "drawdown_series": dd_series,
            "markers": markers,
            "trades": trades,
            "decision_log": sanitize_for_json(decision_log),
        }
        run_id = self._record_history(
            run_type="REGIME_BOT",
            title=f"Regime Bot ({preset} / {transition_policy.value}) @ {dataset_id}",
            summary={
                "total_return_pct": metrics.get("total_return_pct", 0.0),
                "sharpe_annual": metrics.get("sharpe_annual", 0.0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0.0),
                "total_trades": metrics.get("total_trades", len(trades)),
                "regimes_mapped": len(policy_map.policy_by_regime),
            },
            payload={k: v for k, v in output.items() if k not in ("candles", "regime_series")},
        )
        output["run_id"] = run_id
        return sanitize_for_json(output)

    def run_walk_forward_validation(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id", "synthetic_multi_regime_360"))
        max_bars = payload.get("max_bars")
        preset = str(payload.get("preset", "core_7"))
        mode = WalkForwardMode(str(payload.get("mode", "ROLLING")).upper())
        folds = int(payload.get("folds", 3))
        train_bars = int(payload["train_bars"]) if payload.get("train_bars") else None
        test_bars = int(payload["test_bars"]) if payload.get("test_bars") else None
        transition_policy = TransitionPolicy(str(payload.get("transition_policy", "HOLD_UNTIL_EXIT")).upper())

        df = self.datasets.load(dataset_id, max_bars=max_bars)
        cfg = _build_engine_config(payload.get("engine_config"))

        det_raw = payload.get("detector_config") or {}
        det_cfg = RegimeDetectorConfig(
            trend_window=int(det_raw.get("trend_window", 16)),
            vol_window=int(det_raw.get("vol_window", 16)),
            adx_period=int(det_raw.get("adx_period", 10)),
            min_confirm_bars=int(det_raw.get("min_confirm_bars", 2)),
            granularity=RegimeGranularity(str(det_raw.get("granularity", "TREND_ONLY")).upper()),
        )
        trn_raw = payload.get("trainer_config") or {}
        trn_cfg = RegimeTrainerConfig(
            objective=str(trn_raw.get("objective", "COMPOSITE")).upper(),
            min_trades_per_regime=int(trn_raw.get("min_trades_per_regime", 1)),
            min_score_to_trade=float(trn_raw.get("min_score_to_trade", 0.0)),
            allow_cash_regime=bool(trn_raw.get("allow_cash_regime", True)),
        )

        candidates = default_strategy_candidates(preset)
        wf = run_regime_adaptive_walk_forward(
            df,
            candidates=candidates,
            engine_config=cfg,
            detector_config=det_cfg,
            trainer_config=trn_cfg,
            transition_policy=transition_policy,
            folds=folds,
            mode=mode,
            train_bars=train_bars,
            test_bars=test_bars,
            compare_single_strategies=True,
        )

        eq_series: list[dict[str, Any]] = []
        dd_series: list[dict[str, Any]] = []
        if wf.stitched_oos_equity is not None and not wf.stitched_oos_equity.empty:
            for row in wf.stitched_oos_equity.itertuples(index=False):
                t_u = _ts_to_unix(row.time)
                eq_series.append({"time": t_u, "value": round(float(row.equity), 4)})
                dd_series.append({"time": t_u, "value": round(-abs(float(row.drawdown_pct)), 4)})

        benchmarks = (
            wf.benchmark_single_strategies_df.sort_values("oos_return_pct", ascending=False).to_dict(orient="records")
            if wf.benchmark_single_strategies_df is not None and not wf.benchmark_single_strategies_df.empty
            else []
        )
        folds_list = wf.folds_df.to_dict(orient="records") if wf.folds_df is not None and not wf.folds_df.empty else []
        policy_evo = (
            wf.policy_evolution_df.to_dict(orient="records")
            if wf.policy_evolution_df is not None and not wf.policy_evolution_df.empty
            else []
        )
        stitched_metrics = sanitize_for_json(wf.stitched_oos_metrics or {})
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output = {
            "dataset_id": dataset_id,
            "status": wf.status.value,
            "mode": wf.mode.value,
            "preset": preset,
            "duration_ms": duration_ms,
            "messages": list(wf.messages),
            "stitched_oos_metrics": stitched_metrics,
            "stitched_oos_equity": eq_series,
            "stitched_oos_drawdown": dd_series,
            "folds": folds_list,
            "benchmarks": benchmarks,
            "policy_evolution": policy_evo,
        }
        run_id = self._record_history(
            run_type="WALK_FORWARD",
            title=f"Walk-Forward {mode.value} ({len(folds_list)} folds) @ {dataset_id}",
            summary={
                "status": wf.status.value,
                "total_return_pct": stitched_metrics.get("total_return_pct", 0.0),
                "sharpe_annual": stitched_metrics.get("sharpe_annual", 0.0),
                "max_drawdown_pct": stitched_metrics.get("max_drawdown_pct", 0.0),
                "folds_completed": len(folds_list),
            },
            payload=output,
        )
        output["run_id"] = run_id
        return sanitize_for_json(output)

    def scan_live_signal(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Scan the latest closed bar to produce an actionable manual trading signal."""
        t0 = time.perf_counter()
        dataset_id = str(payload.get("dataset_id") or "synthetic_multi_regime_360")
        mode = str(payload.get("mode") or "POLICY_MAP").strip().upper()
        lookback_bars = max(150, min(1500, int(payload.get("lookback_bars") or 400)))
        refresh_mt5 = bool(payload.get("refresh_mt5", False))

        mt5_refresh: dict[str, Any] = {"attempted": False, "ok": None, "error": None, "summary": None}
        if refresh_mt5 and dataset_id.startswith("sqlite:"):
            table_name = dataset_id.split(":", 1)[1]
            report = run_mt5_update_bridge(
                project_root=self.datasets._root,
                db_path=self.datasets._sqlite_db_path(),
                tables=[table_name],
            )
            mt5_refresh = {
                "attempted": True,
                "ok": bool(report.get("ok", False)),
                "error": report.get("error"),
                "summary": report.get("summary"),
            }

        df_full = self.datasets.load(dataset_id)
        if df_full is None or df_full.empty:
            raise ValueError(f"Bộ dữ liệu '{dataset_id}' rỗng.")
        df = df_full.iloc[-lookback_bars:].copy().reset_index(drop=True)

        ec_raw = dict(payload.get("engine_config") or {})
        ec_raw.setdefault("stop_loss_pct", 0.005)
        ec_raw.setdefault("take_profit_pct", 0.0125)
        ec_raw.setdefault("fee_rate", 0.0001)
        ec_raw.setdefault("slippage_rate", 0.0001)
        ec_raw["force_close_at_end"] = False
        cfg = _build_engine_config(ec_raw)

        meta_strat: RegimeAdaptiveStrategy | None = None
        policy_map: RegimePolicyMap | None = None
        strategy_label = ""
        meta_ml_wrapped: Any = None
        meta_ml_model: Any = None
        meta_ml_min_prob: float = 0.50

        if mode == "POLICY_MAP":
            pm_raw = payload.get("policy_map")
            policy_id = payload.get("policy_id")
            if (not isinstance(pm_raw, dict) or "policy_by_regime" not in pm_raw) and policy_id:
                saved_pol = self.get_saved_policy(str(policy_id))
                pm_raw = saved_pol.get("policy_map")
            if not isinstance(pm_raw, dict) or "policy_by_regime" not in pm_raw:
                raise ValueError(
                    "Thiếu RegimePolicyMap hợp lệ. Hãy chọn 1 Policy trong Kho Lưu Trữ, huấn luyện ở Tab Regime Auto-Bot, hoặc nạp file JSON."
                )
            policy_map = RegimePolicyMap.from_dict(pm_raw)
            transition_policy = TransitionPolicy(str(payload.get("transition_policy", "HOLD_UNTIL_EXIT")).upper())
            meta_strat = RegimeAdaptiveStrategy(
                policy_map=policy_map,
                transition_policy=transition_policy,
                record_decision_log=True,
            )
            strat: Any = meta_strat
            det_cfg = policy_map.detector_config
            strategy_label = "RegimeAdaptiveStrategy"

            meta_dict = pm_raw.get("metadata") if isinstance(pm_raw.get("metadata"), dict) else {}
            mm_dict = meta_dict.get("meta_model")
            if (
                isinstance(mm_dict, dict)
                and bool(mm_dict.get("is_fitted"))
                and payload.get("enable_meta_labeling", True) is not False
            ):
                from ..ml.meta_labeling import MetaFilteredStrategy, MetaLabelModel

                meta_ml_model = MetaLabelModel.from_dict(mm_dict)
                raw_mp = payload.get("meta_min_prob")
                meta_ml_min_prob = float(
                    raw_mp if raw_mp not in (None, "") else meta_dict.get("meta_min_prob", 0.50)
                )
                meta_ml_min_prob = min(0.85, max(0.30, meta_ml_min_prob))
                meta_ml_wrapped = MetaFilteredStrategy(meta_strat, model=meta_ml_model, min_prob=meta_ml_min_prob)
                strat = meta_ml_wrapped
        elif mode == "SINGLE_STRATEGY":
            strat_name = str(payload.get("strategy_name") or "ema_trend")
            strat_params = dict(payload.get("strategy_params") or {})
            strat = StrategyRegistry.get(strat_name, **strat_params)
            det_cfg = RegimeDetectorConfig()
            strategy_label = strat_name
        else:
            raise ValueError(f"mode '{mode}' không hợp lệ. Chọn 'POLICY_MAP' hoặc 'SINGLE_STRATEGY'.")

        # Detect regimes over the recent window for context & ribbon
        rdf = CausalRegimeDetector(det_cfg).detect_frame(df)
        regime_by_idx = rdf["stable_regime"].astype(str).tolist()
        trend_by_idx = rdf["trend_regime"].astype(str).tolist()
        vol_by_idx = rdf["vol_regime"].astype(str).tolist()

        # Non-intrusively observe every Signal emitted during the replay
        # (supports both event-driven on_bar() and vectorized generate_signals() strategies).
        emitted_signals: list[dict[str, Any]] = []
        orig_on_bar = strat.on_bar
        orig_generate_signals = getattr(strat, "generate_signals", None)

        def _record_signal(s: Any, b_i: int, bar_time: Any, bar_close: float) -> None:
            if s is None:
                return
            st_name = str(s.signal_type.name).upper()
            if st_name == "FLAT":
                return
            s_meta = getattr(s, "metadata", None) or {}
            emitted_signals.append(
                {
                    "bar_index": int(b_i),
                    "time": pd.Timestamp(bar_time).isoformat(),
                    "unix_time": _ts_to_unix(bar_time),
                    "signal_type": st_name,
                    "price": round(float(bar_close), 6),
                    "regime": regime_by_idx[b_i] if 0 <= b_i < len(regime_by_idx) else "UNKNOWN",
                    "strategy": str(s_meta.get("strategy_name") or s_meta.get("candidate_id") or strategy_label),
                    "is_entry": bool(getattr(s, "is_entry", False)),
                    "is_exit": bool(getattr(s, "is_exit", False)),
                }
            )

        def _observed_on_bar(bar: pd.Series, context: Any) -> Any:
            out = orig_on_bar(bar, context)
            if out is not None:
                sigs = out if isinstance(out, list) else [out]
                for s in sigs:
                    _record_signal(s, int(context.bar_index), bar["time"], float(bar["close"]))
            return out

        def _observed_generate_signals(data_df: pd.DataFrame) -> Any:
            sig_out = orig_generate_signals(data_df)
            sig_list = sig_out if isinstance(sig_out, list) else frame_to_signals(sig_out, symbol=cfg.instrument.symbol)
            bars_df = sig_out.data if hasattr(sig_out, "data") else data_df
            warmup_bars = int(getattr(strat, "warmup_period", 0) or 0)
            for b_i, s in enumerate(sig_list):
                if b_i + 1 < warmup_bars:
                    continue
                if s is not None and b_i < len(bars_df):
                    _record_signal(
                        s,
                        b_i,
                        bars_df["time"].iloc[b_i],
                        float(bars_df["close"].iloc[b_i]),
                    )
            return sig_out

        strat.on_bar = _observed_on_bar
        if callable(orig_generate_signals):
            strat.generate_signals = _observed_generate_signals
        res = BacktestEngine(cfg).run(df, strat)

        # Filter out redundant EXIT_* signals emitted on FLAT bars by vectorized strategies:
        # keep all entry signals, and keep exit signals only when a trade actually exited on
        # that bar (or the previous bar) or in event-driven mode (RegimeAdaptiveStrategy).
        if mode == "SINGLE_STRATEGY" and emitted_signals:
            exit_bar_indices: set[int] = set()
            if isinstance(res.trades, pd.DataFrame) and not res.trades.empty and "exit_bar_index" in res.trades.columns:
                for val in res.trades["exit_bar_index"].dropna().tolist():
                    exit_bar_indices.add(int(val))
                    exit_bar_indices.add(int(val) - 1)
            filtered_sigs: list[dict[str, Any]] = []
            for s in emitted_signals:
                if s["is_entry"] or not s["is_exit"]:
                    filtered_sigs.append(s)
                elif s["bar_index"] in exit_bar_indices:
                    filtered_sigs.append(s)
            emitted_signals = filtered_sigs

        last_idx = len(df) - 1
        last_bar = df.iloc[last_idx]
        last_close = float(last_bar["close"])
        last_time_iso = pd.Timestamp(last_bar["time"]).isoformat()
        last_regime = regime_by_idx[last_idx]
        last_trend = trend_by_idx[last_idx]
        last_vol = vol_by_idx[last_idx]

        # Determine active strategy & policy reason at latest bar
        active_candidate = strategy_label
        active_strategy_name = strategy_label
        policy_reason = "SINGLE_STRATEGY"
        if policy_map is not None:
            p_entry = policy_map.policy_by_regime.get(last_regime)
            if p_entry is not None:
                active_candidate = p_entry.selected_candidate_id or "CASH"
                active_strategy_name = p_entry.strategy_name or "CASH"
                policy_reason = p_entry.reason
            else:
                active_candidate = "CASH"
                active_strategy_name = "CASH"
                policy_reason = "REGIME_NOT_MAPPED"

        # Inspect open position at end of window
        open_pos_info: dict[str, Any] | None = None
        if isinstance(res.open_positions, pd.DataFrame) and not res.open_positions.empty:
            op = res.open_positions.iloc[-1].to_dict()
            op_dir = str(op.get("direction") or op.get("side") or "LONG").upper()
            op_entry = float(op.get("entry_price") or op.get("avg_entry_price") or last_close)
            op_pnl_pct = (
                ((last_close - op_entry) / op_entry * 100.0)
                if op_dir == "LONG"
                else ((op_entry - last_close) / op_entry * 100.0)
            ) if op_entry > 0 else 0.0
            open_pos_info = {
                "side": op_dir,
                "entry_price": round(op_entry, 6),
                "entry_time": pd.Timestamp(op["entry_time"]).isoformat() if pd.notna(op.get("entry_time")) else None,
                "quantity": round(float(op.get("quantity") or 0.0), 6),
                "unrealized_pnl_pct": round(op_pnl_pct, 4),
            }

        # Inspect the most recent closed trade (to catch Strategy Exit / SL / TP / Time Barrier on latest bar)
        last_closed_trade: dict[str, Any] | None = None
        if isinstance(res.trades, pd.DataFrame) and not res.trades.empty:
            lt = res.trades.iloc[-1].to_dict()
            lt_exit_idx = lt.get("exit_bar_index")
            lt_side = str(lt.get("direction") or lt.get("side") or "LONG").upper()
            lt_reason = str(lt.get("exit_reason") or lt.get("reason") or "STRATEGY_EXIT").upper()
            lt_exit_time = pd.Timestamp(lt["exit_time"]).isoformat() if pd.notna(lt.get("exit_time")) else None
            lt_entry_px = float(lt.get("entry_price") or 0.0)
            lt_exit_px = float(lt.get("exit_price") or last_close)
            lt_ret_pct = float(lt.get("return_pct") or 0.0)
            if lt_exit_idx is not None and int(lt_exit_idx) >= last_idx - 1:
                last_closed_trade = {
                    "side": lt_side,
                    "exit_signal_type": f"EXIT_{lt_side}",
                    "exit_reason": lt_reason,
                    "exit_bar_index": int(lt_exit_idx),
                    "exit_time": lt_exit_time,
                    "entry_price": round(lt_entry_px, 6),
                    "exit_price": round(lt_exit_px, 6),
                    "return_pct": round(lt_ret_pct, 4),
                    "net_pnl": round(float(lt.get("net_pnl") or 0.0), 4),
                }

        # Determine actionable signal right now (latest closed bar)
        last_bar_sigs = [s for s in emitted_signals if s["bar_index"] == last_idx]
        last_sig = last_bar_sigs[-1] if last_bar_sigs else None

        action = "WAIT"
        action_label = "CHỜ TÍN HIỆU (ĐANG QUÉT)"
        direction = "FLAT"
        exit_signal_type: str | None = None
        explanation = f"Thị trường ở chế độ {last_regime}. Chiến lược {active_strategy_name} chưa phát tín hiệu vào lệnh tại nến đóng gần nhất."

        if last_sig is not None:
            st_name = last_sig["signal_type"].upper()
            if st_name in {"BUY", "LONG", "ENTER_LONG"}:
                action = "BUY"
                action_label = "MUA NGAY (BUY / LONG)"
                direction = "LONG"
                explanation = f"Tín hiệu MUA mới vừa kích hoạt tại nến đóng {last_time_iso} bởi {last_sig['strategy']} trong chế độ {last_regime}."
            elif st_name in {"SELL", "SHORT", "ENTER_SHORT"}:
                action = "SELL"
                action_label = "BÁN NGAY (SELL / SHORT)"
                direction = "SHORT"
                explanation = f"Tín hiệu BÁN mới vừa kích hoạt tại nến đóng {last_time_iso} bởi {last_sig['strategy']} trong chế độ {last_regime}."
            elif last_sig["is_exit"] or "EXIT" in st_name or "CLOSE" in st_name:
                action = "EXIT"
                exit_signal_type = st_name if st_name in {"EXIT_LONG", "EXIT_SHORT"} else "EXIT"
                if exit_signal_type == "EXIT_LONG":
                    action_label = "ĐÓNG LỆNH MUA (EXIT_LONG)"
                elif exit_signal_type == "EXIT_SHORT":
                    action_label = "ĐÓNG LỆNH BÁN (EXIT_SHORT)"
                else:
                    action_label = "ĐÓNG VỊ THẾ ĐANG GIỮ (EXIT)"
                direction = "FLAT"
                explanation = f"Tín hiệu THOÁT LỆNH ({exit_signal_type}) vừa kích hoạt tại nến đóng {last_time_iso}."
        elif open_pos_info is not None:
            direction = open_pos_info["side"]
            action = "HOLD_LONG" if direction == "LONG" else "HOLD_SHORT"
            action_label = "ĐANG GIỮ LỆNH MUA (LONG)" if direction == "LONG" else "ĐANG GIỮ LỆNH BÁN (SHORT)"
            explanation = (
                f"Đang có vị thế {direction} mở từ {open_pos_info['entry_price']:.2f} "
                f"(lãi/lỗ tạm tính {open_pos_info['unrealized_pnl_pct']:+.2f}%). Tiếp tục giữ theo SL/TP hoặc chờ tín hiệu thoát."
            )
        elif last_closed_trade is not None and last_closed_trade["exit_bar_index"] == last_idx:
            # Position just closed on the latest closed bar (STRATEGY_EXIT / TP / SL / TIME_BARRIER)
            action = "EXIT"
            exit_signal_type = last_closed_trade["exit_signal_type"]
            side_vn = "MUA" if last_closed_trade["side"] == "LONG" else "BÁN"
            action_label = f"ĐÓNG LỆNH {side_vn} ({exit_signal_type} · {last_closed_trade['exit_reason']})"
            direction = "FLAT"
            explanation = (
                f"Vị thế {last_closed_trade['side']} (mở tại {last_closed_trade['entry_price']:.2f}) vừa đóng tại "
                f"{last_closed_trade['exit_price']:.2f} do {last_closed_trade['exit_reason']} "
                f"(PnL {last_closed_trade['return_pct']:+.2f}%). Hãy đóng lệnh tương ứng để tránh gồng tiếp."
            )
        elif active_candidate == "CASH":
            action = "CASH"
            action_label = "ĐỨNG NGOÀI (CỔNG CASH)"
            direction = "FLAT"
            explanation = f"Chế độ {last_regime} bị khóa bởi cổng bảo vệ CASH ({policy_reason}). Khuyến nghị đứng ngoài, không giao dịch."

        # Build manual trade plan levels (Entry, SL, TP, R:R)
        sl_pct = float(cfg.risk.stop_loss_pct or 0.0)
        tp_pct = float(cfg.risk.take_profit_pct or 0.0)
        trade_plan: dict[str, Any] | None = None
        if direction in {"LONG", "SHORT"}:
            ref_px = open_pos_info["entry_price"] if (action.startswith("HOLD_") and open_pos_info) else last_close
            if direction == "LONG":
                sl_px = ref_px * (1.0 - sl_pct) if sl_pct > 0 else None
                tp_px = ref_px * (1.0 + tp_pct) if tp_pct > 0 else None
            else:
                sl_px = ref_px * (1.0 + sl_pct) if sl_pct > 0 else None
                tp_px = ref_px * (1.0 - tp_pct) if tp_pct > 0 else None
            trade_plan = {
                "direction": direction,
                "entry_price": round(ref_px, 6),
                "current_price": round(last_close, 6),
                "stop_loss_price": round(sl_px, 6) if sl_px is not None else None,
                "take_profit_price": round(tp_px, 6) if tp_px is not None else None,
                "stop_loss_pct": round(sl_pct * 100.0, 4),
                "take_profit_pct": round(tp_pct * 100.0, 4),
                "sl_distance": round(abs(ref_px - sl_px), 6) if sl_px is not None else None,
                "tp_distance": round(abs(tp_px - ref_px), 6) if tp_px is not None else None,
                "rr_ratio": round(tp_pct / sl_pct, 2) if (sl_pct > 0 and tp_pct > 0) else None,
            }

        # Slice chart payload to last 180 bars for crisp visualization
        chart_bars = min(180, len(df))
        df_chart = df.iloc[-chart_bars:].reset_index(drop=True)
        rdf_chart = rdf.iloc[-chart_bars:].reset_index(drop=True)
        chart_min_unix = _ts_to_unix(df_chart["time"].iloc[0])

        regime_series = [
            {
                "time": _ts_to_unix(row.time),
                "stable_regime": str(row.stable_regime),
                "trend_regime": str(row.trend_regime),
                "vol_regime": str(row.vol_regime),
            }
            for row in rdf_chart.itertuples(index=False)
        ]

        _, markers = _serialize_trades_and_markers(res.trades)
        chart_markers = [m for m in markers if m["time"] >= chart_min_unix]
        if last_sig is not None and last_sig["unix_time"] >= chart_min_unix and action in {"BUY", "SELL"}:
            is_buy = action == "BUY"
            chart_markers.append(
                {
                    "time": last_sig["unix_time"],
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#22C55E" if is_buy else "#EF4444",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": "LIVE BUY" if is_buy else "LIVE SELL",
                }
            )
            chart_markers.sort(key=lambda m: m["time"])

        # Evaluate USD High-Impact News Guard (Execution Risk Filter)
        enable_news_guard = bool(payload.get("enable_news_guard", True))
        news_before_min = max(0, min(180, int(payload.get("news_before_min", 30))))
        news_after_min = max(0, min(180, int(payload.get("news_after_min", 20))))
        news_brief = self.news.get_brief(
            force_refresh=False,
            before_min=news_before_min,
            after_min=news_after_min,
        )
        news_guard = news_brief.get("news_guard") or {}
        raw_action = action
        if enable_news_guard and news_guard.get("should_block_entry") and action in {"BUY", "SELL"}:
            action = "NEWS_GUARD"
            action_label = "TẠM KHÓA VÀO LỆNH (TIN ĐỎ USD)"
            direction = "FLAT"
            explanation = f"Tín hiệu gốc là {raw_action} nhưng đã bị News Guard tạm khóa: {news_guard.get('message', '')}"
            trade_plan = None

        active_policy_entry = policy_map.policy_by_regime.get(last_regime) if policy_map is not None else None
        analysis = _build_signal_analysis(
            df,
            action=action,
            direction=direction,
            regime=last_regime,
            trend_regime=last_trend,
            vol_regime=last_vol,
            strategy_name=active_strategy_name,
            policy_entry=active_policy_entry,
            trade_plan=trade_plan,
            open_pos_info=open_pos_info,
        )
        if action == "NEWS_GUARD":
            analysis["conclusion"] = f"TẠM KHÓA BỞI NEWS GUARD: Tín hiệu gốc là {raw_action}, nhưng {news_guard.get('message', 'đang sát giờ tin đỏ USD.')}"
        ng_status = str(news_guard.get("status") or "CLEAR")
        analysis["reasons"].append(
            {
                "title": "Kiểm tra Tin Đỏ USD (News Guard)",
                "value": "ĐANG KHÓA TIN" if ng_status == "ACTIVE_LOCK" else ("SẮP CÓ TIN ĐỎ" if ng_status == "UPCOMING_WARN" else "AN TOÀN"),
                "status": "WARN" if ng_status in {"ACTIVE_LOCK", "UPCOMING_WARN"} else "PASS",
                "detail": str(news_guard.get("message") or "Không có tin đỏ USD gần thời điểm hiện tại."),
            }
        )

        meta_labeling_sig: dict[str, Any] = {"enabled": False}
        if meta_ml_wrapped is not None and meta_ml_model is not None:
            from ..ml.meta_labeling import extract_meta_features

            prob = meta_ml_wrapped.last_prob_by_bar.get(last_idx)
            if prob is None and direction in {"LONG", "SHORT"}:
                x_last = extract_meta_features(df, [last_idx], [1 if direction == "LONG" else -1])
                prob = float(meta_ml_model.predict_proba(x_last)[0])
            blocked_latest = any(
                ev.get("bar_index") == last_idx for ev in meta_ml_wrapped.last_filtered_events
            )
            prob_pct = round(prob * 100.0, 1) if prob is not None else None
            min_prob_pct = round(meta_ml_min_prob * 100.0, 1)
            meta_labeling_sig = {
                "enabled": True,
                "prob_pct": prob_pct,
                "min_prob_pct": min_prob_pct,
                "blocked_latest": blocked_latest,
            }
            if blocked_latest:
                ml_val = (
                    f"{prob_pct:.1f}% < {min_prob_pct:.0f}% (ĐÃ CHẶN)"
                    if prob_pct is not None
                    else f"ĐÃ CHẶN (< {min_prob_pct:.0f}%)"
                )
                ml_status = "WARN"
                ml_detail = (
                    f"Bộ lọc Meta-Labeling ML đã chặn tín hiệu tại nến đóng gần nhất vì xác suất thắng "
                    f"({prob_pct:.1f}% < ngưỡng {min_prob_pct:.0f}%)."
                    if prob_pct is not None
                    else f"Bộ lọc Meta-Labeling ML đã chặn tín hiệu tại nến đóng gần nhất (ngưỡng ≥ {min_prob_pct:.0f}%)."
                )
            elif prob_pct is not None:
                ml_passed = prob_pct >= min_prob_pct
                ml_val = f"{prob_pct:.1f}% (ngưỡng ≥ {min_prob_pct:.0f}%)"
                ml_status = "PASS" if ml_passed else "WARN"
                ml_detail = (
                    f"Mô hình Meta-Labeling ML đánh giá độ tin cậy tín hiệu đạt {prob_pct:.1f}% "
                    f"so với ngưỡng lọc {min_prob_pct:.0f}%."
                )
            else:
                ml_val = f"Đang bật (ngưỡng ≥ {min_prob_pct:.0f}%)"
                ml_status = "INFO"
                ml_detail = f"Bộ lọc Meta-Labeling ML đang hoạt động (ngưỡng ≥ {min_prob_pct:.0f}%), chưa có tín hiệu mới tại nến đóng gần nhất."
            analysis["reasons"].append(
                {
                    "title": "Bộ lọc Meta-Labeling ML",
                    "value": ml_val,
                    "status": ml_status,
                    "detail": ml_detail,
                }
            )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_payload = sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "mode": mode,
                "bars_scanned": int(len(df)),
                "duration_ms": duration_ms,
                "mt5_refresh": mt5_refresh,
                "news_guard": news_guard,
                "signal": {
                    "action": action,
                    "raw_action": raw_action,
                    "action_label": action_label,
                    "direction": direction,
                    "explanation": explanation,
                    "bar_time": last_time_iso,
                    "bar_close": round(last_close, 6),
                    "bar_high": round(float(last_bar["high"]), 6),
                    "bar_low": round(float(last_bar["low"]), 6),
                    "regime": last_regime,
                    "trend_regime": last_trend,
                    "vol_regime": last_vol,
                    "candidate_id": active_candidate,
                    "strategy_name": active_strategy_name,
                    "policy_reason": policy_reason,
                    "exit_signal_type": exit_signal_type,
                    "last_closed_trade": last_closed_trade,
                    "trade_plan": trade_plan,
                    "open_position": open_pos_info,
                    "meta_labeling": meta_labeling_sig,
                    "analysis": analysis,
                },
                "recent_signals": list(reversed(emitted_signals[-15:])),
                "candles": _serialize_ohlcv(df_chart),
                "regime_series": regime_series,
                "markers": chart_markers,
            }
        )

        # Optional direct Web UI -> Telegram notification (instant alert on exact MT5 data)
        tg_status: dict[str, Any] = {"sent": False, "error": None}
        if bool(payload.get("send_telegram", False)):
            tg_status = self._maybe_notify_telegram_from_web(out_payload)
        out_payload["telegram"] = tg_status
        return out_payload

    def _weekly_reports_dir(self) -> Path:
        return self._weekly_dir

    def generate_weekly_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Generate and persist a Weekly Regime Audit Report (.json + .md)."""
        dataset_id = str(payload.get("dataset_id") or "synthetic_multi_regime_360")
        pm_raw = payload.get("policy_map")
        if not isinstance(pm_raw, dict) or "policy_by_regime" not in pm_raw:
            raise ValueError(
                "Thiếu RegimePolicyMap hợp lệ để xuất báo cáo tuần. Hãy chạy Regime Auto-Bot hoặc nạp file JSON trước."
            )

        refresh_mt5 = bool(payload.get("refresh_mt5", False))
        mt5_refresh: dict[str, Any] = {"attempted": False, "ok": None, "error": None, "summary": None}
        if refresh_mt5 and dataset_id.startswith("sqlite:"):
            table_name = dataset_id.split(":", 1)[1]
            rep = run_mt5_update_bridge(
                project_root=self.datasets._root,
                db_path=self.datasets._sqlite_db_path(),
                tables=[table_name],
            )
            mt5_refresh = {
                "attempted": True,
                "ok": bool(rep.get("ok", False)),
                "error": rep.get("error"),
                "summary": rep.get("summary"),
            }

        df = self.datasets.load(dataset_id)
        policy_map = RegimePolicyMap.from_dict(pm_raw)
        ec_raw = dict(payload.get("engine_config") or {})
        ec_raw.setdefault("fee_rate", 0.0001)
        ec_raw.setdefault("slippage_rate", 0.0001)
        ecfg = _build_engine_config(ec_raw)

        days = max(1, min(60, int(payload.get("days") or 7)))
        warmup_bars = max(0, min(1000, int(payload.get("warmup_bars") or 250)))
        preset = str(payload.get("counterfactual_preset") or "all_15")
        transition = TransitionPolicy(str(payload.get("transition_policy") or "HOLD_UNTIL_EXIT").upper())
        reports_dir = self._weekly_reports_dir()

        rcfg = WeeklyReportConfig(
            days=days,
            warmup_bars=warmup_bars,
            transition_policy=transition,
            counterfactual_preset=preset,
            reports_dir=reports_dir,
            save_files=True,
        )
        report = generate_weekly_regime_report(
            df,
            policy_map,
            dataset_id=dataset_id,
            engine_config=ecfg,
            report_config=rcfg,
        )
        out = report.to_dict()
        out["markdown"] = report.markdown
        out["mt5_refresh"] = mt5_refresh
        return sanitize_for_json(out)

    def list_weekly_reports(self, limit: int = 4) -> dict[str, Any]:
        reports_dir = self._weekly_reports_dir()
        return sanitize_for_json(
            {
                "reports_dir": str(reports_dir),
                "reports": list_saved_weekly_reports(reports_dir),
                "multi_week_digest": summarize_multi_week_reports(reports_dir, limit=limit),
            }
        )

    def get_weekly_report(self, report_id: str) -> dict[str, Any]:
        safe_id = Path(str(report_id)).name
        j_path = self._weekly_reports_dir() / f"{safe_id}.json"
        if not j_path.exists():
            raise KeyError(f"Không tìm thấy báo cáo tuần '{report_id}'.")
        import json

        data = json.loads(j_path.read_text(encoding="utf-8"))
        m_path = j_path.with_suffix(".md")
        if "markdown" not in data and m_path.exists():
            data["markdown"] = m_path.read_text(encoding="utf-8")
        return sanitize_for_json(data)

    def delete_weekly_report(self, report_id: str) -> bool:
        safe_id = Path(str(report_id)).name
        reports_dir = self._weekly_reports_dir()
        j_path = reports_dir / f"{safe_id}.json"
        m_path = reports_dir / f"{safe_id}.md"
        if not j_path.exists() and not m_path.exists():
            raise KeyError(f"Không tìm thấy báo cáo tuần '{report_id}'.")
        j_path.unlink(missing_ok=True)
        m_path.unlink(missing_ok=True)
        return True

    def clear_weekly_reports(self) -> int:
        reports_dir = self._weekly_reports_dir()
        if not reports_dir.exists():
            return 0
        stems: set[str] = set()
        for f in list(reports_dir.glob("*.json")) + list(reports_dir.glob("*.md")):
            try:
                stems.add(f.stem)
                f.unlink(missing_ok=True)
            except Exception:
                pass
        return len(stems)

    # ── Persistent Regime Policy Vault ──────────────────────────────────────
    def save_policy_to_vault(self, payload: dict[str, Any]) -> dict[str, Any]:
        pm_raw = payload.get("policy_map")
        if not isinstance(pm_raw, dict) or "policy_by_regime" not in pm_raw:
            raise ValueError("Thiếu RegimePolicyMap hợp lệ để lưu vào kho.")
        # Validate schema cleanly
        pm_obj = RegimePolicyMap.from_dict(pm_raw)
        policy_id = f"POL-{uuid.uuid4().hex[:8].upper()}"
        dataset_id = str(payload.get("dataset_id") or "")
        preset = str(payload.get("preset") or "")
        gran = pm_obj.detector_config.granularity.value
        default_name = f"{dataset_id.replace('sqlite:', '') or 'Regime'} · {preset or gran} · {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
        name = str(payload.get("name") or "").strip() or default_name
        active_cnt = sum(1 for e in pm_obj.policy_by_regime.values() if not e.is_cash)
        total_cnt = len(pm_obj.policy_by_regime)
        oos_metrics = payload.get("oos_metrics") or {}
        record = {
            "policy_id": policy_id,
            "name": name,
            "dataset_id": dataset_id,
            "preset": preset,
            "granularity": gran,
            "transition_policy": str(payload.get("transition_policy") or "HOLD_UNTIL_EXIT").upper(),
            "created_at": pd.Timestamp.now("UTC").isoformat(),
            "active_regimes": active_cnt,
            "total_regimes": total_cnt,
            "oos_summary": {
                "total_return_pct": float(oos_metrics.get("total_return_pct", 0.0) or 0.0),
                "profit_factor": float(oos_metrics.get("profit_factor", 0.0) or 0.0),
                "max_drawdown_pct": float(oos_metrics.get("max_drawdown_pct", 0.0) or 0.0),
                "total_trades": int(oos_metrics.get("total_trades", 0) or 0),
            },
            "engine_config": sanitize_for_json(payload.get("engine_config") or {}),
            "policy_map": pm_obj.to_dict(),
        }
        self._policies_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._policies_dir / f"{policy_id}.json"
        out_path.write_text(json.dumps(sanitize_for_json(record), indent=2, ensure_ascii=False), encoding="utf-8")
        return sanitize_for_json(record)

    def list_saved_policies(self) -> list[dict[str, Any]]:
        if not self._policies_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for jf in sorted(self._policies_dir.glob("POL-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not data.get("policy_id"):
                    continue
                items.append(
                    {
                        "policy_id": data["policy_id"],
                        "name": data.get("name", data["policy_id"]),
                        "dataset_id": data.get("dataset_id", ""),
                        "preset": data.get("preset", ""),
                        "granularity": data.get("granularity", ""),
                        "transition_policy": data.get("transition_policy", "HOLD_UNTIL_EXIT"),
                        "created_at": data.get("created_at", ""),
                        "active_regimes": int(data.get("active_regimes", 0)),
                        "total_regimes": int(data.get("total_regimes", 0)),
                        "oos_summary": data.get("oos_summary") or {},
                        "engine_config": data.get("engine_config") or {},
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
        return sanitize_for_json(items)

    def get_saved_policy(self, policy_id: str) -> dict[str, Any]:
        safe_id = Path(str(policy_id)).name
        j_path = self._policies_dir / f"{safe_id}.json"
        if not j_path.exists():
            raise KeyError(f"Không tìm thấy Policy '{policy_id}' trong kho lưu trữ.")
        return sanitize_for_json(json.loads(j_path.read_text(encoding="utf-8")))

    def delete_saved_policy(self, policy_id: str) -> bool:
        safe_id = Path(str(policy_id)).name
        j_path = self._policies_dir / f"{safe_id}.json"
        if not j_path.exists():
            raise KeyError(f"Không tìm thấy Policy '{policy_id}' trong kho lưu trữ.")
        j_path.unlink()
        return True

    # ── XAUUSD News Guard & Daily Brief ─────────────────────────────────────
    def get_xau_news_brief(
        self,
        *,
        force_refresh: bool = False,
        before_min: int = 30,
        after_min: int = 20,
    ) -> dict[str, Any]:
        return sanitize_for_json(
            self.news.get_brief(
                force_refresh=force_refresh,
                before_min=before_min,
                after_min=after_min,
            )
        )

    def add_custom_news_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        ev = self.news.add_custom_event(
            title=str(payload.get("title") or ""),
            time_iso=str(payload.get("time_iso") or ""),
            impact=str(payload.get("impact") or "HIGH"),
        )
        return sanitize_for_json(ev)

    def delete_custom_news_event(self, event_id: str) -> bool:
        return self.news.delete_custom_event(event_id)

    # ── Local Web -> Telegram Bridge (gitignored config) ────────────────────
    def _telegram_cfg_path(self) -> Path:
        return self.news._dir / "telegram_config.json"

    def _telegram_state_path(self) -> Path:
        return self.news._dir / "last_telegram_alert.json"

    def _read_telegram_raw(self) -> dict[str, Any]:
        p = self._telegram_cfg_path()
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def get_telegram_config(self) -> dict[str, Any]:
        raw = self._read_telegram_raw()
        tok = str(raw.get("bot_token") or "").strip()
        cid = str(raw.get("chat_id") or "").strip()
        masked = (f"{tok[:6]}...{tok[-4:]}" if len(tok) > 12 else ("***" if tok else ""))
        return {
            "configured": bool(tok and cid),
            "enabled": bool(raw.get("enabled", True)) and bool(tok and cid),
            "chat_id": cid,
            "bot_token_masked": masked,
        }

    def save_telegram_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        prev = self._read_telegram_raw()
        tok = str(payload.get("bot_token") or "").strip() or str(prev.get("bot_token") or "").strip()
        cid = str(payload.get("chat_id") or "").strip() or str(prev.get("chat_id") or "").strip()
        enabled = bool(payload.get("enabled", True))
        if not tok or not cid:
            raise ValueError("Cần nhập cả TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID.")
        p = self._telegram_cfg_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps({"bot_token": tok, "chat_id": cid, "enabled": enabled}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return self.get_telegram_config()

    def send_telegram_test(self) -> dict[str, Any]:
        raw = self._read_telegram_raw()
        tok = str(raw.get("bot_token") or "").strip()
        cid = str(raw.get("chat_id") or "").strip()
        if not tok or not cid:
            raise ValueError("Chưa lưu Bot Token và Chat ID. Hãy nhập và bấm Lưu trước.")
        send_telegram_message(
            bot_token=tok,
            chat_id=cid,
            text="✅ <b>QuantBacktester Pro Web UI</b> đã kết nối Telegram thành công! Khi có kèo BUY/SELL trên Web, điện thoại sẽ nhận thông báo ngay lập tức.",
        )
        return {"ok": True}

    def _maybe_notify_telegram_from_web(self, scan_result: dict[str, Any]) -> dict[str, Any]:
        raw = self._read_telegram_raw()
        tok = str(raw.get("bot_token") or "").strip()
        cid = str(raw.get("chat_id") or "").strip()
        if not tok or not cid or not bool(raw.get("enabled", True)):
            return {"sent": False, "error": None}

        sig = scan_result.get("signal") or {}
        action = str(sig.get("action") or "WAIT").upper()
        bar_time = str(sig.get("bar_time") or "")
        open_pos = sig.get("open_position") or None
        exit_sig_type = str(sig.get("exit_signal_type") or "").upper()
        alert_key = f"{bar_time}|{exit_sig_type or action}"
        fresh_hold = False
        catchup_exit: dict[str, Any] | None = None

        if bar_time:
            try:
                bt = pd.Timestamp(bar_time)
                if action in {"HOLD_LONG", "HOLD_SHORT"} and isinstance(open_pos, dict) and open_pos.get("entry_time"):
                    et = pd.Timestamp(open_pos["entry_time"])
                    age_min = (bt - et).total_seconds() / 60.0
                    if 0.0 <= age_min <= 20.0:
                        fresh_hold = True
                        alert_key = f"{open_pos['entry_time']}|{action}"
                elif action == "WAIT":
                    for rs in scan_result.get("recent_signals") or []:
                        st = str(rs.get("signal_type") or "").upper()
                        if st not in {"EXIT", "EXIT_LONG", "EXIT_SHORT", "CLOSE", "CLOSE_LONG", "CLOSE_SHORT"}:
                            continue
                        rt = pd.Timestamp(rs.get("time"))
                        age_min = (bt - rt).total_seconds() / 60.0
                        if 0.0 <= age_min <= 20.0:
                            catchup_exit = rs
                            alert_key = f"{rs.get('time')}|{st}"
                            break
            except Exception:
                pass

        if not (action in {"BUY", "SELL", "EXIT", "NEWS_GUARD"} or fresh_hold or catchup_exit is not None):
            return {"sent": False, "error": None}

        st_path = self._telegram_state_path()
        prev_key = ""
        if st_path.exists():
            try:
                prev_key = str(json.loads(st_path.read_text(encoding="utf-8")).get("last_alert_key") or "")
            except Exception:
                pass
        if prev_key == alert_key:
            return {"sent": False, "error": None}

        try:
            msg = format_telegram_signal_message(
                scan_result,
                source_label=f"Web MT5 · {scan_result.get('dataset_id', 'XAUUSD')}",
            )
            if catchup_exit is not None and action == "WAIT":
                ex_type = str(catchup_exit.get("signal_type") or "EXIT").upper()
                msg = (
                    f"🔵 <b>THOÁT LỆNH NGAY: {ex_type} @ {float(catchup_exit.get('price', 0)):.2f}</b>\n"
                    f"⏱ Nến phát tín hiệu thoát: <code>{str(catchup_exit.get('time', ''))[:19].replace('T', ' ')} UTC</code>\n\n"
                    + msg
                )
            send_telegram_message(bot_token=tok, chat_id=cid, text=msg)
            st_path.parent.mkdir(parents=True, exist_ok=True)
            st_path.write_text(
                json.dumps({"last_alert_key": alert_key, "action": action, "bar_time": bar_time}, indent=2),
                encoding="utf-8",
            )
            return {"sent": True, "error": None}
        except Exception as exc:
            return {"sent": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Auto-Trading Bot (MT5 / Paper) Passthrough API
    # ------------------------------------------------------------------

    def bot_status(self) -> dict[str, Any]:
        return sanitize_for_json(self.bot.get_status())

    def bot_get_config(self) -> dict[str, Any]:
        return sanitize_for_json(self.bot.get_config())

    def bot_save_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        return sanitize_for_json(self.bot.save_config(payload))

    def bot_start(self) -> dict[str, Any]:
        return sanitize_for_json(self.bot.start())

    def bot_stop(self, soft: bool = False) -> dict[str, Any]:
        return sanitize_for_json(self.bot.stop(soft=soft))

    def bot_kill_switch(self, reason: str = "MANUAL_KILL_SWITCH") -> dict[str, Any]:
        return sanitize_for_json(self.bot.kill_switch(reason=reason))

    def bot_run_once(self) -> dict[str, Any]:
        return sanitize_for_json(self.bot.run_once())

    def bot_logs(self, limit: int = 60) -> list[dict[str, Any]]:
        return sanitize_for_json(self.bot.get_logs(limit=limit))

    def bot_trades(self, limit: int = 50) -> list[dict[str, Any]]:
        return sanitize_for_json(self.bot.get_paper_trades(limit=limit))

    def bot_health(self) -> dict[str, Any]:
        return sanitize_for_json(self.bot.check_mt5_health())
