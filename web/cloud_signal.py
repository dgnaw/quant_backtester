"""Cloud-ready XAUUSD Live Signal scanner (TwelveData / Yahoo Finance) + Telegram Bot alerts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from .news_service import VN_TZ

TWELVEDATA_URL = "https://api.twelvedata.com/time_series"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval={interval}&range={range}"


def _http_get_json(url: str, timeout: float = 12.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 QuantBacktester/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "QuantBacktester/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def parse_twelvedata_response(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse TwelveData /time_series JSON into standard OHLCV DataFrame sorted ascending."""
    if not isinstance(payload, dict):
        raise ValueError("Phản hồi TwelveData không hợp lệ.")
    if payload.get("status") == "error":
        raise ValueError(f"Lỗi TwelveData API: {payload.get('message', 'Unknown error')}")
    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError("TwelveData không trả về dữ liệu nến (values rỗng).")

    rows: list[dict[str, Any]] = []
    for v in values:
        dt = pd.Timestamp(v["datetime"])
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        else:
            dt = dt.tz_convert("UTC")
        vol_raw = v.get("volume")
        vol = float(vol_raw) if (vol_raw not in (None, "", "0", 0)) else 1000.0
        rows.append(
            {
                "time": dt,
                "open": float(v["open"]),
                "high": float(v["high"]),
                "low": float(v["low"]),
                "close": float(v["close"]),
                "volume": vol,
            }
        )
    df = pd.DataFrame(rows).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    return df


def fetch_twelvedata_ohlcv(
    *,
    api_key: str,
    symbol: str = "XAU/USD",
    interval: str = "15min",
    outputsize: int = 400,
) -> pd.DataFrame:
    """Fetch live OHLCV bars from TwelveData Free API."""
    if not str(api_key or "").strip():
        raise ValueError("Thiếu TWELVEDATA_API_KEY.")
    qs = urllib.parse.urlencode(
        {
            "symbol": symbol,
            "interval": interval,
            "outputsize": max(150, min(1000, int(outputsize))),
            "timezone": "UTC",
            "apikey": str(api_key).strip(),
        }
    )
    data = _http_get_json(f"{TWELVEDATA_URL}?{qs}", timeout=12.0)
    return parse_twelvedata_response(data)


def parse_yahoo_chart_response(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse Yahoo Finance v8 chart JSON (e.g. GC=F 15m) into standard OHLCV DataFrame."""
    chart = (payload or {}).get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Lỗi Yahoo Finance API: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError("Yahoo Finance không trả về dữ liệu nến.")
    r0 = results[0]
    timestamps = r0.get("timestamp") or []
    quote = ((r0.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    vols = quote.get("volume") or []

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(timestamps):
        if i >= len(closes) or opens[i] is None or highs[i] is None or lows[i] is None or closes[i] is None:
            continue
        v_raw = vols[i] if i < len(vols) and vols[i] is not None else 0.0
        vol = float(v_raw) if float(v_raw) > 0 else 1000.0
        rows.append(
            {
                "time": pd.Timestamp(int(ts), unit="s", tz="UTC"),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "volume": vol,
            }
        )
    if not rows:
        raise ValueError("Yahoo Finance không có nến OHLC hợp lệ.")
    return pd.DataFrame(rows).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)


def fetch_yahoo_ohlcv(
    *,
    symbol: str = "GC=F",
    interval: str = "15m",
    range_str: str = "10d",
) -> pd.DataFrame:
    """Fallback free OHLCV fetcher (no API key required) via Yahoo Finance Gold Futures GC=F."""
    url = YAHOO_CHART_URL.format(
        symbol=urllib.parse.quote(symbol),
        interval=urllib.parse.quote(interval),
        range=urllib.parse.quote(range_str),
    )
    data = _http_get_json(url, timeout=12.0)
    return parse_yahoo_chart_response(data)


def format_telegram_signal_message(scan_result: dict[str, Any], *, source_label: str = "XAUUSD M15") -> str:
    """Format a scan_live_signal() result into a clean HTML Telegram alert message."""
    sig = scan_result.get("signal") or {}
    action = str(sig.get("action") or "WAIT").upper()
    plan = sig.get("trade_plan") or None
    analysis = sig.get("analysis") or {}
    ind = analysis.get("indicators") or {}
    ng = scan_result.get("news_guard") or {}

    icon = {
        "BUY": "🟢",
        "SELL": "🔴",
        "EXIT": "🔵",
        "HOLD_LONG": "🟩",
        "HOLD_SHORT": "🟥",
        "NEWS_GUARD": "⚠️",
        "CASH": "🟡",
    }.get(action, "⚪")

    bar_time_str = str(sig.get("bar_time") or "")
    vn_time_str = bar_time_str[:19].replace("T", " ")
    if bar_time_str:
        try:
            dt = datetime.fromisoformat(bar_time_str.replace("Z", "+00:00"))
            vn_time_str = dt.astimezone(VN_TZ).strftime("%Y-%m-%d %H:%M VN")
        except Exception:
            pass

    lines = [
        f"{icon} <b>{html.escape(str(sig.get('action_label') or action))}</b>",
        f"📊 <b>{html.escape(source_label)}</b> · Nến đóng: <code>{html.escape(vn_time_str)}</code>",
        f"🧭 Chế độ: <b>{html.escape(str(sig.get('regime') or 'UNKNOWN'))}</b> · Chiến lược: <code>{html.escape(str(sig.get('strategy_name') or 'CASH'))}</code>",
    ]

    ml_info = sig.get("meta_labeling") or {}
    if isinstance(ml_info, dict) and ml_info.get("enabled") and ml_info.get("prob_pct") is not None:
        prob_pct = float(ml_info["prob_pct"])
        min_prob_pct = float(ml_info.get("min_prob_pct", 50.0))
        lines.append(f"🤖 Độ tin cậy ML: <b>{prob_pct:.1f}%</b> (ngưỡng ≥ {min_prob_pct:.0f}%)")

    if plan:
        entry_px = plan.get("entry_price")
        sl_px = plan.get("stop_loss_price")
        tp_px = plan.get("take_profit_price")
        rr = plan.get("rr_ratio")
        sl_pct = plan.get("stop_loss_pct")
        tp_pct = plan.get("take_profit_pct")
        lines.append("")
        lines.append(f"🎯 <b>Entry:</b> <code>{entry_px:.2f}</code>")
        if sl_px is not None:
            lines.append(f"🛑 <b>SL ({sl_pct:.2f}%):</b> <code>{sl_px:.2f}</code> (±{plan.get('sl_distance', 0):.2f})")
        if tp_px is not None:
            lines.append(f"✅ <b>TP ({tp_pct:.2f}%):</b> <code>{tp_px:.2f}</code> (±{plan.get('tp_distance', 0):.2f})")
        if rr is not None:
            lines.append(f"⚖️ <b>R:R:</b> <code>1 : {rr:.2f}</code>")
    elif action == "EXIT":
        closed = sig.get("last_closed_trade") or {}
        if isinstance(closed, dict) and closed.get("exit_price") is not None:
            lines.append("")
            lines.append(
                f"🚪 <b>Đóng lệnh {html.escape(str(closed.get('side', '')))}:</b> "
                f"Entry <code>{float(closed.get('entry_price', 0)):.2f}</code> → "
                f"Exit <code>{float(closed.get('exit_price', 0)):.2f}</code> "
                f"(<code>{float(closed.get('return_pct', 0)):+.2f}%</code> · {html.escape(str(closed.get('exit_reason', 'EXIT')))})"
            )

    if ind:
        lines.append("")
        lines.append(
            f"📈 EMA12/36: <code>{ind.get('ema12', 0):.1f}/{ind.get('ema36', 0):.1f}</code> · "
            f"ADX: <code>{ind.get('adx14', 0):.1f}</code> · "
            f"RSI: <code>{ind.get('rsi14', 0):.1f}</code> · "
            f"ATR: <code>{ind.get('atr14', 0):.2f}</code>"
        )

    conclusion = str(analysis.get("conclusion") or sig.get("explanation") or "").strip()
    if conclusion:
        lines.append("")
        lines.append(f"💡 {html.escape(conclusion)}")

    if ng.get("status") in {"ACTIVE_LOCK", "UPCOMING_WARN"}:
        lines.append("")
        lines.append(f"📰 <b>News Guard:</b> {html.escape(str(ng.get('message') or ''))}")

    return "\n".join(lines)


def send_telegram_message(
    *,
    bot_token: str,
    chat_id: str,
    text: str,
    parse_mode: str = "HTML",
    poster: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Send a message via Telegram Bot API."""
    token = str(bot_token or "").strip()
    cid = str(chat_id or "").strip()
    if not token or not cid:
        raise ValueError("Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID.")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = {
        "chat_id": cid,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    post_fn = poster or (lambda u, p: _http_post_json(u, p, timeout=10.0))
    resp = post_fn(url, body)
    if not resp.get("ok"):
        raise RuntimeError(f"Telegram API lỗi: {resp}")
    return resp


def _load_alert_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_alert_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cloud_signal_scan(
    *,
    mode: str = "POLICY_MAP",
    policy_path: Path | str | None = None,
    strategy_name: str = "ema_rsi_pullback",
    twelvedata_api_key: str | None = None,
    symbol: str = "XAU/USD",
    interval: str = "15min",
    sl_pct: float = 0.0045,
    tp_pct: float = 0.011,
    fee_rate: float = 0.00015,
    slippage_rate: float = 0.0001,
    enable_news_guard: bool = True,
    news_before_min: int = 30,
    news_after_min: int = 20,
    telegram_bot_token: str | None = None,
    telegram_chat_id: str | None = None,
    notify_all: bool = False,
    state_path: Path | str | None = None,
    ohlcv_override: pd.DataFrame | None = None,
    telegram_poster: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """End-to-end cloud live scan: fetch online OHLCV -> run QuantWebAdapter -> alert Telegram."""
    from .service_adapter import QuantWebAdapter

    # 1. Fetch live OHLCV online (or use override in tests)
    data_source = "OVERRIDE"
    if ohlcv_override is not None:
        df = ohlcv_override.copy().reset_index(drop=True)
    elif str(twelvedata_api_key or "").strip():
        df = fetch_twelvedata_ohlcv(
            api_key=str(twelvedata_api_key),
            symbol=symbol,
            interval=interval,
            outputsize=400,
        )
        data_source = f"TwelveData:{symbol}:{interval}"
    else:
        yf_interval = "15m" if "15" in interval else ("1h" if "h" in interval.lower() else "15m")
        df = fetch_yahoo_ohlcv(symbol="GC=F", interval=yf_interval, range_str="10d")
        data_source = f"YahooFinance:GC=F:{yf_interval}"

    # 2. Register fetched bars as an in-memory CSV upload dataset on a clean adapter
    adapter = QuantWebAdapter()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_meta = adapter.datasets.register_csv_bytes("cloud_xauusd_live.csv", csv_bytes)

    scan_payload: dict[str, Any] = {
        "dataset_id": ds_meta["dataset_id"],
        "mode": str(mode).upper(),
        "refresh_mt5": False,
        "enable_news_guard": bool(enable_news_guard),
        "news_before_min": int(news_before_min),
        "news_after_min": int(news_after_min),
        "engine_config": {
            "stop_loss_pct": float(sl_pct),
            "take_profit_pct": float(tp_pct),
            "fee_rate": float(fee_rate),
            "slippage_rate": float(slippage_rate),
        },
    }

    if scan_payload["mode"] == "POLICY_MAP":
        pm_dict: dict[str, Any] | None = None
        if policy_path is not None and Path(policy_path).exists():
            raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
            pm_dict = raw["policy_map"] if ("policy_map" in raw and isinstance(raw["policy_map"], dict)) else raw
        else:
            saved = adapter.list_saved_policies()
            if saved:
                pm_dict = adapter.get_saved_policy(saved[0]["policy_id"]).get("policy_map")
        if pm_dict is not None:
            scan_payload["policy_map"] = pm_dict
        else:
            # Graceful fallback to top OOS single strategy if no policy exists yet
            scan_payload["mode"] = "SINGLE_STRATEGY"
            scan_payload["strategy_name"] = strategy_name
    else:
        scan_payload["strategy_name"] = strategy_name

    result = adapter.scan_live_signal(scan_payload)
    sig = result.get("signal") or {}
    action = str(sig.get("action") or "WAIT").upper()
    bar_time = str(sig.get("bar_time") or "")
    alert_key = f"{bar_time}|{action}"

    # 3. Deduplicate & send Telegram alert
    # Catch-up window (<= 35 min relative to latest closed bar) handles:
    # (a) Limit/Stop fills that appear directly as HOLD_LONG/HOLD_SHORT
    # (b) GitHub Actions cron delays of 10-30 minutes during peak UTC hours
    s_path = (
        Path(state_path)
        if state_path is not None
        else Path(__file__).resolve().parents[1] / "reports" / "news" / "last_telegram_alert.json"
    )
    prev_state = _load_alert_state(s_path)
    fresh_hold_entry = False
    catchup_signal: dict[str, Any] | None = None
    open_pos = sig.get("open_position") or None

    if bar_time:
        try:
            bt = datetime.fromisoformat(bar_time.replace("Z", "+00:00"))
            if action in {"HOLD_LONG", "HOLD_SHORT"} and isinstance(open_pos, dict) and open_pos.get("entry_time"):
                et = datetime.fromisoformat(str(open_pos["entry_time"]).replace("Z", "+00:00"))
                age_min = (bt - et).total_seconds() / 60.0
                if 0.0 <= age_min <= 35.0:
                    fresh_hold_entry = True
                    alert_key = f"{open_pos['entry_time']}|{action}"
            elif action == "WAIT":
                # Check if an entry OR exit signal fired 1-2 bars ago while cron was delayed
                for rs in result.get("recent_signals") or []:
                    st = str(rs.get("signal_type") or "").upper()
                    if st not in {
                        "BUY",
                        "LONG",
                        "ENTER_LONG",
                        "SELL",
                        "SHORT",
                        "ENTER_SHORT",
                        "EXIT",
                        "EXIT_LONG",
                        "EXIT_SHORT",
                        "CLOSE",
                        "CLOSE_LONG",
                        "CLOSE_SHORT",
                    }:
                        continue
                    rt = datetime.fromisoformat(str(rs.get("time") or "").replace("Z", "+00:00"))
                    age_min = (bt - rt).total_seconds() / 60.0
                    if 0.0 <= age_min <= 35.0:
                        catchup_signal = rs
                        alert_key = f"{rs.get('time')}|{st}"
                        break
        except Exception:
            pass

    is_actionable = action in {"BUY", "SELL", "EXIT", "NEWS_GUARD"} or fresh_hold_entry or (catchup_signal is not None)
    should_notify = bool(notify_all or (is_actionable and prev_state.get("last_alert_key") != alert_key))

    telegram_sent = False
    telegram_error: str | None = None
    msg_text = format_telegram_signal_message(result, source_label=data_source)
    if catchup_signal is not None and action == "WAIT":
        cs_type = str(catchup_signal.get("signal_type") or "").upper()
        if "EXIT" in cs_type or "CLOSE" in cs_type:
            msg_text = (
                f"🔵 <b>THOÁT LỆNH NGAY (CATCH-UP): {cs_type} @ {float(catchup_signal.get('price', 0)):.2f}</b>\n"
                f"⏱ Nến phát tín hiệu thoát: <code>{str(catchup_signal.get('time', ''))[:19].replace('T', ' ')} UTC</code>\n\n"
                + msg_text
            )
        else:
            cs_icon = "🟢" if cs_type in {"BUY", "LONG", "ENTER_LONG"} else "🔴"
            msg_text = (
                f"{cs_icon} <b>TÍN HIỆU MỚI (CATCH-UP): {cs_type} @ {float(catchup_signal.get('price', 0)):.2f}</b>\n"
                f"⏱ Nến phát tín hiệu: <code>{str(catchup_signal.get('time', ''))[:19].replace('T', ' ')} UTC</code>\n\n"
                + msg_text
            )

    if should_notify and str(telegram_bot_token or "").strip() and str(telegram_chat_id or "").strip():
        try:
            send_telegram_message(
                bot_token=str(telegram_bot_token),
                chat_id=str(telegram_chat_id),
                text=msg_text,
                poster=telegram_poster,
            )
            telegram_sent = True
            _save_alert_state(
                s_path,
                {
                    "last_alert_key": alert_key,
                    "sent_at": datetime.now(timezone.utc).isoformat(),
                    "action": action,
                    "bar_time": bar_time,
                },
            )
        except Exception as exc:
            telegram_error = str(exc)

    return {
        "data_source": data_source,
        "action": action,
        "bar_time": bar_time,
        "telegram_sent": telegram_sent,
        "telegram_error": telegram_error,
        "message": msg_text,
        "scan_result": result,
    }
