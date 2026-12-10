"""Unit tests for Cloud Live Signal scanner (TwelveData/Yahoo parsers, Telegram formatting, dedup)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from quant_backtester.web.cloud_signal import (
    format_telegram_signal_message,
    parse_twelvedata_response,
    parse_yahoo_chart_response,
    run_cloud_signal_scan,
)


def test_parse_twelvedata_and_yahoo_responses() -> None:
    td_payload = {
        "status": "ok",
        "values": [
            {"datetime": "2026-12-10 10:15:00", "open": "3710", "high": "3718", "low": "3708", "close": "3715"},
            {"datetime": "2026-12-10 10:00:00", "open": "3700", "high": "3712", "low": "3699", "close": "3710"},
        ],
    }
    df_td = parse_twelvedata_response(td_payload)
    assert len(df_td) == 2
    assert df_td["close"].iloc[0] == 3710.0
    assert df_td["close"].iloc[1] == 3715.0
    assert df_td["volume"].iloc[0] == 1000.0  # safe fallback when metals feed omits volume

    yf_payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1796896800, 1796897700],
                    "indicators": {
                        "quote": [
                            {
                                "open": [3700.0, 3710.0],
                                "high": [3712.0, 3720.0],
                                "low": [3698.0, 3708.0],
                                "close": [3710.0, 3718.0],
                                "volume": [250.0, 320.0],
                            }
                        ]
                    },
                }
            ]
        }
    }
    df_yf = parse_yahoo_chart_response(yf_payload)
    assert len(df_yf) == 2
    assert df_yf["close"].iloc[-1] == 3718.0


def test_format_telegram_signal_message_and_dedup_scan(tmp_path: Path) -> None:
    sample_scan = {
        "signal": {
            "action": "BUY",
            "action_label": "MUA NGAY (BUY / LONG)",
            "bar_time": "2026-12-10T10:15:00+00:00",
            "regime": "BULL_TREND",
            "strategy_name": "ema_rsi_pullback",
            "trade_plan": {
                "entry_price": 3715.0,
                "stop_loss_price": 3698.28,
                "take_profit_price": 3755.87,
                "stop_loss_pct": 0.45,
                "take_profit_pct": 1.1,
                "sl_distance": 16.72,
                "tp_distance": 40.87,
                "rr_ratio": 2.44,
            },
            "analysis": {
                "indicators": {"ema12": 3712.0, "ema36": 3700.0, "adx14": 26.5, "rsi14": 58.2, "atr14": 11.4},
                "conclusion": "KẾT LUẬN MUA (LONG): ema_rsi_pullback xác nhận điểm vào mua.",
            },
        },
        "news_guard": {"status": "CLEAR", "message": "An toàn tin tức."},
    }
    msg = format_telegram_signal_message(sample_scan, source_label="TwelveData:XAU/USD:15min")
    assert "MUA NGAY" in msg
    assert "3715.00" in msg
    assert "3698.28" in msg
    assert "3755.87" in msg
    assert "1 : 2.44" in msg

    # Build 220 synthetic bars and run end-to-end cloud scan with mocked Telegram poster
    n = 220
    times = pd.date_range("2026-12-01", periods=n, freq="15min", tz="UTC")
    closes = [3600.0 + i * 0.6 + 3.0 * math.sin(i / 5.0) for i in range(n)]
    opens = [closes[max(0, i - 1)] for i in range(n)]
    df = pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 2.0 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 2.0 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )

    sent_calls: list[dict] = []

    def _mock_post(url: str, body: dict) -> dict:
        sent_calls.append({"url": url, "body": body})
        return {"ok": True, "result": {"message_id": 1}}

    state_file = tmp_path / "alert_state.json"
    out1 = run_cloud_signal_scan(
        mode="SINGLE_STRATEGY",
        strategy_name="ema_trend",
        enable_news_guard=False,
        telegram_bot_token="123:TEST",
        telegram_chat_id="999999",
        notify_all=True,
        state_path=state_file,
        ohlcv_override=df,
        telegram_poster=_mock_post,
    )
    assert out1["telegram_sent"] is True
    assert len(sent_calls) == 1
    assert state_file.exists()
