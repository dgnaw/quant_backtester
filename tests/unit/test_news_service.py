"""Unit tests for XAUUSD News Guard (Calendar parser, RSS parser, Sentiment, Lock window)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from quant_backtester.web.news_service import (
    XauNewsService,
    classify_headline_sentiment,
    evaluate_news_guard,
    parse_ff_calendar_json,
    parse_gnews_rss_xml,
)


def test_parse_ff_calendar_and_evaluate_news_guard() -> None:
    sample_json = json.dumps(
        [
            {
                "title": "Federal Funds Rate",
                "country": "USD",
                "date": "2026-12-09T19:00:00+00:00",
                "impact": "High",
                "forecast": "4.25%",
                "previous": "4.00%",
            },
            {
                "title": "EUR Low Event",
                "country": "EUR",
                "date": "2026-12-09T12:00:00+00:00",
                "impact": "High",
            },
            {
                "title": "USD Medium Event",
                "country": "USD",
                "date": "2026-12-10T13:30:00+00:00",
                "impact": "Medium",
            },
        ]
    )
    events = parse_ff_calendar_json(sample_json)
    assert len(events) == 2
    assert events[0]["title"] == "Federal Funds Rate"
    assert events[0]["impact"] == "HIGH"

    ev_time = datetime(2026, 12, 9, 19, 0, tzinfo=timezone.utc)

    # 15 minutes before High-impact event -> ACTIVE_LOCK
    g_lock = evaluate_news_guard(events, now_utc=ev_time - timedelta(minutes=15), before_min=30, after_min=20)
    assert g_lock["status"] == "ACTIVE_LOCK"
    assert g_lock["should_block_entry"] is True

    # 10 minutes after High-impact event -> still ACTIVE_LOCK
    g_after = evaluate_news_guard(events, now_utc=ev_time + timedelta(minutes=10), before_min=30, after_min=20)
    assert g_after["status"] == "ACTIVE_LOCK"
    assert g_after["should_block_entry"] is True

    # 60 minutes before -> UPCOMING_WARN
    g_warn = evaluate_news_guard(events, now_utc=ev_time - timedelta(minutes=60), before_min=30, after_min=20)
    assert g_warn["status"] == "UPCOMING_WARN"
    assert g_warn["should_block_entry"] is False

    # 3 hours after -> CLEAR
    g_clear = evaluate_news_guard(events, now_utc=ev_time + timedelta(hours=3), before_min=30, after_min=20)
    assert g_clear["status"] == "CLEAR"
    assert g_clear["should_block_entry"] is False


def test_parse_gnews_rss_and_sentiment_and_custom_events(tmp_path: Path) -> None:
    rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Gold price surges to record high on safe-haven demand and Fed rate cut bets</title>
        <link>https://example.com/1</link>
        <pubDate>Tue, 08 Dec 2026 10:00:00 GMT</pubDate>
        <source>FXNews</source>
      </item>
      <item>
        <title>Gold price plunges as hawkish Fed lifts strong dollar</title>
        <link>https://example.com/2</link>
        <pubDate>Tue, 08 Dec 2026 09:00:00 GMT</pubDate>
        <source>FXNews</source>
      </item>
    </channel></rss>
    """
    items = parse_gnews_rss_xml(rss, limit=5)
    assert len(items) == 2
    assert items[0]["sentiment"] == "BULLISH"
    assert items[1]["sentiment"] == "BEARISH"
    assert classify_headline_sentiment("Gold trades flat ahead of session")[0] == "NEUTRAL"

    svc = XauNewsService(news_dir=tmp_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    ev = svc.add_custom_event(title="Manual CPI Test", time_iso=now_iso, impact="HIGH")
    assert ev["event_id"].startswith("CUSTOM-")
    assert svc.delete_custom_event(ev["event_id"]) is True
