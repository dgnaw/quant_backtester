"""XAUUSD News Guard (USD High-Impact Calendar) & Daily Gold News Brief service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import time
from typing import Any
import urllib.request
import uuid
import xml.etree.ElementTree as ET

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
GNEWS_XAU_URL = "https://news.google.com/rss/search?q=XAUUSD+OR+%22gold+price%22+Fed&hl=en-US&gl=US&ceid=US:en"

VN_TZ = timezone(timedelta(hours=7))

_BULLISH_KEYWORDS = (
    "surge",
    "surges",
    "rally",
    "rallies",
    "jumps",
    "soars",
    "gains",
    "record high",
    "safe-haven",
    "safe haven",
    "rate cut",
    "dovish",
    "geopolitical",
    "inflation",
    "weaker dollar",
    "dollar falls",
    "bullish",
    "climbs",
    "rebounds",
)

_BEARISH_KEYWORDS = (
    "plunge",
    "plunges",
    "drop",
    "drops",
    "falls",
    "slides",
    "tumbles",
    "surrenders",
    "slumps",
    "hawkish",
    "rate hike",
    "strong dollar",
    "dollar rises",
    "yields rise",
    "bearish",
    "retreats",
    "selloff",
    "sell-off",
)


def classify_headline_sentiment(title: str) -> tuple[str, int]:
    """Return ('BULLISH'|'BEARISH'|'NEUTRAL', score) for a gold-related headline."""
    low = str(title or "").lower()
    bull = sum(1 for kw in _BULLISH_KEYWORDS if kw in low)
    bear = sum(1 for kw in _BEARISH_KEYWORDS if kw in low)
    score = bull - bear
    if score > 0:
        return "BULLISH", score
    if score < 0:
        return "BEARISH", score
    return "NEUTRAL", 0


def parse_ff_calendar_json(raw_text: str) -> list[dict[str, Any]]:
    """Parse ForexFactory weekly JSON feed into normalized USD High/Medium events."""
    items = json.loads(raw_text)
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(items):
        if not isinstance(row, dict):
            continue
        country = str(row.get("country") or "").upper()
        impact = str(row.get("impact") or "").strip()
        if country != "USD" or impact not in {"High", "Medium"}:
            continue
        raw_dt = str(row.get("date") or "").strip()
        if not raw_dt:
            continue
        try:
            dt = datetime.fromisoformat(raw_dt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt_utc = dt.astimezone(timezone.utc)
            dt_vn = dt_utc.astimezone(VN_TZ)
        except Exception:
            continue
        out.append(
            {
                "event_id": f"FF-{idx}-{int(dt_utc.timestamp())}",
                "source": "FOREXFACTORY",
                "country": country,
                "impact": impact.upper(),
                "title": str(row.get("title") or "USD Event").strip(),
                "time_utc": dt_utc.isoformat(),
                "time_vn": dt_vn.strftime("%Y-%m-%d %H:%M"),
                "unix_time": int(dt_utc.timestamp()),
                "forecast": str(row.get("forecast") or "").strip(),
                "previous": str(row.get("previous") or "").strip(),
                "is_custom": False,
            }
        )
    out.sort(key=lambda x: x["unix_time"])
    return out


def parse_gnews_rss_xml(raw_xml: str, limit: int = 10) -> list[dict[str, Any]]:
    """Parse Google News RSS XML into normalized gold headlines with sentiment labels."""
    root = ET.fromstring(raw_xml)
    out: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        link = (item.findtext("link") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        time_utc = ""
        time_vn = ""
        unix_time = 0
        if pub_raw:
            try:
                dt = parsedate_to_datetime(pub_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                dt_utc = dt.astimezone(timezone.utc)
                time_utc = dt_utc.isoformat()
                time_vn = dt_utc.astimezone(VN_TZ).strftime("%m-%d %H:%M")
                unix_time = int(dt_utc.timestamp())
            except Exception:
                pass
        sent, score = classify_headline_sentiment(title)
        out.append(
            {
                "title": title,
                "link": link,
                "source": source_name,
                "time_utc": time_utc,
                "time_vn": time_vn,
                "unix_time": unix_time,
                "sentiment": sent,
                "sentiment_score": score,
            }
        )
        if len(out) >= max(1, int(limit)):
            break
    out.sort(key=lambda x: x["unix_time"], reverse=True)
    return out


def evaluate_news_guard(
    events: list[dict[str, Any]],
    *,
    now_utc: datetime | None = None,
    before_min: int = 30,
    after_min: int = 20,
    include_medium: bool = False,
) -> dict[str, Any]:
    """Evaluate whether trading should be paused around high-impact USD news."""
    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    now_ts = int(now.timestamp())
    b_sec = max(0, int(before_min)) * 60
    a_sec = max(0, int(after_min)) * 60
    allowed_impacts = {"HIGH", "MEDIUM"} if include_medium else {"HIGH"}

    relevant = [e for e in (events or []) if str(e.get("impact") or "").upper() in allowed_impacts and e.get("unix_time")]
    active_events: list[dict[str, Any]] = []
    upcoming_events: list[dict[str, Any]] = []

    for ev in relevant:
        ev_ts = int(ev["unix_time"])
        diff_sec = ev_ts - now_ts  # positive = future, negative = past
        if -a_sec <= diff_sec <= b_sec:
            active_events.append({**ev, "minutes_to_event": round(diff_sec / 60.0, 1)})
        elif b_sec < diff_sec <= 120 * 60:
            upcoming_events.append({**ev, "minutes_to_event": round(diff_sec / 60.0, 1)})

    active_events.sort(key=lambda x: abs(x["minutes_to_event"]))
    upcoming_events.sort(key=lambda x: x["minutes_to_event"])

    next_event = None
    future_all = sorted(
        [{**e, "minutes_to_event": round((int(e["unix_time"]) - now_ts) / 60.0, 1)} for e in relevant if int(e["unix_time"]) >= now_ts - a_sec],
        key=lambda x: x["unix_time"],
    )
    if future_all:
        next_event = future_all[0]

    if active_events:
        top = active_events[0]
        mins = top["minutes_to_event"]
        when_str = f"còn {abs(mins):.0f} phút nữa ra tin" if mins > 0 else f"vừa ra tin cách đây {abs(mins):.0f} phút"
        return {
            "status": "ACTIVE_LOCK",
            "should_block_entry": True,
            "before_min": int(before_min),
            "after_min": int(after_min),
            "active_event": top,
            "next_event": top,
            "message": f"ĐANG TRONG VÙNG TIN ĐỎ USD: '{top['title']}' ({top.get('time_vn', '')} VN, {when_str}) — tạm khóa vào lệnh mới để né bão quét râu.",
        }

    if upcoming_events:
        top = upcoming_events[0]
        return {
            "status": "UPCOMING_WARN",
            "should_block_entry": False,
            "before_min": int(before_min),
            "after_min": int(after_min),
            "active_event": None,
            "next_event": top,
            "message": f"SẮP CÓ TIN ĐỎ USD: '{top['title']}' lúc {top.get('time_vn', '')} VN (còn ~{top['minutes_to_event']:.0f} phút). Cân nhắc giảm rủi ro hoặc siết SL.",
        }

    next_msg = (
        f"Tin đỏ USD kế tiếp: '{next_event['title']}' lúc {next_event.get('time_vn', '')} VN."
        if next_event is not None
        else "Không có tin đỏ USD nào trong phần còn lại của tuần."
    )
    return {
        "status": "CLEAR",
        "should_block_entry": False,
        "before_min": int(before_min),
        "after_min": int(after_min),
        "active_event": None,
        "next_event": next_event,
        "message": f"An toàn tin tức — không có tin đỏ USD trong vòng {before_min}p tới. {next_msg}",
    }


def _http_get_text(url: str, timeout: float = 8.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 QuantBacktester/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


class XauNewsService:
    """Disk-cached XAUUSD calendar + RSS headline provider with manual custom events."""

    def __init__(self, news_dir: Path | str | None = None, cache_ttl_sec: int = 1800) -> None:
        self._dir = (
            Path(news_dir)
            if news_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "news"
        )
        self._cache_path = self._dir / "xauusd_news_cache.json"
        self._custom_path = self._dir / "custom_events.json"
        self._ttl = max(60, int(cache_ttl_sec))

    def _load_custom_events(self) -> list[dict[str, Any]]:
        if not self._custom_path.exists():
            return []
        try:
            data = json.loads(self._custom_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_custom_events(self, events: list[dict[str, Any]]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._custom_path.write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf-8")

    def add_custom_event(self, *, title: str, time_iso: str, impact: str = "HIGH") -> dict[str, Any]:
        clean_title = str(title or "").strip()
        if not clean_title:
            raise ValueError("Tên sự kiện tin tức không được rỗng.")
        dt = datetime.fromisoformat(str(time_iso).strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=VN_TZ)
        dt_utc = dt.astimezone(timezone.utc)
        dt_vn = dt_utc.astimezone(VN_TZ)
        imp = str(impact or "HIGH").strip().upper()
        if imp not in {"HIGH", "MEDIUM"}:
            imp = "HIGH"
        ev = {
            "event_id": f"CUSTOM-{uuid.uuid4().hex[:8].upper()}",
            "source": "CUSTOM",
            "country": "USD",
            "impact": imp,
            "title": clean_title,
            "time_utc": dt_utc.isoformat(),
            "time_vn": dt_vn.strftime("%Y-%m-%d %H:%M"),
            "unix_time": int(dt_utc.timestamp()),
            "forecast": "",
            "previous": "",
            "is_custom": True,
        }
        items = self._load_custom_events()
        items.append(ev)
        self._save_custom_events(items)
        return ev

    def delete_custom_event(self, event_id: str) -> bool:
        items = self._load_custom_events()
        new_items = [e for e in items if str(e.get("event_id")) != str(event_id)]
        if len(new_items) == len(items):
            raise KeyError(f"Không tìm thấy sự kiện thủ công '{event_id}'.")
        self._save_custom_events(new_items)
        return True

    def _load_cache(self) -> dict[str, Any] | None:
        if not self._cache_path.exists():
            return None
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def get_brief(
        self,
        *,
        force_refresh: bool = False,
        before_min: int = 30,
        after_min: int = 20,
        include_medium: bool = False,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        cached = self._load_cache()
        now_ts = time.time()
        cache_fresh = cached is not None and (now_ts - float(cached.get("fetched_unix", 0.0))) < self._ttl

        calendar_events: list[dict[str, Any]] = list(cached.get("calendar_events", [])) if cached else []
        headlines: list[dict[str, Any]] = list(cached.get("headlines", [])) if cached else []
        errors: list[str] = []
        fetched_at = cached.get("fetched_at", "") if cached else ""

        if force_refresh or not cache_fresh:
            updated_any = False
            try:
                raw_cal = _http_get_text(FF_CALENDAR_URL, timeout=8.0)
                calendar_events = parse_ff_calendar_json(raw_cal)
                updated_any = True
            except Exception as exc:
                errors.append(f"Lịch kinh tế: {type(exc).__name__}")

            try:
                raw_rss = _http_get_text(GNEWS_XAU_URL, timeout=8.0)
                headlines = parse_gnews_rss_xml(raw_rss, limit=10)
                updated_any = True
            except Exception as exc:
                errors.append(f"Tin XAUUSD: {type(exc).__name__}")

            if updated_any:
                fetched_at = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S VN")
                self._dir.mkdir(parents=True, exist_ok=True)
                self._cache_path.write_text(
                    json.dumps(
                        {
                            "fetched_unix": now_ts,
                            "fetched_at": fetched_at,
                            "calendar_events": calendar_events,
                            "headlines": headlines,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

        # Merge automatic calendar events + user custom events
        all_events = sorted(calendar_events + self._load_custom_events(), key=lambda x: int(x.get("unix_time", 0)))
        guard = evaluate_news_guard(
            all_events,
            now_utc=now_utc,
            before_min=before_min,
            after_min=after_min,
            include_medium=include_medium,
        )

        # Aggregate daily headline sentiment
        bull_cnt = sum(1 for h in headlines if h.get("sentiment") == "BULLISH")
        bear_cnt = sum(1 for h in headlines if h.get("sentiment") == "BEARISH")
        net_sent = bull_cnt - bear_cnt
        sent_label = "HỖ TRỢ TĂNG (BULLISH)" if net_sent > 0 else ("ÁP LỰC GIẢM (BEARISH)" if net_sent < 0 else "TRUNG TÍNH (NEUTRAL)")

        return {
            "fetched_at": fetched_at or "Chưa đồng bộ",
            "errors": errors,
            "news_guard": guard,
            "calendar_events": all_events,
            "headlines": headlines[:8],
            "sentiment_summary": {
                "label": sent_label,
                "bullish_count": bull_cnt,
                "bearish_count": bear_cnt,
                "neutral_count": max(0, len(headlines) - bull_cnt - bear_cnt),
                "net_score": net_sent,
            },
        }
