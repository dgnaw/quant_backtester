"""Configuration models for the On-Demand MT5 Auto-Trading Bot (Exness Cent calibrated)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import re
from typing import Any

_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class BotMode(Enum):
    """Execution mode for AutoBotRunner."""

    PAPER = "PAPER"
    DEMO = "DEMO"
    LIVE = "LIVE"


def _validate_hhmm(value: str, field_name: str) -> str:
    text = str(value or "").strip()
    if not _HHMM_RE.match(text):
        raise ValueError(
            f"{field_name} must be in 24h 'HH:MM' format (00:00-23:59), got {value!r}."
        )
    return text


def _ensure_finite(value: float, field_name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    return val


@dataclass
class SafetyConfig:
    """Hard execution safety limits calibrated for Exness Standard Cent (XAUUSDc / USC)."""

    fixed_lot: float = 0.01
    max_open_positions: int = 1
    max_daily_loss_pct: float = 5.0
    max_daily_trades: int = 4
    max_spread_points: float = 450.0
    magic_number: int = 202612
    deviation_points: int = 150
    allow_live_real_money: bool = False
    no_chase_on_start: bool = True
    use_trading_window: bool = False
    window_start_vn: str = "14:00"
    window_end_vn: str = "22:30"
    auto_flatten_at_end: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        self.fixed_lot = _ensure_finite(self.fixed_lot, "fixed_lot")
        if self.fixed_lot < 0.01:
            raise ValueError(f"fixed_lot must be >= 0.01, got {self.fixed_lot}.")

        self.max_open_positions = int(self.max_open_positions)
        if self.max_open_positions < 1:
            raise ValueError(
                f"max_open_positions must be >= 1, got {self.max_open_positions}."
            )

        self.max_daily_loss_pct = _ensure_finite(
            self.max_daily_loss_pct, "max_daily_loss_pct"
        )
        if self.max_daily_loss_pct <= 0.0 or self.max_daily_loss_pct > 100.0:
            raise ValueError(
                f"max_daily_loss_pct must be in (0, 100], got {self.max_daily_loss_pct}."
            )

        self.max_daily_trades = int(self.max_daily_trades)
        if self.max_daily_trades < 1:
            raise ValueError(
                f"max_daily_trades must be >= 1, got {self.max_daily_trades}."
            )

        self.max_spread_points = _ensure_finite(
            self.max_spread_points, "max_spread_points"
        )
        if self.max_spread_points < 0.0:
            raise ValueError(
                f"max_spread_points must be >= 0, got {self.max_spread_points}."
            )

        self.magic_number = int(self.magic_number)
        if self.magic_number < 0:
            raise ValueError(f"magic_number must be >= 0, got {self.magic_number}.")

        self.deviation_points = int(self.deviation_points)
        if self.deviation_points < 0:
            raise ValueError(
                f"deviation_points must be >= 0, got {self.deviation_points}."
            )

        self.allow_live_real_money = bool(self.allow_live_real_money)
        self.no_chase_on_start = bool(self.no_chase_on_start)
        self.use_trading_window = bool(self.use_trading_window)
        self.window_start_vn = _validate_hhmm(self.window_start_vn, "window_start_vn")
        self.window_end_vn = _validate_hhmm(self.window_end_vn, "window_end_vn")
        self.auto_flatten_at_end = bool(self.auto_flatten_at_end)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SafetyConfig":
        if not data:
            return cls()
        defaults = cls()
        return cls(
            fixed_lot=float(data.get("fixed_lot", defaults.fixed_lot)),
            max_open_positions=int(
                data.get("max_open_positions", defaults.max_open_positions)
            ),
            max_daily_loss_pct=float(
                data.get("max_daily_loss_pct", defaults.max_daily_loss_pct)
            ),
            max_daily_trades=int(
                data.get("max_daily_trades", defaults.max_daily_trades)
            ),
            max_spread_points=float(
                data.get("max_spread_points", defaults.max_spread_points)
            ),
            magic_number=int(data.get("magic_number", defaults.magic_number)),
            deviation_points=int(
                data.get("deviation_points", defaults.deviation_points)
            ),
            allow_live_real_money=bool(
                data.get("allow_live_real_money", defaults.allow_live_real_money)
            ),
            no_chase_on_start=bool(
                data.get("no_chase_on_start", defaults.no_chase_on_start)
            ),
            use_trading_window=bool(
                data.get("use_trading_window", defaults.use_trading_window)
            ),
            window_start_vn=str(data.get("window_start_vn", defaults.window_start_vn)),
            window_end_vn=str(data.get("window_end_vn", defaults.window_end_vn)),
            auto_flatten_at_end=bool(
                data.get("auto_flatten_at_end", defaults.auto_flatten_at_end)
            ),
        )


@dataclass
class BotConfig:
    """Top-level configuration for the On-Demand Auto-Trading Bot."""

    mode: BotMode = BotMode.PAPER
    dataset_id: str = "sqlite:XAUUSD_M15"
    mt5_symbol: str = "XAUUSDc"
    policy_id: str = ""
    sl_pct: float = 0.0045
    tp_pct: float = 0.011
    enable_news_guard: bool = True
    news_before_min: int = 30
    news_after_min: int = 20
    enable_meta_labeling: bool = True
    use_atr_sl_tp: bool = False
    poll_interval_sec: int = 30
    notify_telegram: bool = True
    paper_initial_balance_usc: float = 1000.0
    paper_currency: str = "USC"
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.mode, str):
            try:
                self.mode = BotMode(self.mode.strip().upper())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid mode {self.mode!r}; expected one of {[m.value for m in BotMode]}."
                ) from exc
        elif not isinstance(self.mode, BotMode):
            raise ValueError(f"mode must be BotMode or str, got {type(self.mode).__name__}.")

        self.dataset_id = str(self.dataset_id or "").strip()
        if not self.dataset_id:
            raise ValueError("dataset_id cannot be empty.")

        self.mt5_symbol = str(self.mt5_symbol or "").strip()
        if not self.mt5_symbol:
            raise ValueError("mt5_symbol cannot be empty.")

        self.policy_id = str(self.policy_id or "").strip()

        self.sl_pct = _ensure_finite(self.sl_pct, "sl_pct")
        if self.sl_pct <= 0.0:
            raise ValueError(f"sl_pct must be > 0, got {self.sl_pct}.")

        self.tp_pct = _ensure_finite(self.tp_pct, "tp_pct")
        if self.tp_pct <= 0.0:
            raise ValueError(f"tp_pct must be > 0, got {self.tp_pct}.")

        self.enable_news_guard = bool(self.enable_news_guard)
        self.news_before_min = int(self.news_before_min)
        self.news_after_min = int(self.news_after_min)
        if self.news_before_min < 0 or self.news_after_min < 0:
            raise ValueError("news_before_min and news_after_min must be >= 0.")

        self.enable_meta_labeling = bool(self.enable_meta_labeling)
        self.use_atr_sl_tp = bool(self.use_atr_sl_tp)

        self.poll_interval_sec = int(self.poll_interval_sec)
        if self.poll_interval_sec < 1:
            raise ValueError(
                f"poll_interval_sec must be >= 1, got {self.poll_interval_sec}."
            )

        self.notify_telegram = bool(self.notify_telegram)

        self.paper_initial_balance_usc = _ensure_finite(
            self.paper_initial_balance_usc, "paper_initial_balance_usc"
        )
        if self.paper_initial_balance_usc <= 0.0:
            raise ValueError(
                f"paper_initial_balance_usc must be > 0, got {self.paper_initial_balance_usc}."
            )

        self.paper_currency = str(self.paper_currency or "USC").strip().upper()
        if not self.paper_currency:
            raise ValueError("paper_currency cannot be empty.")

        if isinstance(self.safety, dict):
            self.safety = SafetyConfig.from_dict(self.safety)
        elif not isinstance(self.safety, SafetyConfig):
            raise ValueError(
                f"safety must be SafetyConfig or dict, got {type(self.safety).__name__}."
            )
        self.safety.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "dataset_id": self.dataset_id,
            "mt5_symbol": self.mt5_symbol,
            "policy_id": self.policy_id,
            "sl_pct": self.sl_pct,
            "tp_pct": self.tp_pct,
            "enable_news_guard": self.enable_news_guard,
            "news_before_min": self.news_before_min,
            "news_after_min": self.news_after_min,
            "enable_meta_labeling": self.enable_meta_labeling,
            "use_atr_sl_tp": self.use_atr_sl_tp,
            "poll_interval_sec": self.poll_interval_sec,
            "notify_telegram": self.notify_telegram,
            "paper_initial_balance_usc": self.paper_initial_balance_usc,
            "paper_currency": self.paper_currency,
            "safety": self.safety.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BotConfig":
        if not data:
            return cls()
        defaults = cls()
        raw_mode = data.get("mode", defaults.mode.value)
        mode = raw_mode if isinstance(raw_mode, BotMode) else BotMode(str(raw_mode).strip().upper())

        raw_safety = data.get("safety")
        if isinstance(raw_safety, SafetyConfig):
            safety = SafetyConfig.from_dict(raw_safety.to_dict())
        elif isinstance(raw_safety, dict):
            safety = SafetyConfig.from_dict(raw_safety)
        else:
            safety = SafetyConfig()

        return cls(
            mode=mode,
            dataset_id=str(data.get("dataset_id", defaults.dataset_id)),
            mt5_symbol=str(data.get("mt5_symbol", defaults.mt5_symbol)),
            policy_id=str(data.get("policy_id", defaults.policy_id)),
            sl_pct=float(data.get("sl_pct", defaults.sl_pct)),
            tp_pct=float(data.get("tp_pct", defaults.tp_pct)),
            enable_news_guard=bool(
                data.get("enable_news_guard", defaults.enable_news_guard)
            ),
            news_before_min=int(data.get("news_before_min", defaults.news_before_min)),
            news_after_min=int(data.get("news_after_min", defaults.news_after_min)),
            enable_meta_labeling=bool(
                data.get("enable_meta_labeling", defaults.enable_meta_labeling)
            ),
            use_atr_sl_tp=bool(data.get("use_atr_sl_tp", defaults.use_atr_sl_tp)),
            poll_interval_sec=int(
                data.get("poll_interval_sec", defaults.poll_interval_sec)
            ),
            notify_telegram=bool(data.get("notify_telegram", defaults.notify_telegram)),
            paper_initial_balance_usc=float(
                data.get(
                    "paper_initial_balance_usc", defaults.paper_initial_balance_usc
                )
            ),
            paper_currency=str(data.get("paper_currency", defaults.paper_currency)),
            safety=safety,
        )

    def merged_with(self, updates: dict[str, Any]) -> "BotConfig":
        """Return a validated copy applying a partial dictionary update."""
        base = self.to_dict()
        for key, value in (updates or {}).items():
            if key == "safety" and isinstance(value, dict):
                merged_safety = dict(base["safety"])
                merged_safety.update(value)
                base["safety"] = merged_safety
            elif key in base["safety"] and "safety" not in updates:
                base["safety"][key] = value
            elif key in base:
                base[key] = value
        return BotConfig.from_dict(base)
