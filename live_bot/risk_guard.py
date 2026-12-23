"""Hard execution safety guardrails and daily bot state persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

from .config import BotConfig, BotMode

VN_TZ = timezone(timedelta(hours=7))


def _utc_now(now_utc: datetime | None = None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _parse_bar_timestamp(ts_str: str | None) -> datetime | None:
    text = str(ts_str or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _bar_equal(a: str | None, b: str | None) -> bool:
    sa = str(a or "").strip()
    sb = str(b or "").strip()
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    da = _parse_bar_timestamp(sa)
    db = _parse_bar_timestamp(sb)
    if da is not None and db is not None:
        return da == db
    return False


def _bar_le(a: str | None, b: str | None) -> bool:
    sa = str(a or "").strip()
    sb = str(b or "").strip()
    if not sa or not sb:
        return False
    da = _parse_bar_timestamp(sa)
    db = _parse_bar_timestamp(sb)
    if da is not None and db is not None:
        return da <= db
    return sa <= sb


def _hhmm_to_minutes(hhmm: str) -> int:
    hh, mm = hhmm.strip().split(":")
    return int(hh) * 60 + int(mm)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        path.write_text(text, encoding="utf-8")


@dataclass
class RiskDecision:
    """Result of evaluating all hard safety rules before order entry."""

    allowed: bool
    code: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DailyBotState:
    """Persistent daily counters & execution idempotency state."""

    date_utc: str
    trades_today: int = 0
    realized_pnl_today: float = 0.0
    last_executed_bar_time: str = ""
    halted_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, fallback_date_utc: str) -> "DailyBotState":
        if not isinstance(data, dict):
            return cls(date_utc=fallback_date_utc)
        return cls(
            date_utc=str(data.get("date_utc") or fallback_date_utc),
            trades_today=int(data.get("trades_today") or 0),
            realized_pnl_today=float(data.get("realized_pnl_today") or 0.0),
            last_executed_bar_time=str(data.get("last_executed_bar_time") or ""),
            halted_reason=str(data.get("halted_reason") or ""),
        )


class SafetyRiskGuard:
    """Enforces all hard safety guards before live/demo/paper order submission."""

    def __init__(self, bot_dir: Path | str) -> None:
        self.bot_dir = Path(bot_dir)
        self.state_path = self.bot_dir / "bot_state.json"
        self.kill_flag_path = self.bot_dir / "STOP_BOT.flag"

    def is_kill_switch_active(self) -> bool:
        return self.kill_flag_path.exists()

    def activate_kill_switch(
        self, reason: str = "MANUAL_KILL_SWITCH", now_utc: datetime | None = None
    ) -> DailyBotState:
        now = _utc_now(now_utc)
        self.bot_dir.mkdir(parents=True, exist_ok=True)
        self.kill_flag_path.write_text(
            json.dumps(
                {"reason": str(reason), "activated_at_utc": now.isoformat()},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        state = self.get_state(now_utc=now)
        state.halted_reason = str(reason)
        self._save_state(state)
        return state

    def clear_kill_switch(self, now_utc: datetime | None = None) -> DailyBotState:
        try:
            self.kill_flag_path.unlink(missing_ok=True)
        except OSError:
            pass
        state = self.get_state(now_utc=now_utc)
        if state.halted_reason:
            state.halted_reason = ""
            self._save_state(state)
        return state

    def get_state(self, now_utc: datetime | None = None) -> DailyBotState:
        now = _utc_now(now_utc)
        today_utc = now.strftime("%Y-%m-%d")
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                state = DailyBotState.from_dict(raw, fallback_date_utc=today_utc)
            except Exception:
                state = DailyBotState(date_utc=today_utc)
        else:
            state = DailyBotState(date_utc=today_utc)

        if state.date_utc != today_utc:
            state.date_utc = today_utc
            state.trades_today = 0
            state.realized_pnl_today = 0.0
            state.halted_reason = ""
            self._save_state(state)

        return state

    def _save_state(self, state: DailyBotState) -> None:
        _write_json_atomic(self.state_path, state.to_dict())

    def record_entry(
        self, bar_time: str, now_utc: datetime | None = None
    ) -> DailyBotState:
        state = self.get_state(now_utc=now_utc)
        state.trades_today += 1
        state.last_executed_bar_time = str(bar_time or "").strip()
        self._save_state(state)
        return state

    def record_close(
        self, realized_pnl: float, now_utc: datetime | None = None
    ) -> DailyBotState:
        state = self.get_state(now_utc=now_utc)
        state.realized_pnl_today = round(state.realized_pnl_today + float(realized_pnl), 6)
        self._save_state(state)
        return state

    @staticmethod
    def is_within_trading_window(
        cfg: BotConfig, now_utc: datetime | None = None
    ) -> bool:
        if not cfg.safety.use_trading_window:
            return True
        now_vn = _utc_now(now_utc).astimezone(VN_TZ)
        cur_min = now_vn.hour * 60 + now_vn.minute
        start_min = _hhmm_to_minutes(cfg.safety.window_start_vn)
        end_min = _hhmm_to_minutes(cfg.safety.window_end_vn)

        if start_min <= end_min:
            return start_min <= cur_min <= end_min
        # Overnight range (e.g. 14:00 -> 02:00 VN)
        return cur_min >= start_min or cur_min <= end_min

    def is_outside_window_for_flatten(
        self, cfg: BotConfig, now_utc: datetime | None = None
    ) -> bool:
        if not cfg.safety.use_trading_window or not cfg.safety.auto_flatten_at_end:
            return False
        return not self.is_within_trading_window(cfg, now_utc=now_utc)

    def evaluate_entry(
        self,
        cfg: BotConfig,
        *,
        signal_bar_time: str,
        account_status: dict[str, Any] | None = None,
        open_bot_positions: list[dict[str, Any]] | None = None,
        spread_points: float | None = None,
        started_bar_time: str | None = None,
        floating_pnl: float | None = None,
        now_utc: datetime | None = None,
    ) -> RiskDecision:
        """Evaluate all hard safety rules in strict priority order."""
        now = _utc_now(now_utc)
        acct = account_status or {}
        positions = list(open_bot_positions or [])

        # 1. Kill-Switch flag file or active persisted halt
        if self.is_kill_switch_active():
            return RiskDecision(
                allowed=False,
                code="KILL_SWITCH_ACTIVE",
                reason=f"Kill-switch flag is active ({self.kill_flag_path.name}).",
            )

        state = self.get_state(now_utc=now)
        if state.halted_reason:
            halt_code = (
                "MAX_DAILY_LOSS"
                if state.halted_reason == "MAX_DAILY_LOSS"
                else "BOT_HALTED"
            )
            return RiskDecision(
                allowed=False,
                code=halt_code,
                reason=f"Bot is halted for today: {state.halted_reason}.",
            )

        # 2. Account Mode Lock (DEMO vs REAL / LIVE 2-step explicit lock)
        acct_trade_mode = str(acct.get("account_trade_mode") or "").strip().upper()
        if cfg.mode == BotMode.DEMO and acct_trade_mode != "DEMO":
            return RiskDecision(
                allowed=False,
                code="ACCOUNT_MODE_MISMATCH",
                reason=(
                    f"Bot is configured for DEMO mode but broker account trade mode is "
                    f"'{acct_trade_mode or 'UNKNOWN'}' (expected 'DEMO')."
                ),
            )
        if cfg.mode == BotMode.LIVE and not cfg.safety.allow_live_real_money:
            return RiskDecision(
                allowed=False,
                code="LIVE_LOCK_DISABLED",
                reason="LIVE mode is blocked because safety.allow_live_real_money is False.",
            )

        # 3. Trading Window check (Asia/Ho_Chi_Minh UTC+7, supports overnight wrap)
        if cfg.safety.use_trading_window and not self.is_within_trading_window(
            cfg, now_utc=now
        ):
            now_vn = now.astimezone(VN_TZ).strftime("%H:%M")
            return RiskDecision(
                allowed=False,
                code="OUTSIDE_TRADING_WINDOW",
                reason=(
                    f"Current VN time {now_vn} is outside allowed trading window "
                    f"[{cfg.safety.window_start_vn}, {cfg.safety.window_end_vn}]."
                ),
            )

        # 4. Idempotency / Dedup (never enter twice on the same bar)
        if _bar_equal(signal_bar_time, state.last_executed_bar_time):
            return RiskDecision(
                allowed=False,
                code="DUPLICATE_BAR",
                reason=f"Order already executed on bar {signal_bar_time}.",
            )

        # 5. No Chase on Start (never enter on pre-start / stale bar signals)
        if (
            cfg.safety.no_chase_on_start
            and started_bar_time
            and signal_bar_time
            and _bar_le(signal_bar_time, started_bar_time)
        ):
            return RiskDecision(
                allowed=False,
                code="STALE_PRE_START_SIGNAL",
                reason=(
                    f"Signal bar {signal_bar_time} <= start baseline {started_bar_time} "
                    f"(no_chase_on_start=True)."
                ),
            )

        # 6. Max Open Positions (scoped to bot positions)
        if len(positions) >= cfg.safety.max_open_positions:
            return RiskDecision(
                allowed=False,
                code="MAX_OPEN_POSITIONS",
                reason=(
                    f"Open bot positions ({len(positions)}) reached limit "
                    f"max_open_positions={cfg.safety.max_open_positions}."
                ),
            )

        # 7. Max Daily Trades & Max Daily Loss Circuit Breaker
        if state.trades_today >= cfg.safety.max_daily_trades:
            return RiskDecision(
                allowed=False,
                code="MAX_DAILY_TRADES",
                reason=(
                    f"Daily trade count ({state.trades_today}) reached limit "
                    f"max_daily_trades={cfg.safety.max_daily_trades}."
                ),
            )

        account_balance = float(acct.get("balance") or 0.0)
        if floating_pnl is not None:
            eff_floating = float(floating_pnl)
        elif acct.get("floating_pnl") is not None:
            eff_floating = float(acct["floating_pnl"])
        elif positions:
            eff_floating = sum(
                float(p.get("profit", p.get("floating_pnl", 0.0)) or 0.0)
                for p in positions
            )
        elif acct.get("equity") is not None and acct.get("balance") is not None:
            eff_floating = float(acct["equity"]) - float(acct["balance"])
        else:
            eff_floating = 0.0

        daily_limit = account_balance * (cfg.safety.max_daily_loss_pct / 100.0)
        net_daily_pnl = state.realized_pnl_today + eff_floating
        if account_balance > 0.0 and net_daily_pnl <= -daily_limit:
            state.halted_reason = "MAX_DAILY_LOSS"
            self._save_state(state)
            return RiskDecision(
                allowed=False,
                code="MAX_DAILY_LOSS",
                reason=(
                    f"Daily PnL ({net_daily_pnl:+.4f}) breached -{cfg.safety.max_daily_loss_pct:.2f}% "
                    f"limit (-{daily_limit:.4f} on balance {account_balance:.4f}). Bot halted for UTC day."
                ),
            )

        # 8. Max Spread Guard
        eff_spread = (
            float(spread_points)
            if spread_points is not None
            else (
                float(acct["spread_points"])
                if acct.get("spread_points") is not None
                else None
            )
        )
        if eff_spread is not None and eff_spread > cfg.safety.max_spread_points:
            return RiskDecision(
                allowed=False,
                code="SPREAD_TOO_WIDE",
                reason=(
                    f"Current spread ({eff_spread:.1f} pts) exceeds "
                    f"max_spread_points={cfg.safety.max_spread_points:.1f}."
                ),
            )

        return RiskDecision(allowed=True, code="OK", reason="All safety guards passed.")
