"""On-Demand Auto-Trading Bot runner coordinating live scanning, safety guards, broker execution, and audit logs."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import inspect
import json
from pathlib import Path
import threading
from typing import Any, Callable

from .broker_mt5 import MT5BrokerGateway, find_mt5_python_executable
from .broker_paper import PaperBrokerGateway
from .config import BotConfig, BotMode
from .risk_guard import SafetyRiskGuard, _parse_bar_timestamp

_EXIT_SIGNAL_TYPES = frozenset(
    {"EXIT", "EXIT_LONG", "EXIT_SHORT", "CLOSE", "CLOSE_LONG", "CLOSE_SHORT"}
)


def _exit_side_from_signal(sig_type: str | None) -> str | None:
    st = str(sig_type or "").strip().upper()
    if st in {"EXIT_LONG", "CLOSE_LONG"}:
        return "LONG"
    if st in {"EXIT_SHORT", "CLOSE_SHORT"}:
        return "SHORT"
    return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        path.write_text(text, encoding="utf-8")


class AutoBotRunner:
    """Thread-safe controller for On-Demand Paper/Demo/Live automated trading."""

    def __init__(
        self,
        adapter: Any,
        bot_dir: Path | str | None = None,
        broker_factory: Callable[..., Any] | None = None,
        *,
        now_fn: Callable[[], datetime] | None = None,
        telegram_sender: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.adapter = adapter
        self.bot_dir = (
            Path(bot_dir)
            if bot_dir is not None
            else Path(__file__).resolve().parents[1] / "reports" / "live_bot"
        )
        self.bot_dir.mkdir(parents=True, exist_ok=True)
        self._config_path = self.bot_dir / "bot_config.json"
        self._audit_path = self.bot_dir / "bot_audit.jsonl"
        self._broker_factory = broker_factory
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._telegram_sender = telegram_sender

        self.risk_guard = SafetyRiskGuard(self.bot_dir)
        self._config = self._load_config()
        self._broker: Any | None = None

        self._state_lock = threading.RLock()
        self._tick_lock = threading.RLock()
        self._audit_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._running = False
        self._stopping_soft = False
        self._started_at: str | None = None
        self._started_bar_time: str | None = None
        self._last_tick_at: str | None = None
        self._last_signal: dict[str, Any] | None = None
        self._last_decision: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._tick_count = 0

    def _now_utc(self) -> datetime:
        dt = self._now_fn()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def _load_config(self) -> BotConfig:
        if self._config_path.exists():
            try:
                raw = json.loads(self._config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return BotConfig.from_dict(raw)
            except Exception:
                pass
        cfg = BotConfig()
        _write_json_atomic(self._config_path, cfg.to_dict())
        return cfg

    def _project_root(self) -> Path:
        ds = getattr(self.adapter, "datasets", None)
        root = getattr(ds, "_root", None)
        if root is not None:
            return Path(root)
        return Path(__file__).resolve().parents[2]

    def _build_broker(self, cfg: BotConfig) -> Any:
        if self._broker_factory is not None:
            try:
                sig = inspect.signature(self._broker_factory)
                if len(sig.parameters) >= 2:
                    return self._broker_factory(cfg, self.bot_dir)
                return self._broker_factory(cfg)
            except TypeError:
                return self._broker_factory(cfg)

        if cfg.mode == BotMode.PAPER:
            return PaperBrokerGateway(
                self.bot_dir,
                initial_balance=cfg.paper_initial_balance_usc,
                currency=cfg.paper_currency,
                symbol=cfg.mt5_symbol,
            )

        return MT5BrokerGateway(
            project_root=self._project_root(),
            symbol=cfg.mt5_symbol,
            expected_mode=cfg.mode,
            allow_live_real_money=cfg.safety.allow_live_real_money,
            magic_number=cfg.safety.magic_number,
            deviation_points=cfg.safety.deviation_points,
        )

    def _get_broker(self) -> Any:
        with self._state_lock:
            if self._broker is None:
                self._broker = self._build_broker(self._config)
            return self._broker

    def _log_audit(
        self,
        event: str,
        message: str,
        *,
        level: str = "INFO",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = {
            "timestamp_utc": self._now_utc().isoformat(),
            "level": str(level).upper(),
            "event": str(event).upper(),
            "mode": self._config.mode.value,
            "message": str(message),
            "details": details or {},
        }
        with self._audit_lock:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def _notify_telegram(self, text: str) -> bool:
        if not self._config.notify_telegram:
            return False
        read_raw = getattr(self.adapter, "_read_telegram_raw", None)
        if not callable(read_raw):
            return False
        try:
            raw = read_raw() or {}
            token = str(raw.get("bot_token") or "").strip()
            chat_id = str(raw.get("chat_id") or "").strip()
            if not token or not chat_id or not bool(raw.get("enabled", True)):
                return False

            sender = self._telegram_sender
            if sender is None:
                from quant_backtester.web.cloud_signal import send_telegram_message

                sender = send_telegram_message
            sender(bot_token=token, chat_id=chat_id, text=text)
            return True
        except Exception as exc:
            self._log_audit(
                "TELEGRAM_ERROR",
                f"Failed to send Telegram notification: {exc}",
                level="WARN",
            )
            return False

    def _resolve_policy_id(self, cfg: BotConfig) -> str:
        if cfg.policy_id:
            return cfg.policy_id
        list_fn = getattr(self.adapter, "list_saved_policies", None)
        if callable(list_fn):
            try:
                saved = list_fn() or []
                if saved and isinstance(saved[0], dict) and saved[0].get("policy_id"):
                    return str(saved[0]["policy_id"])
            except Exception:
                pass
        return ""

    def _build_scan_payload(
        self, cfg: BotConfig, *, refresh_mt5: bool | None = None
    ) -> dict[str, Any]:
        policy_id = self._resolve_policy_id(cfg)
        do_refresh = (
            bool(refresh_mt5)
            if refresh_mt5 is not None
            else (cfg.mode != BotMode.PAPER and cfg.dataset_id.startswith("sqlite:"))
        )
        payload: dict[str, Any] = {
            "dataset_id": cfg.dataset_id,
            "mode": "POLICY_MAP" if policy_id else "SINGLE_STRATEGY",
            "policy_id": policy_id or None,
            "strategy_name": "ema_rsi_pullback",
            "refresh_mt5": do_refresh,
            "enable_news_guard": cfg.enable_news_guard,
            "news_before_min": cfg.news_before_min,
            "news_after_min": cfg.news_after_min,
            "enable_meta_labeling": cfg.enable_meta_labeling,
            "send_telegram": False,
            "engine_config": {
                "stop_loss_pct": cfg.sl_pct,
                "take_profit_pct": cfg.tp_pct,
                "use_atr_sl_tp": cfg.use_atr_sl_tp,
            },
        }
        return payload

    def _detect_baseline_bar_time(self, cfg: BotConfig) -> str | None:
        # 1. Fast path: inspect latest bar directly from DatasetStore if present
        ds = getattr(self.adapter, "datasets", None)
        load_fn = getattr(ds, "load", None)
        if callable(load_fn):
            try:
                df = load_fn(cfg.dataset_id)
                if df is not None and not df.empty and "time" in df.columns:
                    ts = df["time"].iloc[-1]
                    return ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
            except Exception:
                pass

        # 2. Custom adapter hook if provided
        latest_fn = getattr(self.adapter, "get_latest_bar_time", None)
        if callable(latest_fn):
            try:
                val = latest_fn(cfg.dataset_id)
                if val:
                    return str(val)
            except Exception:
                pass

        # 3. Fallback: non-refresh scan via adapter.scan_live_signal
        scan_fn = getattr(self.adapter, "scan_live_signal", None)
        if callable(scan_fn):
            try:
                res = scan_fn(self._build_scan_payload(cfg, refresh_mt5=False))
                bt = (res.get("signal") or {}).get("bar_time")
                if bt:
                    return str(bt)
            except Exception:
                pass
        return None

    def get_config(self) -> dict[str, Any]:
        with self._state_lock:
            return self._config.to_dict()

    def save_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            new_cfg = self._config.merged_with(payload or {})
            if self._running and new_cfg.mode != self._config.mode:
                raise ValueError(
                    "Cannot switch bot mode while bot is running. Stop the bot first before changing mode."
                )
            self._config = new_cfg
            _write_json_atomic(self._config_path, new_cfg.to_dict())
            if not self._running:
                self._broker = None
            self._log_audit(
                "CONFIG_SAVED",
                f"Updated bot config (mode={new_cfg.mode.value}, symbol={new_cfg.mt5_symbol}, lot={new_cfg.safety.fixed_lot}).",
                details={"config": new_cfg.to_dict()},
            )
            return new_cfg.to_dict()

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            cfg = self._config
            broker = self._get_broker()
            now_utc = self._now_utc()

        account: dict[str, Any] = {}
        open_positions: list[dict[str, Any]] = []
        try:
            account = broker.get_account_status(cfg.mt5_symbol)
        except Exception as exc:
            account = {"ok": False, "error": str(exc)}
        try:
            open_positions = broker.get_open_positions(cfg.safety.magic_number)
        except Exception:
            open_positions = []

        daily_state = self.risk_guard.get_state(now_utc=now_utc).to_dict()

        with self._state_lock:
            return {
                "running": self._running,
                "stopping_soft": self._stopping_soft,
                "mode": cfg.mode.value,
                "config": cfg.to_dict(),
                "started_at": self._started_at,
                "started_bar_time": self._started_bar_time,
                "last_tick_at": self._last_tick_at,
                "last_signal": self._last_signal,
                "last_decision": self._last_decision,
                "last_error": self._last_error,
                "tick_count": self._tick_count,
                "kill_switch_active": self.risk_guard.is_kill_switch_active(),
                "daily_state": daily_state,
                "account": account,
                "open_positions": open_positions,
            }

    def start(self, *, started_bar_time: str | None = None) -> dict[str, Any]:
        with self._state_lock:
            if self._running:
                return {
                    "ok": True,
                    "already_running": True,
                    "status": self.get_status(),
                }

            cfg = self._config
            if cfg.mode == BotMode.LIVE and not cfg.safety.allow_live_real_money:
                raise ValueError(
                    "Cannot start bot in LIVE mode while safety.allow_live_real_money is False."
                )

            now_utc = self._now_utc()
            self.risk_guard.clear_kill_switch(now_utc=now_utc)

            broker = self._build_broker(cfg)
            broker.connect()

            if cfg.mode == BotMode.DEMO:
                acct = broker.get_account_status(cfg.mt5_symbol)
                acct_mode = str(acct.get("account_trade_mode") or "").strip().upper()
                if not acct.get("ok") or acct_mode != "DEMO":
                    broker.disconnect()
                    raise ValueError(
                        f"ACCOUNT_MODE_MISMATCH: Bot is in DEMO mode but MT5 account is '{acct_mode or 'UNKNOWN'}'."
                    )

            baseline_bar: str | None = None
            if cfg.safety.no_chase_on_start:
                baseline_bar = (
                    str(started_bar_time)
                    if started_bar_time
                    else self._detect_baseline_bar_time(cfg)
                )

            self._broker = broker
            self._started_bar_time = baseline_bar
            self._started_at = now_utc.isoformat()
            self._last_error = None
            self._stopping_soft = False
            self._running = True
            self._stop_event.clear()

            self._thread = threading.Thread(
                target=self._poll_loop,
                name=f"AutoBotRunner-{cfg.mode.value}",
                daemon=True,
            )
            self._thread.start()

            self._log_audit(
                "BOT_STARTED",
                f"AutoBot started in {cfg.mode.value} mode on {cfg.mt5_symbol} (lot={cfg.safety.fixed_lot}, baseline_bar={baseline_bar or 'NONE'}).",
                details={
                    "mode": cfg.mode.value,
                    "symbol": cfg.mt5_symbol,
                    "started_bar_time": baseline_bar,
                },
            )

        self._notify_telegram(
            f"🤖 <b>AutoBot STARTED ({html.escape(cfg.mode.value)})</b>\n"
            f"Symbol: <code>{html.escape(cfg.mt5_symbol)}</code> · Lot: <code>{cfg.safety.fixed_lot}</code>\n"
            f"SL: <code>{cfg.sl_pct * 100:.2f}%</code> · TP: <code>{cfg.tp_pct * 100:.2f}%</code>"
        )
        return {"ok": True, "already_running": False, "status": self.get_status()}

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            interval = max(1, int(self._config.poll_interval_sec))
            if self._stop_event.wait(timeout=interval):
                break
            if not self._running:
                break
            try:
                self.run_once()
            except Exception as exc:
                with self._state_lock:
                    self._last_error = str(exc)
                self._log_audit(
                    "POLL_ERROR",
                    f"Unhandled error during bot tick: {exc}",
                    level="ERROR",
                )

    def _finalize_stop(self, *, event: str, message: str) -> None:
        thread_to_join: threading.Thread | None = None
        broker_to_close: Any | None = None
        with self._state_lock:
            self._stop_event.set()
            self._running = False
            self._stopping_soft = False
            thread_to_join = self._thread
            self._thread = None
            broker_to_close = self._broker

        if (
            thread_to_join is not None
            and thread_to_join.is_alive()
            and thread_to_join is not threading.current_thread()
        ):
            thread_to_join.join(timeout=2.0)

        if broker_to_close is not None:
            try:
                broker_to_close.disconnect()
            except Exception:
                pass

        self._log_audit(event, message)

    def stop(self, soft: bool = False) -> dict[str, Any]:
        with self._state_lock:
            cfg = self._config
            running = self._running
            broker = self._get_broker()

        if soft and running:
            open_positions = broker.get_open_positions(cfg.safety.magic_number)
            if len(open_positions) > 0:
                with self._state_lock:
                    self._stopping_soft = True
                self._log_audit(
                    "BOT_SOFT_STOP_REQUESTED",
                    f"Soft-stop armed: waiting for {len(open_positions)} open position(s) to close before stopping.",
                    details={"open_positions": len(open_positions)},
                )
                return {
                    "ok": True,
                    "stopping_soft": True,
                    "open_positions": len(open_positions),
                    "status": self.get_status(),
                }

        self._finalize_stop(
            event="BOT_STOPPED",
            message="AutoBot stopped cleanly.",
        )
        return {"ok": True, "stopping_soft": False, "status": self.get_status()}

    def kill_switch(self, reason: str = "MANUAL_KILL_SWITCH") -> dict[str, Any]:
        now_utc = self._now_utc()
        with self._state_lock:
            cfg = self._config
            broker = self._get_broker()

        self.risk_guard.activate_kill_switch(reason=reason, now_utc=now_utc)
        self._stop_event.set()
        with self._state_lock:
            self._running = False
            self._stopping_soft = False
            thread_to_join = self._thread
            self._thread = None

        if (
            thread_to_join is not None
            and thread_to_join.is_alive()
            and thread_to_join is not threading.current_thread()
        ):
            thread_to_join.join(timeout=2.0)

        close_res: dict[str, Any] = {"ok": True, "closed": [], "errors": [], "total_realized_pnl": 0.0}
        try:
            close_res = broker.close_positions(
                magic_number=cfg.safety.magic_number,
                side=None,
                reason=reason,
            )
        except Exception as exc:
            close_res = {"ok": False, "closed": [], "errors": [{"error": str(exc)}], "total_realized_pnl": 0.0}

        closed_list = list(close_res.get("closed") or [])
        total_pnl = float(
            close_res.get(
                "total_realized_pnl",
                sum(float(c.get("pnl", 0.0) or 0.0) for c in closed_list),
            )
            or 0.0
        )
        if closed_list:
            self.risk_guard.record_close(total_pnl, now_utc=now_utc)

        try:
            broker.disconnect()
        except Exception:
            pass

        self._log_audit(
            "KILL_SWITCH",
            f"KILL SWITCH triggered ({reason}): closed {len(closed_list)} position(s), realized PnL={total_pnl:+.4f}.",
            level="CRITICAL",
            details={
                "reason": reason,
                "closed_positions": closed_list,
                "errors": close_res.get("errors") or [],
            },
        )
        self._notify_telegram(
            f"🚨 <b>KILL SWITCH ACTIVATED ({html.escape(cfg.mode.value)})</b>\n"
            f"Reason: <code>{html.escape(reason)}</code>\n"
            f"Closed positions: <b>{len(closed_list)}</b> · PnL: <code>{total_pnl:+.4f}</code>"
        )
        return {
            "ok": bool(close_res.get("ok", True)),
            "reason": reason,
            "closed_positions": closed_list,
            "close_result": close_res,
            "status": self.get_status(),
        }

    def _find_catchup_exit(
        self,
        recent_signals: list[dict[str, Any]],
        bar_time: str,
        open_positions: list[dict[str, Any]],
    ) -> tuple[str | None, str] | None:
        if not recent_signals or not open_positions:
            return None
        bt = _parse_bar_timestamp(bar_time)
        if bt is None:
            return None

        earliest_entry = None
        for p in open_positions:
            et = _parse_bar_timestamp(p.get("bar_time") or p.get("opened_at"))
            if et is not None and (earliest_entry is None or et < earliest_entry):
                earliest_entry = et

        for rs in recent_signals:
            st = str(rs.get("signal_type") or "").strip().upper()
            if st not in _EXIT_SIGNAL_TYPES:
                continue
            rt = _parse_bar_timestamp(rs.get("time"))
            if rt is None:
                continue
            age_min = (bt - rt).total_seconds() / 60.0
            if not (0.0 <= age_min <= 35.0):
                continue
            if earliest_entry is not None and rt <= earliest_entry:
                continue
            return _exit_side_from_signal(st), f"CATCHUP_{st}"
        return None

    def run_once(self) -> dict[str, Any]:
        """Execute a single deterministic scan -> risk guard -> execution tick."""
        with self._tick_lock:
            now_utc = self._now_utc()
            with self._state_lock:
                cfg = self._config
                broker = self._get_broker()
                started_bar_time = self._started_bar_time
                stopping_soft = self._stopping_soft

            scan_payload = self._build_scan_payload(cfg)
            scan_result = self.adapter.scan_live_signal(scan_payload)
            sig = scan_result.get("signal") or {}

            action = str(sig.get("action") or "WAIT").strip().upper()
            bar_time = str(sig.get("bar_time") or "").strip()
            bar_close = float(sig.get("bar_close") or 0.0)
            bar_high = float(sig.get("bar_high") or bar_close)
            bar_low = float(sig.get("bar_low") or bar_close)
            exit_sig_type = str(sig.get("exit_signal_type") or "").strip().upper()
            trade_plan = sig.get("trade_plan") or {}
            recent_signals = list(scan_result.get("recent_signals") or [])

            settled_trades: list[dict[str, Any]] = []
            closed_trades: list[dict[str, Any]] = []
            order_result: dict[str, Any] | None = None
            decision_dict: dict[str, Any] | None = None
            action_taken = "NOOP"

            # 1. Paper Mark-to-Market (SL/TP settlement on latest closed candle)
            if cfg.mode == BotMode.PAPER and hasattr(broker, "mark_to_market") and bar_close > 0.0:
                settled_trades = broker.mark_to_market(
                    high=bar_high,
                    low=bar_low,
                    close=bar_close,
                    bar_time=bar_time,
                    magic_number=cfg.safety.magic_number,
                )
                for st in settled_trades:
                    pnl_val = float(st.get("pnl", 0.0) or 0.0)
                    self.risk_guard.record_close(pnl_val, now_utc=now_utc)
                    self._log_audit(
                        "PAPER_SL_TP_SETTLED",
                        f"Paper {st['side']} #{st['ticket']} settled by {st['reason']} @ {st['exit_price']} (PnL {pnl_val:+.4f} {st.get('currency', cfg.paper_currency)}).",
                        details=st,
                    )
                    self._notify_telegram(
                        f"🏁 <b>PAPER {html.escape(st['reason'])} ({html.escape(st['side'])})</b>\n"
                        f"Symbol: <code>{html.escape(st['symbol'])}</code> · Exit: <code>{st['exit_price']}</code>\n"
                        f"PnL: <code>{pnl_val:+.4f} {html.escape(str(st.get('currency', cfg.paper_currency)))}</code>"
                    )
                if settled_trades:
                    action_taken = "PAPER_SETTLED"

            account_status = broker.get_account_status(cfg.mt5_symbol)
            open_positions = broker.get_open_positions(cfg.safety.magic_number)

            # 2. Handle explicit EXIT / EXIT_LONG / EXIT_SHORT or catch-up EXIT
            exit_request: tuple[str | None, str] | None = None
            if action in {"EXIT", "EXIT_LONG", "EXIT_SHORT"}:
                eff_exit_type = exit_sig_type or action
                exit_request = (_exit_side_from_signal(eff_exit_type), eff_exit_type)
            elif open_positions and action == "WAIT":
                exit_request = self._find_catchup_exit(
                    recent_signals, bar_time, open_positions
                )

            if exit_request is not None and open_positions:
                target_side, exit_reason = exit_request
                matching = [
                    p
                    for p in open_positions
                    if target_side is None
                    or str(p.get("side", "")).upper() == target_side
                ]
                if matching:
                    close_res = broker.close_positions(
                        magic_number=cfg.safety.magic_number,
                        side=target_side,
                        current_price=bar_close if bar_close > 0 else None,
                        reason=exit_reason,
                        bar_time=bar_time,
                    )
                    newly_closed = list(close_res.get("closed") or [])
                    if newly_closed:
                        closed_trades.extend(newly_closed)
                        realized = float(
                            close_res.get(
                                "total_realized_pnl",
                                sum(float(c.get("pnl", 0.0) or 0.0) for c in newly_closed),
                            )
                            or 0.0
                        )
                        self.risk_guard.record_close(realized, now_utc=now_utc)
                        action_taken = "CLOSED"
                        self._log_audit(
                            "POSITION_CLOSED",
                            f"Closed {len(newly_closed)} position(s) on {exit_reason} @ {bar_close:.2f} (PnL {realized:+.4f}).",
                            details={"reason": exit_reason, "closed": newly_closed},
                        )
                        self._notify_telegram(
                            f"🔵 <b>BOT CLOSED ({html.escape(cfg.mode.value)} · {html.escape(exit_reason)})</b>\n"
                            f"Closed: <b>{len(newly_closed)}</b> · PnL: <code>{realized:+.4f}</code>"
                        )
                    open_positions = broker.get_open_positions(cfg.safety.magic_number)
                    account_status = broker.get_account_status(cfg.mt5_symbol)

            # 3. Auto-flatten at end of trading window
            if open_positions and self.risk_guard.is_outside_window_for_flatten(
                cfg, now_utc=now_utc
            ):
                flatten_res = broker.close_positions(
                    magic_number=cfg.safety.magic_number,
                    side=None,
                    current_price=bar_close if bar_close > 0 else None,
                    reason="AUTO_FLATTEN_WINDOW_END",
                    bar_time=bar_time,
                )
                flattened = list(flatten_res.get("closed") or [])
                if flattened:
                    closed_trades.extend(flattened)
                    realized = float(
                        flatten_res.get(
                            "total_realized_pnl",
                            sum(float(c.get("pnl", 0.0) or 0.0) for c in flattened),
                        )
                        or 0.0
                    )
                    self.risk_guard.record_close(realized, now_utc=now_utc)
                    action_taken = "AUTO_FLATTENED"
                    self._log_audit(
                        "AUTO_FLATTEN",
                        f"Auto-flattened {len(flattened)} position(s) outside VN trading window (PnL {realized:+.4f}).",
                        details={"closed": flattened},
                    )
                    self._notify_telegram(
                        f"⏰ <b>AUTO-FLATTEN ({html.escape(cfg.mode.value)})</b>\n"
                        f"Closed {len(flattened)} position(s) at trading window end · PnL: <code>{realized:+.4f}</code>"
                    )
                open_positions = broker.get_open_positions(cfg.safety.magic_number)
                account_status = broker.get_account_status(cfg.mt5_symbol)

            # 4. Soft-stop check: never enter new trades while soft-stopping; auto-stop when flat
            if stopping_soft:
                if len(open_positions) == 0:
                    self._finalize_stop(
                        event="BOT_SOFT_STOP_COMPLETED",
                        message="All open positions closed; soft-stop completed and bot stopped.",
                    )
                    self._notify_telegram(
                        f"🛑 <b>AutoBot SOFT-STOP COMPLETED ({html.escape(cfg.mode.value)})</b>\nAll positions flat; bot stopped."
                    )
                    action_taken = "SOFT_STOP_COMPLETED"
                else:
                    if action_taken == "NOOP":
                        action_taken = "SOFT_STOP_WAITING"
            # 5. Evaluate fresh BUY / SELL entries through SafetyRiskGuard
            elif action in {"BUY", "SELL"}:
                decision = self.risk_guard.evaluate_entry(
                    cfg,
                    signal_bar_time=bar_time,
                    account_status=account_status,
                    open_bot_positions=open_positions,
                    spread_points=account_status.get("spread_points"),
                    started_bar_time=started_bar_time,
                    now_utc=now_utc,
                )
                decision_dict = decision.to_dict()
                if not decision.allowed:
                    action_taken = f"BLOCKED:{decision.code}"
                    self._log_audit(
                        "ENTRY_BLOCKED",
                        f"Blocked {action} on bar {bar_time}: [{decision.code}] {decision.reason}",
                        level="WARN",
                        details={"action": action, "bar_time": bar_time, "decision": decision_dict},
                    )
                else:
                    side = "LONG" if action == "BUY" else "SHORT"
                    entry_px = float(trade_plan.get("entry_price") or bar_close or 0.0)
                    sl_px = trade_plan.get("stop_loss_price")
                    tp_px = trade_plan.get("take_profit_price")
                    if sl_px is None and entry_px > 0.0:
                        sl_px = entry_px * (1.0 - cfg.sl_pct if side == "LONG" else 1.0 + cfg.sl_pct)
                    if tp_px is None and entry_px > 0.0:
                        tp_px = entry_px * (1.0 + cfg.tp_pct if side == "LONG" else 1.0 - cfg.tp_pct)

                    order_req = {
                        "side": side,
                        "symbol": cfg.mt5_symbol,
                        "volume": cfg.safety.fixed_lot,
                        "price": entry_px,
                        "sl": sl_px,
                        "tp": tp_px,
                        "sl_pct": cfg.sl_pct,
                        "tp_pct": cfg.tp_pct,
                        "magic": cfg.safety.magic_number,
                        "deviation_points": cfg.safety.deviation_points,
                        "bar_time": bar_time,
                        "comment": f"QB_{cfg.mode.value}_{action}",
                    }
                    order_result = broker.submit_live_order(order_req)
                    if order_result.get("ok"):
                        self.risk_guard.record_entry(bar_time, now_utc=now_utc)
                        action_taken = f"OPENED_{side}"
                        self._log_audit(
                            "ORDER_OPENED",
                            f"Opened {side} {order_result.get('volume', cfg.safety.fixed_lot)} {order_result.get('symbol', cfg.mt5_symbol)} @ {order_result.get('price')} (SL={order_result.get('sl')}, TP={order_result.get('tp')}).",
                            details={"order_req": order_req, "order_result": order_result},
                        )
                        icon = "🟢" if side == "LONG" else "🔴"
                        self._notify_telegram(
                            f"{icon} <b>BOT EXECUTED {side} ({html.escape(cfg.mode.value)})</b>\n"
                            f"Symbol: <code>{html.escape(str(order_result.get('symbol', cfg.mt5_symbol)))}</code> · "
                            f"Lot: <code>{order_result.get('volume', cfg.safety.fixed_lot)}</code>\n"
                            f"Entry: <code>{order_result.get('price')}</code> · "
                            f"SL: <code>{order_result.get('sl')}</code> · TP: <code>{order_result.get('tp')}</code>"
                        )
                    else:
                        action_taken = "ORDER_FAILED"
                        self._log_audit(
                            "ORDER_FAILED",
                            f"Order {side} failed on bar {bar_time}: {order_result.get('error')}",
                            level="ERROR",
                            details={"order_req": order_req, "order_result": order_result},
                        )
                        self._notify_telegram(
                            f"⚠️ <b>BOT ORDER FAILED ({html.escape(cfg.mode.value)})</b>\n"
                            f"Side: <code>{side}</code> · Error: <code>{html.escape(str(order_result.get('error')))}</code>"
                        )

            # Update runner telemetry
            with self._state_lock:
                self._tick_count += 1
                self._last_tick_at = now_utc.isoformat()
                self._last_signal = {
                    "action": action,
                    "bar_time": bar_time,
                    "bar_close": bar_close,
                    "regime": sig.get("regime"),
                    "strategy_name": sig.get("strategy_name"),
                }
                self._last_decision = decision_dict
                self._last_error = None

            return {
                "ok": True,
                "tick_at_utc": now_utc.isoformat(),
                "mode": cfg.mode.value,
                "signal_action": action,
                "bar_time": bar_time,
                "action_taken": action_taken,
                "risk_decision": decision_dict,
                "order_result": order_result,
                "settled_trades": settled_trades,
                "closed_trades": closed_trades,
                "open_positions": broker.get_open_positions(cfg.safety.magic_number),
                "account": broker.get_account_status(cfg.mt5_symbol),
            }

    def get_logs(self, limit: int = 60) -> list[dict[str, Any]]:
        if not self._audit_path.exists():
            return []
        n = max(1, int(limit))
        entries: list[dict[str, Any]] = []
        with self._audit_lock:
            try:
                lines = self._audit_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return []
        for line in reversed(lines[-n:]):
            text = line.strip()
            if not text:
                continue
            try:
                entries.append(json.loads(text))
            except json.JSONDecodeError:
                continue
        return entries

    def get_paper_trades(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._state_lock:
            cfg = self._config
        paper = PaperBrokerGateway(
            self.bot_dir,
            initial_balance=cfg.paper_initial_balance_usc,
            currency=cfg.paper_currency,
            symbol=cfg.mt5_symbol,
        )
        return paper.list_closed_trades(limit=limit)

    def check_mt5_health(self) -> dict[str, Any]:
        with self._state_lock:
            cfg = self._config
        py_exec, exec_mode = find_mt5_python_executable(self._project_root())

        if self._broker_factory is not None and cfg.mode != BotMode.PAPER:
            broker = self._get_broker()
            health = broker.get_account_status(cfg.mt5_symbol)
            return {
                "mt5_available": bool(health.get("ok", False)),
                "execution_mode": "injected",
                "mt5_python": py_exec,
                **health,
            }

        mt5_broker = MT5BrokerGateway(
            project_root=self._project_root(),
            symbol=cfg.mt5_symbol,
            expected_mode=BotMode.DEMO if cfg.mode == BotMode.PAPER else cfg.mode,
            allow_live_real_money=cfg.safety.allow_live_real_money,
            magic_number=cfg.safety.magic_number,
            deviation_points=cfg.safety.deviation_points,
        )
        health = mt5_broker.get_account_status(cfg.mt5_symbol)
        return {
            "mt5_available": exec_mode != "unavailable",
            "execution_mode": exec_mode,
            "mt5_python": py_exec,
            **health,
        }
