"""Paper broker simulator calibrated for Exness Standard Cent (XAUUSDc / USC) & USD accounts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from quant_backtester.execution.boundary import (
    ExecutionEnvironment,
    LiveBrokerGateway,
)

_CENT_CURRENCIES = frozenset({"USC", "USX", "EURC", "GBPC", "CENT", "CENTS"})


def _normalize_side(raw: str | None) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().upper()
    if val in {"", "ALL"}:
        return None
    if val in {"BUY", "LONG", "ENTER_LONG", "EXIT_LONG"}:
        return "LONG"
    if val in {"SELL", "SHORT", "ENTER_SHORT", "EXIT_SHORT"}:
        return "SHORT"
    raise ValueError(f"Unsupported side {raw!r}; expected LONG/BUY or SHORT/SELL.")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        path.write_text(text, encoding="utf-8")


class PaperBrokerGateway(LiveBrokerGateway):
    """Persistent file-backed Paper Broker simulating Cent (USC) or USD gold execution.

    Contract & PnL convention:
    - Exness Standard Cent `XAUUSDc` (`currency="USC"`):
      1.0 Cent lot = 1.0 troy oz -> `0.01` lot = `0.01` oz.
      A $1.00 price move at `0.01` lot yields `$0.01 USD = 1.0 USC`
      (`price_diff * lot * 100.0` USC).
      Example: `16.4` price move at `0.01` lot = `16.4 USC` = `$0.164 USD`.
    - Standard `XAUUSD` (`currency="USD"`):
      1.0 Standard lot = 100.0 troy oz -> `0.01` lot = `1.0` oz.
      A $1.00 price move at `0.01` lot yields `$1.00 USD`
      (`price_diff * lot * 100.0` USD).
    """

    execution_environment: ExecutionEnvironment = ExecutionEnvironment.PAPER
    is_live_broker: bool = True

    def __init__(
        self,
        bot_dir: Path | str,
        *,
        initial_balance: float = 1000.0,
        currency: str = "USC",
        symbol: str = "XAUUSDc",
        spread_points: float = 18.0,
        point: float = 0.01,
        digits: int = 2,
        contract_size: float | None = None,
    ) -> None:
        self.bot_dir = Path(bot_dir)
        self.store_path = self.bot_dir / "paper_trades.json"
        self.initial_balance = float(initial_balance)
        self.currency = str(currency or "USC").strip().upper()
        self.is_cent = self.currency in _CENT_CURRENCIES
        self.symbol = str(symbol or "XAUUSDc").strip()
        self.spread_points = float(spread_points)
        self.point = float(point)
        self.digits = int(digits)
        # Real troy ounces per 1.0 lot: 1.0 oz for Cent lot, 100.0 oz for Standard USD lot
        self.contract_size = (
            float(contract_size)
            if contract_size is not None
            else (1.0 if self.is_cent else 100.0)
        )
        self._connected = False
        self._state = self._load_or_init_state()

    def _usd_divisor(self) -> float:
        return 100.0 if self.is_cent else 1.0

    def _compute_pnl(
        self, side: str, entry_price: float, exit_price: float, volume: float
    ) -> tuple[float, float]:
        """Return `(pnl_in_account_currency, pnl_in_usd)`."""
        diff = (
            (float(exit_price) - float(entry_price))
            if side == "LONG"
            else (float(entry_price) - float(exit_price))
        )
        pnl_usd = diff * float(volume) * self.contract_size
        pnl_acct = pnl_usd * self._usd_divisor()
        return round(pnl_acct, 6), round(pnl_usd, 6)

    def _default_state(self) -> dict[str, Any]:
        return {
            "initial_balance": self.initial_balance,
            "balance": self.initial_balance,
            "currency": self.currency,
            "is_cent": self.is_cent,
            "symbol": self.symbol,
            "last_price": 0.0,
            "next_ticket": 100001,
            "open_positions": [],
            "closed_trades": [],
        }

    def _load_or_init_state(self) -> dict[str, Any]:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "balance" in data:
                    data.setdefault("initial_balance", self.initial_balance)
                    data.setdefault("currency", self.currency)
                    data.setdefault("is_cent", self.is_cent)
                    data.setdefault("symbol", self.symbol)
                    data.setdefault("last_price", 0.0)
                    data.setdefault("next_ticket", 100001)
                    data.setdefault("open_positions", [])
                    data.setdefault("closed_trades", [])
                    return data
            except Exception:
                pass
        state = self._default_state()
        self._save_state(state)
        return state

    def _save_state(self, state: dict[str, Any] | None = None) -> None:
        _write_json_atomic(self.store_path, state or self._state)

    def connect(self) -> None:
        self._state = self._load_or_init_state()
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_account_status(self, symbol: str | None = None) -> dict[str, Any]:
        self._state = self._load_or_init_state()
        balance = float(self._state.get("balance", self.initial_balance))
        open_positions = self._state.get("open_positions") or []
        floating_pnl = round(
            sum(float(p.get("profit", 0.0) or 0.0) for p in open_positions), 6
        )
        equity = round(balance + floating_pnl, 6)
        div = self._usd_divisor()
        last_px = float(self._state.get("last_price") or 0.0)
        half_spread = (self.spread_points * self.point) / 2.0
        bid = round(last_px - half_spread, self.digits) if last_px > 0 else 0.0
        ask = round(last_px + half_spread, self.digits) if last_px > 0 else 0.0
        return {
            "ok": True,
            "terminal_connected": True,
            "trade_allowed": True,
            "account_login": 0,
            "account_server": "PaperSimulator-Cent" if self.is_cent else "PaperSimulator",
            "account_trade_mode": "PAPER",
            "currency": self.currency,
            "is_cent": self.is_cent,
            "balance": round(balance, 4),
            "equity": round(equity, 4),
            "floating_pnl": round(floating_pnl, 4),
            "balance_usd_equiv": round(balance / div, 4),
            "equity_usd_equiv": round(equity / div, 4),
            "symbol_resolved": symbol or self.symbol,
            "bid": bid,
            "ask": ask,
            "point": self.point,
            "digits": self.digits,
            "spread_points": self.spread_points,
            "volume_min": 0.01,
            "volume_step": 0.01,
            "volume_max": 100.0,
        }

    def get_open_positions(
        self, magic_number: int | None = None
    ) -> list[dict[str, Any]]:
        self._state = self._load_or_init_state()
        positions = list(self._state.get("open_positions") or [])
        if magic_number is None:
            return [dict(p) for p in positions]
        target_magic = int(magic_number)
        return [dict(p) for p in positions if int(p.get("magic", -1)) == target_magic]

    def submit_live_order(self, order_req: dict[str, Any]) -> dict[str, Any]:
        self._state = self._load_or_init_state()
        side = _normalize_side(order_req.get("side"))
        if side not in {"LONG", "SHORT"}:
            return {"ok": False, "error": f"Invalid order side: {order_req.get('side')!r}"}

        volume = float(order_req.get("volume", order_req.get("lot", 0.01)))
        if volume <= 0.0:
            return {"ok": False, "error": f"Order volume must be > 0, got {volume}."}

        entry_price = float(
            order_req.get("price", order_req.get("entry_price", self._state.get("last_price", 0.0)))
        )
        if entry_price <= 0.0:
            return {"ok": False, "error": "Entry price must be > 0 for paper order."}

        sl = order_req.get("sl")
        tp = order_req.get("tp")
        sl_val = round(float(sl), self.digits) if (sl is not None and float(sl) > 0) else None
        tp_val = round(float(tp), self.digits) if (tp is not None and float(tp) > 0) else None

        ticket = int(self._state.get("next_ticket", 100001))
        self._state["next_ticket"] = ticket + 1
        self._state["last_price"] = round(entry_price, self.digits)

        now_iso = datetime.now(timezone.utc).isoformat()
        pos = {
            "ticket": ticket,
            "symbol": str(order_req.get("symbol") or self.symbol),
            "side": side,
            "volume": round(volume, 4),
            "entry_price": round(entry_price, self.digits),
            "current_price": round(entry_price, self.digits),
            "sl": sl_val,
            "tp": tp_val,
            "magic": int(order_req.get("magic", 0)),
            "comment": str(order_req.get("comment") or "PAPER_ORDER"),
            "opened_at": now_iso,
            "bar_time": str(order_req.get("bar_time") or ""),
            "profit": 0.0,
            "profit_usd": 0.0,
            "currency": self.currency,
        }
        self._state["open_positions"].append(pos)
        self._save_state()

        return {
            "ok": True,
            "retcode": 10009,
            "ticket": ticket,
            "order": ticket,
            "deal": ticket,
            "symbol": pos["symbol"],
            "side": side,
            "volume": pos["volume"],
            "price": pos["entry_price"],
            "sl": sl_val,
            "tp": tp_val,
            "magic": pos["magic"],
            "comment": pos["comment"],
            "opened_at": now_iso,
            "error": None,
        }

    def close_positions(
        self,
        magic_number: int | None = None,
        side: str | None = None,
        current_price: float | None = None,
        reason: str = "EXIT",
        bar_time: str | None = None,
    ) -> dict[str, Any]:
        self._state = self._load_or_init_state()
        target_side = _normalize_side(side)
        target_magic = int(magic_number) if magic_number is not None else None

        remaining: list[dict[str, Any]] = []
        closed_now: list[dict[str, Any]] = []
        total_pnl = 0.0
        now_iso = datetime.now(timezone.utc).isoformat()

        for pos in self._state.get("open_positions") or []:
            magic_match = target_magic is None or int(pos.get("magic", -1)) == target_magic
            side_match = target_side is None or str(pos.get("side", "")).upper() == target_side
            if not (magic_match and side_match):
                remaining.append(pos)
                continue

            exit_px = (
                float(current_price)
                if (current_price is not None and float(current_price) > 0)
                else float(
                    pos.get("current_price")
                    or self._state.get("last_price")
                    or pos["entry_price"]
                )
            )
            exit_px = round(exit_px, self.digits)
            pnl_acct, pnl_usd = self._compute_pnl(
                pos["side"], float(pos["entry_price"]), exit_px, float(pos["volume"])
            )
            self._state["balance"] = round(
                float(self._state["balance"]) + pnl_acct, 6
            )
            self._state["last_price"] = exit_px
            total_pnl += pnl_acct

            closed_rec = {
                "ticket": pos["ticket"],
                "symbol": pos["symbol"],
                "side": pos["side"],
                "volume": pos["volume"],
                "entry_price": pos["entry_price"],
                "exit_price": exit_px,
                "sl": pos.get("sl"),
                "tp": pos.get("tp"),
                "magic": pos.get("magic", 0),
                "opened_at": pos.get("opened_at"),
                "closed_at": now_iso,
                "entry_bar_time": pos.get("bar_time", ""),
                "exit_bar_time": str(bar_time or ""),
                "pnl": round(pnl_acct, 4),
                "pnl_usd": round(pnl_usd, 4),
                "currency": self.currency,
                "reason": str(reason or "EXIT"),
                "comment": pos.get("comment", ""),
            }
            self._state["closed_trades"].append(closed_rec)
            closed_now.append(closed_rec)

        self._state["open_positions"] = remaining
        self._save_state()
        return {
            "ok": True,
            "closed": closed_now,
            "total_realized_pnl": round(total_pnl, 4),
            "errors": [],
        }

    def mark_to_market(
        self,
        high: float,
        low: float,
        close: float,
        bar_time: str | None = None,
        magic_number: int | None = None,
    ) -> list[dict[str, Any]]:
        """Update unrealized PnL and settle any paper positions whose SL or TP was hit."""
        self._state = self._load_or_init_state()
        hi = float(high)
        lo = float(low)
        cl = round(float(close), self.digits)
        self._state["last_price"] = cl

        target_magic = int(magic_number) if magic_number is not None else None
        remaining: list[dict[str, Any]] = []
        settled: list[dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for pos in self._state.get("open_positions") or []:
            if target_magic is not None and int(pos.get("magic", -1)) != target_magic:
                remaining.append(pos)
                continue

            same_entry_bar = bool(
                bar_time and pos.get("bar_time") and str(bar_time) == str(pos.get("bar_time"))
            )
            side = str(pos.get("side", "LONG")).upper()
            sl = pos.get("sl")
            tp = pos.get("tp")
            hit_price: float | None = None
            hit_reason: str | None = None

            if not same_entry_bar:
                if side == "LONG":
                    # Conservative tie-breaker: SL takes precedence over TP if both touched intrabar
                    if sl is not None and lo <= float(sl):
                        hit_price = round(float(sl), self.digits)
                        hit_reason = "SL_HIT"
                    elif tp is not None and hi >= float(tp):
                        hit_price = round(float(tp), self.digits)
                        hit_reason = "TP_HIT"
                else:
                    if sl is not None and hi >= float(sl):
                        hit_price = round(float(sl), self.digits)
                        hit_reason = "SL_HIT"
                    elif tp is not None and lo <= float(tp):
                        hit_price = round(float(tp), self.digits)
                        hit_reason = "TP_HIT"

            if hit_price is not None and hit_reason is not None:
                pnl_acct, pnl_usd = self._compute_pnl(
                    side, float(pos["entry_price"]), hit_price, float(pos["volume"])
                )
                self._state["balance"] = round(
                    float(self._state["balance"]) + pnl_acct, 6
                )
                closed_rec = {
                    "ticket": pos["ticket"],
                    "symbol": pos["symbol"],
                    "side": side,
                    "volume": pos["volume"],
                    "entry_price": pos["entry_price"],
                    "exit_price": hit_price,
                    "sl": sl,
                    "tp": tp,
                    "magic": pos.get("magic", 0),
                    "opened_at": pos.get("opened_at"),
                    "closed_at": now_iso,
                    "entry_bar_time": pos.get("bar_time", ""),
                    "exit_bar_time": str(bar_time or ""),
                    "pnl": round(pnl_acct, 4),
                    "pnl_usd": round(pnl_usd, 4),
                    "currency": self.currency,
                    "reason": hit_reason,
                    "comment": pos.get("comment", ""),
                }
                self._state["closed_trades"].append(closed_rec)
                settled.append(closed_rec)
            else:
                pnl_acct, pnl_usd = self._compute_pnl(
                    side, float(pos["entry_price"]), cl, float(pos["volume"])
                )
                pos["current_price"] = cl
                pos["profit"] = round(pnl_acct, 4)
                pos["profit_usd"] = round(pnl_usd, 4)
                remaining.append(pos)

        self._state["open_positions"] = remaining
        self._save_state()
        return settled

    def list_closed_trades(self, limit: int = 50) -> list[dict[str, Any]]:
        self._state = self._load_or_init_state()
        trades = list(self._state.get("closed_trades") or [])
        n = max(1, int(limit))
        return list(reversed(trades[-n:]))
