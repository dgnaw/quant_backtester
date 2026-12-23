"""Standalone MetaTrader 5 execution worker (stdlib + dynamic MetaTrader5 only).

Runs either in-process or as a subprocess under `quant_env/Scripts/python.exe`.
Reads a single JSON command from stdin (or `--payload-file`), executes on MT5,
and prints a single JSON result object to stdout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Any

_CENT_CURRENCIES = frozenset({"USC", "USX", "EURC", "GBPC", "CENT", "CENTS"})
_KNOWN_SUFFIXES = ("c", "m", ".a", ".c", "pro", "_i", ".")


def _strip_symbol_suffix(symbol: str) -> str:
    clean = str(symbol or "").strip()
    lower = clean.lower()
    for sfx in ("pro", ".a", ".c", "_i", "c", "m", "."):
        if lower.endswith(sfx) and len(clean) > len(sfx) + 2:
            return clean[: -len(sfx)]
    return clean


def _resolve_symbol(mt5: Any, requested_symbol: str) -> str:
    req = str(requested_symbol or "XAUUSDc").strip()
    base = _strip_symbol_suffix(req)
    candidates: list[str] = []
    for cand in (
        req,
        f"{base}c",
        f"{base}m",
        base,
        f"{base}.a",
        f"{base}.c",
        f"{base}pro",
        f"{base}_i",
    ):
        if cand and cand not in candidates:
            candidates.append(cand)

    for cand in candidates:
        try:
            if mt5.symbol_select(cand, True):
                info = mt5.symbol_info(cand)
                if info is not None:
                    return cand
        except Exception:
            continue
    return req


def _trade_mode_name(mt5: Any, raw_mode: Any) -> str:
    demo_c = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    contest_c = getattr(mt5, "ACCOUNT_TRADE_MODE_CONTEST", 1)
    real_c = getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", 2)
    if raw_mode == demo_c:
        return "DEMO"
    if raw_mode == contest_c:
        return "CONTEST"
    if raw_mode == real_c:
        return "REAL"
    return str(raw_mode or "UNKNOWN").upper()


def _detect_filling_modes(mt5: Any, symbol_info: Any) -> list[int]:
    ioc = int(getattr(mt5, "ORDER_FILLING_IOC", 1))
    fok = int(getattr(mt5, "ORDER_FILLING_FOK", 0))
    ret = int(getattr(mt5, "ORDER_FILLING_RETURN", 2))
    mask = int(getattr(symbol_info, "filling_mode", 0) or 0)

    ordered: list[int] = []
    if mask & 2:
        ordered.append(ioc)
    if mask & 1:
        ordered.append(fok)
    if not ordered:
        ordered.extend([ioc, fok, ret])
    elif ret not in ordered:
        ordered.append(ret)
    return ordered


def _normalize_volume(raw_volume: float, symbol_info: Any) -> float:
    vol_min = float(getattr(symbol_info, "volume_min", 0.01) or 0.01)
    vol_max = float(getattr(symbol_info, "volume_max", 100.0) or 100.0)
    vol_step = float(getattr(symbol_info, "volume_step", 0.01) or 0.01)

    vol = float(raw_volume)
    if vol_step > 0.0:
        steps = round((vol - vol_min) / vol_step)
        vol = vol_min + steps * vol_step
    vol = max(vol_min, min(vol_max, vol))

    if 0.0 < vol_step < 1.0:
        decimals = max(0, int(math.ceil(-math.log10(vol_step))))
    else:
        decimals = 2
    return round(vol, decimals)


def _send_with_filling_fallback(
    mt5: Any, request: dict[str, Any], filling_modes: list[int]
) -> Any:
    invalid_fill = int(getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030))
    last_res = None
    for fmode in filling_modes:
        req = dict(request)
        req["type_filling"] = fmode
        last_res = mt5.order_send(req)
        if last_res is None:
            continue
        if int(getattr(last_res, "retcode", -1)) != invalid_fill:
            return last_res
    return last_res


def _account_snapshot(mt5: Any, requested_symbol: str) -> dict[str, Any]:
    term = mt5.terminal_info()
    acct = mt5.account_info()
    if acct is None:
        err = mt5.last_error() if hasattr(mt5, "last_error") else "unknown"
        return {
            "ok": False,
            "terminal_connected": bool(getattr(term, "connected", False)) if term else False,
            "trade_allowed": False,
            "error": f"MT5 account_info() returned None (last_error={err}).",
        }

    trade_mode = _trade_mode_name(mt5, getattr(acct, "trade_mode", None))
    currency = str(getattr(acct, "currency", "") or "").strip().upper()
    server = str(getattr(acct, "server", "") or "")
    is_cent = (currency in _CENT_CURRENCIES) or ("cent" in server.lower())
    div = 100.0 if is_cent else 1.0

    balance = float(getattr(acct, "balance", 0.0) or 0.0)
    equity = float(getattr(acct, "equity", balance) or balance)
    term_connected = bool(getattr(term, "connected", True)) if term is not None else True
    term_trade = bool(getattr(term, "trade_allowed", True)) if term is not None else True
    acct_trade = bool(getattr(acct, "trade_allowed", True))
    trade_allowed = term_trade and acct_trade

    resolved = _resolve_symbol(mt5, requested_symbol)
    sym_info = mt5.symbol_info(resolved)
    tick = mt5.symbol_info_tick(resolved)

    bid = float(getattr(tick, "bid", 0.0) or 0.0) if tick is not None else 0.0
    ask = float(getattr(tick, "ask", 0.0) or 0.0) if tick is not None else 0.0
    point = float(getattr(sym_info, "point", 0.01) or 0.01) if sym_info is not None else 0.01
    digits = int(getattr(sym_info, "digits", 2) or 2) if sym_info is not None else 2
    vol_min = float(getattr(sym_info, "volume_min", 0.01) or 0.01) if sym_info is not None else 0.01
    vol_step = float(getattr(sym_info, "volume_step", 0.01) or 0.01) if sym_info is not None else 0.01
    vol_max = float(getattr(sym_info, "volume_max", 100.0) or 100.0) if sym_info is not None else 100.0

    if ask > 0.0 and bid > 0.0 and point > 0.0:
        spread_points = round((ask - bid) / point, 2)
    elif sym_info is not None:
        spread_points = float(getattr(sym_info, "spread", 0.0) or 0.0)
    else:
        spread_points = 0.0

    return {
        "ok": True,
        "terminal_connected": term_connected,
        "trade_allowed": trade_allowed,
        "account_login": int(getattr(acct, "login", 0) or 0),
        "account_server": server,
        "account_trade_mode": trade_mode,
        "currency": currency,
        "is_cent": is_cent,
        "balance": round(balance, 4),
        "equity": round(equity, 4),
        "floating_pnl": round(equity - balance, 4),
        "balance_usd_equiv": round(balance / div, 4),
        "equity_usd_equiv": round(equity / div, 4),
        "symbol_resolved": resolved,
        "bid": round(bid, digits),
        "ask": round(ask, digits),
        "point": point,
        "digits": digits,
        "spread_points": spread_points,
        "volume_min": vol_min,
        "volume_step": vol_step,
        "volume_max": vol_max,
    }


def _handle_positions(mt5: Any, payload: dict[str, Any]) -> dict[str, Any]:
    magic_number = int(payload.get("magic", payload.get("magic_number", 202612)))
    req_symbol = str(payload.get("symbol") or "").strip()

    raw_positions: Any
    if req_symbol:
        resolved = _resolve_symbol(mt5, req_symbol)
        raw_positions = mt5.positions_get(symbol=resolved)
    else:
        raw_positions = mt5.positions_get()

    buy_type = int(getattr(mt5, "POSITION_TYPE_BUY", 0))
    out: list[dict[str, Any]] = []
    for p in raw_positions or []:
        if int(getattr(p, "magic", -1)) != magic_number:
            continue
        p_type = int(getattr(p, "type", buy_type))
        side = "LONG" if p_type == buy_type else "SHORT"
        t_raw = getattr(p, "time", None)
        opened_at = (
            datetime.fromtimestamp(int(t_raw), tz=timezone.utc).isoformat()
            if t_raw is not None
            else ""
        )
        out.append(
            {
                "ticket": int(getattr(p, "ticket", 0)),
                "symbol": str(getattr(p, "symbol", "")),
                "side": side,
                "volume": float(getattr(p, "volume", 0.0)),
                "entry_price": float(getattr(p, "price_open", 0.0)),
                "current_price": float(getattr(p, "price_current", 0.0)),
                "sl": float(getattr(p, "sl", 0.0)) or None,
                "tp": float(getattr(p, "tp", 0.0)) or None,
                "magic": int(getattr(p, "magic", 0)),
                "profit": float(getattr(p, "profit", 0.0)),
                "comment": str(getattr(p, "comment", "")),
                "opened_at": opened_at,
            }
        )
    return {"ok": True, "positions": out, "count": len(out)}


def _handle_open_order(mt5: Any, payload: dict[str, Any]) -> dict[str, Any]:
    req_symbol = str(payload.get("symbol") or "XAUUSDc").strip()
    snap = _account_snapshot(mt5, req_symbol)
    if not snap.get("ok"):
        return {
            "ok": False,
            "code": "MT5_ACCOUNT_ERROR",
            "error": snap.get("error", "Cannot read MT5 account."),
        }

    expected_mode = str(payload.get("expected_mode") or "DEMO").strip().upper()
    actual_mode = str(snap.get("account_trade_mode") or "").upper()
    allow_live = bool(payload.get("allow_live_real_money", False))

    if expected_mode == "DEMO" and actual_mode != "DEMO":
        return {
            "ok": False,
            "code": "ACCOUNT_MODE_MISMATCH",
            "error": f"Refused DEMO order: MT5 account trade_mode is '{actual_mode}', expected 'DEMO'.",
        }
    if expected_mode == "LIVE" and not allow_live:
        return {
            "ok": False,
            "code": "LIVE_LOCK_DISABLED",
            "error": "Refused LIVE order: allow_live_real_money must be True.",
        }
    if not snap.get("trade_allowed"):
        return {
            "ok": False,
            "code": "TRADE_NOT_ALLOWED",
            "error": "MT5 Algo Trading is disabled on terminal or account (trade_allowed=False).",
        }

    resolved = str(snap["symbol_resolved"])
    sym_info = mt5.symbol_info(resolved)
    tick = mt5.symbol_info_tick(resolved)
    if sym_info is None or tick is None:
        return {
            "ok": False,
            "code": "SYMBOL_UNAVAILABLE",
            "error": f"Cannot fetch symbol_info or live tick for '{resolved}'.",
        }

    raw_side = str(payload.get("side") or "").strip().upper()
    if raw_side in {"BUY", "LONG"}:
        is_buy = True
        norm_side = "LONG"
    elif raw_side in {"SELL", "SHORT"}:
        is_buy = False
        norm_side = "SHORT"
    else:
        return {
            "ok": False,
            "code": "INVALID_SIDE",
            "error": f"Invalid order side: {raw_side!r}.",
        }

    digits = int(getattr(sym_info, "digits", 2) or 2)
    point = float(getattr(sym_info, "point", 0.01) or 0.01)
    exec_price = float(tick.ask if is_buy else tick.bid)
    if exec_price <= 0.0:
        return {
            "ok": False,
            "code": "INVALID_QUOTE",
            "error": f"Invalid live quote for '{resolved}': bid={tick.bid}, ask={tick.ask}.",
        }

    norm_vol = _normalize_volume(
        float(payload.get("volume", payload.get("lot", 0.01))), sym_info
    )

    # Compute SL & TP rounded to symbol digits
    sl_raw = payload.get("sl")
    tp_raw = payload.get("tp")
    sl_pct = float(payload.get("sl_pct") or 0.0)
    tp_pct = float(payload.get("tp_pct") or 0.0)

    sl_val = 0.0
    tp_val = 0.0
    if sl_raw is not None and float(sl_raw) > 0.0:
        sl_val = round(float(sl_raw), digits)
    elif sl_pct > 0.0:
        sl_val = round(exec_price * (1.0 - sl_pct if is_buy else 1.0 + sl_pct), digits)

    if tp_raw is not None and float(tp_raw) > 0.0:
        tp_val = round(float(tp_raw), digits)
    elif tp_pct > 0.0:
        tp_val = round(exec_price * (1.0 + tp_pct if is_buy else 1.0 - tp_pct), digits)

    stops_level = int(getattr(sym_info, "trade_stops_level", 0) or 0)
    min_dist = stops_level * point
    if min_dist > 0.0:
        if sl_val > 0.0:
            if is_buy and (exec_price - sl_val) < min_dist:
                sl_val = round(exec_price - min_dist, digits)
            elif (not is_buy) and (sl_val - exec_price) < min_dist:
                sl_val = round(exec_price + min_dist, digits)
        if tp_val > 0.0:
            if is_buy and (tp_val - exec_price) < min_dist:
                tp_val = round(exec_price + min_dist, digits)
            elif (not is_buy) and (exec_price - tp_val) < min_dist:
                tp_val = round(exec_price - min_dist, digits)

    magic = int(payload.get("magic", payload.get("magic_number", 202612)))
    deviation = int(payload.get("deviation_points", 25))
    comment = str(payload.get("comment") or "QuantBot")[:31]

    req: dict[str, Any] = {
        "action": int(getattr(mt5, "TRADE_ACTION_DEAL", 1)),
        "symbol": resolved,
        "volume": norm_vol,
        "type": int(
            getattr(mt5, "ORDER_TYPE_BUY", 0)
            if is_buy
            else getattr(mt5, "ORDER_TYPE_SELL", 1)
        ),
        "price": round(exec_price, digits),
        "deviation": deviation,
        "magic": magic,
        "comment": comment,
        "type_time": int(getattr(mt5, "ORDER_TIME_GTC", 0)),
    }
    if sl_val > 0.0:
        req["sl"] = sl_val
    if tp_val > 0.0:
        req["tp"] = tp_val

    filling_modes = _detect_filling_modes(mt5, sym_info)
    res = _send_with_filling_fallback(mt5, req, filling_modes)
    if res is None:
        err = mt5.last_error() if hasattr(mt5, "last_error") else "unknown"
        return {
            "ok": False,
            "retcode": None,
            "order": None,
            "deal": None,
            "price": round(exec_price, digits),
            "sl": sl_val or None,
            "tp": tp_val or None,
            "volume": norm_vol,
            "symbol": resolved,
            "side": norm_side,
            "comment": comment,
            "error": f"mt5.order_send() returned None (last_error={err}).",
        }

    done_codes = {
        int(getattr(mt5, "TRADE_RETCODE_DONE", 10009)),
        int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
    }
    retcode = int(getattr(res, "retcode", -1))
    ok = retcode in done_codes
    filled_price = float(getattr(res, "price", exec_price) or exec_price)
    res_comment = str(getattr(res, "comment", "") or "")

    return {
        "ok": ok,
        "retcode": retcode,
        "order": int(getattr(res, "order", 0) or 0),
        "deal": int(getattr(res, "deal", 0) or 0),
        "price": round(filled_price, digits),
        "sl": sl_val or None,
        "tp": tp_val or None,
        "volume": norm_vol,
        "symbol": resolved,
        "side": norm_side,
        "magic": magic,
        "comment": res_comment or comment,
        "error": None if ok else f"MT5 order_send failed (retcode={retcode}: {res_comment}).",
    }


def _handle_close_positions(mt5: Any, payload: dict[str, Any]) -> dict[str, Any]:
    magic = int(payload.get("magic", payload.get("magic_number", 202612)))
    req_symbol = str(payload.get("symbol") or "").strip()
    raw_side = payload.get("side")
    target_side: str | None = None
    if raw_side is not None:
        rs = str(raw_side).strip().upper()
        if rs in {"LONG", "BUY"}:
            target_side = "LONG"
        elif rs in {"SHORT", "SELL"}:
            target_side = "SHORT"
        elif rs in {"", "ALL"}:
            target_side = None

    raw_positions = (
        mt5.positions_get(symbol=_resolve_symbol(mt5, req_symbol))
        if req_symbol
        else mt5.positions_get()
    )
    buy_pos_type = int(getattr(mt5, "POSITION_TYPE_BUY", 0))
    order_buy = int(getattr(mt5, "ORDER_TYPE_BUY", 0))
    order_sell = int(getattr(mt5, "ORDER_TYPE_SELL", 1))
    deal_action = int(getattr(mt5, "TRADE_ACTION_DEAL", 1))
    gtc_time = int(getattr(mt5, "ORDER_TIME_GTC", 0))
    done_codes = {
        int(getattr(mt5, "TRADE_RETCODE_DONE", 10009)),
        int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
    }
    deviation = int(payload.get("deviation_points", 25))
    comment = str(payload.get("comment") or "QuantBot_CLOSE")[:31]

    closed: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    total_realized_pnl = 0.0

    for p in raw_positions or []:
        if int(getattr(p, "magic", -1)) != magic:
            continue
        is_long = int(getattr(p, "type", buy_pos_type)) == buy_pos_type
        pos_side = "LONG" if is_long else "SHORT"
        if target_side is not None and pos_side != target_side:
            continue

        sym = str(getattr(p, "symbol", req_symbol))
        sym_info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            errors.append(
                {
                    "ticket": int(getattr(p, "ticket", 0)),
                    "error": f"No live tick available to close '{sym}'.",
                }
            )
            continue

        digits = int(getattr(sym_info, "digits", 2) or 2) if sym_info is not None else 2
        close_px = float(tick.bid if is_long else tick.ask)
        req = {
            "action": deal_action,
            "symbol": sym,
            "position": int(getattr(p, "ticket", 0)),
            "volume": float(getattr(p, "volume", 0.0)),
            "type": order_sell if is_long else order_buy,
            "price": round(close_px, digits),
            "deviation": deviation,
            "magic": magic,
            "comment": comment,
            "type_time": gtc_time,
        }
        filling_modes = _detect_filling_modes(mt5, sym_info)
        res = _send_with_filling_fallback(mt5, req, filling_modes)
        retcode = int(getattr(res, "retcode", -1)) if res is not None else -1
        if res is not None and retcode in done_codes:
            profit_val = float(getattr(p, "profit", 0.0) or 0.0)
            total_realized_pnl += profit_val
            closed.append(
                {
                    "ticket": int(getattr(p, "ticket", 0)),
                    "symbol": sym,
                    "side": pos_side,
                    "volume": float(getattr(p, "volume", 0.0)),
                    "entry_price": float(getattr(p, "price_open", 0.0)),
                    "exit_price": round(
                        float(getattr(res, "price", close_px) or close_px), digits
                    ),
                    "order": int(getattr(res, "order", 0) or 0),
                    "deal": int(getattr(res, "deal", 0) or 0),
                    "retcode": retcode,
                    "pnl": round(profit_val, 4),
                    "reason": comment,
                }
            )
        else:
            res_comment = str(getattr(res, "comment", "") or "") if res is not None else "order_send returned None"
            errors.append(
                {
                    "ticket": int(getattr(p, "ticket", 0)),
                    "retcode": retcode,
                    "error": f"Failed to close ticket {getattr(p, 'ticket', 0)} (retcode={retcode}: {res_comment}).",
                }
            )

    return {
        "ok": len(errors) == 0,
        "closed": closed,
        "errors": errors,
        "total_realized_pnl": round(total_realized_pnl, 4),
    }


def execute_worker_command(
    payload: dict[str, Any], *, mt5_module: Any = None
) -> dict[str, Any]:
    """Execute a single MT5 worker JSON command."""
    action = str((payload or {}).get("action") or "").strip().lower()
    if action not in {"health", "positions", "open_order", "close_positions"}:
        return {"ok": False, "error": f"Unsupported MT5 worker action: {action!r}."}

    mt5 = mt5_module
    if mt5 is None:
        try:
            mt5 = importlib.import_module("MetaTrader5")
        except ImportError as exc:
            return {
                "ok": False,
                "error": f"MetaTrader5 package is not installed in this Python interpreter: {exc}",
            }

    if not mt5.initialize():
        err = mt5.last_error() if hasattr(mt5, "last_error") else "unknown"
        return {
            "ok": False,
            "terminal_connected": False,
            "trade_allowed": False,
            "error": f"mt5.initialize() failed (last_error={err}). Ensure MetaTrader 5 Terminal is open.",
        }

    try:
        if action == "health":
            return _account_snapshot(mt5, str(payload.get("symbol") or "XAUUSDc"))
        if action == "positions":
            return _handle_positions(mt5, payload)
        if action == "open_order":
            return _handle_open_order(mt5, payload)
        if action == "close_positions":
            return _handle_close_positions(mt5, payload)
        return {"ok": False, "error": f"Unhandled action: {action!r}."}
    except Exception as exc:
        return {"ok": False, "error": f"MT5 worker exception ({type(exc).__name__}): {exc}"}
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Standalone MT5 Execution Worker")
    parser.add_argument(
        "--payload-file",
        default="",
        help="Optional path to JSON payload file (defaults to reading stdin).",
    )
    args = parser.parse_args()

    try:
        if args.payload_file:
            raw_text = Path(args.payload_file).read_text(encoding="utf-8")
        else:
            raw_text = sys.stdin.read()
        payload = json.loads(raw_text) if raw_text.strip() else {}
    except Exception as exc:
        out = {"ok": False, "error": f"Invalid worker JSON input: {exc}"}
        print(json.dumps(out, ensure_ascii=False))
        sys.exit(1)

    result = execute_worker_command(payload)
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":
    _cli()
