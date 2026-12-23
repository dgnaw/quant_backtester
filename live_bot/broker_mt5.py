"""MetaTrader 5 broker gateway delegating to standalone mt5_exec_worker (in-process or quant_env subprocess)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from quant_backtester.execution.boundary import (
    ExecutionEnvironment,
    LiveBrokerGateway,
)

from .config import BotMode
from .mt5_exec_worker import execute_worker_command


def find_mt5_python_executable(project_root: Path | None = None) -> tuple[str | None, str]:
    """Locate a Python interpreter that has `MetaTrader5` installed (no Flask dependency).

    Returns `(executable_path_or_none, mode)` where mode is one of:
    - `'in_process'`
    - `'subprocess'`
    - `'unavailable'`
    """
    if importlib.util.find_spec("MetaTrader5") is not None:
        return sys.executable, "in_process"

    env_override = os.environ.get("QUANT_MT5_PYTHON")
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override))

    root = project_root or Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            root / "quant_env" / "Scripts" / "python.exe",
            root / "quant_env" / "bin" / "python",
            root / ".venv" / "Scripts" / "python.exe",
            root / "venv" / "Scripts" / "python.exe",
        ]
    )

    for cand in candidates:
        if cand.exists():
            return str(cand), "subprocess"
    return None, "unavailable"


class MT5BrokerGateway(LiveBrokerGateway):
    """Live/Demo MetaTrader 5 gateway isolated behind `LiveBrokerGateway`."""

    execution_environment: ExecutionEnvironment = ExecutionEnvironment.LIVE
    is_live_broker: bool = True

    def __init__(
        self,
        *,
        project_root: Path | str | None = None,
        symbol: str = "XAUUSDc",
        expected_mode: BotMode | str = BotMode.DEMO,
        allow_live_real_money: bool = False,
        magic_number: int = 202612,
        deviation_points: int = 25,
        timeout_seconds: int = 30,
        worker_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.project_root = (
            Path(project_root)
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.symbol = str(symbol or "XAUUSDc").strip()
        self.expected_mode = (
            expected_mode
            if isinstance(expected_mode, BotMode)
            else BotMode(str(expected_mode).strip().upper())
        )
        self.allow_live_real_money = bool(allow_live_real_money)
        self.magic_number = int(magic_number)
        self.deviation_points = int(deviation_points)
        self.timeout_seconds = max(5, int(timeout_seconds))
        self._worker_runner = worker_runner
        self._worker_script = Path(__file__).resolve().with_name("mt5_exec_worker.py")
        self._connected = False
        self._last_health: dict[str, Any] = {}

    def _invoke_worker(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._worker_runner is not None:
            res = self._worker_runner(dict(payload))
            return res if isinstance(res, dict) else {"ok": False, "error": "Invalid mock worker response."}

        py_exec, mode = find_mt5_python_executable(self.project_root)
        if mode == "in_process":
            return execute_worker_command(payload)

        if mode == "unavailable" or not py_exec:
            return {
                "ok": False,
                "terminal_connected": False,
                "trade_allowed": False,
                "error": (
                    "MetaTrader5 Python environment not found "
                    "(checked current Python and quant_env/Scripts/python.exe)."
                ),
            }

        cmd = [py_exec, str(self._worker_script)]
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(payload, ensure_ascii=False),
                cwd=str(self.project_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"MT5 execution worker timed out after {self.timeout_seconds}s.",
            }
        except OSError as exc:
            return {
                "ok": False,
                "error": f"Failed to launch MT5 worker subprocess: {exc}",
            }

        stdout = (proc.stdout or "").strip()
        if stdout:
            for line in reversed(stdout.splitlines()):
                text = line.strip()
                if text.startswith("{") and text.endswith("}"):
                    try:
                        parsed = json.loads(text)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        pass

        stderr = (proc.stderr or stdout).strip()[:400]
        return {
            "ok": False,
            "error": f"MT5 worker exited with code {proc.returncode}: {stderr}",
        }

    def connect(self) -> None:
        health = self.get_account_status()
        if not health.get("ok"):
            self._connected = False
            raise ConnectionError(
                str(health.get("error") or "Failed to connect to MetaTrader 5 terminal.")
            )
        self._last_health = health
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_account_status(self, symbol: str | None = None) -> dict[str, Any]:
        health = self._invoke_worker(
            {"action": "health", "symbol": symbol or self.symbol}
        )
        if health.get("ok"):
            self._last_health = health
        return health

    def get_open_positions(
        self, magic_number: int | None = None, symbol: str | None = None
    ) -> list[dict[str, Any]]:
        eff_magic = self.magic_number if magic_number is None else int(magic_number)
        res = self._invoke_worker(
            {
                "action": "positions",
                "magic": eff_magic,
                "symbol": str(symbol or "").strip(),
            }
        )
        if not res.get("ok"):
            return []
        positions = res.get("positions") or []
        return [
            dict(p)
            for p in positions
            if int(p.get("magic", -1)) == eff_magic
        ]

    def submit_live_order(self, order_req: dict[str, Any]) -> dict[str, Any]:
        eff_mode_raw = order_req.get("expected_mode", self.expected_mode)
        eff_mode = (
            eff_mode_raw
            if isinstance(eff_mode_raw, BotMode)
            else BotMode(str(eff_mode_raw).strip().upper())
        )
        eff_allow_live = bool(
            order_req.get("allow_live_real_money", self.allow_live_real_money)
        )
        symbol = str(order_req.get("symbol") or self.symbol).strip()

        # Defense-in-depth mode lock before invoking order_send on MT5
        if eff_mode == BotMode.LIVE and not eff_allow_live:
            return {
                "ok": False,
                "code": "LIVE_LOCK_DISABLED",
                "error": "LIVE real-money order blocked because allow_live_real_money is False.",
            }

        if eff_mode == BotMode.DEMO:
            health = self.get_account_status(symbol)
            if not health.get("ok"):
                return {
                    "ok": False,
                    "code": "MT5_HEALTH_FAILED",
                    "error": str(health.get("error") or "Cannot verify MT5 account trade mode."),
                }
            acct_mode = str(health.get("account_trade_mode") or "").strip().upper()
            if acct_mode != "DEMO":
                return {
                    "ok": False,
                    "code": "ACCOUNT_MODE_MISMATCH",
                    "error": (
                        f"Refused DEMO order: MT5 account trade_mode is '{acct_mode or 'UNKNOWN'}' "
                        f"(expected 'DEMO')."
                    ),
                }

        worker_payload: dict[str, Any] = {
            "action": "open_order",
            "symbol": symbol,
            "side": order_req.get("side"),
            "volume": float(order_req.get("volume", order_req.get("lot", 0.01))),
            "sl": order_req.get("sl"),
            "tp": order_req.get("tp"),
            "sl_pct": order_req.get("sl_pct"),
            "tp_pct": order_req.get("tp_pct"),
            "magic": int(order_req.get("magic", self.magic_number)),
            "deviation_points": int(
                order_req.get("deviation_points", self.deviation_points)
            ),
            "expected_mode": eff_mode.value,
            "allow_live_real_money": eff_allow_live,
            "comment": str(order_req.get("comment") or "QuantBot"),
        }
        return self._invoke_worker(worker_payload)

    def close_positions(
        self,
        magic_number: int | None = None,
        side: str | None = None,
        current_price: float | None = None,
        reason: str = "EXIT",
        bar_time: str | None = None,
    ) -> dict[str, Any]:
        del current_price, bar_time  # MT5 always closes at live broker bid/ask
        eff_magic = self.magic_number if magic_number is None else int(magic_number)
        return self._invoke_worker(
            {
                "action": "close_positions",
                "magic": eff_magic,
                "side": side,
                "symbol": self.symbol,
                "deviation_points": self.deviation_points,
                "comment": str(reason or "QuantBot_CLOSE"),
            }
        )
