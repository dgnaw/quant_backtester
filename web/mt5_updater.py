"""MetaTrader 5 (MT5) OHLCV updater for market_data.db with automatic quant_env worker bridge."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

RECOMMENDED_TABLES: tuple[str, ...] = (
    "XAUUSD_M5",
    "XAUUSD_M15",
    "XAUUSD_H1",
    "XAUUSD_D1",
    "EURUSD_M5",
    "EURUSD_M15",
    "EURUSD_H1",
    "EURUSD_D1",
    "GBPUSD_M15",
    "GBPUSD_H1",
    "GBPUSD_D1",
    "USDJPY_M15",
    "USDJPY_H1",
    "USDJPY_D1",
)

SUPPORTED_TIMEFRAMES: tuple[str, ...] = ("M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1")

DEFAULT_FULL_CANDLES_BY_TF: dict[str, int] = {
    "M1": 5000,
    "M5": 5000,
    "M15": 5000,
    "M30": 4000,
    "H1": 3000,
    "H4": 2000,
    "D1": 1000,
    "W1": 500,
}

DEFAULT_INCREMENTAL_CANDLES_BY_TF: dict[str, int] = {
    "M1": 1500,
    "M5": 1000,
    "M15": 800,
    "M30": 600,
    "H1": 500,
    "H4": 400,
    "D1": 300,
    "W1": 120,
}

_TABLE_RE = re.compile(r"^([A-Za-z0-9]+)_(M1|M5|M15|M30|H1|H4|D1|W1)$")
_COMMON_SUFFIXES: tuple[str, ...] = ("", "m", ".a", ".c", "pro", "_i", "c", ".")


def parse_table_spec(table_name: str) -> tuple[str, str]:
    """Validate and split `<SYMBOL>_<TF>` into `(symbol, timeframe_name)`."""
    clean = str(table_name or "").strip().upper()
    m = _TABLE_RE.match(clean)
    if not m:
        raise ValueError(
            f"Tên bảng '{table_name}' không hợp lệ. Cần định dạng <SYMBOL>_<TF>, ví dụ XAUUSD_H1 hoặc BTCUSD_M15."
        )
    return m.group(1), m.group(2)


def _list_db_tables_meta(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    out: list[dict[str, Any]] = []
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name ASC"
        ).fetchall()
        for (tbl,) in rows:
            tname = str(tbl)
            try:
                cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0])
                mn, mx = conn.execute(f'SELECT MIN(time), MAX(time) FROM "{tname}"').fetchone()
            except Exception:
                cnt, mn, mx = 0, None, None
            out.append(
                {
                    "table": tname,
                    "rows": cnt,
                    "min_time": str(mn) if mn is not None else None,
                    "max_time": str(mx) if mx is not None else None,
                }
            )
    return out


def find_mt5_python_executable(project_root: Path | None = None) -> tuple[str | None, str]:
    """Locate a Python interpreter that has `MetaTrader5` installed.

    Returns `(executable_path_or_inprocess, mode)` where mode is one of:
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


def get_mt5_status(project_root: Path | None = None, db_path: Path | None = None) -> dict[str, Any]:
    """Inspect MT5 worker availability, existing SQLite tables, and missing recommended tables."""
    root = project_root or Path(__file__).resolve().parents[2]
    eff_db = db_path or (root / "market_data.db")
    py_exec, mode = find_mt5_python_executable(root)
    existing = _list_db_tables_meta(eff_db)
    existing_names = {t["table"].upper() for t in existing}
    missing = [t for t in RECOMMENDED_TABLES if t not in existing_names]
    short_tables = [t["table"] for t in existing if t["rows"] < 200]
    return {
        "mt5_available": mode != "unavailable",
        "execution_mode": mode,
        "mt5_python": py_exec,
        "db_path": str(eff_db),
        "existing_tables": existing,
        "missing_recommended_tables": missing,
        "short_tables": short_tables,
        "recommended_tables": list(RECOMMENDED_TABLES),
        "supported_timeframes": list(SUPPORTED_TIMEFRAMES),
    }


def resolve_mt5_symbol(mt5_mod: Any, symbol: str) -> str:
    """Resolve broker-specific symbol suffix (e.g. XAUUSD -> XAUUSDm on Exness)."""
    for sfx in _COMMON_SUFFIXES:
        candidate = f"{symbol}{sfx}"
        if mt5_mod.symbol_select(candidate, True):
            return candidate
    return symbol


def _ensure_table(cursor: sqlite3.Cursor, table_name: str) -> None:
    cursor.execute(
        f"""
        CREATE TABLE IF NOT EXISTS "{table_name}" (
            time        TEXT PRIMARY KEY,
            open        REAL NOT NULL,
            high        REAL NOT NULL,
            low         REAL NOT NULL,
            close       REAL NOT NULL,
            tick_volume INTEGER NOT NULL,
            spread      INTEGER NOT NULL
        )
        """
    )


def upsert_ohlcv_sqlite(db_path: Path, table_name: str, df: pd.DataFrame) -> dict[str, Any]:
    """Insert new OHLCV candles into SQLite without duplicating existing timestamps."""
    parse_table_spec(table_name)
    work = df.copy()
    work["time"] = work["time"].astype(str)
    work["high"] = np.maximum(work["high"], np.maximum(work["open"], work["close"]))
    work["low"] = np.minimum(work["low"], np.minimum(work["open"], work["close"]))
    if "tick_volume" not in work.columns:
        work["tick_volume"] = work.get("volume", 0)
    if "spread" not in work.columns:
        work["spread"] = 0

    rows = [
        (
            str(r.time),
            float(r.open),
            float(r.high),
            float(r.low),
            float(r.close),
            int(r.tick_volume),
            int(r.spread),
        )
        for r in work[["time", "open", "high", "low", "close", "tick_volume", "spread"]].itertuples(index=False)
    ]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        _ensure_table(cur, table_name)
        before_count = int(cur.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0])

        # Historical bars: ignore existing; last 2 bars: replace so recently closed candle is fresh
        hist_rows = rows[:-2] if len(rows) > 2 else []
        tail_rows = rows[-2:] if rows else []

        if hist_rows:
            cur.executemany(
                f"""
                INSERT OR IGNORE INTO "{table_name}"
                    (time, open, high, low, close, tick_volume, spread)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                hist_rows,
            )
        if tail_rows:
            cur.executemany(
                f"""
                INSERT OR REPLACE INTO "{table_name}"
                    (time, open, high, low, close, tick_volume, spread)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                tail_rows,
            )
        conn.commit()
        after_count = int(cur.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0])
        latest_time = cur.execute(f'SELECT MAX(time) FROM "{table_name}"').fetchone()[0]

    return {
        "added_rows": max(0, after_count - before_count),
        "fetched_rows": len(rows),
        "total_rows": after_count,
        "latest_time": str(latest_time) if latest_time is not None else None,
    }


def _fetch_mt5_dataframe(mt5_mod: Any, symbol: str, tf_name: str, num_candles: int) -> tuple[str, pd.DataFrame]:
    tf_const = getattr(mt5_mod, f"TIMEFRAME_{tf_name}", None)
    if tf_const is None:
        raise ValueError(f"MT5 không hỗ trợ khung thời gian '{tf_name}'.")

    actual_symbol = resolve_mt5_symbol(mt5_mod, symbol)
    if not mt5_mod.symbol_select(actual_symbol, True):
        raise ConnectionError(f"Không thể kích hoạt mã '{actual_symbol}' trong Market Watch của MT5.")

    rates = mt5_mod.copy_rates_from_pos(actual_symbol, tf_const, 0, int(num_candles))
    if rates is None or len(rates) == 0:
        err = mt5_mod.last_error() if hasattr(mt5_mod, "last_error") else "unknown"
        raise RuntimeError(f"Không thể tải nến cho '{actual_symbol}' ({tf_name}). Mã lỗi MT5: {err}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    if "tick_volume" not in df.columns:
        df["tick_volume"] = df.get("real_volume", 0)
    if "spread" not in df.columns:
        df["spread"] = 0
    return actual_symbol, df[["time", "open", "high", "low", "close", "tick_volume", "spread"]]


def update_tables_via_mt5(
    db_path: Path,
    tables: Sequence[str] | None = None,
    *,
    include_missing_recommended: bool = False,
    custom_tables: Sequence[str] | None = None,
    mt5_module: Any = None,
) -> dict[str, Any]:
    """Fetch latest OHLCV from MetaTrader 5 and upsert into `market_data.db`."""
    mt5_mod = mt5_module
    if mt5_mod is None:
        try:
            mt5_mod = importlib.import_module("MetaTrader5")
        except ImportError as exc:
            return {
                "ok": False,
                "error": f"Không tìm thấy thư viện MetaTrader5 trong môi trường Python hiện tại: {exc}",
                "results": [],
            }

    existing_meta = {t["table"].upper(): t for t in _list_db_tables_meta(db_path)}
    target_set: list[str] = []

    def _add_unique(name: str) -> None:
        clean = str(name or "").strip().upper()
        if clean and clean not in target_set:
            target_set.append(clean)

    if tables:
        for t in tables:
            _add_unique(t)
    else:
        for t in sorted(existing_meta.keys()):
            _add_unique(t)
        if not target_set:
            for t in RECOMMENDED_TABLES:
                _add_unique(t)

    if include_missing_recommended:
        for t in RECOMMENDED_TABLES:
            _add_unique(t)

    for t in (custom_tables or []):
        _add_unique(t)

    if not mt5_mod.initialize():
        err = mt5_mod.last_error() if hasattr(mt5_mod, "last_error") else "unknown"
        return {
            "ok": False,
            "error": (
                f"Không thể kết nối tới MetaTrader 5 Terminal (mã lỗi: {err}). "
                "Hãy mở ứng dụng MetaTrader 5 trên Windows và đăng nhập tài khoản trước khi bấm Cập nhật."
            ),
            "results": [],
        }

    results: list[dict[str, Any]] = []
    success_count = 0
    failed_count = 0
    total_added = 0

    try:
        for tbl in target_set:
            try:
                sym, tf_name = parse_table_spec(tbl)
                prev_rows = existing_meta.get(tbl, {}).get("rows", 0)
                num_candles = (
                    DEFAULT_FULL_CANDLES_BY_TF.get(tf_name, 3000)
                    if prev_rows < 300
                    else DEFAULT_INCREMENTAL_CANDLES_BY_TF.get(tf_name, 800)
                )
                broker_sym, df = _fetch_mt5_dataframe(mt5_mod, sym, tf_name, num_candles)
                stats = upsert_ohlcv_sqlite(db_path, tbl, df)
                success_count += 1
                total_added += stats["added_rows"]
                results.append(
                    {
                        "table": tbl,
                        "broker_symbol": broker_sym,
                        "timeframe": tf_name,
                        "ok": True,
                        **stats,
                        "error": None,
                    }
                )
            except Exception as exc:
                failed_count += 1
                results.append(
                    {
                        "table": tbl,
                        "broker_symbol": None,
                        "timeframe": None,
                        "ok": False,
                        "added_rows": 0,
                        "fetched_rows": 0,
                        "total_rows": existing_meta.get(tbl, {}).get("rows", 0),
                        "latest_time": existing_meta.get(tbl, {}).get("max_time"),
                        "error": str(exc),
                    }
                )
    finally:
        try:
            mt5_mod.shutdown()
        except Exception:
            pass

    return {
        "ok": success_count > 0 or failed_count == 0,
        "error": None if success_count > 0 else "Tất cả các bảng đều cập nhật thất bại.",
        "summary": {
            "requested": len(target_set),
            "succeeded": success_count,
            "failed": failed_count,
            "total_added_rows": total_added,
        },
        "results": results,
    }


def run_mt5_update_bridge(
    project_root: Path | None = None,
    db_path: Path | None = None,
    *,
    tables: Sequence[str] | None = None,
    include_missing_recommended: bool = False,
    custom_tables: Sequence[str] | None = None,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run MT5 update in-process if available, else delegate cleanly to `quant_env` subprocess."""
    root = project_root or Path(__file__).resolve().parents[2]
    eff_db = db_path or (root / "market_data.db")
    py_exec, mode = find_mt5_python_executable(root)

    if mode == "in_process":
        return update_tables_via_mt5(
            eff_db,
            tables=tables,
            include_missing_recommended=include_missing_recommended,
            custom_tables=custom_tables,
        )

    if mode == "unavailable" or not py_exec:
        return {
            "ok": False,
            "error": (
                "Không tìm thấy môi trường Python có cài thư viện MetaTrader5 "
                "(đã tìm trong Python hiện tại và quant_env/Scripts/python.exe)."
            ),
            "results": [],
        }

    cmd = [
        py_exec,
        str(Path(__file__).resolve()),
        "--db",
        str(eff_db),
        "--json",
    ]
    if tables:
        cmd.extend(["--tables", ",".join(tables)])
    if include_missing_recommended:
        cmd.append("--include-missing")
    if custom_tables:
        cmd.extend(["--custom", ",".join(custom_tables)])

    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"Quá thời gian chờ cập nhật MT5 ({timeout_seconds}s). Kiểm tra lại kết nối MT5 Terminal.",
            "results": [],
        }

    stdout = (proc.stdout or "").strip()
    if stdout:
        # Parse last JSON object printed on stdout
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    pass
    return {
        "ok": False,
        "error": f"MT5 worker trả về lỗi (exit={proc.returncode}): {(proc.stderr or stdout)[:400]}",
        "results": [],
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="MT5 SQLite Market Data Updater")
    parser.add_argument("--db", default="market_data.db", help="Đường dẫn tới market_data.db")
    parser.add_argument("--tables", default="", help="Danh sách bảng cách nhau bởi dấu phẩy")
    parser.add_argument("--custom", default="", help="Danh sách bảng mới bổ sung cách nhau bởi dấu phẩy")
    parser.add_argument("--include-missing", action="store_true", help="Tạo và tải thêm 6 bảng đề xuất còn thiếu")
    parser.add_argument("--json", action="store_true", help="Xuất kết quả dạng JSON 1 dòng")
    args = parser.parse_args()

    tables = [x.strip() for x in args.tables.split(",") if x.strip()] or None
    custom = [x.strip() for x in args.custom.split(",") if x.strip()] or None
    report = update_tables_via_mt5(
        Path(args.db),
        tables=tables,
        include_missing_recommended=args.include_missing,
        custom_tables=custom,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if report.get("ok") else 1)


if __name__ == "__main__":
    _cli()
