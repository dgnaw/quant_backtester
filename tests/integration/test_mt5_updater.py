"""Integration & unit tests for MT5 SQLite updater, tick_volume mapping, and Flask endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quant_backtester.web import DatasetStore, QuantWebAdapter, create_app
from quant_backtester.web.mt5_updater import (
    RECOMMENDED_TABLES,
    get_mt5_status,
    parse_table_spec,
    update_tables_via_mt5,
)


class _FakeMT5:
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_H1 = 60
    TIMEFRAME_D1 = 1440

    def __init__(self, *, init_ok: bool = True, broker_suffix: str = "m", fail_symbols: set[str] | None = None):
        self._init_ok = init_ok
        self._suffix = broker_suffix
        self._fail_symbols = fail_symbols or set()
        self.shutdown_called = False

    def initialize(self) -> bool:
        return self._init_ok

    def shutdown(self) -> None:
        self.shutdown_called = True

    def last_error(self) -> tuple[int, str]:
        return (-1, "FAKE_MT5_ERROR")

    def symbol_select(self, sym: str, enable: bool) -> bool:
        base = sym[:-len(self._suffix)] if self._suffix and sym.endswith(self._suffix) else sym
        if base in self._fail_symbols:
            return False
        if self._suffix:
            return sym.endswith(self._suffix)
        return True

    def copy_rates_from_pos(self, sym: str, tf: int, start_pos: int, count: int) -> list[dict[str, Any]]:
        n = min(count, 45)
        step = tf * 60
        base_ts = 1760000000
        rows = []
        for i in range(n):
            px = 2000.0 + i * 0.5
            rows.append(
                {
                    "time": base_ts + i * step,
                    "open": px,
                    "high": px + 1.5,
                    "low": px - 1.2,
                    "close": px + 0.3,
                    "tick_volume": 777 + i,
                    "spread": 12,
                }
            )
        return rows


def test_parse_table_spec_valid_and_invalid() -> None:
    assert parse_table_spec("xauusd_h1") == ("XAUUSD", "H1")
    assert parse_table_spec("EURUSD_M15") == ("EURUSD", "M15")
    with pytest.raises(ValueError):
        parse_table_spec("DROP TABLE; --")
    with pytest.raises(ValueError):
        parse_table_spec("XAUUSD_M99")


def test_update_tables_via_mt5_upsert_suffix_and_fault_tolerance(tmp_path: Path) -> None:
    db_path = tmp_path / "market_data.db"
    fake = _FakeMT5(broker_suffix="m", fail_symbols={"BADSYM"})

    rep1 = update_tables_via_mt5(
        db_path,
        tables=["XAUUSD_H1", "BADSYM_M15"],
        mt5_module=fake,
    )
    assert rep1["ok"] is True
    assert fake.shutdown_called is True
    assert rep1["summary"]["succeeded"] == 1
    assert rep1["summary"]["failed"] == 1
    assert rep1["summary"]["total_added_rows"] == 45

    xau_row = next(r for r in rep1["results"] if r["table"] == "XAUUSD_H1")
    assert xau_row["broker_symbol"] == "XAUUSDm"
    assert xau_row["total_rows"] == 45

    # Re-running with identical data adds 0 duplicates
    rep2 = update_tables_via_mt5(db_path, tables=["XAUUSD_H1"], mt5_module=fake)
    assert rep2["ok"] is True
    assert rep2["summary"]["total_added_rows"] == 0
    assert rep2["results"][0]["total_rows"] == 45

    # Verify DatasetStore loads real tick_volume -> volume and real bar count
    ds_store = DatasetStore(project_root=tmp_path)
    meta_list = ds_store.list_datasets()
    sql_meta = next(d for d in meta_list if d["dataset_id"] == "sqlite:XAUUSD_H1")
    assert sql_meta["bars"] == 45
    assert sql_meta["end_time"] is not None

    loaded_df = ds_store.load("sqlite:XAUUSD_H1")
    assert len(loaded_df) == 45
    assert float(loaded_df["volume"].iloc[0]) == 777.0


def test_mt5_init_failure_returns_clean_error(tmp_path: Path) -> None:
    db_path = tmp_path / "market_data.db"
    rep = update_tables_via_mt5(db_path, tables=["XAUUSD_H1"], mt5_module=_FakeMT5(init_ok=False))
    assert rep["ok"] is False
    assert "MetaTrader 5" in rep["error"]


def test_flask_mt5_status_and_update_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_store = DatasetStore(project_root=tmp_path)
    adapter = QuantWebAdapter(dataset_store=ds_store)
    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    r_st = client.get("/api/mt5/status")
    assert r_st.status_code == 200
    st = r_st.get_json()["status"]
    assert len(st["missing_recommended_tables"]) == len(RECOMMENDED_TABLES)

    fake = _FakeMT5(broker_suffix="")
    monkeypatch.setattr(
        "quant_backtester.web.app.run_mt5_update_bridge",
        lambda project_root, db_path, tables=None, include_missing_recommended=False, custom_tables=None: update_tables_via_mt5(
            db_path,
            tables=tables,
            include_missing_recommended=include_missing_recommended,
            custom_tables=custom_tables,
            mt5_module=fake,
        ),
    )

    r_up = client.post(
        "/api/mt5/update",
        json={"include_missing_recommended": True, "custom_tables": "BTCUSD_H1"},
    )
    assert r_up.status_code == 200
    body = r_up.get_json()
    assert body["ok"] is True
    assert body["summary"]["succeeded"] == len(RECOMMENDED_TABLES) + 1
    assert any(d["dataset_id"] == "sqlite:BTCUSD_H1" for d in body["datasets"])
    assert len(body["status"]["missing_recommended_tables"]) == 0
