"""Dataset registry and loaders (Synthetic Multi-Regime, Sample CSV, SQLite, User Upload)."""

from __future__ import annotations

import io
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_backtester.data.validator import DataValidator


@dataclass
class DatasetMeta:
    dataset_id: str
    label: str
    source_type: str
    bars: int
    start_time: str | None = None
    end_time: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "label": self.label,
            "source_type": self.source_type,
            "bars": self.bars,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "description": self.description,
        }


def generate_synthetic_multi_regime(n_bars: int = 360, seed: int = 42) -> pd.DataFrame:
    """Deterministic multi-regime hourly OHLCV dataset (Bull -> Sideways -> Bear -> Bull High-Vol -> Sideways)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-01", periods=n_bars, freq="1h", tz="UTC")
    seg = max(40, n_bars // 5)

    closes = [2000.0]
    for i in range(1, n_bars):
        if i < seg:
            # Bull Low-Vol
            drift, sigma = 1.65, 1.4
        elif i < 2 * seg:
            # Sideways oscillating
            center = closes[seg - 1]
            drift = -0.18 * (closes[-1] - center) + 3.2 * np.sin(i * 0.65)
            sigma = 1.1
        elif i < 3 * seg:
            # Bear High-Vol
            drift, sigma = -1.95, 3.6
        elif i < 4 * seg:
            # Bull High-Vol breakout
            drift, sigma = 2.15, 3.4
        else:
            # Sideways Low-Vol consolidation
            center = closes[4 * seg - 1]
            drift = -0.16 * (closes[-1] - center) + 2.4 * np.cos(i * 0.55)
            sigma = 1.0
        nxt = max(50.0, closes[-1] + drift + float(rng.normal(0.0, sigma)))
        closes.append(nxt)

    opens = [closes[0]] + closes[:-1]
    c_arr = np.asarray(closes, dtype=float)
    o_arr = np.asarray(opens, dtype=float)
    wick_up = np.abs(rng.normal(1.6, 0.8, size=n_bars)) + 0.5
    wick_dn = np.abs(rng.normal(1.6, 0.8, size=n_bars)) + 0.5
    highs = np.maximum(o_arr, c_arr) + wick_up
    lows = np.maximum(1.0, np.minimum(o_arr, c_arr) - wick_dn)
    vols = np.round(1200.0 + np.abs(c_arr - o_arr) * 180.0 + rng.uniform(50.0, 400.0, size=n_bars), 2)

    return pd.DataFrame(
        {
            "time": times,
            "open": np.round(o_arr, 4),
            "high": np.round(highs, 4),
            "low": np.round(lows, 4),
            "close": np.round(c_arr, 4),
            "volume": vols,
        }
    )


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {c: str(c).strip().lower() for c in df.columns}
    work = df.rename(columns=renamed).copy()

    # Common alias mappings
    if "time" not in work.columns:
        for alias in ("timestamp", "date", "datetime", "open_time"):
            if alias in work.columns:
                work = work.rename(columns={alias: "time"})
                break

    required = ["time", "open", "high", "low", "close"]
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(f"Thiếu cột dữ liệu bắt buộc: {missing}. Cần tối thiểu time, open, high, low, close.")

    if "volume" not in work.columns:
        for v_alias in ("tick_volume", "real_volume", "vol"):
            if v_alias in work.columns:
                work = work.rename(columns={v_alias: "volume"})
                break
        if "volume" not in work.columns:
            work["volume"] = 1000.0

    work["time"] = pd.to_datetime(work["time"], utc=True, errors="coerce")
    work = work.dropna(subset=["time", "open", "high", "low", "close"]).copy()
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["open", "high", "low", "close"]).copy()
    work["volume"] = work["volume"].fillna(1000.0)
    work = work.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    # Ensure OHLC invariants
    work["high"] = np.maximum(work["high"], np.maximum(work["open"], work["close"]))
    work["low"] = np.minimum(work["low"], np.minimum(work["open"], work["close"]))

    clean = work[["time", "open", "high", "low", "close", "volume"]].copy()
    if len(clean) < 20:
        raise ValueError(f"Dữ liệu quá ngắn ({len(clean)} nến). Cần tối thiểu 20 nến để backtest.")

    DataValidator().validate(clean)
    return clean


class DatasetStore:
    """Manages built-in, local file, SQLite, and session-uploaded OHLCV datasets."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._root = project_root or Path(__file__).resolve().parents[2]
        self._uploaded: dict[str, tuple[DatasetMeta, pd.DataFrame]] = {}
        self._synthetic_cache: dict[str, pd.DataFrame] = {
            "synthetic_multi_regime_360": generate_synthetic_multi_regime(360, seed=42),
            "synthetic_multi_regime_600": generate_synthetic_multi_regime(600, seed=108),
        }

    def _sample_csv_path(self) -> Path:
        return self._root / "quant_backtester" / "examples" / "sample_ohlc.csv"

    def _sqlite_db_path(self) -> Path:
        return self._root / "market_data.db"

    def _list_sqlite_tables_meta(self) -> list[dict[str, Any]]:
        db_path = self._sqlite_db_path()
        if not db_path.exists():
            return []
        out: list[dict[str, Any]] = []
        try:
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
                            "start_time": str(mn) if mn is not None else None,
                            "end_time": str(mx) if mx is not None else None,
                        }
                    )
        except Exception:
            return []
        return out

    def _list_sqlite_tables(self) -> list[str]:
        return [m["table"] for m in self._list_sqlite_tables_meta()]

    def list_datasets(self) -> list[dict[str, Any]]:
        items: list[DatasetMeta] = []

        for key, label, desc in [
            (
                "synthetic_multi_regime_360",
                "Synthetic Multi-Regime (360H)",
                "360 nến H1 luân phiên Bull / Sideways / Bear / High-Vol — tối ưu để kiểm thử nhanh",
            ),
            (
                "synthetic_multi_regime_600",
                "Synthetic Multi-Regime (600H)",
                "600 nến H1 đa chế độ — phù hợp Walk-Forward nhiều folds",
            ),
        ]:
            df = self._synthetic_cache[key]
            items.append(
                DatasetMeta(
                    dataset_id=key,
                    label=label,
                    source_type="SYNTHETIC",
                    bars=len(df),
                    start_time=pd.Timestamp(df["time"].iloc[0]).isoformat(),
                    end_time=pd.Timestamp(df["time"].iloc[-1]).isoformat(),
                    description=desc,
                )
            )

        sample_path = self._sample_csv_path()
        if sample_path.exists():
            try:
                sdf = _normalize_ohlcv_df(pd.read_csv(sample_path))
                items.append(
                    DatasetMeta(
                        dataset_id="sample_ohlc",
                        label="sample_ohlc.csv (Built-in)",
                        source_type="CSV_BUILTIN",
                        bars=len(sdf),
                        start_time=pd.Timestamp(sdf["time"].iloc[0]).isoformat(),
                        end_time=pd.Timestamp(sdf["time"].iloc[-1]).isoformat(),
                        description="Tệp dữ liệu mẫu tích hợp trong quant_backtester/examples/",
                    )
                )
            except Exception:
                pass

        for tmeta in self._list_sqlite_tables_meta():
            tbl = tmeta["table"]
            latest_str = (tmeta["end_time"] or "")[:16]
            desc = (
                f"MT5 SQLite · Mới nhất: {latest_str}"
                if latest_str
                else f"Bảng '{tbl}' từ market_data.db cục bộ"
            )
            items.append(
                DatasetMeta(
                    dataset_id=f"sqlite:{tbl}",
                    label=f"SQLite: {tbl}",
                    source_type="SQLITE",
                    bars=int(tmeta["rows"]),
                    start_time=tmeta["start_time"],
                    end_time=tmeta["end_time"],
                    description=desc,
                )
            )

        for meta, _ in self._uploaded.values():
            items.append(meta)

        return [m.to_dict() for m in items]

    def register_csv_bytes(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        raw_df = pd.read_csv(io.StringIO(text))
        clean_df = _normalize_ohlcv_df(raw_df)
        ds_id = f"upload:{uuid.uuid4().hex[:8]}"
        meta = DatasetMeta(
            dataset_id=ds_id,
            label=f"Uploaded: {filename}",
            source_type="UPLOAD_CSV",
            bars=len(clean_df),
            start_time=pd.Timestamp(clean_df["time"].iloc[0]).isoformat(),
            end_time=pd.Timestamp(clean_df["time"].iloc[-1]).isoformat(),
            description=f"Tải lên bởi người dùng ({len(clean_df)} nến)",
        )
        self._uploaded[ds_id] = (meta, clean_df)
        return meta.to_dict()

    def load(self, dataset_id: str, max_bars: int | None = None) -> pd.DataFrame:
        if dataset_id in self._synthetic_cache:
            df = self._synthetic_cache[dataset_id].copy()
        elif dataset_id == "sample_ohlc":
            df = _normalize_ohlcv_df(pd.read_csv(self._sample_csv_path()))
        elif dataset_id.startswith("upload:"):
            if dataset_id not in self._uploaded:
                raise KeyError(f"Dataset '{dataset_id}' không tồn tại trong phiên hiện tại.")
            df = self._uploaded[dataset_id][1].copy()
        elif dataset_id.startswith("sqlite:"):
            tbl = dataset_id.split(":", 1)[1]
            if tbl not in self._list_sqlite_tables():
                raise KeyError(f"Bảng SQLite '{tbl}' không tồn tại.")
            with sqlite3.connect(f"file:{self._sqlite_db_path()}?mode=ro", uri=True) as conn:
                raw = pd.read_sql_query(f'SELECT * FROM "{tbl}"', conn)
            df = _normalize_ohlcv_df(raw)
        else:
            raise KeyError(f"Dataset '{dataset_id}' không hợp lệ.")

        if max_bars is not None and int(max_bars) > 0 and len(df) > int(max_bars):
            df = df.iloc[-int(max_bars):].reset_index(drop=True)
        return df
