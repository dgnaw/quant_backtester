"""Versioning metadata and deterministic data fingerprinting (J7)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

ENGINE_VERSION: str = "1.1.0"
CONFIG_SCHEMA_VERSION: str = "1.1"
RESULT_SCHEMA_VERSION: str = "1.1"


@dataclass(frozen=True)
class VersionInfo:
    """Immutable version and provenance metadata attached to a backtest run."""

    engine_version: str = ENGINE_VERSION
    strategy_name: str = "unknown"
    strategy_version: str = "1.0.0"
    data_version: str = "1.0.0"
    data_source: str = "unknown"
    data_fingerprint: str = ""
    config_schema_version: str = CONFIG_SCHEMA_VERSION
    result_schema_version: str = RESULT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, str]:
        return {
            "engine_version": str(self.engine_version),
            "strategy_name": str(self.strategy_name),
            "strategy_version": str(self.strategy_version),
            "data_version": str(self.data_version),
            "data_source": str(self.data_source),
            "data_fingerprint": str(self.data_fingerprint),
            "config_schema_version": str(self.config_schema_version),
            "result_schema_version": str(self.result_schema_version),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VersionInfo:
        return cls(
            engine_version=str(payload.get("engine_version", ENGINE_VERSION)),
            strategy_name=str(payload.get("strategy_name", "unknown")),
            strategy_version=str(payload.get("strategy_version", "1.0.0")),
            data_version=str(payload.get("data_version", "1.0.0")),
            data_source=str(payload.get("data_source", "unknown")),
            data_fingerprint=str(payload.get("data_fingerprint", "")),
            config_schema_version=str(
                payload.get("config_schema_version", CONFIG_SCHEMA_VERSION)
            ),
            result_schema_version=str(
                payload.get("result_schema_version", RESULT_SCHEMA_VERSION)
            ),
        )


def compute_data_fingerprint(df: pd.DataFrame | None) -> str:
    """Compute a deterministic SHA-256 fingerprint for an OHLCV market DataFrame."""
    hasher = hashlib.sha256()
    if df is None or df.empty:
        hasher.update(b"EMPTY_DATAFRAME")
        return hasher.hexdigest()

    cols = [str(c) for c in df.columns]
    meta = {
        "rows": int(len(df)),
        "columns": cols,
        "index_start": str(df.index[0]),
        "index_end": str(df.index[-1]),
    }
    hasher.update(json.dumps(meta, sort_keys=True).encode("utf-8"))

    # Hash timestamps deterministically
    idx_ns = pd.to_datetime(df.index).asi8.tobytes()
    hasher.update(idx_ns)

    # Hash canonical OHLCV + extra numeric/string columns deterministically
    for col in sorted(df.columns, key=str):
        series = df[col]
        hasher.update(str(col).encode("utf-8"))
        if pd.api.types.is_numeric_dtype(series):
            arr = series.astype("float64").round(10).fillna(-999999999.0).to_numpy()
            hasher.update(arr.tobytes())
        else:
            vals = "|".join(series.astype(str).tolist()).encode("utf-8")
            hasher.update(vals)

    return hasher.hexdigest()


def build_version_info(
    *,
    strategy: Any = None,
    market_data_df: pd.DataFrame | None = None,
    data_version: str | None = None,
    data_source: str | None = None,
    data_fingerprint: str | None = None,
) -> VersionInfo:
    """Construct VersionInfo from strategy, market data, and optional overrides."""
    if strategy is None:
        strategy_name = "unknown"
        strategy_version = "1.0.0"
    else:
        strategy_name = getattr(strategy, "name", None) or strategy.__class__.__name__
        strategy_version = str(getattr(strategy, "version", "1.0.0"))

    fingerprint = (
        data_fingerprint
        if data_fingerprint is not None
        else compute_data_fingerprint(market_data_df)
    )

    return VersionInfo(
        engine_version=ENGINE_VERSION,
        strategy_name=str(strategy_name),
        strategy_version=strategy_version,
        data_version=str(data_version or "1.0.0"),
        data_source=str(data_source or "dataframe"),
        data_fingerprint=fingerprint,
        config_schema_version=CONFIG_SCHEMA_VERSION,
        result_schema_version=RESULT_SCHEMA_VERSION,
    )
