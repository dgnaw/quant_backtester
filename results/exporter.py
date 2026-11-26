"""Artifact bundle exporter and loader for BacktestResult persistence (J4)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from quant_backtester.models.result import BacktestResult
from quant_backtester.versioning import RESULT_SCHEMA_VERSION, VersionInfo

from .serializer import (
    config_from_json,
    config_to_json,
    sanitize_for_json,
)

_CSV_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("trades", "trades.csv"),
    ("orders", "orders.csv"),
    ("order_events", "order_events.csv"),
    ("ledger", "ledger.csv"),
    ("equity", "equity.csv"),
    ("open_positions", "open_positions.csv"),
    ("trade_allocations", "trade_allocations.csv"),
    ("risk_events", "risk_events.csv"),
)


def _write_dataframe_csv(df: pd.DataFrame | None, target_path: Path) -> int:
    if df is None:
        pd.DataFrame().to_csv(target_path, index=False)
        return 0
    df.to_csv(target_path, index=False)
    return int(len(df))


def _read_dataframe_csv(source_path: Path) -> pd.DataFrame:
    if not source_path.exists() or source_path.stat().st_size == 0:
        return pd.DataFrame()
    text = source_path.read_text(encoding="utf-8").strip()
    if not text:
        return pd.DataFrame()
    return pd.read_csv(source_path)


def export_result_bundle(
    result: BacktestResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export a complete BacktestResult bundle (JSON metadata + CSV audit tables) to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written_files: dict[str, Path] = {}
    row_counts: dict[str, int] = {}

    # 1. Config JSON
    config_path = out_path / "config.json"
    config_path.write_text(config_to_json(result.config, indent=2), encoding="utf-8")
    written_files["config"] = config_path

    # 2. Metrics & Summary JSON
    metrics_payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "strategy_name": result.strategy_name,
        "strategy_parameters": sanitize_for_json(result.strategy_parameters),
        "effective_trade_start": int(result.effective_trade_start),
        "final_balance": sanitize_for_json(result.final_balance),
        "final_equity": sanitize_for_json(result.final_equity),
        "metrics": sanitize_for_json(result.metrics),
        "accounting_reconciliation": sanitize_for_json(result.accounting_reconciliation),
        "version_info": sanitize_for_json(result.version_info),
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    written_files["metrics"] = metrics_path

    # 3. CSV Audit Tables
    for attr_name, filename in _CSV_ARTIFACTS:
        csv_path = out_path / filename
        df_obj: pd.DataFrame | None = getattr(result, attr_name, None)
        row_counts[attr_name] = _write_dataframe_csv(df_obj, csv_path)
        written_files[attr_name] = csv_path

    # 4. Manifest JSON
    manifest_payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "strategy_name": result.strategy_name,
        "version_info": sanitize_for_json(result.version_info),
        "row_counts": row_counts,
        "files": {key: path.name for key, path in written_files.items()},
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    written_files["manifest"] = manifest_path

    return written_files


def load_result_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Load an exported BacktestResult artifact bundle from disk."""
    base_path = Path(bundle_dir)
    manifest_path = base_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Result bundle manifest not found at '{manifest_path}'.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = config_from_json((base_path / "config.json").read_text(encoding="utf-8"))
    metrics_summary = json.loads((base_path / "metrics.json").read_text(encoding="utf-8"))

    raw_version = metrics_summary.get("version_info") or manifest.get("version_info")
    version_info = VersionInfo.from_dict(raw_version) if isinstance(raw_version, dict) else None

    loaded: dict[str, Any] = {
        "manifest": manifest,
        "config": config,
        "strategy_name": metrics_summary.get("strategy_name", manifest.get("strategy_name", "")),
        "strategy_parameters": metrics_summary.get("strategy_parameters", {}),
        "effective_trade_start": int(metrics_summary.get("effective_trade_start", 0)),
        "final_balance": metrics_summary.get("final_balance"),
        "final_equity": metrics_summary.get("final_equity"),
        "metrics": metrics_summary.get("metrics", {}),
        "accounting_reconciliation": metrics_summary.get("accounting_reconciliation"),
        "version_info": version_info,
    }

    for attr_name, filename in _CSV_ARTIFACTS:
        loaded[attr_name] = _read_dataframe_csv(base_path / filename)

    return loaded
