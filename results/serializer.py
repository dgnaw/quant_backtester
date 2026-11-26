"""Deterministic serialization and deserialization for Config, Result, and Trades (J4)."""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict
from datetime import datetime
from enum import Enum
from typing import Any

import pandas as pd

from quant_backtester.config import (
    AccountConfig,
    AnalyticsConfig,
    CommissionMode,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    IntrabarConflictPolicy,
    MissingCorrelationPolicy,
    PositionMode,
    ReversePolicy,
    RiskConfig,
    SizingBasis,
    SizingMode,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.models.result import BacktestResult
from quant_backtester.versioning import CONFIG_SCHEMA_VERSION, RESULT_SCHEMA_VERSION, VersionInfo


def sanitize_for_json(value: Any) -> Any:
    """Recursively normalize Python, Pandas, and NumPy types into strict RFC-8259 JSON primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, VersionInfo):
        return value.to_dict()
    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            return None
        return pd.Timestamp(value).isoformat()
    if isinstance(value, pd.DataFrame):
        return dataframe_to_records(value)
    if isinstance(value, pd.Series):
        return [sanitize_for_json(v) for v in value.tolist()]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if isinstance(k, tuple):
                key_str = "|".join(str(part) for part in k)
            elif isinstance(k, Enum):
                key_str = str(k.value)
            else:
                key_str = str(k)
            out[key_str] = sanitize_for_json(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_json(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return sanitize_for_json(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dataclass_fields__"):
        return sanitize_for_json(asdict(value))
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_for_json(value.item())
        except Exception:
            return str(value)
    if pd.isna(value):
        return None
    return str(value)


def dataframe_to_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert a DataFrame into JSON-safe list of dicts preserving column names."""
    if df is None or df.empty:
        return []
    records: list[dict[str, Any]] = []
    for raw_row in df.to_dict(orient="records"):
        clean_row = {str(col): sanitize_for_json(val) for col, val in raw_row.items()}
        records.append(clean_row)
    return records


def config_to_dict(config: EngineConfig) -> dict[str, Any]:
    """Serialize an EngineConfig (or BacktestConfig) into a lossless JSON-safe dictionary."""
    nested_corr: dict[str, dict[str, float]] = {}
    for key, rho in (config.risk.correlation_matrix or {}).items():
        if isinstance(key, tuple) and len(key) == 2:
            sym_a, sym_b = str(key[0]), str(key[1])
            nested_corr.setdefault(sym_a, {})[sym_b] = float(rho)

    risk_dict = {
        "stop_loss_pct": config.risk.stop_loss_pct,
        "take_profit_pct": config.risk.take_profit_pct,
        "default_sizing_mode": config.risk.default_sizing_mode.value,
        "sizing_mode": (
            config.risk.sizing_mode.value if config.risk.sizing_mode is not None else None
        ),
        "sizing_basis": config.risk.sizing_basis.value,
        "risk_per_trade_pct": config.risk.risk_per_trade_pct,
        "risk_per_trade_amount": config.risk.risk_per_trade_amount,
        "clamp_to_max_lot": config.risk.clamp_to_max_lot,
        "include_fees_in_risk": config.risk.include_fees_in_risk,
        "include_slippage_in_risk": config.risk.include_slippage_in_risk,
        "max_risk_per_trade_pct": config.risk.max_risk_per_trade_pct,
        "max_risk_per_trade_amount": config.risk.max_risk_per_trade_amount,
        "max_daily_loss_pct": config.risk.max_daily_loss_pct,
        "max_daily_loss_amount": config.risk.max_daily_loss_amount,
        "trading_timezone": config.risk.trading_timezone,
        "max_drawdown_pct": config.risk.max_drawdown_pct,
        "max_drawdown_amount": config.risk.max_drawdown_amount,
        "liquidate_on_max_drawdown": config.risk.liquidate_on_max_drawdown,
        "max_symbol_lots": config.risk.max_symbol_lots,
        "max_account_lots": config.risk.max_account_lots,
        "max_symbol_notional": config.risk.max_symbol_notional,
        "max_account_notional": config.risk.max_account_notional,
        "include_pending_orders_in_exposure": config.risk.include_pending_orders_in_exposure,
        "leverage": config.risk.leverage,
        "enable_margin_check": config.risk.enable_margin_check,
        "enforce_margin_check": config.risk.enforce_margin_check,
        "reserve_margin_for_pending_orders": config.risk.reserve_margin_for_pending_orders,
        "margin_call_level_pct": config.risk.margin_call_level_pct,
        "stop_out_level_pct": config.risk.stop_out_level_pct,
        "enable_correlation_check": config.risk.enable_correlation_check,
        "correlation_matrix": nested_corr,
        "correlation_threshold": config.risk.correlation_threshold,
        "max_correlated_positions": config.risk.max_correlated_positions,
        "max_correlated_notional": config.risk.max_correlated_notional,
        "missing_correlation_policy": config.risk.missing_correlation_policy.value,
    }

    payload = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "account": {
            "initial_balance": config.account.initial_balance,
            "base_currency": config.account.base_currency,
            "account_currency": config.account.account_currency,
            "leverage": config.account.leverage,
        },
        "instrument": {
            "symbol": config.instrument.symbol,
            "base_currency": config.instrument.base_currency,
            "lot_size": config.instrument.lot_size,
            "contract_size": config.instrument.contract_size,
            "min_lot": config.instrument.min_lot,
            "max_lot": config.instrument.max_lot,
            "lot_step": config.instrument.lot_step,
            "point_size": config.instrument.point_size,
            "quote_currency": config.instrument.quote_currency,
            "margin_currency": config.instrument.margin_currency,
            "leverage": config.instrument.leverage,
        },
        "spread": {
            "spread_price": config.spread.spread_price,
            "spread_points": config.spread.spread_points,
            "price_type": config.spread.price_type,
        },
        "fee": {
            "fee_rate_per_side": config.fee.fee_rate_per_side,
            "commission_per_lot": config.fee.commission_per_lot,
            "commission_mode": (
                config.fee.commission_mode.value
                if isinstance(config.fee.commission_mode, CommissionMode)
                else str(config.fee.commission_mode)
            ),
        },
        "slippage": {
            "slippage_price": config.slippage.slippage_price,
            "slippage_rate": config.slippage.slippage_rate,
        },
        "risk": risk_dict,
        "analytics": {
            "risk_free_rate_annual": config.analytics.risk_free_rate_annual,
            "timeframe": config.analytics.timeframe,
            "auto_annualize_from_data": config.analytics.auto_annualize_from_data,
            "trading_days_per_year": config.analytics.trading_days_per_year,
            "trading_hours_per_day": config.analytics.trading_hours_per_day,
            "enable_buy_and_hold_benchmark": config.analytics.enable_buy_and_hold_benchmark,
        },
        "bars_per_year": config.bars_per_year,
        "risk_free_rate_annual": config.risk_free_rate_annual,
        "timeframe": config.timeframe,
        "auto_annualize_from_data": config.auto_annualize_from_data,
        "force_close_at_end": config.force_close_at_end,
        "reverse_policy": config.reverse_policy.value,
        "intrabar_conflict_policy": config.intrabar_conflict_policy.value,
        "limit_penetration": config.limit_penetration,
        "default_position_mode": config.default_position_mode.value,
        "position_mode_by_symbol": {
            str(sym): mode.value for sym, mode in (config.position_mode_by_symbol or {}).items()
        },
    }
    return sanitize_for_json(payload)


def config_from_dict(payload: dict[str, Any]) -> EngineConfig:
    """Reconstruct an EngineConfig from a dictionary produced by config_to_dict."""
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict for EngineConfig deserialization, got {type(payload).__name__}.")

    acc_raw = dict(payload.get("account", {}))
    inst_raw = dict(payload.get("instrument", {}))
    spread_raw = dict(payload.get("spread", {}))
    fee_raw = dict(payload.get("fee", {}))
    slip_raw = dict(payload.get("slippage", {}))
    risk_raw = dict(payload.get("risk", {}))
    analytics_raw = dict(payload.get("analytics", {}))

    if "default_sizing_mode" in risk_raw and risk_raw["default_sizing_mode"] is not None:
        risk_raw["default_sizing_mode"] = SizingMode(risk_raw["default_sizing_mode"])
    if "sizing_mode" in risk_raw and risk_raw["sizing_mode"] is not None:
        risk_raw["sizing_mode"] = SizingMode(risk_raw["sizing_mode"])
    if "sizing_basis" in risk_raw and risk_raw["sizing_basis"] is not None:
        risk_raw["sizing_basis"] = SizingBasis(risk_raw["sizing_basis"])
    if (
        "missing_correlation_policy" in risk_raw
        and risk_raw["missing_correlation_policy"] is not None
    ):
        risk_raw["missing_correlation_policy"] = MissingCorrelationPolicy(
            risk_raw["missing_correlation_policy"]
        )

    pos_by_sym = {
        str(sym): PositionMode(mode)
        for sym, mode in (payload.get("position_mode_by_symbol") or {}).items()
    }

    return EngineConfig(
        account=AccountConfig(**acc_raw),
        instrument=InstrumentConfig(**inst_raw),
        spread=SpreadConfig(**spread_raw),
        fee=FeeConfig(**fee_raw),
        slippage=SlippageConfig(**slip_raw),
        risk=RiskConfig(**risk_raw),
        analytics=AnalyticsConfig(**analytics_raw),
        bars_per_year=int(payload.get("bars_per_year", 96 * 252)),
        risk_free_rate_annual=payload.get("risk_free_rate_annual"),
        timeframe=payload.get("timeframe"),
        auto_annualize_from_data=payload.get("auto_annualize_from_data"),
        force_close_at_end=bool(payload.get("force_close_at_end", True)),
        reverse_policy=ReversePolicy(payload.get("reverse_policy", ReversePolicy.IGNORE.value)),
        intrabar_conflict_policy=IntrabarConflictPolicy(
            payload.get(
                "intrabar_conflict_policy",
                IntrabarConflictPolicy.WORST_CASE_SL_FIRST.value,
            )
        ),
        limit_penetration=float(payload.get("limit_penetration", 0.0)),
        default_position_mode=PositionMode(
            payload.get("default_position_mode", PositionMode.NETTING_SINGLE.value)
        ),
        position_mode_by_symbol=pos_by_sym,
    )


def config_to_json(config: EngineConfig, *, indent: int | None = 2) -> str:
    """Serialize an EngineConfig into strict RFC-8259 JSON."""
    return json.dumps(
        config_to_dict(config),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )


def config_from_json(raw_json: str) -> EngineConfig:
    """Deserialize an EngineConfig from a JSON string."""
    payload = json.loads(raw_json)
    return config_from_dict(payload)


def trades_to_records(result_or_trades: BacktestResult | pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize closed trades into JSON-safe record dictionaries."""
    trades_df = (
        result_or_trades.trades
        if isinstance(result_or_trades, BacktestResult)
        else result_or_trades
    )
    return dataframe_to_records(trades_df)


def trades_to_json(
    result_or_trades: BacktestResult | pd.DataFrame,
    *,
    indent: int | None = 2,
) -> str:
    """Serialize closed trades into strict RFC-8259 JSON."""
    return json.dumps(
        trades_to_records(result_or_trades),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )


def trades_to_csv(result_or_trades: BacktestResult | pd.DataFrame) -> str:
    """Serialize closed trades into CSV text (preserving header even when empty)."""
    trades_df = (
        result_or_trades.trades
        if isinstance(result_or_trades, BacktestResult)
        else result_or_trades
    )
    buf = io.StringIO()
    trades_df.to_csv(buf, index=False)
    return buf.getvalue()


def result_to_dict(
    result: BacktestResult,
    *,
    include_series: bool = True,
) -> dict[str, Any]:
    """Serialize a BacktestResult into a JSON-safe dictionary."""
    payload: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "version_info": sanitize_for_json(result.version_info),
        "strategy_name": result.strategy_name,
        "strategy_parameters": sanitize_for_json(result.strategy_parameters),
        "effective_trade_start": int(result.effective_trade_start),
        "final_balance": sanitize_for_json(result.final_balance),
        "final_equity": sanitize_for_json(result.final_equity),
        "config": config_to_dict(result.config),
        "metrics": sanitize_for_json(result.metrics),
        "accounting_reconciliation": sanitize_for_json(result.accounting_reconciliation),
        "trades": dataframe_to_records(result.trades),
    }
    if include_series:
        payload.update(
            {
                "equity": dataframe_to_records(result.equity),
                "orders": dataframe_to_records(result.orders),
                "order_events": dataframe_to_records(result.order_events),
                "ledger": dataframe_to_records(result.ledger),
                "open_positions": dataframe_to_records(result.open_positions),
                "trade_allocations": dataframe_to_records(result.trade_allocations),
                "risk_events": dataframe_to_records(result.risk_events),
                "signal_log": sanitize_for_json(result.signal_log),
            }
        )
    return payload


def result_to_json(
    result: BacktestResult,
    *,
    include_series: bool = True,
    indent: int | None = 2,
) -> str:
    """Serialize a BacktestResult into strict RFC-8259 JSON (NaN/Inf safely converted to null)."""
    return json.dumps(
        result_to_dict(result, include_series=include_series),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )
