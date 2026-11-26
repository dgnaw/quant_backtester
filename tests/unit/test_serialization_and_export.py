"""Unit tests for Group J4: Config, Result, Trade Log Serialization & Bundle Export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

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
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.results import (
    config_from_json,
    config_to_dict,
    config_to_json,
    export_result_bundle,
    load_result_bundle,
    result_to_json,
    trades_to_csv,
    trades_to_json,
    trades_to_records,
)
from quant_backtester.strategies.base import Strategy, StrategyMode


def _make_bars(n: int = 16) -> pd.DataFrame:
    times = pd.date_range("2025-03-01", periods=n, freq="1h", tz="UTC")
    closes = [2000.0 + (i * 2.0 if i % 4 != 3 else -1.5) for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.5 for c in closes],
            "high": [c + 2.5 for c in closes],
            "low": [c - 2.5 for c in closes],
            "close": closes,
            "volume": [250.0] * n,
        }
    )


class _SimpleCycleStrategy(Strategy):
    name = "simple_cycle_strategy"
    version = "1.2.0"
    mode = StrategyMode.EVENT_DRIVEN

    def on_bar(self, bar: pd.Series, context) -> Signal | None:
        if context.bar_index in (1, 8) and context.position.is_flat:
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.LONG)
        if context.bar_index in (4, 12) and context.position.is_long:
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
        return None


def test_engine_config_lossless_json_roundtrip_and_execution_parity() -> None:
    original_cfg = EngineConfig(
        account=AccountConfig(initial_balance=25_000.0, base_currency="USD", leverage=50.0),
        instrument=InstrumentConfig(
            symbol="XAUUSD",
            lot_size=0.05,
            contract_size=100.0,
            min_lot=0.01,
            max_lot=20.0,
            lot_step=0.01,
            point_size=0.01,
        ),
        spread=SpreadConfig(spread_points=15.0, price_type="MID"),
        fee=FeeConfig(
            fee_rate_per_side=0.0001,
            commission_per_lot=3.5,
            commission_mode=CommissionMode.ROUND_TURN,
        ),
        slippage=SlippageConfig(slippage_price=0.05),
        risk=RiskConfig(
            stop_loss_pct=0.02,
            take_profit_pct=0.04,
            default_sizing_mode=SizingMode.RISK_BASED,
            sizing_basis=SizingBasis.EQUITY,
            risk_per_trade_pct=0.01,
            max_daily_loss_pct=0.05,
            max_drawdown_pct=0.15,
            enable_margin_check=True,
            margin_call_level_pct=120.0,
            stop_out_level_pct=50.0,
            enable_correlation_check=True,
            correlation_matrix={("XAUUSD", "EURUSD"): 0.78},
            correlation_threshold=0.70,
            max_correlated_positions=2,
            missing_correlation_policy=MissingCorrelationPolicy.IGNORE,
        ),
        analytics=AnalyticsConfig(
            risk_free_rate_annual=0.03,
            timeframe="H1",
            trading_days_per_year=252,
        ),
        reverse_policy=ReversePolicy.REVERSE,
        intrabar_conflict_policy=IntrabarConflictPolicy.BEST_CASE_TP_FIRST,
        limit_penetration=0.02,
        default_position_mode=PositionMode.NETTING_SCALE_IN,
        position_mode_by_symbol={"XAUUSD": PositionMode.NETTING_SCALE_IN},
    )

    raw_json = config_to_json(original_cfg)
    parsed = json.loads(raw_json)
    assert parsed["risk"]["correlation_matrix"]["XAUUSD"]["EURUSD"] == pytest.approx(0.78)

    restored_cfg = config_from_json(raw_json)
    assert config_to_dict(restored_cfg) == config_to_dict(original_cfg)
    assert restored_cfg.risk.correlation_matrix[("EURUSD", "XAUUSD")] == pytest.approx(0.78)

    df = _make_bars(16)
    res_orig = BacktestEngine(original_cfg).run(df, _SimpleCycleStrategy())
    res_restored = BacktestEngine(restored_cfg).run(df, _SimpleCycleStrategy())
    assert res_restored.final_balance == pytest.approx(res_orig.final_balance)
    pd.testing.assert_frame_equal(res_restored.trades, res_orig.trades)


def test_result_and_trade_serialization_rfc8259_and_bundle_export(tmp_path: Path) -> None:
    df = _make_bars(16)
    cfg = EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))
    res = BacktestEngine(cfg).run(df, _SimpleCycleStrategy())
    assert len(res.trades) == 2

    # Inject a NaN metric edge case to verify strict RFC-8259 sanitization
    res.metrics["synthetic_nan_metric"] = float("nan")
    json_payload = result_to_json(res, include_series=True)
    decoded = json.loads(json_payload)
    assert decoded["metrics"]["synthetic_nan_metric"] is None
    assert len(decoded["trades"]) == 2
    assert len(decoded["equity"]) == 16
    assert decoded["version_info"]["strategy_version"] == "1.2.0"

    # Trade log serializers
    t_records = trades_to_records(res)
    t_json = json.loads(trades_to_json(res))
    t_csv = trades_to_csv(res)
    assert len(t_records) == 2
    assert t_json == t_records
    assert "trade_id" in t_csv.splitlines()[0]
    assert len(t_csv.strip().splitlines()) == 3

    # Export and reload bundle
    bundle_dir = tmp_path / "exported_run"
    written = export_result_bundle(res, bundle_dir)
    expected_keys = {
        "manifest",
        "config",
        "metrics",
        "trades",
        "orders",
        "order_events",
        "ledger",
        "equity",
        "open_positions",
        "trade_allocations",
        "risk_events",
    }
    assert expected_keys.issubset(written.keys())
    assert all(p.exists() for p in written.values())

    loaded = load_result_bundle(bundle_dir)
    assert loaded["strategy_name"] == "simple_cycle_strategy"
    assert loaded["final_balance"] == pytest.approx(res.final_balance)
    assert loaded["version_info"].strategy_version == "1.2.0"
    assert len(loaded["trades"]) == 2
    assert len(loaded["equity"]) == 16
    assert config_to_dict(loaded["config"]) == config_to_dict(cfg)
