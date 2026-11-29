"""Unit tests cho I1 – Module Completeness, Manifest, Public API & Common Error Contracts."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.analytics.returns import compute_return_series
from quant_backtester.config import AccountConfig, EngineConfig, RiskConfig
from quant_backtester.data.validator import DataValidator
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.order import Order, OrderIntent, OrderSide, OrderType
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.account import Account
from quant_backtester.portfolio.portfolio import Portfolio
from quant_backtester.risk.estimator import RiskEstimator
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.validation.train_test import split_in_sample_out_of_sample

ROOT = Path(__file__).resolve().parents[2]

MODULE_TEST_MANIFEST = [
    {
        "subsystem": "Core Engine (A)",
        "modules": ["quant_backtester.engine"],
        "unit_tests": ["tests/test_framework.py", "tests/unit/test_strategy_seam.py"],
        "integration_tests": ["tests/integration/test_full_lifecycle_traceability.py"],
        "required": True,
    },
    {
        "subsystem": "Config & Models",
        "modules": [
            "quant_backtester.config",
            "quant_backtester.models.order",
            "quant_backtester.models.fill",
            "quant_backtester.models.quote",
            "quant_backtester.models.signal",
            "quant_backtester.models.trade",
            "quant_backtester.models.result",
        ],
        "unit_tests": [
            "tests/test_config.py",
            "tests/test_models.py",
            "tests/unit/test_order_schema.py",
            "tests/unit/test_quote.py",
            "tests/unit/test_signal.py",
        ],
        "integration_tests": ["tests/test_engine_integration.py"],
        "required": True,
    },
    {
        "subsystem": "Data (B)",
        "modules": [
            "quant_backtester.data.validator",
            "quant_backtester.data.data_feed",
            "quant_backtester.data.loader",
            "quant_backtester.data.market_data",
            "quant_backtester.data.multi_asset_feed",
            "quant_backtester.data.trading_calendar",
        ],
        "unit_tests": [
            "tests/unit/test_data_validation.py",
            "tests/unit/test_data_feed.py",
            "tests/unit/test_loader.py",
            "tests/unit/test_market_data.py",
            "tests/unit/test_missing_and_timezone.py",
        ],
        "integration_tests": ["tests/integration/test_multi_asset_feed.py"],
        "required": True,
    },
    {
        "subsystem": "Strategies (C)",
        "modules": [
            "quant_backtester.strategies.base",
            "quant_backtester.strategies.parameters",
            "quant_backtester.strategies.registry",
            "quant_backtester.strategies.translator",
            "quant_backtester.strategies.indicators",
            "quant_backtester.strategies.mean_reversion",
            "quant_backtester.strategies.ema_trend",
            "quant_backtester.strategies.donchian_breakout",
            "quant_backtester.strategies.rsi_bollinger_range",
            "quant_backtester.strategies.sr_box_range",
            "quant_backtester.strategies.macd_momentum",
            "quant_backtester.strategies.squeeze_momentum",
            "quant_backtester.strategies.atr_volume_breakout",
            "quant_backtester.strategies.pending_stop_breakout",
            "quant_backtester.strategies.ema_rsi_pullback",
            "quant_backtester.strategies.limit_ema_pullback",
            "quant_backtester.strategies.gap_fade",
            "quant_backtester.strategies.gap_and_go",
            "quant_backtester.strategies.vwap_ema_scalper",
            "quant_backtester.strategies.wick_rejection_scalper",
        ],
        "unit_tests": [
            "tests/unit/test_strategy_independence.py",
            "tests/unit/test_strategy_dual_interface.py",
            "tests/unit/test_strategy_params_and_state.py",
            "tests/unit/test_strategy_warmup.py",
            "tests/unit/test_signal_translator.py",
            "tests/unit/test_trend_strategies.py",
            "tests/unit/test_range_strategies.py",
            "tests/unit/test_momentum_strategies.py",
            "tests/unit/test_breakout_strategies.py",
            "tests/unit/test_pullback_strategies.py",
            "tests/unit/test_gap_strategies.py",
            "tests/unit/test_scalping_strategies.py",
            "tests/test_registry.py",
        ],
        "integration_tests": [
            "tests/integration/test_strategy_integration.py",
            "tests/integration/test_strategy_modes.py",
            "tests/integration/test_trend_trading_integration.py",
            "tests/integration/test_range_trading_integration.py",
            "tests/integration/test_momentum_trading_integration.py",
            "tests/integration/test_breakout_trading_integration.py",
            "tests/integration/test_pullback_trading_integration.py",
            "tests/integration/test_gap_trading_integration.py",
            "tests/integration/test_scalping_trading_integration.py",
        ],
        "required": True,
    },
    {
        "subsystem": "Execution (D)",
        "modules": [
            "quant_backtester.execution.order_manager",
            "quant_backtester.execution.standard",
            "quant_backtester.execution.fee",
            "quant_backtester.execution.slippage",
            "quant_backtester.execution.spread",
        ],
        "unit_tests": [
            "tests/unit/test_order_lifecycle.py",
            "tests/unit/test_order_eligibility.py",
            "tests/unit/test_market_execution.py",
            "tests/unit/test_limit_execution.py",
            "tests/unit/test_stop_execution.py",
            "tests/unit/test_gap_handling.py",
            "tests/unit/test_intrabar_conflict.py",
            "tests/unit/test_fee_model.py",
            "tests/unit/test_slippage_model.py",
            "tests/unit/test_spread_model.py",
            "tests/unit/test_time_in_force.py",
        ],
        "integration_tests": ["tests/integration/test_engine_execution.py", "tests/integration/test_execution_golden.py"],
        "required": True,
    },
    {
        "subsystem": "Portfolio (E)",
        "modules": [
            "quant_backtester.portfolio.account",
            "quant_backtester.portfolio.ledger",
            "quant_backtester.portfolio.position",
            "quant_backtester.portfolio.portfolio",
        ],
        "unit_tests": [
            "tests/unit/test_position_lifecycle.py",
            "tests/unit/test_portfolio_on_fill.py",
            "tests/unit/test_trade_linkage.py",
            "tests/unit/test_account_invariants.py",
            "tests/unit/test_ledger.py",
            "tests/unit/test_end_of_test_policy.py",
            "tests/unit/test_position_mode.py",
        ],
        "integration_tests": ["tests/integration/test_portfolio_accounting_integration.py"],
        "required": True,
    },
    {
        "subsystem": "Risk (F)",
        "modules": [
            "quant_backtester.risk.simple",
            "quant_backtester.risk.sizing",
            "quant_backtester.risk.margin",
            "quant_backtester.risk.monitors",
            "quant_backtester.risk.halt",
        ],
        "unit_tests": [
            "tests/unit/test_position_sizing.py",
            "tests/unit/test_trade_risk_limit.py",
            "tests/unit/test_daily_loss.py",
            "tests/unit/test_drawdown.py",
            "tests/unit/test_exposure_and_correlation.py",
            "tests/unit/test_margin_model.py",
            "tests/unit/test_pending_order.py",
            "tests/unit/test_trading_halt.py",
        ],
        "integration_tests": ["tests/integration/test_risk_management_integration.py"],
        "required": True,
    },
    {
        "subsystem": "Analytics (G)",
        "modules": [
            "quant_backtester.analytics.accounting",
            "quant_backtester.analytics.returns",
            "quant_backtester.analytics.drawdown",
            "quant_backtester.analytics.annualization",
            "quant_backtester.analytics.performance",
            "quant_backtester.analytics.trade_analysis",
            "quant_backtester.analytics.benchmark",
            "quant_backtester.analytics.period_analysis",
            "quant_backtester.analytics.report",
        ],
        "unit_tests": [
            "tests/unit/test_accounting_analytics.py",
            "tests/unit/test_returns_analytics.py",
            "tests/unit/test_drawdown_analytics.py",
            "tests/unit/test_performance_ratios.py",
            "tests/unit/test_trade_analysis.py",
            "tests/unit/test_benchmark_and_period_analysis.py",
        ],
        "integration_tests": ["tests/integration/test_analytics_integration.py"],
        "required": True,
    },
    {
        "subsystem": "Validation (H)",
        "modules": [
            "quant_backtester.validation.lookahead",
            "quant_backtester.validation.warmup_guard",
            "quant_backtester.validation.train_test",
            "quant_backtester.validation.walk_forward",
            "quant_backtester.validation.reproducibility",
            "quant_backtester.validation.stress_test",
            "quant_backtester.validation.parameter_stability",
            "quant_backtester.validation.regime_analysis",
            "quant_backtester.validation.overfitting",
            "quant_backtester.validation.integrity_report",
        ],
        "unit_tests": [
            "tests/unit/test_lookahead.py",
            "tests/unit/test_warmup_guard.py",
            "tests/unit/test_train_test_split.py",
            "tests/unit/test_grid_runner_and_walk_forward.py",
            "tests/unit/test_reproducibility.py",
            "tests/unit/test_stress_and_parameter_stability.py",
            "tests/unit/test_regime_and_overfitting.py",
        ],
        "integration_tests": ["tests/integration/test_validation_integrity_integration.py"],
        "required": True,
    },
    {
        "subsystem": "Extensibility & Production Readiness (J)",
        "modules": [
            "quant_backtester.versioning",
            "quant_backtester.execution.boundary",
            "quant_backtester.execution.registry",
            "quant_backtester.results.serializer",
            "quant_backtester.results.exporter",
            "quant_backtester.runtime.hooks",
            "quant_backtester.runtime.logging",
            "quant_backtester.runtime.parallel",
            "quant_backtester.runtime.api",
        ],
        "unit_tests": [
            "tests/unit/test_extensibility_and_boundary.py",
            "tests/unit/test_hooks_and_logging.py",
            "tests/unit/test_serialization_and_export.py",
        ],
        "integration_tests": ["tests/integration/test_production_readiness.py"],
        "required": True,
    },
    {
        "subsystem": "Regime-Adaptive Meta-Strategy",
        "modules": [
            "quant_backtester.regime.models",
            "quant_backtester.regime.detector",
            "quant_backtester.regime.trainer",
            "quant_backtester.regime.adaptive_strategy",
            "quant_backtester.regime.walk_forward",
        ],
        "unit_tests": ["tests/unit/test_regime_detector_and_trainer.py"],
        "integration_tests": ["tests/integration/test_regime_adaptive_meta_strategy.py"],
        "required": True,
    },
]


def _count_test_functions(rel_path: str) -> int:
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))


def test_module_manifest_imports_and_substantive_tests():
    for entry in MODULE_TEST_MANIFEST:
        for mod_name in entry["modules"]:
            mod = importlib.import_module(mod_name)
            assert mod is not None
        for rel in entry["unit_tests"] + entry["integration_tests"]:
            p = ROOT / rel
            assert p.exists(), f"Thiếu test file cho {entry['subsystem']}: {rel}"
            assert _count_test_functions(rel) > 0, f"Test file rỗng (không có test_*): {rel}"


def test_package_public_exports_all_exist():
    packages = [
        "quant_backtester",
        "quant_backtester.data",
        "quant_backtester.strategies",
        "quant_backtester.execution",
        "quant_backtester.portfolio",
        "quant_backtester.risk",
        "quant_backtester.analytics",
        "quant_backtester.validation",
        "quant_backtester.testing",
        "quant_backtester.results",
        "quant_backtester.runtime",
        "quant_backtester.regime",
    ]
    for pkg_name in packages:
        pkg = importlib.import_module(pkg_name)
        exports = getattr(pkg, "__all__", None)
        if exports is not None:
            for sym in exports:
                assert hasattr(pkg, sym), f"{pkg_name}.__all__ khai báo '{sym}' nhưng không tồn tại."


def test_common_input_error_contracts_across_subsystems():
    # Config error
    with pytest.raises(ValueError):
        AccountConfig(initial_balance=-100.0)
    with pytest.raises(ValueError):
        RiskConfig(stop_loss_pct=-0.1)

    # DataValidator error
    bad_df = pd.DataFrame([{"time": "2026-01-01", "open": 100.0, "high": 90.0, "low": 95.0, "close": 100.0}])
    assert not DataValidator().validate(bad_df).is_valid

    # Strategy mode contract error
    with pytest.raises(TypeError):
        class BrokenStrategy(Strategy):
            mode = StrategyMode.EVENT_DRIVEN
        BrokenStrategy.validate_mode_contract()

    # Order / Signal validation errors
    with pytest.raises(ValueError):
        Signal(time=pd.Timestamp("2026-01-01"), symbol="", signal_type=SignalType.LONG)
    with pytest.raises(ValueError):
        Order(
            order_id="ORD-ERR",
            time=pd.Timestamp("2026-01-01"),
            symbol="XAUUSD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=-1.0,
            units=-100.0,
        )

    # Portfolio currency mismatch error
    cfg = EngineConfig()
    acc = Account(initial_balance=1000.0, account_currency="USD")
    with pytest.raises(ValueError, match="CURRENCY"):
        acc.validate_currency_compatibility("JPY")

    # Risk estimator invalid quantity / reference_price
    with pytest.raises(ValueError):
        RiskEstimator().estimate(
            OrderIntent(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, stop_loss_price=1990.0),
            quantity=-0.01,
            reference_price=2000.0,
            instrument_config=cfg.instrument,
        )

    # Analytics & Validation empty/invalid errors
    with pytest.raises(ValueError):
        compute_return_series(pd.DataFrame([{"wrong_col": 1}]))
    with pytest.raises(ValueError):
        split_in_sample_out_of_sample(pd.DataFrame(), train_ratio=0.7)
