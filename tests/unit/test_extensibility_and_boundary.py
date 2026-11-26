"""Unit tests for Group J1 (Registries), J7 (Versioning), and J8 (Live Execution Boundary)."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_backtester.config import EngineConfig
from quant_backtester.data.market_data import MarketData
from quant_backtester.engine import BacktestEngine
from quant_backtester.execution import (
    ExecutionEnvironment,
    ExecutionModel,
    ExecutionModelRegistry,
    ImmediateExecutionModel,
    LiveBrokerGateway,
    LiveExecutionBoundaryError,
    StandardExecutionModel,
    assert_backtest_execution_only,
)
from quant_backtester.models.fill import Fill
from quant_backtester.models.order import Order, OrderStatus
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.strategies.parameters import Parameter
from quant_backtester.strategies.registry import StrategyRegistry
from quant_backtester.versioning import (
    CONFIG_SCHEMA_VERSION,
    ENGINE_VERSION,
    RESULT_SCHEMA_VERSION,
    VersionInfo,
    compute_data_fingerprint,
)


def _sample_ohlc(n: int = 12) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    closes = [2000.0 + i * 2.5 for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 1.0 for c in closes],
            "high": [c + 3.0 for c in closes],
            "low": [c - 3.0 for c in closes],
            "close": closes,
            "volume": [100.0 + i for i in range(n)],
        }
    )


class _VersionedTestStrategy(Strategy):
    name = "versioned_test_strategy"
    version = "2.4.1"
    mode = StrategyMode.EVENT_DRIVEN
    parameters = (Parameter("entry_bar", int, default=1, min_value=0),)

    def on_bar(self, bar: pd.Series, context) -> Signal | None:
        if context.bar_index == self.entry_bar and context.position.is_flat:
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.LONG)
        if context.bar_index == self.entry_bar + 3 and context.position.is_long:
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
        return None


class _CustomBacktestExecModel(ExecutionModel):
    execution_environment = ExecutionEnvironment.BACKTEST

    def __init__(self, fixed_fee: float = 0.25) -> None:
        self.fixed_fee = float(fixed_fee)
        self._seq = 0

    def reset_for_run(self) -> None:
        self._seq = 0

    def execute_order(self, order: Order, bar: pd.Series) -> Fill | None:
        if order.status != OrderStatus.PENDING:
            return None
        self._seq += 1
        order.status = OrderStatus.FILLED
        return Fill(
            fill_id=f"CUST-FILL-{self._seq:04d}",
            order_id=order.order_id,
            time=pd.Timestamp(bar["time"]),
            symbol=order.symbol,
            side=order.side,
            price=float(bar["open"]),
            quantity=order.quantity,
            units=order.units,
            fee=self.fixed_fee,
            slippage=0.0,
            reason=order.reason,
        )


class _DummyLiveBroker(LiveBrokerGateway):
    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def submit_live_order(self, order):
        return order


class _MisconfiguredPaperExecModel(ExecutionModel):
    execution_environment = ExecutionEnvironment.PAPER

    def execute_order(self, order: Order, bar: pd.Series) -> Fill | None:
        return None


class _FlaggedLiveExecModel(ExecutionModel):
    execution_environment = ExecutionEnvironment.BACKTEST
    is_live_broker = True

    def execute_order(self, order: Order, bar: pd.Series) -> Fill | None:
        return None


# =============================================================================
# J1: StrategyRegistry & ExecutionModelRegistry
# =============================================================================


def test_strategy_registry_lifecycle_and_inspection() -> None:
    reg_name = "test_j1_versioned_strat"
    StrategyRegistry.unregister(reg_name)
    assert not StrategyRegistry.has(reg_name)

    try:
        StrategyRegistry.register(reg_name, _VersionedTestStrategy)
        assert StrategyRegistry.has(reg_name)
        assert reg_name in StrategyRegistry.list_strategies()
        assert StrategyRegistry.get_class(reg_name) is _VersionedTestStrategy

        inst = StrategyRegistry.get(reg_name, entry_bar=2)
        assert isinstance(inst, _VersionedTestStrategy)
        assert inst.entry_bar == 2
        assert inst.version == "2.4.1"
    finally:
        StrategyRegistry.unregister(reg_name)
        assert not StrategyRegistry.has(reg_name)

    with pytest.raises(KeyError):
        StrategyRegistry.get_class(reg_name)


def test_execution_model_registry_builtins_and_custom_plugin() -> None:
    assert ExecutionModelRegistry.has("standard")
    assert ExecutionModelRegistry.has("immediate")
    assert "standard" in ExecutionModelRegistry.list_models()
    assert "immediate" in ExecutionModelRegistry.list_models()

    cfg = EngineConfig()
    std_model = ExecutionModelRegistry.create("standard", config=cfg)
    imm_model = ExecutionModelRegistry.create("immediate", config=cfg)
    assert isinstance(std_model, StandardExecutionModel)
    assert isinstance(imm_model, ImmediateExecutionModel)

    plugin_name = "custom_zero_slip_exec"
    ExecutionModelRegistry.unregister(plugin_name)
    try:
        ExecutionModelRegistry.register(plugin_name, _CustomBacktestExecModel)
        assert ExecutionModelRegistry.has(plugin_name)

        engine = BacktestEngine(config=cfg, execution_model=plugin_name)
        assert isinstance(engine.execution_model, _CustomBacktestExecModel)

        res = engine.run(_sample_ohlc(10), _VersionedTestStrategy(entry_bar=1))
        assert len(res.trades) == 1
        assert float(res.trades.iloc[0]["total_fee"]) == pytest.approx(0.50)
    finally:
        ExecutionModelRegistry.unregister(plugin_name)
        assert not ExecutionModelRegistry.has(plugin_name)


# =============================================================================
# J7: Engine, Strategy & Data Versioning
# =============================================================================


def test_version_info_propagation_and_data_fingerprint_determinism() -> None:
    df1 = _sample_ohlc(15)
    df2 = _sample_ohlc(15)
    fp1 = compute_data_fingerprint(df1)
    fp2 = compute_data_fingerprint(df2)
    assert len(fp1) == 64
    assert fp1 == fp2

    df_mutated = df1.copy()
    df_mutated.loc[5, "close"] += 0.01
    assert compute_data_fingerprint(df_mutated) != fp1

    md = MarketData(
        data=df1,
        symbol="XAUUSD",
        timeframe="H1",
        source="dukascopy_parquet",
        data_version="2026.11-clean",
    )
    assert md.data_fingerprint == fp1

    engine = BacktestEngine(EngineConfig())
    strat = _VersionedTestStrategy(entry_bar=2)
    result = engine.run(md, strat)

    v_info = result.version_info
    assert isinstance(v_info, VersionInfo)
    assert v_info.engine_version == ENGINE_VERSION
    assert v_info.config_schema_version == CONFIG_SCHEMA_VERSION
    assert v_info.result_schema_version == RESULT_SCHEMA_VERSION
    assert v_info.strategy_name == "versioned_test_strategy"
    assert v_info.strategy_version == "2.4.1"
    assert v_info.data_version == "2026.11-clean"
    assert v_info.data_source == "dukascopy_parquet"
    assert v_info.data_fingerprint == fp1

    round_tripped = VersionInfo.from_dict(v_info.to_dict())
    assert round_tripped == v_info


# =============================================================================
# J8: Strict Isolation Between Backtest and Live Broker Execution
# =============================================================================


def test_live_broker_gateway_rejected_in_engine_and_registry() -> None:
    live_gw = _DummyLiveBroker()

    with pytest.raises(LiveExecutionBoundaryError):
        assert_backtest_execution_only(_DummyLiveBroker)

    with pytest.raises(LiveExecutionBoundaryError):
        assert_backtest_execution_only(live_gw)

    with pytest.raises(LiveExecutionBoundaryError):
        BacktestEngine(EngineConfig(), execution_model=live_gw)  # type: ignore[arg-type]

    with pytest.raises(LiveExecutionBoundaryError):
        ExecutionModelRegistry.register("forbidden_live", _DummyLiveBroker)  # type: ignore[arg-type]


def test_paper_and_live_flagged_models_rejected_at_boundary() -> None:
    with pytest.raises(LiveExecutionBoundaryError):
        ExecutionModelRegistry.register("paper_adapter", _MisconfiguredPaperExecModel)

    with pytest.raises(LiveExecutionBoundaryError):
        BacktestEngine(EngineConfig(), execution_model=_MisconfiguredPaperExecModel())

    with pytest.raises(LiveExecutionBoundaryError):
        BacktestEngine(EngineConfig(), execution_model=_FlaggedLiveExecModel())

    # Factory returning a PAPER model at runtime must also be blocked on create()
    factory_name = "sneaky_factory"
    ExecutionModelRegistry.unregister(factory_name)
    try:
        ExecutionModelRegistry.register(factory_name, lambda **_: _MisconfiguredPaperExecModel())
        with pytest.raises(LiveExecutionBoundaryError):
            ExecutionModelRegistry.create(factory_name)
    finally:
        ExecutionModelRegistry.unregister(factory_name)
