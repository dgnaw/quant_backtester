"""Registry for pluggable Backtest ExecutionModels with strict LIVE boundary checks (J1, J8)."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Type

from quant_backtester.config import EngineConfig
from quant_backtester.execution.base import ExecutionModel
from quant_backtester.execution.boundary import assert_backtest_execution_only
from quant_backtester.execution.fee import (
    BaseFeeModel,
    CompositeFeeModel,
    FixedCommissionModel,
    PercentageFeeModel,
    ZeroFeeModel,
)
from quant_backtester.execution.immediate import ImmediateExecutionModel
from quant_backtester.execution.slippage import (
    BaseSlippageModel,
    FixedSlippageModel,
    PercentageSlippageModel,
    ZeroSlippageModel,
)
from quant_backtester.execution.spread import (
    FixedSpreadModel,
    SpreadModel,
    ZeroSpreadModel,
)
from quant_backtester.execution.standard import StandardExecutionModel

ExecutionModelEntry = Type[ExecutionModel] | Callable[..., ExecutionModel]


def _build_spread_from_config(cfg: EngineConfig) -> SpreadModel:
    if cfg.spread.spread_points is not None and cfg.spread.spread_points > 0.0:
        return FixedSpreadModel.from_points(cfg.spread.spread_points, cfg.instrument.point_size)
    if cfg.spread.spread_price > 0.0:
        return FixedSpreadModel(spread_price=cfg.spread.spread_price)
    return ZeroSpreadModel()


def _build_fee_from_config(cfg: EngineConfig) -> BaseFeeModel:
    models: list[BaseFeeModel] = []
    if cfg.fee.fee_rate_per_side > 0.0:
        models.append(PercentageFeeModel(cfg.fee.fee_rate_per_side, currency=cfg.account.base_currency))
    if cfg.fee.commission_per_lot > 0.0:
        models.append(
            FixedCommissionModel(
                amount_per_lot=cfg.fee.commission_per_lot,
                mode=cfg.fee.commission_mode,
                contract_size=cfg.instrument.contract_size,
                currency=cfg.account.base_currency,
            )
        )
    if not models:
        return ZeroFeeModel(currency=cfg.account.base_currency)
    if len(models) == 1:
        return models[0]
    return CompositeFeeModel(models, currency=cfg.account.base_currency)


def _build_slippage_from_config(cfg: EngineConfig) -> BaseSlippageModel:
    if cfg.slippage.slippage_rate > 0.0:
        return PercentageSlippageModel(cfg.slippage.slippage_rate)
    if cfg.slippage.slippage_price > 0.0:
        return FixedSlippageModel(cfg.slippage.slippage_price)
    return ZeroSlippageModel()


def _create_standard_model(config: EngineConfig | None = None, **kwargs: Any) -> StandardExecutionModel:
    if config is None:
        return StandardExecutionModel(**kwargs)
    params: dict[str, Any] = {
        "spread_model": _build_spread_from_config(config),
        "fee_model": _build_fee_from_config(config),
        "slippage_model": _build_slippage_from_config(config),
        "conflict_policy": config.intrabar_conflict_policy,
        "limit_penetration": config.limit_penetration,
        "contract_size": config.instrument.contract_size,
    }
    params.update(kwargs)
    return StandardExecutionModel(**params)


def _create_immediate_model(config: EngineConfig | None = None, **kwargs: Any) -> ImmediateExecutionModel:
    if config is None:
        return ImmediateExecutionModel(**kwargs)
    params: dict[str, Any] = {
        "fee_model": _build_fee_from_config(config),
        "slippage_model": _build_slippage_from_config(config),
    }
    # Ignore spread_model if passed generically by BacktestEngine
    kwargs_clean = {k: v for k, v in kwargs.items() if k != "spread_model"}
    params.update(kwargs_clean)
    return ImmediateExecutionModel(**params)


class ExecutionModelRegistry:
    """Global registry for Backtest-isolated ExecutionModel implementations."""

    _registry: dict[str, ExecutionModelEntry] = {}

    @classmethod
    def _validate_entry(cls, entry: Any) -> None:
        assert_backtest_execution_only(entry)
        if inspect.isclass(entry):
            if not issubclass(entry, ExecutionModel):
                raise TypeError(f"'{entry.__name__}' must inherit from ExecutionModel.")
        elif not callable(entry):
            raise TypeError(f"Registered execution model '{entry!r}' must be an ExecutionModel class or factory.")

    @classmethod
    def register(
        cls,
        name: str,
        model_cls_or_factory: ExecutionModelEntry | None = None,
    ) -> Any:
        """Register an ExecutionModel class or factory under `name` (direct call or decorator)."""
        key = str(name).strip().lower()
        if not key:
            raise ValueError("Execution model registry name must not be empty.")

        if model_cls_or_factory is not None:
            cls._validate_entry(model_cls_or_factory)
            cls._registry[key] = model_cls_or_factory
            return model_cls_or_factory

        def decorator(target: ExecutionModelEntry) -> ExecutionModelEntry:
            cls._validate_entry(target)
            cls._registry[key] = target
            return target

        return decorator

    @classmethod
    def unregister(cls, name: str) -> None:
        key = str(name).strip().lower()
        cls._registry.pop(key, None)

    @classmethod
    def has(cls, name: str) -> bool:
        key = str(name).strip().lower()
        return key in cls._registry

    @classmethod
    def get_class_or_factory(cls, name: str) -> ExecutionModelEntry:
        key = str(name).strip().lower()
        if key not in cls._registry:
            raise KeyError(
                f"Execution model '{name}' is not registered. Available: {cls.list_models()}"
            )
        return cls._registry[key]

    @classmethod
    def create(
        cls,
        name: str,
        config: EngineConfig | None = None,
        **kwargs: Any,
    ) -> ExecutionModel:
        """Instantiate a registered ExecutionModel and verify its backtest boundary."""
        entry = cls.get_class_or_factory(name)
        if inspect.isclass(entry):
            sig = inspect.signature(entry.__init__)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            call_kwargs = dict(kwargs)
            if config is not None and ("config" in sig.parameters or accepts_var_kw):
                call_kwargs.setdefault("config", config)
            # Filter out engine-injected kwargs like spread_model if custom class doesn't accept them
            if not accepts_var_kw:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
            instance = entry(**call_kwargs)
        else:
            sig = inspect.signature(entry)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            call_kwargs = dict(kwargs)
            if config is not None and ("config" in sig.parameters or accepts_var_kw):
                call_kwargs.setdefault("config", config)
            if not accepts_var_kw:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
            instance = entry(**call_kwargs)

        assert_backtest_execution_only(instance)
        if not isinstance(instance, ExecutionModel):
            raise TypeError(
                f"Factory for '{name}' returned '{type(instance).__name__}', expected ExecutionModel."
            )
        return instance

    @classmethod
    def list_models(cls) -> list[str]:
        return sorted(cls._registry.keys())


# Pre-register built-in backtest execution models
ExecutionModelRegistry.register("standard", _create_standard_model)
ExecutionModelRegistry.register("immediate", _create_immediate_model)
