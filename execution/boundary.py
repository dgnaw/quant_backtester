"""Execution environment boundary separating Backtest from Paper/Live brokers (J8)."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any


class ExecutionEnvironment(Enum):
    """Explicit runtime environment tag for execution adapters."""

    BACKTEST = "BACKTEST"
    PAPER = "PAPER"
    LIVE = "LIVE"


class LiveExecutionBoundaryError(RuntimeError):
    """Raised when a non-BACKTEST or LiveBrokerGateway adapter is wired into BacktestEngine."""


class LiveBrokerGateway(ABC):
    """Abstract interface for live/paper broker execution adapters.

    Subclasses of LiveBrokerGateway are strictly forbidden inside BacktestEngine
    and ExecutionModelRegistry to prevent accidental real-money order routing
    during historical simulations.
    """

    execution_environment: ExecutionEnvironment = ExecutionEnvironment.LIVE
    is_live_broker: bool = True

    @abstractmethod
    def connect(self) -> None:
        """Establish connection to external broker API."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection to external broker API."""

    @abstractmethod
    def submit_live_order(self, order: Any) -> Any:
        """Route an order to a live or paper broker endpoint."""


def assert_backtest_execution_only(candidate: Any) -> None:
    """Verify that an execution model class or instance is strictly BACKTEST-isolated.

    Raises:
        LiveExecutionBoundaryError: If candidate implements LiveBrokerGateway,
            declares is_live_broker=True, or declares execution_environment != BACKTEST.
    """
    if candidate is None:
        return

    is_cls = inspect.isclass(candidate)
    target_name = (
        candidate.__name__ if is_cls else candidate.__class__.__name__
    )

    # 1. Explicit LiveBrokerGateway inheritance check
    if is_cls:
        if issubclass(candidate, LiveBrokerGateway):
            raise LiveExecutionBoundaryError(
                f"LiveBrokerGateway subclass '{target_name}' cannot be registered or used "
                f"in BacktestEngine. Backtest execution is strictly isolated from live brokers."
            )
    else:
        if isinstance(candidate, LiveBrokerGateway):
            raise LiveExecutionBoundaryError(
                f"LiveBrokerGateway instance '{target_name}' cannot be used in BacktestEngine. "
                f"Backtest execution is strictly isolated from live brokers."
            )

    # 2. Explicit live-broker flag check
    if getattr(candidate, "is_live_broker", False) is True:
        raise LiveExecutionBoundaryError(
            f"Execution adapter '{target_name}' has is_live_broker=True and is forbidden "
            f"in BacktestEngine."
        )

    # 3. Environment tag check (only callable factories without attributes defer check to created instance)
    if not is_cls and callable(candidate) and not hasattr(candidate, "execute_order"):
        env = getattr(candidate, "execution_environment", ExecutionEnvironment.BACKTEST)
    else:
        env = getattr(candidate, "execution_environment", None)

    if env is None:
        raise LiveExecutionBoundaryError(
            f"Execution model '{target_name}' must explicitly declare "
            f"execution_environment = ExecutionEnvironment.BACKTEST."
        )

    if isinstance(env, str):
        normalized = env.upper()
        if normalized != ExecutionEnvironment.BACKTEST.value:
            raise LiveExecutionBoundaryError(
                f"Execution model '{target_name}' targets environment '{env}', "
                f"expected ExecutionEnvironment.BACKTEST."
            )
    elif isinstance(env, ExecutionEnvironment):
        if env != ExecutionEnvironment.BACKTEST:
            raise LiveExecutionBoundaryError(
                f"Execution model '{target_name}' targets environment '{env.value}', "
                f"expected ExecutionEnvironment.BACKTEST."
            )
    else:
        raise LiveExecutionBoundaryError(
            f"Execution model '{target_name}' has invalid execution_environment={env!r}; "
            f"expected ExecutionEnvironment.BACKTEST."
        )
