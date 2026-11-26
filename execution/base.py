from abc import ABC, abstractmethod
import pandas as pd
from quant_backtester.execution.boundary import ExecutionEnvironment
from quant_backtester.models.order import Order
from quant_backtester.models.fill import Fill


class ExecutionModel(ABC):
    execution_environment: ExecutionEnvironment = ExecutionEnvironment.BACKTEST
    is_live_broker: bool = False

    @abstractmethod
    def execute_order(self, order: Order, bar: pd.Series) -> Fill | None:
        raise NotImplementedError


