"""Headless programmatic Backtest API without UI/CLI/stdout coupling (J6)."""

from __future__ import annotations

import copy
import inspect
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence, Type

import pandas as pd

from quant_backtester.config import EngineConfig
from quant_backtester.data.market_data import MarketData
from quant_backtester.execution.base import ExecutionModel
from quant_backtester.models.result import BacktestResult
from quant_backtester.results.serializer import (
    config_from_dict,
    result_to_dict,
    sanitize_for_json,
)
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.strategies.registry import StrategyRegistry
from quant_backtester.versioning import VersionInfo

from .hooks import BacktestEventHooks
from .logging import LogLevel, StructuredLogger
from .parallel import BacktestJob, ParallelBacktestRunner


@dataclass
class BacktestRequest:
    """Pure-data programmatic request to run a headless Backtest."""

    market_data: pd.DataFrame | MarketData | list[dict[str, Any]]
    strategy: Strategy | Type[Strategy] | str
    strategy_params: dict[str, Any] = field(default_factory=dict)
    config: EngineConfig | dict[str, Any] | None = None
    execution_model: ExecutionModel | str | None = None
    trade_start: int = 0
    run_mode: StrategyMode | str | None = None
    request_id: str | None = None
    data_version: str | None = None
    data_source: str | None = None
    include_series_in_payload: bool = True
    log_level: LogLevel | str = LogLevel.INFO
    hooks: BacktestEventHooks | None = None


@dataclass
class BacktestResponse:
    """Structured headless response returned by BacktestService."""

    request_id: str
    success: bool
    result: BacktestResult | None = None
    version_info: VersionInfo | None = None
    logs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    error_type: str | None = None
    duration_ms: float = 0.0
    include_series: bool = True

    def to_dict(self, *, include_series: bool | None = None) -> dict[str, Any]:
        eff_series = self.include_series if include_series is None else bool(include_series)
        return {
            "request_id": self.request_id,
            "success": self.success,
            "version_info": sanitize_for_json(self.version_info),
            "result": (
                result_to_dict(self.result, include_series=eff_series)
                if self.result is not None
                else None
            ),
            "logs": sanitize_for_json(self.logs),
            "error": self.error,
            "error_type": self.error_type,
            "duration_ms": sanitize_for_json(self.duration_ms),
        }

    def to_json(
        self,
        *,
        include_series: bool | None = None,
        indent: int | None = 2,
    ) -> str:
        return json.dumps(
            self.to_dict(include_series=include_series),
            ensure_ascii=False,
            allow_nan=False,
            indent=indent,
        )


def _coerce_market_data(
    raw_data: pd.DataFrame | MarketData | list[dict[str, Any]],
) -> pd.DataFrame | MarketData:
    if isinstance(raw_data, (pd.DataFrame, MarketData)):
        return raw_data
    if isinstance(raw_data, list):
        df = pd.DataFrame(raw_data)
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
        return df
    raise TypeError(
        f"Unsupported market_data type '{type(raw_data).__name__}'. "
        f"Expected DataFrame, MarketData, or list[dict]."
    )


def _coerce_config(raw_config: EngineConfig | dict[str, Any] | None) -> EngineConfig:
    if raw_config is None:
        return EngineConfig()
    if isinstance(raw_config, EngineConfig):
        return copy.deepcopy(raw_config)
    if isinstance(raw_config, dict):
        return config_from_dict(raw_config)
    raise TypeError(
        f"Unsupported config type '{type(raw_config).__name__}'. Expected EngineConfig or dict."
    )


def _coerce_strategy(
    raw_strategy: Strategy | Type[Strategy] | str,
    params: dict[str, Any],
) -> Strategy:
    if isinstance(raw_strategy, Strategy):
        cloned = copy.deepcopy(raw_strategy)
        cloned.reset()
        return cloned
    if inspect.isclass(raw_strategy) and issubclass(raw_strategy, Strategy):
        return raw_strategy(**dict(params or {}))
    if isinstance(raw_strategy, str):
        return StrategyRegistry.get(raw_strategy, **dict(params or {}))
    raise TypeError(
        f"Unsupported strategy '{raw_strategy!r}'. Expected Strategy instance, Strategy subclass, or registered name."
    )


def _coerce_run_mode(raw_mode: StrategyMode | str | None) -> StrategyMode | None:
    if raw_mode is None or isinstance(raw_mode, StrategyMode):
        return raw_mode
    if isinstance(raw_mode, str):
        return StrategyMode(raw_mode.strip().upper())
    raise TypeError(f"Unsupported run_mode '{raw_mode!r}'.")


class BacktestService:
    """Stateless headless service executing single or batch backtests via pure Python objects."""

    def run(
        self,
        request: BacktestRequest,
        *,
        raise_on_error: bool = False,
    ) -> BacktestResponse:
        req_id = request.request_id or f"REQ-{uuid.uuid4().hex[:12]}"
        logger = StructuredLogger(
            name=f"quant_backtester.api.{req_id}",
            level=request.log_level,
            run_id=req_id,
            capture_in_memory=True,
        )
        t0 = time.perf_counter()
        try:
            from quant_backtester.engine import BacktestEngine

            cfg = _coerce_config(request.config)
            data = _coerce_market_data(request.market_data)
            strat = _coerce_strategy(request.strategy, request.strategy_params)
            mode = _coerce_run_mode(request.run_mode)

            engine = BacktestEngine(
                config=cfg,
                execution_model=request.execution_model,
                hooks=request.hooks,
                logger=logger,
            )
            res = engine.run(
                market_data=data,
                strategy=strat,
                trade_start=request.trade_start,
                run_mode=mode,
                run_id=req_id,
                data_version=request.data_version,
                data_source=request.data_source,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return BacktestResponse(
                request_id=req_id,
                success=True,
                result=res,
                version_info=res.version_info,
                logs=[entry.to_dict() for entry in logger.records],
                duration_ms=elapsed_ms,
                include_series=request.include_series_in_payload,
            )
        except Exception as exc:
            if raise_on_error:
                raise
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.error(
                "RUN_ERROR",
                f"Headless backtest failed: {exc}",
                run_id=req_id,
                error_type=type(exc).__name__,
            )
            return BacktestResponse(
                request_id=req_id,
                success=False,
                result=None,
                version_info=None,
                logs=[entry.to_dict() for entry in logger.records],
                error=str(exc),
                error_type=type(exc).__name__,
                duration_ms=elapsed_ms,
                include_series=request.include_series_in_payload,
            )

    def run_batch(
        self,
        requests: Sequence[BacktestRequest],
        *,
        max_workers: int | None = None,
        backend: str = "thread",
    ) -> list[BacktestResponse]:
        """Run a batch of BacktestRequests concurrently via ParallelBacktestRunner."""
        if not requests:
            return []

        jobs: list[BacktestJob] = []
        req_ids: list[str] = []
        include_flags: list[bool] = []

        for req in requests:
            req_id = req.request_id or f"REQ-{uuid.uuid4().hex[:12]}"
            req_ids.append(req_id)
            include_flags.append(req.include_series_in_payload)

            cfg = _coerce_config(req.config)
            data = _coerce_market_data(req.market_data)
            mode = _coerce_run_mode(req.run_mode)

            strat_inst: Strategy | None = None
            strat_cls: Type[Strategy] | None = None
            strat_name: str | None = None
            if isinstance(req.strategy, Strategy):
                strat_inst = req.strategy
            elif inspect.isclass(req.strategy) and issubclass(req.strategy, Strategy):
                strat_cls = req.strategy
            elif isinstance(req.strategy, str):
                strat_name = req.strategy
            else:
                raise TypeError(f"Unsupported strategy in batch request '{req_id}': {req.strategy!r}")

            jobs.append(
                BacktestJob(
                    job_id=req_id,
                    market_data=data,
                    strategy=strat_inst,
                    strategy_cls=strat_cls,
                    strategy_name=strat_name,
                    strategy_params=dict(req.strategy_params or {}),
                    config=cfg,
                    execution_model=req.execution_model,
                    trade_start=req.trade_start,
                    run_mode=mode,
                    data_version=req.data_version,
                    data_source=req.data_source,
                )
            )

        runner = ParallelBacktestRunner(max_workers=max_workers, backend=backend)
        job_results = runner.run(jobs)

        responses: list[BacktestResponse] = []
        for req_id, inc_series, jr in zip(req_ids, include_flags, job_results):
            responses.append(
                BacktestResponse(
                    request_id=req_id,
                    success=jr.success,
                    result=jr.result,
                    version_info=jr.result.version_info if jr.result is not None else None,
                    logs=[],
                    error=jr.error,
                    error_type=jr.error_type,
                    duration_ms=jr.duration_ms,
                    include_series=inc_series,
                )
            )
        return responses


def run_headless_backtest(
    request: BacktestRequest,
    *,
    raise_on_error: bool = False,
) -> BacktestResponse:
    """Convenience entrypoint for single headless programmatic backtest execution."""
    return BacktestService().run(request, raise_on_error=raise_on_error)
