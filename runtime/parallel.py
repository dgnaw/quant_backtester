"""Parallel execution runner for independent Backtest jobs (J5)."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Sequence, Type

import pandas as pd

from quant_backtester.config import EngineConfig
from quant_backtester.data.market_data import MarketData
from quant_backtester.execution.base import ExecutionModel
from quant_backtester.models.result import BacktestResult
from quant_backtester.results.serializer import (
    config_from_dict,
    config_to_dict,
    dataframe_to_records,
    sanitize_for_json,
)
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.strategies.registry import StrategyRegistry


def compute_backtest_result_hash(result: BacktestResult) -> str:
    """Compute a deterministic SHA-256 hash of a BacktestResult's accounting outputs."""
    canonical = {
        "final_balance": sanitize_for_json(result.final_balance),
        "final_equity": sanitize_for_json(result.final_equity),
        "metrics": sanitize_for_json(result.metrics),
        "trades": dataframe_to_records(result.trades),
        "orders": dataframe_to_records(result.orders),
        "ledger": dataframe_to_records(result.ledger),
        "equity": dataframe_to_records(result.equity),
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class BacktestJob:
    """Self-contained specification for an isolated Backtest run."""

    job_id: str
    market_data: pd.DataFrame | MarketData
    strategy: Strategy | None = None
    strategy_cls: Type[Strategy] | None = None
    strategy_name: str | None = None
    strategy_params: dict[str, Any] = field(default_factory=dict)
    config: EngineConfig | None = None
    execution_model: ExecutionModel | str | None = None
    trade_start: int = 0
    run_mode: StrategyMode | None = None
    data_version: str | None = None
    data_source: str | None = None


@dataclass
class BacktestJobResult:
    """Outcome of executing a single BacktestJob."""

    job_id: str
    success: bool
    result: BacktestResult | None = None
    result_fingerprint: str | None = None
    error: str | None = None
    error_type: str | None = None
    duration_ms: float = 0.0


def _resolve_isolated_strategy(job: BacktestJob) -> Strategy:
    if job.strategy is not None:
        cloned = copy.deepcopy(job.strategy)
        cloned.reset()
        return cloned
    if job.strategy_cls is not None:
        params = dict(job.strategy_params or {})
        return job.strategy_cls(**params)
    if job.strategy_name is not None:
        params = dict(job.strategy_params or {})
        return StrategyRegistry.get(job.strategy_name, **params)
    raise ValueError(
        f"BacktestJob '{job.job_id}' must provide one of `strategy`, `strategy_cls`, or `strategy_name`."
    )


def _resolve_isolated_config(config: EngineConfig | None) -> EngineConfig:
    if config is None:
        return EngineConfig()
    # Reconstruct via serializer dict to guarantee zero shared nested state
    return config_from_dict(config_to_dict(config))


def _resolve_isolated_market_data(
    market_data: pd.DataFrame | MarketData,
) -> pd.DataFrame | MarketData:
    if isinstance(market_data, MarketData):
        return MarketData(
            data=market_data.data.copy(deep=True),
            symbol=market_data.symbol,
            timeframe=market_data.timeframe,
            source=market_data.source,
            price_type=market_data.price_type,
            timezone=market_data.timezone,
            volume_type=market_data.volume_type,
            data_version=market_data.data_version,
            extra_metadata=copy.deepcopy(market_data.extra_metadata),
        )
    if isinstance(market_data, pd.DataFrame):
        return market_data.copy(deep=True)
    raise TypeError(f"Unsupported market_data type: {type(market_data).__name__}.")


def _execute_single_job(index: int, job: BacktestJob) -> tuple[int, BacktestJobResult]:
    """Top-level worker entrypoint (picklable for ProcessPoolExecutor on Windows)."""
    from quant_backtester.engine import BacktestEngine

    t0 = time.perf_counter()
    try:
        isolated_cfg = _resolve_isolated_config(job.config)
        isolated_strat = _resolve_isolated_strategy(job)
        isolated_data = _resolve_isolated_market_data(job.market_data)

        if isinstance(job.execution_model, ExecutionModel):
            exec_mod: ExecutionModel | str | None = copy.deepcopy(job.execution_model)
        else:
            exec_mod = job.execution_model

        engine = BacktestEngine(
            config=isolated_cfg,
            execution_model=exec_mod,
        )
        res = engine.run(
            market_data=isolated_data,
            strategy=isolated_strat,
            trade_start=job.trade_start,
            run_mode=job.run_mode,
            run_id=job.job_id,
            data_version=job.data_version,
            data_source=job.data_source,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fp = compute_backtest_result_hash(res)
        return (
            index,
            BacktestJobResult(
                job_id=job.job_id,
                success=True,
                result=res,
                result_fingerprint=fp,
                duration_ms=elapsed_ms,
            ),
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return (
            index,
            BacktestJobResult(
                job_id=job.job_id,
                success=False,
                result=None,
                result_fingerprint=None,
                error=str(exc),
                error_type=type(exc).__name__,
                duration_ms=elapsed_ms,
            ),
        )


class ParallelBacktestRunner:
    """Runs multiple independent BacktestJobs concurrently with strict state isolation."""

    def __init__(
        self,
        max_workers: int | None = None,
        *,
        backend: str = "thread",
        fail_fast: bool = False,
    ) -> None:
        norm_backend = str(backend).strip().lower()
        if norm_backend not in ("thread", "process"):
            raise ValueError(
                f"Unsupported parallel backend '{backend}'. Expected 'thread' or 'process'."
            )
        if max_workers is not None and (isinstance(max_workers, bool) or max_workers <= 0):
            raise ValueError("max_workers must be a positive integer or None.")
        self.max_workers = max_workers
        self.backend = norm_backend
        self.fail_fast = bool(fail_fast)

    def run_sequential(self, jobs: Sequence[BacktestJob]) -> list[BacktestJobResult]:
        """Run jobs sequentially with the exact same isolation guarantees as parallel execution."""
        results: list[BacktestJobResult] = []
        for idx, job in enumerate(jobs):
            _, job_res = _execute_single_job(idx, job)
            if self.fail_fast and not job_res.success:
                raise RuntimeError(
                    f"Job '{job.job_id}' failed ({job_res.error_type}): {job_res.error}"
                )
            results.append(job_res)
        return results

    def run(self, jobs: Sequence[BacktestJob]) -> list[BacktestJobResult]:
        """Execute all jobs concurrently and return results in deterministic input order."""
        if not jobs:
            return []

        ordered: list[BacktestJobResult | None] = [None] * len(jobs)
        executor_cls = (
            ThreadPoolExecutor if self.backend == "thread" else ProcessPoolExecutor
        )

        with executor_cls(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(_execute_single_job, idx, job): (idx, job)
                for idx, job in enumerate(jobs)
            }
            for fut in as_completed(futures):
                idx, job_res = fut.result()
                if self.fail_fast and not job_res.success:
                    for pending_fut in futures:
                        pending_fut.cancel()
                    raise RuntimeError(
                        f"Job '{job_res.job_id}' failed ({job_res.error_type}): {job_res.error}"
                    )
                ordered[idx] = job_res

        return [res for res in ordered if res is not None]
