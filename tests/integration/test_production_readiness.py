"""Integration tests for Group J5 (Parallel Runner) and J6 (Headless Programmatic API)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from quant_backtester.config import AccountConfig, EngineConfig, RiskConfig
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.results import config_to_dict
from quant_backtester.runtime import (
    BacktestJob,
    BacktestRequest,
    BacktestService,
    LogLevel,
    ParallelBacktestRunner,
    run_headless_backtest,
)
from quant_backtester.strategies.base import Strategy, StrategyMode
from quant_backtester.strategies.parameters import Parameter
from quant_backtester.strategies.registry import StrategyRegistry


def _build_ohlc_dataframe(n: int = 24) -> pd.DataFrame:
    times = pd.date_range("2025-04-01", periods=n, freq="1h", tz="UTC")
    closes = [2000.0 + (i % 6) * 2.5 - (i % 3) * 1.0 for i in range(n)]
    return pd.DataFrame(
        {
            "time": times,
            "open": [c - 0.5 for c in closes],
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": closes,
            "volume": [1000.0] * n,
        }
    )


class ParallelTestStrategy(Strategy):
    """Top-level picklable Strategy with mutable internal state to verify worker isolation."""

    name = "parallel_test_strategy"
    version = "1.5.0"
    mode = StrategyMode.EVENT_DRIVEN
    parameters = (
        Parameter("hold_bars", int, default=3, min_value=1, max_value=20),
        Parameter("entry_modulo", int, default=5, min_value=2, max_value=20),
    )

    def _initial_state(self) -> dict[str, int]:
        return {"bars_processed": 0, "entry_bar": -1}

    def on_bar(self, bar: pd.Series, context) -> Signal | None:
        self.state["bars_processed"] += 1
        if context.position.is_flat and context.bar_index % self.entry_modulo == 1:
            self.state["entry_bar"] = context.bar_index
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.LONG)
        if (
            context.position.is_long
            and self.state["entry_bar"] >= 0
            and context.bar_index - self.state["entry_bar"] >= self.hold_bars
        ):
            return Signal(time=context.time, symbol=context.symbol, signal_type=SignalType.EXIT_LONG)
        return None


# =============================================================================
# J5: Parallel Independent Backtests (Thread & Process Pools)
# =============================================================================


def test_parallel_runner_thread_and_process_parity_and_state_isolation() -> None:
    df = _build_ohlc_dataframe(24)
    shared_template = ParallelTestStrategy(hold_bars=3, entry_modulo=5)

    jobs = [
        BacktestJob(
            job_id=f"JOB-{idx:02d}",
            market_data=df,
            strategy=shared_template if idx % 2 == 0 else None,
            strategy_cls=ParallelTestStrategy if idx % 2 == 1 else None,
            strategy_params={"hold_bars": 2 + (idx % 3), "entry_modulo": 4 + (idx % 2)},
            config=EngineConfig(
                account=AccountConfig(initial_balance=10_000.0 + idx * 1_000.0),
                risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10),
            ),
        )
        for idx in range(5)
    ]

    seq_results = ParallelBacktestRunner(backend="thread").run_sequential(jobs)
    thread_results = ParallelBacktestRunner(max_workers=3, backend="thread").run(jobs)
    proc_results = ParallelBacktestRunner(max_workers=2, backend="process").run(jobs)

    # Shared strategy template must remain untouched
    assert shared_template.state["bars_processed"] == 0

    assert [r.job_id for r in thread_results] == [j.job_id for j in jobs]
    assert [r.job_id for r in proc_results] == [j.job_id for j in jobs]

    for seq_r, thr_r, prc_r in zip(seq_results, thread_results, proc_results):
        assert seq_r.success and thr_r.success and prc_r.success
        assert thr_r.result_fingerprint == seq_r.result_fingerprint
        assert prc_r.result_fingerprint == seq_r.result_fingerprint
        assert thr_r.result.final_balance == pytest.approx(seq_r.result.final_balance)
        assert prc_r.result.final_balance == pytest.approx(seq_r.result.final_balance)


def test_parallel_runner_error_isolation_without_aborting_healthy_jobs() -> None:
    df = _build_ohlc_dataframe(12)
    jobs = [
        BacktestJob(
            job_id="GOOD-1",
            market_data=df,
            strategy_cls=ParallelTestStrategy,
            strategy_params={"hold_bars": 2, "entry_modulo": 4},
        ),
        BacktestJob(
            job_id="BAD-TRADE-START",
            market_data=df,
            strategy_cls=ParallelTestStrategy,
            trade_start=999,
        ),
        BacktestJob(
            job_id="GOOD-2",
            market_data=df,
            strategy_cls=ParallelTestStrategy,
            strategy_params={"hold_bars": 3, "entry_modulo": 5},
        ),
    ]

    results = ParallelBacktestRunner(max_workers=2, backend="thread", fail_fast=False).run(jobs)
    assert [r.job_id for r in results] == ["GOOD-1", "BAD-TRADE-START", "GOOD-2"]
    assert results[0].success is True
    assert results[1].success is False
    assert results[1].error_type == "ValueError"
    assert results[2].success is True


# =============================================================================
# J6: Headless Programmatic API Without UI Dependency
# =============================================================================


def test_headless_api_runs_pure_data_payloads_silently_without_ui(capsys) -> None:
    reg_name = "headless_parallel_strat"
    StrategyRegistry.unregister(reg_name)
    try:
        StrategyRegistry.register(reg_name, ParallelTestStrategy)
        df = _build_ohlc_dataframe(16)
        raw_records = [
            {
                "time": pd.Timestamp(row["time"]).isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            for _, row in df.iterrows()
        ]
        cfg_dict = config_to_dict(
            EngineConfig(risk=RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10))
        )

        req = BacktestRequest(
            request_id="API-REQ-001",
            market_data=raw_records,
            strategy=reg_name,
            strategy_params={"hold_bars": 2, "entry_modulo": 4},
            config=cfg_dict,
            data_version="v2026.11",
            data_source="json_feed",
            log_level=LogLevel.INFO,
        )
        resp = run_headless_backtest(req)

        # Must produce zero stdout/stderr output
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

        assert resp.success is True
        assert resp.request_id == "API-REQ-001"
        assert resp.version_info is not None
        assert resp.version_info.data_version == "v2026.11"
        assert resp.version_info.strategy_version == "1.5.0"
        assert len(resp.logs) >= 2

        json_out = json.loads(resp.to_json(include_series=False))
        assert json_out["success"] is True
        assert "equity" not in json_out["result"]
        assert "metrics" in json_out["result"]

        # Error handling in headless mode returns structured error response
        bad_req = BacktestRequest(
            request_id="API-REQ-ERR",
            market_data=raw_records,
            strategy="non_existent_strategy_xyz",
        )
        err_resp = BacktestService().run(bad_req, raise_on_error=False)
        assert err_resp.success is False
        assert err_resp.error_type == "KeyError"

        # Batch execution via service
        batch_resps = BacktestService().run_batch(
            [
                BacktestRequest(
                    request_id="BATCH-1",
                    market_data=df,
                    strategy=ParallelTestStrategy,
                    strategy_params={"hold_bars": 2, "entry_modulo": 4},
                ),
                BacktestRequest(
                    request_id="BATCH-2",
                    market_data=df,
                    strategy=ParallelTestStrategy,
                    strategy_params={"hold_bars": 3, "entry_modulo": 5},
                ),
            ],
            max_workers=2,
            backend="thread",
        )
        assert [r.request_id for r in batch_resps] == ["BATCH-1", "BATCH-2"]
        assert all(r.success for r in batch_resps)
    finally:
        StrategyRegistry.unregister(reg_name)


def test_runtime_api_module_has_zero_ui_or_cli_imports() -> None:
    api_path = Path(__file__).resolve().parents[2] / "runtime" / "api.py"
    tree = ast.parse(api_path.read_text(encoding="utf-8"))
    forbidden = {
        "matplotlib",
        "plotly",
        "seaborn",
        "tkinter",
        "streamlit",
        "gradio",
        "PyQt5",
        "PyQt6",
        "argparse",
        "click",
    }
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint(forbidden)
