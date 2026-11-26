"""Unit tests cho I8 – Kiểm thử tự động Tài liệu, Strategy Ví dụ & End-to-End Example."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from quant_backtester.config import BacktestConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.run_full_workflow_example import run_example
from quant_backtester.examples.strategies.rsi_mean_reversion_example import (
    RSIMeanReversionExample,
)
from quant_backtester.strategies.base import StrategyMode
from quant_backtester.validation.lookahead import verify_no_lookahead
from quant_backtester.validation.reproducibility import compute_result_fingerprint

ROOT = Path(__file__).resolve().parents[2]


def test_rsi_example_strategy_dual_mode_equivalence_and_causal():
    t = np.arange(90, dtype=float)
    closes = 2000.0 + 30.0 * np.sin(t * 0.4)
    opens = np.r_[closes[0], closes[:-1]]
    df = pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=90, freq="15min", tz="UTC"),
            "open": opens,
            "high": np.maximum(opens, closes) + 2.0,
            "low": np.minimum(opens, closes) - 2.0,
            "close": closes,
            "volume": [100.0] * 90,
        }
    )
    cfg = BacktestConfig(initial_balance=10_000.0, stop_loss_pct=0.0, take_profit_pct=0.0)

    r_vec = BacktestEngine(cfg).run(df, RSIMeanReversionExample(10, 30.0, 70.0), run_mode=StrategyMode.VECTORIZED)
    r_evt = BacktestEngine(cfg).run(df, RSIMeanReversionExample(10, 30.0, 70.0), run_mode=StrategyMode.EVENT_DRIVEN)
    assert len(r_vec.trades) > 0
    assert compute_result_fingerprint(r_vec) == compute_result_fingerprint(r_evt)

    la = verify_no_lookahead(df, RSIMeanReversionExample(10, 30.0, 70.0), cfg, sample_step=25)
    assert la.is_valid


def test_full_workflow_example_script_runs_cleanly(tmp_path):
    t = np.arange(80, dtype=float)
    closes = 2000.0 + 25.0 * np.sin(t * 0.4)
    opens = np.r_[closes[0], closes[:-1]]
    csv_file = tmp_path / "mini_ohlc.csv"
    pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=80, freq="15min", tz="UTC"),
            "open": opens,
            "high": np.maximum(opens, closes) + 2.0,
            "low": np.minimum(opens, closes) - 2.0,
            "close": closes,
            "volume": [100.0] * 80,
        }
    ).to_csv(csv_file, index=False)

    out = run_example(csv_path=csv_file)
    assert out["result"].accounting_reconciliation.is_valid
    assert "RSI MEAN REVERSION EXAMPLE REPORT" in out["report_text"]
    assert out["integrity"].statuses["H1_LOOKAHEAD"].value == "PASS"


def test_documentation_files_exist_and_contain_required_sections():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "API_AND_STRATEGY_GUIDE.md").read_text(encoding="utf-8")

    for section in ("Group A", "Group I", "COVERAGE_REPORT.md", "docs/API_AND_STRATEGY_GUIDE.md"):
        assert section in readme

    for part in ("Phần A", "Phần B", "Phần C", "Phần D", "Phần E", "Phần F"):
        assert part in guide
    assert "RSIMeanReversionExample" in guide or "rsi_mean_reversion_example.py" in guide


def test_cli_run_backtest_executes_cleanly(tmp_path, monkeypatch):
    import sys
    from quant_backtester.run_backtest import main as cli_main

    t = np.arange(150, dtype=float)
    closes = 2000.0 + 25.0 * np.sin(t * 0.4)
    opens = np.r_[closes[0], closes[:-1]]
    csv_file = tmp_path / "cli_ohlc.csv"
    pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=150, freq="15min", tz="UTC"),
            "open": opens,
            "high": np.maximum(opens, closes) + 2.0,
            "low": np.minimum(opens, closes) - 2.0,
            "close": closes,
            "volume": [100.0] * 150,
        }
    ).to_csv(csv_file, index=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["quant_backtester.run_backtest", str(csv_file), "--window", "12", "--std-multiplier", "1.4", "--walk-forward"],
    )
    cli_main()
    assert (tmp_path / "output" / "trades_train.csv").exists()
    assert (tmp_path / "output" / "trades_test.csv").exists()
    assert (tmp_path / "output" / "walk_forward_folds.csv").exists()
