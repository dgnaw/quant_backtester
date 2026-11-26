"""Integration tests cho I6 – Multi-Layer Determinism Suite (5 lớp)."""
from __future__ import annotations

import copy
import random
import numpy as np
import pandas as pd
import pytest

from quant_backtester.config import BacktestConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.strategies.base import StrategyMode
from quant_backtester.strategies.mean_reversion import MeanReversionStrategy
from quant_backtester.validation.reproducibility import (
    compute_input_fingerprint,
    compute_result_fingerprint,
)
from quant_backtester.validation.walk_forward import WalkForwardMode, run_walk_forward


def _sample_market(n: int = 120, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    closes = 2000.0 + 18.0 * np.sin(t * 0.35) + np.cumsum(rng.normal(0.0, 0.8, size=n))
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
            "open": opens,
            "high": np.maximum(opens, closes) + 2.0,
            "low": np.minimum(opens, closes) - 2.0,
            "close": closes,
            "volume": [100.0] * n,
        }
    )


def test_layer_1_and_2_fresh_and_repeated_engine_determinism_with_semantic_fingerprints():
    df = _sample_market(100)
    cfg = BacktestConfig(initial_balance=10_000.0, spread_price=0.2, fee_rate_per_side=0.0002, slippage_price=0.05)

    # Hai Engine instance độc lập với Strategy instance mới
    res1 = BacktestEngine(copy.deepcopy(cfg)).run(df.copy(), MeanReversionStrategy(15, 1.5))
    res2 = BacktestEngine(copy.deepcopy(cfg)).run(df.copy(), MeanReversionStrategy(15, 1.5))

    # Chạy lặp lại trên cùng Engine instance (kiểm tra reset_for_run)
    shared_engine = BacktestEngine(copy.deepcopy(cfg))
    res3 = shared_engine.run(df.copy(), MeanReversionStrategy(15, 1.5))
    res4 = shared_engine.run(df.copy(), MeanReversionStrategy(15, 1.5))

    fp1 = compute_result_fingerprint(res1)
    assert fp1 == compute_result_fingerprint(res2)
    assert fp1 == compute_result_fingerprint(res3)
    assert fp1 == compute_result_fingerprint(res4)
    assert compute_input_fingerprint(df, MeanReversionStrategy(15, 1.5), cfg) == compute_input_fingerprint(
        df.copy(), MeanReversionStrategy(15, 1.5), copy.deepcopy(cfg)
    )


def test_layer_3_vectorized_and_event_driven_mode_equivalence():
    df = _sample_market(120)
    cfg = BacktestConfig(initial_balance=10_000.0, spread_price=0.1, fee_rate_per_side=0.00015, slippage_price=0.02)

    res_vec = BacktestEngine(copy.deepcopy(cfg)).run(
        df.copy(), MeanReversionStrategy(20, 1.5), run_mode=StrategyMode.VECTORIZED
    )
    res_evt = BacktestEngine(copy.deepcopy(cfg)).run(
        df.copy(), MeanReversionStrategy(20, 1.5), run_mode=StrategyMode.EVENT_DRIVEN
    )

    assert len(res_vec.trades) > 0
    assert compute_result_fingerprint(res_vec) == compute_result_fingerprint(res_evt)
    assert res_vec.metrics == res_evt.metrics


def test_layer_4_input_dataframe_column_order_and_index_invariance():
    df = _sample_market(90)
    cfg = BacktestConfig(initial_balance=10_000.0)
    base = BacktestEngine(cfg).run(df, MeanReversionStrategy(15, 1.5))

    reordered = df[["close", "low", "volume", "open", "time", "high"]].copy()
    reordered.index = range(500, 500 + len(reordered))
    res_reordered = BacktestEngine(cfg).run(reordered, MeanReversionStrategy(15, 1.5))

    assert compute_result_fingerprint(base) == compute_result_fingerprint(res_reordered)


def test_layer_5_external_rng_pollution_immunity_and_walk_forward_determinism():
    df = _sample_market(150)
    cfg = BacktestConfig(initial_balance=10_000.0)

    random.seed(111)
    np.random.seed(111)
    r1 = BacktestEngine(cfg).run(df, MeanReversionStrategy(15, 1.5))
    wf1 = run_walk_forward(
        df, MeanReversionStrategy, cfg, param_grid={"window": [12, 16], "std_multiplier": [1.4, 1.8]},
        folds=3, mode=WalkForwardMode.ROLLING, min_train_trades=0,
    )

    random.seed(999999)
    np.random.seed(999999)
    r2 = BacktestEngine(cfg).run(df, MeanReversionStrategy(15, 1.5))
    wf2 = run_walk_forward(
        df, MeanReversionStrategy, cfg, param_grid={"window": [12, 16], "std_multiplier": [1.4, 1.8]},
        folds=3, mode=WalkForwardMode.ROLLING, min_train_trades=0,
    )

    assert compute_result_fingerprint(r1) == compute_result_fingerprint(r2)
    pd.testing.assert_frame_equal(wf1.stitched_oos_equity, wf2.stitched_oos_equity)
    pd.testing.assert_frame_equal(wf1.folds_df, wf2.folds_df)
