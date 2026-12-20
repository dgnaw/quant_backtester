"""Unit tests for quant_backtester.ml.meta_labeling (Feature #2: Meta-Labeling ML Filter)."""

from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from quant_backtester.config import EngineConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.ml import (
    META_FEATURE_NAMES,
    MetaFilteredStrategy,
    MetaLabelConfig,
    MetaLabelModel,
    compute_meta_feature_frame,
    compute_triple_barrier_labels,
    extract_meta_features,
    train_meta_label_model,
)
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.portfolio.position import PositionSide, PositionView
from quant_backtester.strategies.base import Strategy, StrategyMode, StrategySignals
from quant_backtester.strategies.context import StrategyContext


def _make_synthetic_ohlc(n: int = 160, seed: int = 42, base_price: float = 2300.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-02 00:00:00+00:00", periods=n, freq="15min")
    returns = rng.normal(0.0001, 0.0018, size=n)
    closes = base_price * np.cumprod(1.0 + returns)
    opens = np.concatenate([[base_price], closes[:-1]])
    spreads = np.abs(rng.normal(0.0008, 0.0004, size=n)) * closes
    highs = np.maximum(opens, closes) + spreads
    lows = np.minimum(opens, closes) - spreads
    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": rng.integers(100, 1000, size=n),
        }
    )


class _ScriptedEventStrategy(Strategy):
    """Deterministic EVENT_DRIVEN test strategy emitting scripted signals by bar index."""

    name = "scripted_event"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN

    def __init__(self, signal_map: dict[int, SignalType]):
        super().__init__()
        self.signal_map = dict(signal_map)
        self.fills_received = 0
        self.started = False
        self.ended = False

    def on_start(self, df: pd.DataFrame | None = None) -> None:
        self.started = True

    def on_end(self) -> None:
        self.ended = True

    def on_fill(self, fill_view) -> None:
        self.fills_received += 1

    def on_bar(self, bar: pd.Series, context: StrategyContext) -> Signal | None:
        sig_type = self.signal_map.get(context.bar_index)
        if sig_type is None:
            return None
        return Signal(
            time=pd.Timestamp(bar["time"]),
            symbol=context.symbol,
            signal_type=sig_type,
        )


class _ScriptedBatchStrategy(Strategy):
    """Deterministic VECTORIZED (batch) test strategy."""

    name = "scripted_batch"
    mode: ClassVar[StrategyMode] = StrategyMode.VECTORIZED

    def __init__(self, entries: dict[int, int], exit_longs: set[int] | None = None):
        super().__init__()
        self.entries = dict(entries)
        self.exit_longs = set(exit_longs or set())

    def generate_signals(self, market_data: pd.DataFrame) -> StrategySignals:
        df = market_data.copy()
        entry_arr = np.zeros(len(df), dtype=int)
        exit_l = np.zeros(len(df), dtype=bool)
        exit_s = np.zeros(len(df), dtype=bool)
        for idx, val in self.entries.items():
            if 0 <= idx < len(df):
                entry_arr[idx] = val
        for idx in self.exit_longs:
            if 0 <= idx < len(df):
                exit_l[idx] = True
        df["entry_signal"] = entry_arr
        df["exit_long_signal"] = exit_l
        df["exit_short_signal"] = exit_s
        return StrategySignals(data=df)


class _StubModel(MetaLabelModel):
    """Stub fitted model returning deterministic probabilities per bar via feature[0] or queue."""

    def __init__(self, probs_sequence: list[float], fitted: bool = True):
        super().__init__()
        self._probs = list(probs_sequence)
        self._cursor = 0
        self.is_fitted = fitted

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        n = 1 if arr.ndim == 1 else arr.shape[0]
        out = []
        for _ in range(n):
            p = self._probs[min(self._cursor, len(self._probs) - 1)]
            self._cursor += 1
            out.append(p)
        return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. MetaLabelConfig tests
# ---------------------------------------------------------------------------


def test_meta_label_config_roundtrip_and_defaults():
    cfg = MetaLabelConfig()
    assert cfg.min_prob == pytest.approx(0.55)
    assert cfg.l2_reg == pytest.approx(1.5)
    assert cfg.min_samples == 15
    assert cfg.n_iter == 350
    assert cfg.learning_rate == pytest.approx(0.15)
    assert cfg.max_holding_bars == 24
    assert cfg.use_atr_barriers is True

    d = cfg.to_dict()
    rebuilt = MetaLabelConfig.from_dict(json.loads(json.dumps(d)))
    assert rebuilt == cfg

    with pytest.raises(ValueError):
        MetaLabelConfig(min_prob=1.5)
    with pytest.raises(ValueError):
        MetaLabelConfig(l2_reg=-0.1)


# ---------------------------------------------------------------------------
# 2. Causal Feature Engineering tests
# ---------------------------------------------------------------------------


def test_feature_extraction_is_strictly_causal_and_finite():
    df_orig = _make_synthetic_ohlc(n=120, seed=7)
    df_mut = df_orig.copy()

    t = 70
    # Perturb every bar strictly AFTER bar t drastically
    df_mut.loc[t + 1 :, "open"] *= 1.8
    df_mut.loc[t + 1 :, "high"] *= 2.1
    df_mut.loc[t + 1 :, "low"] *= 0.5
    df_mut.loc[t + 1 :, "close"] *= 1.9

    frame_orig = compute_meta_feature_frame(df_orig)
    frame_mut = compute_meta_feature_frame(df_mut)

    assert not frame_orig.isna().any().any()
    assert np.all(np.isfinite(frame_orig.to_numpy()))

    # Every row <= t must be bit-for-bit identical
    pd.testing.assert_frame_equal(frame_orig.iloc[: t + 1], frame_mut.iloc[: t + 1])

    # Extract directional vectors at bar t for LONG and SHORT
    vec_orig_long = extract_meta_features(df_orig, t, 1)
    vec_mut_long = extract_meta_features(df_mut, t, 1)
    vec_orig_short = extract_meta_features(df_orig, t, -1)

    assert vec_orig_long.shape == (len(META_FEATURE_NAMES),)
    assert np.array_equal(vec_orig_long, vec_mut_long)
    assert vec_orig_long[0] == 1.0
    assert vec_orig_short[0] == -1.0
    # wick_bias flips sign with direction
    wick_idx = META_FEATURE_NAMES.index("wick_bias")
    assert vec_orig_long[wick_idx] == pytest.approx(-vec_orig_short[wick_idx])
    # session_sin^2 + session_cos^2 == 1
    sin_idx = META_FEATURE_NAMES.index("session_sin")
    cos_idx = META_FEATURE_NAMES.index("session_cos")
    assert (vec_orig_long[sin_idx] ** 2 + vec_orig_long[cos_idx] ** 2) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Triple-Barrier Labeling tests
# ---------------------------------------------------------------------------


def test_triple_barrier_tp_sl_conflict_time_and_embargo():
    # Build deterministic 15-bar OHLC with fixed barriers (use_atr_barriers=False)
    n = 15
    times = pd.date_range("2025-01-02 00:00:00+00:00", periods=n, freq="15min")
    opens = np.full(n, 100.0)
    highs = np.full(n, 100.2)
    lows = np.full(n, 99.8)
    closes = np.full(n, 100.0)

    # Scenario A: entry at bar 0 (exec bar 1 @ 100.0), LONG TP (+1.0% -> 101.0) hit on bar 2
    highs[2] = 101.5

    # Scenario B: entry at bar 3 (exec bar 4 @ 100.0), LONG SL (-0.5% -> 99.5) hit on bar 5
    lows[5] = 99.2

    # Scenario C: entry at bar 6 (exec bar 7 @ 100.0), BOTH SL and TP hit on bar 7 -> conservative 0
    highs[7] = 102.0
    lows[7] = 98.0

    # Scenario D: entry at bar 8 (exec bar 9 @ 100.0), vertical barrier (max_holding_bars=3 -> bar 11)
    # Close at bar 11 is 100.3 (+0.3% > 0.05%) -> label 1
    closes[11] = 100.3

    # Scenario E: entry at bar 11 (exec bar 12 @ 100.0), vertical barrier at bar 14
    # Close at bar 14 is 100.02 (+0.02% <= 0.05%) -> label 0
    closes[14] = 100.02

    df = pd.DataFrame(
        {"time": times, "open": opens, "high": highs, "low": lows, "close": closes}
    )
    cfg = MetaLabelConfig(
        use_atr_barriers=False,
        sl_pct=0.005,
        tp_pct=0.010,
        max_holding_bars=3,
    )

    # Include last bar (14) to verify embargo skips it
    entry_indices = [0, 3, 6, 8, 11, 14]
    directions = [1, 1, 1, 1, 1, 1]
    valid_mask, labels, returns = compute_triple_barrier_labels(df, entry_indices, directions, cfg)

    assert list(valid_mask) == [True, True, True, True, True, False]
    assert list(labels[:5]) == [1, 0, 0, 1, 0]
    assert returns[0] == pytest.approx(0.010)
    assert returns[1] == pytest.approx(-0.005)
    assert returns[2] == pytest.approx(-0.005)
    assert returns[3] == pytest.approx(0.003)
    assert returns[4] == pytest.approx(0.0002)


def test_triple_barrier_short_and_atr_barriers():
    df = _make_synthetic_ohlc(n=60, seed=11, base_price=2000.0)
    # Force a clean SHORT TP hit after bar 30
    exec_open = float(df.loc[31, "open"])
    df.loc[31, "high"] = exec_open * 1.0005
    df.loc[31, "low"] = exec_open * 0.9995
    df.loc[32, "high"] = exec_open * 1.0005
    df.loc[32, "low"] = exec_open * 0.95  # huge drop -> SHORT TP hit

    cfg = MetaLabelConfig(use_atr_barriers=True, max_holding_bars=10)
    valid_mask, labels, returns = compute_triple_barrier_labels(df, [30], [-1], cfg)
    assert valid_mask[0]
    assert labels[0] == 1
    assert returns[0] > 0.0


# ---------------------------------------------------------------------------
# 4. Pure NumPy MetaLabelModel tests
# ---------------------------------------------------------------------------


def test_meta_label_model_linearly_separable_and_json_roundtrip():
    rng = np.random.default_rng(123)
    n_pos = 80
    n_neg = 40  # imbalanced classes to test balanced weighting
    n_feat = len(META_FEATURE_NAMES)

    X_pos = rng.normal(loc=1.5, scale=0.6, size=(n_pos, n_feat))
    X_neg = rng.normal(loc=-1.5, scale=0.6, size=(n_neg, n_feat))
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

    model = MetaLabelModel(l2_reg=1.0, n_iter=350, learning_rate=0.15, min_samples=15)
    model.fit(X, y)

    assert model.is_fitted is True
    assert model.n_train_samples == n_pos + n_neg
    assert model.train_accuracy >= 0.95

    probs = model.predict_proba(X)
    assert probs.shape == (n_pos + n_neg,)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert float(np.mean(probs[:n_pos])) > 0.85
    assert float(np.mean(probs[n_pos:])) < 0.15

    # Feature importances dictionary
    fi = model.feature_importances()
    assert set(fi.keys()) == set(META_FEATURE_NAMES)
    assert all(isinstance(v, float) and np.isfinite(v) for v in fi.values())

    # Lossless JSON roundtrip
    serialized = json.dumps(model.to_dict())
    restored = MetaLabelModel.from_dict(json.loads(serialized))
    probs_restored = restored.predict_proba(X)
    assert restored.is_fitted is True
    assert np.allclose(probs, probs_restored, atol=1e-12, rtol=0.0)


def test_meta_label_model_min_samples_and_single_class_passthrough():
    rng = np.random.default_rng(9)
    X_small = rng.normal(size=(10, len(META_FEATURE_NAMES)))
    y_small = np.array([0, 1] * 5)

    m_small = MetaLabelModel(min_samples=15).fit(X_small, y_small)
    assert m_small.is_fitted is False
    probs = m_small.predict_proba(X_small)
    assert np.allclose(probs, 0.5)

    # Single class -> unfitted pass-through
    X_one = rng.normal(size=(30, len(META_FEATURE_NAMES)))
    y_one = np.ones(30)
    m_one = MetaLabelModel(min_samples=15).fit(X_one, y_one)
    assert m_one.is_fitted is False


# ---------------------------------------------------------------------------
# 5. train_meta_label_model tests (VECTORIZED & EVENT_DRIVEN)
# ---------------------------------------------------------------------------


def test_train_meta_label_model_vectorized_and_event_driven():
    df = _make_synthetic_ohlc(n=200, seed=55)
    # Create entries every 6 bars across the dataset (including inside embargo zone at the end)
    entries = {i: (1 if i % 12 == 0 else -1) for i in range(40, 195, 6)}
    batch_strat = _ScriptedBatchStrategy(entries=entries)
    event_strat = _ScriptedEventStrategy(
        {i: (SignalType.LONG if d > 0 else SignalType.SHORT) for i, d in entries.items()}
    )

    cfg = MetaLabelConfig(min_samples=10, max_holding_bars=24)
    model_b, diag_b = train_meta_label_model(df, batch_strat, cfg)
    model_e, diag_e = train_meta_label_model(df, event_strat, cfg)

    # Embargo excludes entries in last 24 bars (>= 176)
    expected_valid = sum(1 for i in entries if i <= len(df) - cfg.max_holding_bars - 1)
    assert diag_b["n_samples"] == expected_valid
    assert diag_e["n_samples"] == expected_valid
    assert diag_b["is_fitted"] is True
    assert diag_e["is_fitted"] is True
    assert set(diag_b["feature_weights"].keys()) == set(META_FEATURE_NAMES)
    assert np.allclose(model_b.weights_, model_e.weights_, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. MetaFilteredStrategy tests
# ---------------------------------------------------------------------------


def test_meta_filtered_strategy_blocks_low_prob_and_preserves_high_prob_and_exits():
    df = _make_synthetic_ohlc(n=60, seed=21)
    scripted = _ScriptedEventStrategy(
        {
            40: SignalType.LONG,       # stub prob 0.30 -> BLOCKED
            42: SignalType.SHORT,      # stub prob 0.80 -> ALLOWED
            44: SignalType.EXIT_SHORT, # EXIT -> ALWAYS ALLOWED
            46: SignalType.EXIT_LONG,  # EXIT -> ALWAYS ALLOWED
            48: SignalType.EXIT_ALL,   # EXIT -> ALWAYS ALLOWED
        }
    )
    stub_model = _StubModel([0.30, 0.80], fitted=True)
    wrapped = MetaFilteredStrategy(primary_strategy=scripted, model=stub_model, min_prob=0.55)
    wrapped.on_start(df)
    assert scripted.started is True

    outputs = {}
    for idx in [40, 42, 44, 46, 48]:
        row = df.iloc[idx]
        pos = PositionView(symbol="XAUUSD", side=PositionSide.FLAT)
        ctx = StrategyContext(time=row["time"], bar_index=idx, symbol="XAUUSD", position=pos, data=df)
        outputs[idx] = wrapped.on_bar(row, ctx)

    # Bar 40 blocked
    assert outputs[40] is None
    assert wrapped.last_prob_by_bar[40] == pytest.approx(0.30)
    assert len(wrapped.last_filtered_events) == 1
    assert wrapped.last_filtered_events[0]["bar_index"] == 40
    assert wrapped.last_filtered_events[0]["action"] == "BLOCKED"

    # Bar 42 allowed with meta_prob metadata
    assert outputs[42] is not None
    assert outputs[42].signal_type == SignalType.SHORT
    assert outputs[42].metadata["meta_prob"] == pytest.approx(0.80)
    assert wrapped.last_prob_by_bar[42] == pytest.approx(0.80)

    # All exit signals preserved unconditionally
    assert outputs[44] is not None and outputs[44].signal_type == SignalType.EXIT_SHORT
    assert outputs[46] is not None and outputs[46].signal_type == SignalType.EXIT_LONG
    assert outputs[48] is not None and outputs[48].signal_type == SignalType.EXIT_ALL

    wrapped.on_end()
    assert scripted.ended is True


def test_meta_filtered_strategy_passthrough_when_unfitted_and_wraps_batch_in_engine():
    df = _make_synthetic_ohlc(n=100, seed=33)
    batch_strat = _ScriptedBatchStrategy(entries={45: 1, 70: -1}, exit_longs={55})
    unfitted_model = MetaLabelModel(min_samples=50)
    assert unfitted_model.is_fitted is False

    wrapped = MetaFilteredStrategy(primary_strategy=batch_strat, model=unfitted_model, min_prob=0.95)
    engine = BacktestEngine(EngineConfig())
    result = engine.run(df, wrapped)

    # Unfitted model acts as pass-through -> no entries blocked, trades executed cleanly
    assert len(wrapped.last_filtered_events) == 0
    assert 45 in wrapped.last_prob_by_bar
    assert result.trades is not None
    assert len(result.trades) >= 1
