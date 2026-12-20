from __future__ import annotations

import math
import pandas as pd
import pytest

from quant_backtester.config import BacktestConfig, EngineConfig, RiskConfig
from quant_backtester.engine import BacktestEngine
from quant_backtester.execution.immediate import ImmediateExecutionModel
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.strategies.base import Strategy, StrategyMode


class _OneShotSignalStrategy(Strategy):
    """Emits a single BUY or SELL signal on a specific bar index."""

    mode = StrategyMode.VECTORIZED

    def __init__(self, signal_bar: int, direction: int = 1):
        super().__init__(name="OneShotSignal")
        self.signal_bar = signal_bar
        self.direction = direction

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["entry_signal"] = 0
        out["exit_long_signal"] = False
        out["exit_short_signal"] = False
        if 0 <= self.signal_bar < len(out):
            out.loc[out.index[self.signal_bar], "entry_signal"] = self.direction
        return out


class _RecordingRiskManagerWrapper:
    """Thin spy around engine.risk_manager to capture exact finalized SL/TP prices."""

    def __init__(self, inner):
        self._inner = inner
        self.recorded_sl_tp: list[tuple[float, float | None, float | None]] = []

    def finalize_entry_sl_tp(self, order, proposed_fill_price, context=None):
        ok, reason, sl_p, tp_p = self._inner.finalize_entry_sl_tp(
            order, proposed_fill_price, context=context
        )
        if ok:
            self.recorded_sl_tp.append((float(proposed_fill_price), sl_p, tp_p))
        return ok, reason, sl_p, tp_p

    def __getattr__(self, item):
        return getattr(self._inner, item)


def _make_ohlc(
    n_bars: int,
    base_price: float = 2000.0,
    half_range: float = 2.0,
    start: str = "2025-01-01 00:00:00",
    freq: str = "15min",
) -> pd.DataFrame:
    times = pd.date_range(start=start, periods=n_bars, freq=freq)
    return pd.DataFrame(
        {
            "time": times,
            "open": [base_price] * n_bars,
            "high": [base_price + half_range] * n_bars,
            "low": [base_price - half_range] * n_bars,
            "close": [base_price] * n_bars,
        }
    )


# ---------------------------------------------------------------------------
# 1. Config & Validation Tests
# ---------------------------------------------------------------------------


def test_risk_config_triple_barrier_defaults_and_passthrough():
    cfg = EngineConfig()
    assert cfg.risk.use_atr_sl_tp is False
    assert cfg.risk.atr_period == 14
    assert cfg.risk.atr_sl_multiplier == 1.5
    assert cfg.risk.atr_tp_multiplier == 3.0
    assert cfg.risk.min_sl_pct == 0.002
    assert cfg.risk.max_sl_pct == 0.015
    assert cfg.risk.max_holding_bars is None

    # EngineConfig passthrough properties
    assert cfg.use_atr_sl_tp is False
    assert cfg.atr_period == 14
    assert cfg.atr_sl_multiplier == 1.5
    assert cfg.atr_tp_multiplier == 3.0
    assert cfg.min_sl_pct == 0.002
    assert cfg.max_sl_pct == 0.015
    assert cfg.max_holding_bars is None

    # BacktestConfig kwargs forwarding
    bt_cfg = BacktestConfig(
        use_atr_sl_tp=True,
        atr_period=10,
        atr_sl_multiplier=2.0,
        atr_tp_multiplier=4.0,
        min_sl_pct=0.003,
        max_sl_pct=0.02,
        max_holding_bars=12,
    )
    assert bt_cfg.use_atr_sl_tp is True
    assert bt_cfg.atr_period == 10
    assert bt_cfg.atr_sl_multiplier == 2.0
    assert bt_cfg.atr_tp_multiplier == 4.0
    assert bt_cfg.min_sl_pct == 0.003
    assert bt_cfg.max_sl_pct == 0.02
    assert bt_cfg.max_holding_bars == 12


@pytest.mark.parametrize(
    "kwargs",
    [
        {"atr_period": 1},
        {"atr_period": 0},
        {"atr_period": True},
        {"atr_sl_multiplier": 0.0},
        {"atr_sl_multiplier": -1.0},
        {"atr_sl_multiplier": float("nan")},
        {"atr_tp_multiplier": 0.0},
        {"atr_tp_multiplier": -2.0},
        {"min_sl_pct": 0.0},
        {"max_sl_pct": -0.01},
        {"min_sl_pct": 0.02, "max_sl_pct": 0.01},
        {"max_holding_bars": 0},
        {"max_holding_bars": -5},
        {"max_holding_bars": True},
    ],
)
def test_risk_config_triple_barrier_validation_errors(kwargs):
    with pytest.raises(ValueError):
        RiskConfig(**kwargs)


# ---------------------------------------------------------------------------
# 2. 100% Backward Compatibility (Disabled Mode)
# ---------------------------------------------------------------------------


def test_disabled_mode_is_100_pct_identical():
    df = _make_ohlc(40, base_price=2000.0, half_range=5.0)
    # Trigger TP on bar 25
    df.loc[25, "high"] = 2050.0

    strat = _OneShotSignalStrategy(signal_bar=19, direction=1)
    cfg_default = EngineConfig(risk=RiskConfig(stop_loss_pct=0.01, take_profit_pct=0.02))
    cfg_explicit_off = EngineConfig(
        risk=RiskConfig(
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            use_atr_sl_tp=False,
            max_holding_bars=None,
        )
    )

    res1 = BacktestEngine(cfg_default).run(df, strat)
    res2 = BacktestEngine(cfg_explicit_off).run(df, strat)

    pd.testing.assert_frame_equal(res1.trades, res2.trades)
    pd.testing.assert_frame_equal(res1.equity, res2.equity)
    assert res1.final_balance == res2.final_balance
    assert len(res1.trades) == 1
    assert res1.trades.iloc[0]["reason"] == "TAKE_PROFIT"


# ---------------------------------------------------------------------------
# 3. Dynamic ATR SL/TP: High-Vol vs Low-Vol, Bounds, Long/Short, Fallback
# ---------------------------------------------------------------------------


def test_dynamic_atr_widens_in_high_vol_vs_low_vol():
    # Low volatility: constant TR = 6.0 -> ATR = 6.0
    # At price 2000, raw_sl_pct = (6.0 * 1.5) / 2000 = 0.0045 (within [0.002, 0.015])
    df_low = _make_ohlc(30, base_price=2000.0, half_range=3.0)
    # High volatility: constant TR = 16.0 -> ATR = 16.0
    # At price 2000, raw_sl_pct = (16.0 * 1.5) / 2000 = 0.012 (within [0.002, 0.015])
    df_high = _make_ohlc(30, base_price=2000.0, half_range=8.0)

    cfg = EngineConfig(
        risk=RiskConfig(
            use_atr_sl_tp=True,
            atr_period=10,
            atr_sl_multiplier=1.5,
            atr_tp_multiplier=3.0,
            min_sl_pct=0.002,
            max_sl_pct=0.015,
        )
    )
    strat = _OneShotSignalStrategy(signal_bar=15, direction=1)

    eng_low = BacktestEngine(cfg)
    spy_low = _RecordingRiskManagerWrapper(eng_low.risk_manager)
    eng_low.risk_manager = spy_low
    eng_low.run(df_low, strat)

    eng_high = BacktestEngine(cfg)
    spy_high = _RecordingRiskManagerWrapper(eng_high.risk_manager)
    eng_high.risk_manager = spy_high
    eng_high.run(df_high, strat)

    assert len(spy_low.recorded_sl_tp) == 1
    assert len(spy_high.recorded_sl_tp) == 1

    entry_low, sl_low, tp_low = spy_low.recorded_sl_tp[0]
    entry_high, sl_high, tp_high = spy_high.recorded_sl_tp[0]

    assert entry_low == pytest.approx(2000.0)
    assert entry_high == pytest.approx(2000.0)

    expected_sl_pct_low = (6.0 * 1.5) / 2000.0  # 0.0045
    expected_tp_pct_low = expected_sl_pct_low * 2.0  # 0.0090
    assert sl_low == pytest.approx(2000.0 * (1.0 - expected_sl_pct_low))
    assert tp_low == pytest.approx(2000.0 * (1.0 + expected_tp_pct_low))

    expected_sl_pct_high = (16.0 * 1.5) / 2000.0  # 0.012
    expected_tp_pct_high = expected_sl_pct_high * 2.0  # 0.024
    assert sl_high == pytest.approx(2000.0 * (1.0 - expected_sl_pct_high))
    assert tp_high == pytest.approx(2000.0 * (1.0 + expected_tp_pct_high))

    # High-vol SL and TP distances are strictly wider than low-vol
    assert (entry_high - sl_high) > (entry_low - sl_low)
    assert (tp_high - entry_high) > (tp_low - entry_low)


def test_dynamic_atr_respects_min_and_max_sl_pct_bounds_long_and_short():
    # Dead session: TR = 0.2 -> raw_sl_pct = (0.2 * 1.5) / 2000 = 0.00015 < min_sl_pct (0.002)
    df_dead = _make_ohlc(25, base_price=2000.0, half_range=0.1)
    # Extreme spike session: TR = 100.0 -> raw_sl_pct = (100.0 * 1.5) / 2000 = 0.075 > max_sl_pct (0.015)
    df_spike = _make_ohlc(25, base_price=2000.0, half_range=50.0)

    cfg = EngineConfig(
        risk=RiskConfig(
            use_atr_sl_tp=True,
            atr_period=5,
            atr_sl_multiplier=1.5,
            atr_tp_multiplier=3.0,  # R:R = 2.0
            min_sl_pct=0.002,
            max_sl_pct=0.015,
        )
    )

    # Dead session -> LONG clamped to min_sl_pct
    eng_dead = BacktestEngine(cfg)
    spy_dead = _RecordingRiskManagerWrapper(eng_dead.risk_manager)
    eng_dead.risk_manager = spy_dead
    eng_dead.run(df_dead, _OneShotSignalStrategy(signal_bar=10, direction=1))

    entry_d, sl_d, tp_d = spy_dead.recorded_sl_tp[0]
    assert sl_d == pytest.approx(entry_d * (1.0 - 0.002))
    assert tp_d == pytest.approx(entry_d * (1.0 + 0.004))

    # Spike session -> SHORT clamped to max_sl_pct
    eng_spike = BacktestEngine(cfg)
    spy_spike = _RecordingRiskManagerWrapper(eng_spike.risk_manager)
    eng_spike.risk_manager = spy_spike
    eng_spike.run(df_spike, _OneShotSignalStrategy(signal_bar=10, direction=-1))

    entry_s, sl_s, tp_s = spy_spike.recorded_sl_tp[0]
    assert sl_s == pytest.approx(entry_s * (1.0 + 0.015))
    assert tp_s == pytest.approx(entry_s * (1.0 - 0.030))


def test_dynamic_atr_fallback_when_atr_is_nan():
    # Signal at bar 2 -> fills at bar 3 open -> uses atr[2], which is NaN when atr_period=14
    df = _make_ohlc(20, base_price=2000.0, half_range=5.0)
    cfg = EngineConfig(
        risk=RiskConfig(
            stop_loss_pct=0.01,
            take_profit_pct=0.025,
            use_atr_sl_tp=True,
            atr_period=14,
            atr_sl_multiplier=1.5,
            atr_tp_multiplier=3.0,
        )
    )
    eng = BacktestEngine(cfg)
    spy = _RecordingRiskManagerWrapper(eng.risk_manager)
    eng.risk_manager = spy
    eng.run(df, _OneShotSignalStrategy(signal_bar=2, direction=1))

    assert len(spy.recorded_sl_tp) == 1
    entry_p, sl_p, tp_p = spy.recorded_sl_tp[0]
    assert sl_p == pytest.approx(entry_p * (1.0 - 0.01))
    assert tp_p == pytest.approx(entry_p * (1.0 + 0.025))


# ---------------------------------------------------------------------------
# 4. Time Barrier (max_holding_bars) Tests
# ---------------------------------------------------------------------------


def test_time_barrier_closes_stalled_position_with_exact_reason():
    # Flat market: SL/TP will never trigger
    df = _make_ohlc(30, base_price=2000.0, half_range=0.5)
    # Signal at bar 4 -> fills at bar 5 open -> with max_holding_bars=6, closes at bar 11 close
    df.loc[11, "high"] = 2002.0
    df.loc[11, "close"] = 2001.25

    cfg = EngineConfig(
        risk=RiskConfig(
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
            max_holding_bars=6,
        )
    )
    res = BacktestEngine(cfg).run(df, _OneShotSignalStrategy(signal_bar=4, direction=1))

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["reason"] == "TIME_BARRIER"
    assert int(tr["entry_bar_index"]) == 5
    assert int(tr["exit_bar_index"]) == 11
    assert int(tr["holding_bars"]) == 6
    assert float(tr["exit_price"]) == pytest.approx(2001.25)


def test_intrabar_sl_tp_takes_precedence_over_time_barrier():
    df = _make_ohlc(30, base_price=2000.0, half_range=0.5)
    # Signal at bar 4 -> fills at bar 5 open @ 2000 -> SL = 1980 (1%), TP = 2040 (2%)
    # On bar 11 (exact bar where max_holding_bars=6 would trigger), low hits SL = 1975
    df.loc[11, "low"] = 1975.0

    cfg = EngineConfig(
        risk=RiskConfig(
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_holding_bars=6,
        )
    )
    res = BacktestEngine(cfg).run(df, _OneShotSignalStrategy(signal_bar=4, direction=1))

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["reason"] == "STOP_LOSS"
    assert int(tr["exit_bar_index"]) == 11


def test_time_barrier_works_on_custom_execution_model():
    df = _make_ohlc(25, base_price=2000.0, half_range=0.5)
    df.loc[10, "close"] = 1998.5

    cfg = EngineConfig(
        risk=RiskConfig(
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
            max_holding_bars=5,
        )
    )
    res = BacktestEngine(cfg, execution_model=ImmediateExecutionModel()).run(
        df, _OneShotSignalStrategy(signal_bar=4, direction=-1)
    )

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["reason"] == "TIME_BARRIER"
    assert int(tr["entry_bar_index"]) == 5
    assert int(tr["exit_bar_index"]) == 10
    assert int(tr["holding_bars"]) == 5


# ---------------------------------------------------------------------------
# 5. Zero Look-Ahead Test
# ---------------------------------------------------------------------------


def test_dynamic_atr_zero_lookahead():
    # Entry signal at bar 14 -> fills at bar 15 open using strictly causal atr[14]
    df_orig = _make_ohlc(35, base_price=2000.0, half_range=4.0)
    df_mutated = df_orig.copy()

    # Mutate bar 15's high/low/close (keeping open=2000.0 intact and within non-triggering bounds)
    df_mutated.loc[15, "high"] = 2009.0
    df_mutated.loc[15, "low"] = 1995.0
    df_mutated.loc[15, "close"] = 2005.0

    # Massively mutate all future bars > 15
    df_mutated.loc[16:, "high"] = 2500.0
    df_mutated.loc[16:, "low"] = 1500.0
    df_mutated.loc[16:, "close"] = 2200.0

    cfg = EngineConfig(
        risk=RiskConfig(
            use_atr_sl_tp=True,
            atr_period=10,
            atr_sl_multiplier=1.5,
            atr_tp_multiplier=3.0,
            min_sl_pct=0.002,
            max_sl_pct=0.015,
        )
    )
    strat = _OneShotSignalStrategy(signal_bar=14, direction=1)

    eng1 = BacktestEngine(cfg)
    spy1 = _RecordingRiskManagerWrapper(eng1.risk_manager)
    eng1.risk_manager = spy1
    eng1.run(df_orig, strat)

    eng2 = BacktestEngine(cfg)
    spy2 = _RecordingRiskManagerWrapper(eng2.risk_manager)
    eng2.risk_manager = spy2
    eng2.run(df_mutated, strat)

    assert len(spy1.recorded_sl_tp) == 1
    assert len(spy2.recorded_sl_tp) == 1

    entry1, sl1, tp1 = spy1.recorded_sl_tp[0]
    entry2, sl2, tp2 = spy2.recorded_sl_tp[0]

    assert entry1 == entry2
    assert sl1 == sl2
    assert tp1 == tp2
    assert math.isfinite(sl1) and math.isfinite(tp1)
