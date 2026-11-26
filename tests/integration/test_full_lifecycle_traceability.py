"""Integration tests cho I2 – End-to-End Lifecycle Traceability (Scenarios A–F xuyên A–H)."""
from __future__ import annotations

import pandas as pd
import pytest

from quant_backtester.analytics.report import build_analytics_result
from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    PositionMode,
    ReversePolicy,
    RiskConfig,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.data.data_feed import SingleAssetDataFeed
from quant_backtester.data.market_data import MarketData
from quant_backtester.data.validator import DataValidator
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.order import OrderStatus
from quant_backtester.models.signal import SignalType
from quant_backtester.strategies.mean_reversion import MeanReversionStrategy
from quant_backtester.tests.fixtures.scenario_builders import (
    ScriptedSignalStrategy,
    make_bars_from_rows,
    make_signal,
)
from quant_backtester.validation.config import MarketRegimeConfig, ValidationConfig
from quant_backtester.validation.integrity_report import run_integrity_suite
from quant_backtester.validation.models import ValidationStatus


def _cfg(**kwargs) -> EngineConfig:
    risk_kw = kwargs.pop("risk", None) or RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0)
    return EngineConfig(
        account=AccountConfig(initial_balance=kwargs.pop("initial_balance", 10_000.0), base_currency="USD"),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=kwargs.pop("spread_price", 0.20), price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=kwargs.pop("fee_rate_per_side", 0.0005), commission_per_lot=0.0),
        slippage=SlippageConfig(slippage_price=kwargs.pop("slippage_price", 0.05)),
        risk=risk_kw,
        **kwargs,
    )


def test_scenario_a_long_lifecycle_full_traceability():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2003.0, 1999.0, 2001.0),
            (2001.0, 2012.0, 2000.0, 2010.0),
            (2010.0, 2022.0, 2008.0, 2020.0),
            (2020.0, 2022.0, 2015.0, 2018.0),
        ]
    )
    # DataValidator + SingleAssetDataFeed trước khi chạy Engine
    assert DataValidator().validate(df).is_valid
    md = MarketData(data=df, symbol="XAUUSD", timeframe="M15", source="test")
    feed = SingleAssetDataFeed(md)
    assert len(feed._df) == 5

    strat = ScriptedSignalStrategy(
        {
            1: make_signal(df["time"].iloc[1], "XAUUSD", SignalType.LONG, quantity=0.01, stop_loss_price=1990.0),
            3: make_signal(df["time"].iloc[3], "XAUUSD", SignalType.EXIT_LONG),
        }
    )
    res = BacktestEngine(_cfg()).run(feed.market_data.data, strat)

    # Truy vết đầy đủ Signal -> Order -> Fill -> Trade -> Ledger -> Analytics
    assert len(res.signal_log) >= 2
    assert len(res.orders) == 2
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["direction"] == "LONG"
    assert tr["entry_order_id"] == res.orders.iloc[0]["order_id"]
    assert tr["exit_order_id"] == res.orders.iloc[1]["order_id"]
    assert tr["entry_price"] == pytest.approx(2001.0 + 0.10 + 0.05)  # Ask Open + Slippage
    assert tr["exit_price"] == pytest.approx(2020.0 - 0.10 - 0.05)   # Bid Open - Slippage
    assert len(res.trade_allocations) == 1
    assert res.trade_allocations.iloc[0]["trade_id"] == tr["trade_id"]
    assert res.accounting_reconciliation.is_valid


def test_scenario_b_short_lifecycle_bid_ask_and_pnl():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2001.0, 1990.0, 1992.0),
            (1992.0, 1993.0, 1980.0, 1982.0),
            (1980.0, 1983.0, 1978.0, 1981.0),
        ]
    )
    strat = ScriptedSignalStrategy(
        {
            0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.SHORT, quantity=0.02),
            2: make_signal(df["time"].iloc[2], "XAUUSD", SignalType.EXIT_SHORT),
        }
    )
    res = BacktestEngine(_cfg()).run(df, strat)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["direction"] == "SHORT"
    assert tr["entry_price"] == pytest.approx(2000.0 - 0.10 - 0.05)
    assert tr["exit_price"] == pytest.approx(1980.0 + 0.10 + 0.05)
    assert tr["net_pnl"] > 0.0
    assert res.accounting_reconciliation.is_valid


def test_scenario_c_risk_rejection_audit_and_no_fill():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2004.0, 1997.0, 2002.0),
            (2002.0, 2005.0, 1999.0, 2003.0),
        ]
    )
    rejections: list[str] = []

    class ProbeRejectStrategy(ScriptedSignalStrategy):
        def on_intent_rejected(self, intent, reason: str) -> None:
            rejections.append(reason)

    strat = ProbeRejectStrategy(
        {0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.05, stop_loss_price=1900.0)}
    )
    cfg = _cfg(
        risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0, max_risk_per_trade_pct=0.001)  # Cap $10 << $500 risk
    )
    res = BacktestEngine(cfg).run(df, strat)
    assert len(res.trades) == 0
    assert len(res.open_positions) == 0
    assert len(res.ledger) == 0
    assert (res.orders["status"] == OrderStatus.REJECTED.value).all()
    assert len(rejections) == 1
    assert not res.risk_events.empty


def test_scenario_d_scale_in_and_partial_close_allocation_traceability():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2005.0, 1999.0, 2004.0),
            (2010.0, 2014.0, 2008.0, 2012.0),
            (2020.0, 2025.0, 2018.0, 2024.0),
            (2024.0, 2028.0, 2022.0, 2026.0),
        ]
    )
    strat = ScriptedSignalStrategy(
        {
            0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.02, stop_loss_price=1990.0),
            1: make_signal(df["time"].iloc[1], "XAUUSD", SignalType.LONG, quantity=0.02, stop_loss_price=2000.0),
            2: make_signal(df["time"].iloc[2], "XAUUSD", SignalType.EXIT_LONG, quantity=0.03),
        }
    )
    cfg = _cfg(default_position_mode=PositionMode.NETTING_SCALE_IN, force_close_at_end=False)
    res = BacktestEngine(cfg).run(df, strat)
    assert len(res.trades) == 1
    assert len(res.trade_allocations) == 2  # FIFO: 0.02 lot từ lệnh 1 + 0.01 lot từ lệnh 2
    assert len(res.open_positions) == 1
    assert res.open_positions.iloc[0]["quantity"] == pytest.approx(0.01)
    assert res.accounting_reconciliation.is_valid


def test_scenario_e_two_order_reverse_lifecycle():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2006.0, 1999.0, 2005.0),
            (2010.0, 2012.0, 2008.0, 2009.0),
            (1995.0, 1998.0, 1993.0, 1996.0),
        ]
    )
    strat = ScriptedSignalStrategy(
        {
            0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.01),
            1: make_signal(df["time"].iloc[1], "XAUUSD", SignalType.SHORT, quantity=0.02),
        }
    )
    cfg = _cfg(reverse_policy=ReversePolicy.TWO_ORDER_REVERSE, force_close_at_end=False)
    res = BacktestEngine(cfg).run(df, strat)
    assert len(res.orders) == 3  # ENTRY_LONG, EXIT_LONG, ENTRY_SHORT
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["direction"] == "LONG"
    assert len(res.open_positions) == 1
    assert res.open_positions.iloc[0]["side"] == "SHORT"
    assert res.open_positions.iloc[0]["quantity"] == pytest.approx(0.02)


def test_scenario_f_analytics_and_gate04_validation_no_side_effects():
    import numpy as np

    t = np.arange(120, dtype=float)
    closes = 2000.0 + 25.0 * np.sin(t * 0.45)
    opens = np.r_[closes[0], closes[:-1]]
    df = pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=120, freq="1D", tz="UTC"),
            "open": opens,
            "high": np.maximum(opens, closes) + 2.5,
            "low": np.minimum(opens, closes) - 2.5,
            "close": closes,
            "volume": [100.0] * 120,
        }
    )
    cfg = _cfg(bars_per_year=252, spread_price=0.0, fee_rate_per_side=0.0, slippage_price=0.0)
    strat = MeanReversionStrategy(window=10, std_multiplier=1.1)
    res = BacktestEngine(cfg).run(df, strat)
    eq_snapshot = res.equity.copy(deep=True)

    analytics = build_analytics_result(res, cfg)
    assert analytics.reconciliation.is_valid

    vcfg = ValidationConfig(sample_step=40, max_lookahead_samples=3, walk_forward_folds=3, min_train_trades=0)
    integrity = run_integrity_suite(
        df,
        strat,
        cfg,
        vcfg,
        baseline_result=res,
        param_grid={"window": [8, 10], "std_multiplier": [1.0, 1.2]},
        stress_multipliers=(0.0, 1.0),
        regime_config=MarketRegimeConfig(trend_window=15, vol_window=15),
    )
    assert integrity.statuses["H1_LOOKAHEAD"] == ValidationStatus.PASS
    assert integrity.statuses["H2_WARMUP"] == ValidationStatus.PASS
    assert integrity.statuses["H5_REPRODUCIBILITY"] == ValidationStatus.PASS
    assert integrity.gate_04_passed
    pd.testing.assert_frame_equal(res.equity, eq_snapshot)
