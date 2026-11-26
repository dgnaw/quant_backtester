"""Integration tests cho I4 – Edge-Case & Boundary Matrix (Nhóm A, B, C, D & Bổ sung)."""
from __future__ import annotations

import pandas as pd
import pytest

from quant_backtester.analytics.annualization import infer_bars_per_year_from_timestamps
from quant_backtester.config import (
    AccountConfig,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    IntrabarConflictPolicy,
    PositionMode,
    RiskConfig,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.data.market_data import MarketData
from quant_backtester.data.trading_calendar import GapType, MissingCandleDetector, TradingCalendar
from quant_backtester.data.validator import DataQualityPolicy, DataValidator
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.order import OrderStatus
from quant_backtester.models.signal import SignalType
from quant_backtester.tests.fixtures.scenario_builders import (
    ScriptedSignalStrategy,
    make_bars_from_rows,
    make_signal,
)


def _cfg(
    *,
    initial_balance: float = 10_000.0,
    spread_price: float = 0.0,
    slippage_price: float = 0.0,
    fee_rate: float = 0.0,
    conflict_policy: IntrabarConflictPolicy = IntrabarConflictPolicy.WORST_CASE_SL_FIRST,
    force_close_at_end: bool = True,
    enable_margin_check: bool = False,
    leverage: float = 100.0,
    default_position_mode: PositionMode = PositionMode.NETTING_SINGLE,
) -> EngineConfig:
    return EngineConfig(
        account=AccountConfig(initial_balance=initial_balance, base_currency="USD", leverage=leverage),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=spread_price, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=fee_rate, commission_per_lot=0.0),
        slippage=SlippageConfig(slippage_price=slippage_price),
        risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0, enable_margin_check=enable_margin_check),
        intrabar_conflict_policy=conflict_policy,
        force_close_at_end=force_close_at_end,
        default_position_mode=default_position_mode,
    )


# ==============================================================================
# NHÓM A – GAP QUA STOP LOSS VÀ TAKE PROFIT (4 KỊCH BẢN)
# ==============================================================================


@pytest.mark.parametrize(
    ("side", "sl", "tp", "bar2", "expected_reason", "expected_exit_price"),
    [
        # Long Gap-Down qua SL=1980 -> Bid Open=1950 - slip(0.1) = 1949.9
        (SignalType.LONG, 1980.0, 2040.0, (1950.0, 1960.0, 1945.0, 1955.0), "STOP_GAP", 1949.9),
        # Long Gap-Up qua TP=2030 -> Bid Open=2060 (TP gap không cộng slippage)
        (SignalType.LONG, 1980.0, 2030.0, (2060.0, 2065.0, 2055.0, 2062.0), "TAKE_PROFIT_GAP", 2060.0),
        # Short Gap-Up qua SL=2020 -> Ask Open=2050 + slip(0.1) = 2050.1
        (SignalType.SHORT, 2020.0, 1960.0, (2050.0, 2055.0, 2045.0, 2048.0), "STOP_GAP", 2050.1),
        # Short Gap-Down qua TP=1970 -> Ask Open=1940 (TP gap không cộng slippage)
        (SignalType.SHORT, 2020.0, 1970.0, (1940.0, 1945.0, 1935.0, 1942.0), "TAKE_PROFIT_GAP", 1940.0),
    ],
)
def test_ec_a_gap_across_sl_and_tp_long_and_short(side, sl, tp, bar2, expected_reason, expected_exit_price):
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2005.0, 1995.0, 2000.0),
            bar2,
            (bar2[3], bar2[3] + 2.0, bar2[3] - 2.0, bar2[3]),
        ]
    )
    strat = ScriptedSignalStrategy(
        {0: make_signal(df["time"].iloc[0], "XAUUSD", side, quantity=0.01, stop_loss_price=sl, take_profit_price=tp)}
    )
    res = BacktestEngine(_cfg(slippage_price=0.1)).run(df, strat)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["exit_price"] == pytest.approx(expected_exit_price)
    assert expected_reason in str(tr["reason"])


# ==============================================================================
# NHÓM B – DUAL SL/TP HIT & SAME-BAR ENTRY + PROTECTIVE EXIT
# ==============================================================================


@pytest.mark.parametrize(
    ("side", "sl", "tp", "policy", "expected_exit_price", "expected_reason_prefix"),
    [
        (SignalType.LONG, 1990.0, 2015.0, IntrabarConflictPolicy.WORST_CASE_SL_FIRST, 1990.0, "STOP_LOSS"),
        (SignalType.LONG, 1990.0, 2015.0, IntrabarConflictPolicy.BEST_CASE_TP_FIRST, 2015.0, "TAKE_PROFIT"),
        (SignalType.SHORT, 2010.0, 1985.0, IntrabarConflictPolicy.WORST_CASE_SL_FIRST, 2010.0, "STOP_LOSS"),
        (SignalType.SHORT, 2010.0, 1985.0, IntrabarConflictPolicy.BEST_CASE_TP_FIRST, 1985.0, "TAKE_PROFIT"),
    ],
)
def test_ec_b_dual_sl_tp_hit_same_candle_policies(side, sl, tp, policy, expected_exit_price, expected_reason_prefix):
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2002.0, 1998.0, 2000.0),  # Entry tại Bar 1 Open = 2000 (không chạm SL/TP ở Bar 1)
            (2000.0, 2025.0, 1980.0, 2005.0),  # Bar 2 quét qua cả SL và TP
        ]
    )
    strat = ScriptedSignalStrategy(
        {0: make_signal(df["time"].iloc[0], "XAUUSD", side, quantity=0.01, stop_loss_price=sl, take_profit_price=tp)}
    )
    res = BacktestEngine(_cfg(conflict_policy=policy)).run(df, strat)
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_price"] == pytest.approx(expected_exit_price)
    assert str(res.trades.iloc[0]["reason"]).startswith(expected_reason_prefix)


def test_ec_b4_same_bar_entry_open_and_protective_exit_in_range():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2025.0, 1985.0, 2005.0),  # Bar 1 mở lệnh tại Open=2000 rồi ngay trong Range chạm SL=1990
            (2005.0, 2008.0, 2002.0, 2006.0),
        ]
    )
    strat = ScriptedSignalStrategy(
        {0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.01, stop_loss_price=1990.0, take_profit_price=2020.0)}
    )
    res = BacktestEngine(_cfg(conflict_policy=IntrabarConflictPolicy.WORST_CASE_SL_FIRST)).run(df, strat)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["entry_bar_index"] == 1
    assert tr["exit_bar_index"] == 1
    assert tr["exit_price"] == pytest.approx(1990.0)


# ==============================================================================
# NHÓM C – MISSING DATA, WEEKEND GAP, DEGENERATE MARKET
# ==============================================================================


def test_ec_c1_c2_missing_candle_weekend_gap_and_invalid_ohlc():
    # Thứ Sáu -> Thứ Hai (nghỉ cuối tuần không phải lỗi), nhưng thiếu 2 nến giữa phiên Thứ Hai
    t_fri = pd.Timestamp("2026-01-02 22:00:00", tz="UTC")
    t_mon0 = pd.Timestamp("2026-01-05 00:00:00", tz="UTC")
    t_mon1 = pd.Timestamp("2026-01-05 01:00:00", tz="UTC")
    t_mon2 = pd.Timestamp("2026-01-05 02:00:00", tz="UTC")
    t_mon3 = pd.Timestamp("2026-01-05 03:00:00", tz="UTC")
    t_mon6 = pd.Timestamp("2026-01-05 06:00:00", tz="UTC")  # Thiếu 04:00, 05:00 trong phiên
    times_gap = [t_fri, t_mon0, t_mon1, t_mon2, t_mon3, t_mon6]
    df_gap = pd.DataFrame(
        {
            "time": times_gap,
            "open": [2000.0 + i for i in range(len(times_gap))],
            "high": [2006.0 + i for i in range(len(times_gap))],
            "low": [1995.0 + i for i in range(len(times_gap))],
            "close": [2001.0 + i for i in range(len(times_gap))],
            "volume": [100.0] * len(times_gap),
        }
    )
    validator = DataValidator(DataQualityPolicy())
    rep = validator.validate(df_gap)
    assert rep.is_valid

    gaps = MissingCandleDetector(TradingCalendar()).detect_gaps(df_gap, timeframe="H1")
    assert any(g.gap_type == GapType.WEEKEND_GAP for g in gaps)
    missing_gaps = [g for g in gaps if g.gap_type == GapType.MISSING_CANDLE]
    assert len(missing_gaps) == 1 and missing_gaps[0].missing_count == 2

    # infer_bars_per_year từ median delta (1H -> 24 * 252) bất chấp weekend gap
    inferred = infer_bars_per_year_from_timestamps(df_gap["time"], trading_calendar=TradingCalendar())
    assert inferred == 24 * 252

    # Dữ liệu trùng timestamp / OHLC lỗi phải bị từ chối
    bad_df = df_gap.copy()
    bad_df.loc[1, "high"] = 1900.0  # High < Low
    assert not validator.validate(bad_df).is_valid
    with pytest.raises(ValueError):
        MarketData(data=pd.DataFrame(), symbol="XAUUSD", timeframe="H1", source="test")


def test_ec_c3_c4_flat_price_zero_trades_and_insufficient_warmup():
    df_flat = make_bars_from_rows([(2000.0, 2000.0, 2000.0, 2000.0)] * 10)
    res_flat = BacktestEngine(_cfg()).run(df_flat, ScriptedSignalStrategy({}))
    assert res_flat.metrics["total_trades"] == 0
    assert res_flat.metrics["max_drawdown_pct"] == pytest.approx(0.0)
    assert res_flat.metrics["sharpe_annual"] == pytest.approx(0.0)
    assert res_flat.metrics["volatility_annual"] == pytest.approx(0.0)

    # Dữ liệu ngắn hơn warmup -> ValueError
    with pytest.raises(ValueError, match="warmup_period"):
        BacktestEngine(_cfg()).run(df_flat.iloc[:5], ScriptedSignalStrategy({}, warmup=10))


# ==============================================================================
# NHÓM D – END-OF-TEST POLICY, PENDING ORDERS & MARGIN REJECTION
# ==============================================================================


def test_ec_d1_force_close_expires_pending_orders_and_liquidates_open_position():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2005.0, 1999.0, 2004.0),  # Khớp LONG tại Open=2000
            (2004.0, 2008.0, 2003.0, 2006.0),
            (2006.0, 2010.0, 2005.0, 2009.0),  # Cuối kỳ Close=2009
        ]
    )
    strat = ScriptedSignalStrategy(
        {
            0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.01),
            1: make_signal(df["time"].iloc[1], "XAUUSD", SignalType.LONG, quantity=0.01, order_type="LIMIT", limit_price=1500.0),
        }
    )
    res = BacktestEngine(_cfg(force_close_at_end=True, fee_rate=0.001, default_position_mode=PositionMode.NETTING_SCALE_IN)).run(df, strat)
    assert len(res.open_positions) == 0
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_price"] == pytest.approx(2009.0)
    expired = res.orders[res.orders["status"] == OrderStatus.EXPIRED.value]
    assert len(expired) >= 1


def test_ec_d2_keep_open_preserves_remaining_fee_and_risk_and_reconciles():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2006.0, 1998.0, 2005.0),
            (2005.0, 2012.0, 2004.0, 2010.0),
        ]
    )
    strat = ScriptedSignalStrategy(
        {0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.02, stop_loss_price=1990.0)}
    )
    res = BacktestEngine(_cfg(force_close_at_end=False, fee_rate=0.001)).run(df, strat)
    assert len(res.trades) == 0
    assert len(res.open_positions) == 1
    op = res.open_positions.iloc[0]
    assert op["remaining_entry_fee"] > 0.0
    assert op["remaining_risk_amount"] > 0.0
    assert op["unrealized_pnl"] == pytest.approx((2010.0 - 2000.0) * 2.0)
    assert res.accounting_reconciliation.is_valid


def test_ec_d3_d4_insufficient_margin_and_ioc_gtc_order_expiration():
    df = make_bars_from_rows(
        [
            (2000.0, 2002.0, 1998.0, 2000.0),
            (2000.0, 2003.0, 1999.0, 2001.0),
            (2001.0, 2004.0, 1999.0, 2002.0),
            (2002.0, 2005.0, 2000.0, 2003.0),
        ]
    )
    # Vốn nhỏ 100$, đòn bẩy 1:1 -> mua 0.01 lot (notional = 2000$) phải bị REJECT vì thiếu Margin
    strat_margin = ScriptedSignalStrategy(
        {0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.01)}
    )
    res_rej = BacktestEngine(_cfg(initial_balance=100.0, leverage=1.0, enable_margin_check=True)).run(df, strat_margin)
    assert len(res_rej.trades) == 0
    assert (res_rej.orders["status"] == OrderStatus.REJECTED.value).any()

    # IOC không khớp và GTC hết hạn sau 1 nến
    strat_tif = ScriptedSignalStrategy(
        {
            0: make_signal(df["time"].iloc[0], "XAUUSD", SignalType.LONG, quantity=0.01, order_type="LIMIT", limit_price=1800.0, time_in_force="IOC"),
            1: make_signal(df["time"].iloc[1], "XAUUSD", SignalType.LONG, quantity=0.01, order_type="LIMIT", limit_price=1800.0, expire_after_bars=1),
        }
    )
    res_tif = BacktestEngine(_cfg()).run(df, strat_tif)
    statuses = res_tif.orders["status"].tolist()
    assert OrderStatus.CANCELLED.value in statuses
    assert OrderStatus.EXPIRED.value in statuses
