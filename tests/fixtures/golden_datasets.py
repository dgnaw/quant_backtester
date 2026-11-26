"""Dữ liệu OHLCV nhỏ (4-6 nến), cấu hình và Strategy kịch bản cho 6 Golden Cases (I3)."""
from __future__ import annotations

from typing import Any, ClassVar
import pandas as pd

from quant_backtester.config import (
    AccountConfig,
    CommissionMode,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    PositionMode,
    ReversePolicy,
    RiskConfig,
    SizingBasis,
    SizingMode,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.strategies.base import Strategy, StrategyMode


class GoldenScriptedStrategy(Strategy):
    """Strategy phát tín hiệu chính xác tại các bar_index định sẵn cho Golden Test."""

    name = "golden_scripted_strategy"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN

    def __init__(self, signals_by_bar: dict[int, Signal]):
        super().__init__()
        self.signals_by_bar = dict(signals_by_bar)

    def on_bar(self, bar: pd.Series, context) -> Signal | None:
        return self.signals_by_bar.get(context.bar_index)


def _sig(
    time: pd.Timestamp,
    symbol: str,
    signal_type: SignalType,
    *,
    quantity: float | None = None,
    stop_loss_price: float | None = None,
    take_profit_price: float | None = None,
) -> Signal:
    directives: dict[str, Any] = {}
    if quantity is not None:
        directives["quantity"] = quantity
    if stop_loss_price is not None:
        directives["stop_loss_price"] = stop_loss_price
    if take_profit_price is not None:
        directives["take_profit_price"] = take_profit_price
    meta = {"directives": directives} if directives else None
    return Signal(time=time, symbol=symbol, signal_type=signal_type, metadata=meta)


# ---------------------------------------------------------------------------
# Golden Case 1: Long Trade với Spread, Slippage và Percentage Fee (5 nến)
# ---------------------------------------------------------------------------
def golden_case_1_inputs() -> tuple[pd.DataFrame, EngineConfig, Strategy]:
    times = pd.date_range("2026-01-01 00:00:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":  [2000.0, 2000.0, 2010.0, 2020.0, 2015.0],
            "high":  [2002.0, 2012.0, 2022.0, 2021.0, 2018.0],
            "low":   [1998.0, 1999.0, 2008.0, 2014.0, 2012.0],
            "close": [2000.0, 2010.0, 2020.0, 2015.0, 2016.0],
            "volume": [100.0] * 5,
        }
    )
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=1000.0, base_currency="USD"),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=0.20, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.001, commission_per_lot=0.0),
        slippage=SlippageConfig(slippage_price=0.05),
        risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0),
        force_close_at_end=True,
    )
    strat = GoldenScriptedStrategy(
        {
            0: _sig(times[0], "XAUUSD", SignalType.LONG, quantity=0.01),
            2: _sig(times[2], "XAUUSD", SignalType.EXIT_LONG),
        }
    )
    return df, cfg, strat


# ---------------------------------------------------------------------------
# Golden Case 2: Short Trade với Fixed Round-Turn Commission, TP & R-Multiple
# ---------------------------------------------------------------------------
def golden_case_2_inputs() -> tuple[pd.DataFrame, EngineConfig, Strategy]:
    times = pd.date_range("2026-01-02 00:00:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":  [2000.0, 2000.0, 1990.0, 1985.0, 1986.0],
            "high":  [2002.0, 2001.0, 1992.0, 1988.0, 1989.0],
            "low":   [1998.0, 1988.0, 1978.0, 1982.0, 1984.0],  # Bar 2 bid_low=1977.9, ask_low=1978.1 <= TP(1980.1)
            "close": [2000.0, 1990.0, 1982.0, 1986.0, 1987.0],
            "volume": [100.0] * 5,
        }
    )
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=1000.0, base_currency="USD"),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.02, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=0.20, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0, commission_per_lot=10.0, commission_mode=CommissionMode.ROUND_TURN),
        slippage=SlippageConfig(slippage_price=0.0),
        risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0),
        force_close_at_end=True,
    )
    strat = GoldenScriptedStrategy(
        {
            0: _sig(
                times[0],
                "XAUUSD",
                SignalType.SHORT,
                quantity=0.02,
                stop_loss_price=2010.10,
                take_profit_price=1980.10,
            ),
        }
    )
    return df, cfg, strat


# ---------------------------------------------------------------------------
# Golden Case 3: Scale-in + Partial Close + KEEP_OPEN (6 nến)
# ---------------------------------------------------------------------------
def golden_case_3_inputs() -> tuple[pd.DataFrame, EngineConfig, Strategy]:
    times = pd.date_range("2026-01-03 00:00:00", periods=6, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":  [2000.0, 2000.0, 2010.0, 2025.0, 2030.0, 2032.0],
            "high":  [2002.0, 2012.0, 2026.0, 2031.0, 2034.0, 2036.0],
            "low":   [1998.0, 1999.0, 2008.0, 2022.0, 2028.0, 2030.0],
            "close": [2000.0, 2010.0, 2025.0, 2030.0, 2032.0, 2035.0],
            "volume": [100.0] * 6,
        }
    )
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=10_000.0, base_currency="USD"),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=0.0, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0, commission_per_lot=140.0, commission_mode=CommissionMode.ROUND_TURN),
        slippage=SlippageConfig(slippage_price=0.0),
        risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0),
        default_position_mode=PositionMode.NETTING_SCALE_IN,
        force_close_at_end=False,
    )
    strat = GoldenScriptedStrategy(
        {
            0: _sig(times[0], "XAUUSD", SignalType.LONG, quantity=0.02, stop_loss_price=1990.0),
            1: _sig(times[1], "XAUUSD", SignalType.LONG, quantity=0.02, stop_loss_price=2000.0),
            2: _sig(times[2], "XAUUSD", SignalType.EXIT_LONG, quantity=0.03),
        }
    )
    return df, cfg, strat


# ---------------------------------------------------------------------------
# Golden Case 4: Reverse Long -> Short (TWO_ORDER_REVERSE, 5 nến)
# ---------------------------------------------------------------------------
def golden_case_4_inputs() -> tuple[pd.DataFrame, EngineConfig, Strategy]:
    times = pd.date_range("2026-01-04 00:00:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":  [2000.0, 2000.0, 2005.0, 2010.0, 2002.0],
            "high":  [2002.0, 2006.0, 2012.0, 2012.0, 2004.0],
            "low":   [1998.0, 1998.0, 2003.0, 2000.0, 1994.0],
            "close": [2000.0, 2005.0, 2010.0, 2002.0, 1995.0],
            "volume": [100.0] * 5,
        }
    )
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=1000.0, base_currency="USD"),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=0.0, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0, commission_per_lot=100.0, commission_mode=CommissionMode.ROUND_TURN),
        slippage=SlippageConfig(slippage_price=0.0),
        risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0),
        reverse_policy=ReversePolicy.TWO_ORDER_REVERSE,
        force_close_at_end=True,
    )
    strat = GoldenScriptedStrategy(
        {
            0: _sig(times[0], "XAUUSD", SignalType.LONG, quantity=0.01),
            2: _sig(times[2], "XAUUSD", SignalType.SHORT, quantity=0.02),
        }
    )
    return df, cfg, strat


# ---------------------------------------------------------------------------
# Golden Case 5: Risk-Based Position Sizing & Margin Level (4 nến)
# ---------------------------------------------------------------------------
def golden_case_5_inputs() -> tuple[pd.DataFrame, EngineConfig, Strategy]:
    times = pd.date_range("2026-01-05 00:00:00", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open":  [2000.0, 2000.0, 2005.0, 2006.0],
            "high":  [2002.0, 2007.0, 2008.0, 2010.0],
            "low":   [1998.0, 1995.0, 2002.0, 2004.0],
            "close": [2000.0, 2005.0, 2006.0, 2008.0],
            "volume": [100.0] * 4,
        }
    )
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=10_000.0, base_currency="USD", leverage=100.0),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, min_lot=0.01, max_lot=10.0, lot_step=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=0.0, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0, commission_per_lot=10.0, commission_mode=CommissionMode.ROUND_TURN),
        slippage=SlippageConfig(slippage_price=0.0),
        risk=RiskConfig(
            stop_loss_pct=0.0,
            take_profit_pct=0.0,
            sizing_mode=SizingMode.RISK_BASED,
            sizing_basis=SizingBasis.EQUITY,
            risk_per_trade_pct=0.01,  # $100 budget
            include_fees_in_risk=True,
            enable_margin_check=True,
        ),
        force_close_at_end=False,
    )
    strat = GoldenScriptedStrategy(
        {
            0: _sig(times[0], "XAUUSD", SignalType.LONG, stop_loss_price=1980.0),
        }
    )
    return df, cfg, strat


# ---------------------------------------------------------------------------
# Golden Case 6: Deposit, Withdrawal, TWR & Dual Drawdown (5 nến)
# ---------------------------------------------------------------------------
def golden_case_6_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, EngineConfig]:
    times = pd.date_range("2026-01-06 00:00:00", periods=5, freq="1D", tz="UTC")
    equity_df = pd.DataFrame(
        {
            "time": times,
            "balance": [1000.0, 1100.0, 1490.0, 1190.0, 1309.0],
            "equity":  [1000.0, 1100.0, 1490.0, 1190.0, 1309.0],
            "position": [0, 0, 0, 0, 0],
        }
    )
    ledger_df = pd.DataFrame(
        [
            {"entry_id": "LED-00001", "time": times[0], "timestamp": times[0], "transaction_type": "DEPOSIT", "amount": 1000.0, "balance_after": 1000.0, "reason": "INITIAL_BALANCE"},
            {"entry_id": "LED-00002", "time": times[1], "timestamp": times[1], "transaction_type": "TRADE_PNL", "amount": 100.0, "balance_after": 1100.0, "reason": "CLOSE_XAUUSD"},
            {"entry_id": "LED-00003", "time": times[2], "timestamp": times[2], "transaction_type": "TRADE_PNL", "amount": -110.0, "balance_after": 990.0, "reason": "CLOSE_XAUUSD"},
            {"entry_id": "LED-00004", "time": times[2], "timestamp": times[2], "transaction_type": "DEPOSIT", "amount": 500.0, "balance_after": 1490.0, "reason": "TOP_UP"},
            {"entry_id": "LED-00005", "time": times[3], "timestamp": times[3], "transaction_type": "WITHDRAWAL", "amount": -300.0, "balance_after": 1190.0, "reason": "CASH_OUT"},
            {"entry_id": "LED-00006", "time": times[4], "timestamp": times[4], "transaction_type": "TRADE_PNL", "amount": 119.0, "balance_after": 1309.0, "reason": "CLOSE_XAUUSD"},
        ]
    )
    trades_df = pd.DataFrame(
        [
            {"trade_id": "TRD-00001", "entry_time": times[0], "exit_time": times[1], "direction": "LONG", "gross_pnl": 100.0, "net_pnl": 100.0, "entry_fee": 0.0, "exit_fee": 0.0, "total_fee": 0.0},
            {"trade_id": "TRD-00002", "entry_time": times[1], "exit_time": times[2], "direction": "LONG", "gross_pnl": -110.0, "net_pnl": -110.0, "entry_fee": 0.0, "exit_fee": 0.0, "total_fee": 0.0},
            {"trade_id": "TRD-00003", "entry_time": times[3], "exit_time": times[4], "direction": "LONG", "gross_pnl": 119.0, "net_pnl": 119.0, "entry_fee": 0.0, "exit_fee": 0.0, "total_fee": 0.0},
        ]
    )
    cfg = EngineConfig(
        account=AccountConfig(initial_balance=1000.0, base_currency="USD"),
        bars_per_year=252,
    )
    return equity_df, trades_df, ledger_df, cfg
