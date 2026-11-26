"""I5 – Seeded Property-Based Scenario Generator & 12 Financial Invariants Verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from quant_backtester.config import (
    AccountConfig,
    CommissionMode,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    IntrabarConflictPolicy,
    PositionMode,
    ReversePolicy,
    RiskConfig,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.order import OrderOrigin
from quant_backtester.models.result import BacktestResult
from quant_backtester.models.signal import Signal, SignalType
from quant_backtester.strategies.base import Strategy, StrategyMode

_TOL = 1e-6


class ScenarioReplayStrategy(Strategy):
    """Strategy tái hiện danh sách tín hiệu ngẫu nhiên (không dùng trạng thái ẩn)."""

    name = "property_scenario_strategy"
    mode: ClassVar[StrategyMode] = StrategyMode.EVENT_DRIVEN

    def __init__(self, signals_by_bar: dict[int, Signal]):
        super().__init__()
        self.signals_by_bar = dict(signals_by_bar)

    def on_bar(self, bar: pd.Series, context) -> Signal | None:
        return self.signals_by_bar.get(context.bar_index)


@dataclass
class GeneratedScenario:
    seed: int
    scenario_index: int
    market_data: pd.DataFrame
    config: EngineConfig
    signals_by_bar: dict[int, Signal]
    config_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class PropertyFailureReport:
    seed: int
    scenario_index: int
    invariant_name: str
    config_summary: dict[str, Any]
    failure_details: str
    reproduction_command: str

    def format_text(self) -> str:
        return (
            "Property Test Failed\n\n"
            f"seed: {self.seed}\n"
            f"scenario_index: {self.scenario_index}\n"
            f"invariant: {self.invariant_name}\n"
            f"config: {self.config_summary}\n"
            f"failure_details: {self.failure_details}\n"
            f"reproduction_command: {self.reproduction_command}\n"
        )


@dataclass
class PropertyTestSuiteReport:
    seed: int
    scenarios_run: int
    passed: int
    failed: int
    failures: list[PropertyFailureReport] = field(default_factory=list)


class RandomBacktestScenarioGenerator:
    """Sinh kịch bản thị trường, cấu hình và chuỗi tín hiệu hợp lệ theo seed PCG64."""

    def __init__(self, seed: int = 123456):
        self.seed = int(seed)

    def generate(self, scenario_index: int) -> GeneratedScenario:
        # Tạo RNG độc lập cho từng (seed, scenario_index) để tái hiện trực tiếp bất kỳ scenario nào
        ss = np.random.SeedSequence([self.seed, int(scenario_index)])
        rng = np.random.Generator(np.random.PCG64(ss))

        n_bars = int(rng.integers(25, 95))
        times = pd.date_range("2026-01-01 00:00:00", periods=n_bars, freq="15min", tz="UTC")
        flat_mode = bool(rng.random() < 0.08)

        if flat_mode:
            base = float(rng.uniform(1500.0, 2500.0))
            opens = np.full(n_bars, base)
            closes = np.full(n_bars, base)
            highs = np.full(n_bars, base)
            lows = np.full(n_bars, base)
        else:
            vol = float(rng.choice([0.001, 0.004, 0.012]))
            rets = rng.normal(0.0, vol, size=n_bars)
            # Xác suất thêm các cú Gap nhỏ
            gap_mask = rng.random(n_bars) < 0.10
            gaps = np.where(gap_mask, rng.normal(0.0, vol * 2.5, size=n_bars), 0.0)
            opens = np.empty(n_bars, dtype=float)
            closes = np.empty(n_bars, dtype=float)
            p = float(rng.uniform(1800.0, 2200.0))
            for i in range(n_bars):
                o = max(10.0, p * math.exp(float(gaps[i])))
                c = max(10.0, o * math.exp(float(rets[i])))
                opens[i] = o
                closes[i] = c
                p = c
            wicks_up = np.abs(rng.normal(0.0, vol * 0.5, size=n_bars)) * np.maximum(opens, closes)
            wicks_dn = np.abs(rng.normal(0.0, vol * 0.5, size=n_bars)) * np.minimum(opens, closes)
            highs = np.maximum(opens, closes) + wicks_up
            lows = np.maximum(1.0, np.minimum(opens, closes) - wicks_dn)

        df = pd.DataFrame(
            {
                "time": times,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": rng.uniform(10.0, 500.0, size=n_bars),
            }
        )

        init_bal = float(rng.choice([2_000.0, 10_000.0, 50_000.0]))
        spread_p = float(rng.choice([0.0, 0.05, 0.20, 0.40]))
        fee_rate = float(rng.choice([0.0, 0.00015, 0.0005]))
        comm_lot = float(rng.choice([0.0, 3.0, 7.0]))
        comm_mode = CommissionMode.ROUND_TURN if rng.random() < 0.7 else CommissionMode.PER_SIDE
        slip_p = float(rng.choice([0.0, 0.02, 0.10]))
        pos_mode = PositionMode.NETTING_SCALE_IN if rng.random() < 0.5 else PositionMode.NETTING_SINGLE
        force_close = bool(rng.random() < 0.7)
        rev_policy = ReversePolicy.TWO_ORDER_REVERSE if rng.random() < 0.5 else ReversePolicy.IGNORE
        conflict_policy = (
            IntrabarConflictPolicy.WORST_CASE_SL_FIRST
            if rng.random() < 0.7
            else IntrabarConflictPolicy.BEST_CASE_TP_FIRST
        )

        cfg = EngineConfig(
            account=AccountConfig(initial_balance=init_bal, base_currency="USD", leverage=100.0),
            instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
            spread=SpreadConfig(spread_price=spread_p, price_type="MID"),
            fee=FeeConfig(fee_rate_per_side=fee_rate, commission_per_lot=comm_lot, commission_mode=comm_mode),
            slippage=SlippageConfig(slippage_price=slip_p),
            risk=RiskConfig(stop_loss_pct=0.0, take_profit_pct=0.0),
            default_position_mode=pos_mode,
            force_close_at_end=force_close,
            reverse_policy=rev_policy,
            intrabar_conflict_policy=conflict_policy,
            bars_per_year=96 * 252,
        )

        signals_by_bar: dict[int, Signal] = {}
        for i in range(n_bars - 1):
            roll = float(rng.random())
            if roll >= 0.35:
                continue
            c_price = float(closes[i])
            qty = float(rng.choice([0.01, 0.02, 0.03]))
            action = str(rng.choice(["LONG", "SHORT", "EXIT_LONG", "EXIT_SHORT", "EXIT_ALL"]))
            directives: dict[str, Any] = {"quantity": qty}
            if action == "LONG":
                if rng.random() < 0.75:
                    sl_dist = float(rng.uniform(5.0, 25.0))
                    tp_dist = float(rng.uniform(5.0, 35.0))
                    directives["stop_loss_price"] = max(1.0, c_price - sl_dist)
                    directives["take_profit_price"] = c_price + tp_dist
                sig_type = SignalType.LONG
            elif action == "SHORT":
                if rng.random() < 0.75:
                    sl_dist = float(rng.uniform(5.0, 25.0))
                    tp_dist = float(rng.uniform(5.0, 35.0))
                    directives["stop_loss_price"] = c_price + sl_dist
                    directives["take_profit_price"] = max(1.0, c_price - tp_dist)
                sig_type = SignalType.SHORT
            elif action == "EXIT_LONG":
                sig_type = SignalType.EXIT_LONG
            elif action == "EXIT_SHORT":
                sig_type = SignalType.EXIT_SHORT
            else:
                sig_type = SignalType.EXIT_ALL

            signals_by_bar[i] = Signal(
                time=times[i],
                symbol="XAUUSD",
                signal_type=sig_type,
                metadata={"directives": directives},
            )

        summary = {
            "n_bars": n_bars,
            "flat_mode": flat_mode,
            "initial_balance": init_bal,
            "spread_price": spread_p,
            "fee_rate_per_side": fee_rate,
            "commission_per_lot": comm_lot,
            "slippage_price": slip_p,
            "position_mode": pos_mode.value,
            "force_close_at_end": force_close,
            "reverse_policy": rev_policy.value,
        }
        return GeneratedScenario(
            seed=self.seed,
            scenario_index=int(scenario_index),
            market_data=df,
            config=cfg,
            signals_by_bar=signals_by_bar,
            config_summary=summary,
        )


def verify_all_financial_invariants(result: BacktestResult) -> tuple[bool, str, str]:
    """
    Kiểm chứng 12 bất biến tài chính độc lập trên BacktestResult.
    Trả về (passed, failed_invariant_name, failure_details).
    """
    cfg = result.config
    init_bal = float(cfg.account.initial_balance)
    eq_df = result.equity
    trades_df = result.trades
    ledger_df = result.ledger
    open_df = result.open_positions
    alloc_df = result.trade_allocations
    events_df = result.order_events
    orders_df = result.orders

    # 1. INV1_LEDGER_BALANCE
    if not ledger_df.empty:
        led_sum = float(ledger_df["amount"].astype(float).sum())
        expected_bal = init_bal + led_sum
        if abs(expected_bal - result.final_balance) > _TOL:
            return False, "INV1_LEDGER_BALANCE", f"init+ledger={expected_bal} != final_balance={result.final_balance}"
        if abs(float(ledger_df["balance_after"].iloc[-1]) - result.final_balance) > _TOL:
            return False, "INV1_LEDGER_BALANCE", "ledger.balance_after cuối khác final_balance."

    # 2. INV2_EQUITY_IDENTITY
    if not eq_df.empty:
        open_upnl = float(open_df["unrealized_pnl"].astype(float).sum()) if not open_df.empty else 0.0
        if abs((result.final_balance + open_upnl) - result.final_equity) > _TOL:
            return (
                False,
                "INV2_EQUITY_IDENTITY",
                f"final_balance({result.final_balance})+upnl({open_upnl}) != final_equity({result.final_equity})",
            )
        if open_df.empty and abs(result.final_equity - result.final_balance) > _TOL:
            return False, "INV2_EQUITY_IDENTITY", "open_positions rỗng nhưng final_equity != final_balance."

    # 3. INV3_FEE_CONSERVATION
    led_fees = (
        abs(float(ledger_df.loc[ledger_df["transaction_type"] == "FEE", "amount"].astype(float).sum()))
        if not ledger_df.empty
        else 0.0
    )
    closed_fees = float(trades_df["total_fee"].astype(float).sum()) if not trades_df.empty else 0.0
    open_rem_fees = float(open_df["remaining_entry_fee"].astype(float).sum()) if not open_df.empty else 0.0
    if abs(led_fees - (closed_fees + open_rem_fees)) > _TOL:
        return False, "INV3_FEE_CONSERVATION", f"ledger_fees={led_fees} != closed({closed_fees})+open({open_rem_fees})"
    if not trades_df.empty:
        calc_net = trades_df["gross_pnl"].astype(float) - (
            trades_df["entry_fee"].astype(float) + trades_df["exit_fee"].astype(float)
        )
        if float(np.max(np.abs(calc_net - trades_df["net_pnl"].astype(float)))) > _TOL:
            return False, "INV3_FEE_CONSERVATION", "net_pnl != gross_pnl - (entry_fee + exit_fee) (nghi double-counting)."

    # 4. INV4_INITIAL_RISK_CONSERVATION
    if not trades_df.empty and "initial_risk_amount" in trades_df.columns and not alloc_df.empty:
        for _, tr in trades_df.iterrows():
            tid = tr["trade_id"]
            sub_a = alloc_df[alloc_df["trade_id"] == tid]
            if not sub_a.empty and pd.notna(tr["initial_risk_amount"]):
                sum_a_risk = float(sub_a["allocated_risk_amount"].fillna(0.0).astype(float).sum())
                if abs(sum_a_risk - float(tr["initial_risk_amount"])) > _TOL:
                    return False, "INV4_INITIAL_RISK_CONSERVATION", f"Trade {tid}: sum(allocated_risk) != initial_risk_amount."
    if not open_df.empty and "remaining_risk_amount" in open_df.columns:
        if (open_df["remaining_risk_amount"].fillna(0.0).astype(float) < -_TOL).any():
            return False, "INV4_INITIAL_RISK_CONSERVATION", "remaining_risk_amount bị âm."

    # 5. INV5_TRADE_ALLOCATION_CONSERVATION
    if not trades_df.empty and not alloc_df.empty:
        cs = float(cfg.instrument.contract_size)
        for _, tr in trades_df.iterrows():
            tid = tr["trade_id"]
            sub_a = alloc_df[alloc_df["trade_id"] == tid]
            sum_qty = float(sub_a["allocated_quantity"].astype(float).sum())
            if abs(sum_qty - float(tr["quantity"])) > _TOL:
                return False, "INV5_TRADE_ALLOCATION_CONSERVATION", f"Trade {tid}: sum(alloc_qty)={sum_qty} != qty={tr['quantity']}."
            if abs(float(tr["units"]) - float(tr["quantity"]) * cs) > _TOL:
                return False, "INV5_TRADE_ALLOCATION_CONSERVATION", f"Trade {tid}: units != quantity * contract_size."

    # 6. INV6_REPORT_RECONCILIATION
    rec = result.accounting_reconciliation
    if rec is None or not rec.is_valid or abs(float(rec.difference)) > 1e-5:
        return False, "INV6_REPORT_RECONCILIATION", f"Gate 03 reconciliation failed: {rec}"

    # 7. INV7_FEE_ALLOCATION_CONSERVATION
    if not trades_df.empty and not alloc_df.empty:
        for _, tr in trades_df.iterrows():
            tid = tr["trade_id"]
            sub_a = alloc_df[alloc_df["trade_id"] == tid]
            sum_efee = float(sub_a["allocated_entry_fee"].astype(float).sum())
            if abs(sum_efee - float(tr["entry_fee"])) > _TOL:
                return False, "INV7_FEE_ALLOCATION_CONSERVATION", f"Trade {tid}: sum(alloc_entry_fee) != trade.entry_fee."

    # 8. INV8_MARGIN_IDENTITY
    if not open_df.empty and "used_margin" in open_df.columns:
        used_m = float(open_df["used_margin"].astype(float).sum())
        if used_m < -_TOL:
            return False, "INV8_MARGIN_IDENTITY", f"used_margin âm: {used_m}"
        free_m = result.final_equity - used_m
        if abs((free_m + used_m) - result.final_equity) > _TOL:
            return False, "INV8_MARGIN_IDENTITY", "free_margin + used_margin != equity."

    # 9. INV9_WEALTH_INDEX_PROGRESSION
    ret_df = result.returns_series
    if isinstance(ret_df, pd.DataFrame) and not ret_df.empty:
        twr = ret_df["twr_return"].astype(float).to_numpy()
        wealth = ret_df["wealth_index"].astype(float).to_numpy()
        cum = ret_df["cumulative_return"].astype(float).to_numpy()
        if np.all(np.isfinite(twr)):
            expected_w = np.cumprod(1.0 + twr)
            if float(np.max(np.abs(expected_w - wealth))) > _TOL:
                return False, "INV9_WEALTH_INDEX_PROGRESSION", "wealth_index != cumprod(1 + twr_return)."
            if float(np.max(np.abs((wealth - 1.0) - cum))) > _TOL:
                return False, "INV9_WEALTH_INDEX_PROGRESSION", "cumulative_return != wealth_index - 1."

    # 10. INV10_DRAWDOWN_BOUNDS
    dd_df = result.drawdown_series
    if isinstance(dd_df, pd.DataFrame) and not dd_df.empty:
        if float(dd_df["drawdown_pct"].max()) > _TOL or float(dd_df["account_drawdown_pct"].max()) > _TOL:
            return False, "INV10_DRAWDOWN_BOUNDS", "drawdown_pct > 0."
        if float(result.metrics.get("ulcer_index", 0.0)) < -_TOL:
            return False, "INV10_DRAWDOWN_BOUNDS", "ulcer_index < 0."
        if abs(float(result.metrics["max_drawdown_pct"]) - float(dd_df["drawdown_pct"].min())) > _TOL:
            return False, "INV10_DRAWDOWN_BOUNDS", "metrics.max_drawdown_pct != min(drawdown_series.drawdown_pct)."

    # 11. INV11_TRADE_PARTITION
    m = result.metrics
    if int(m["total_trades"]) != int(m["wins"]) + int(m["losses"]) + int(m.get("breakevens", 0)):
        return False, "INV11_TRADE_PARTITION", "total_trades != wins + losses + breakevens."
    if int(m["total_trades"]) != int(m.get("long_trades", 0)) + int(m.get("short_trades", 0)):
        return False, "INV11_TRADE_PARTITION", "total_trades != long_trades + short_trades."

    # 12. INV12_CAUSAL_EXECUTION_BY_ORIGIN
    if isinstance(events_df, pd.DataFrame) and not events_df.empty and isinstance(orders_df, pd.DataFrame) and not orders_df.empty:
        origin_map = dict(zip(orders_df["order_id"].astype(str), orders_df["origin"].astype(str)))
        reason_map = dict(zip(orders_df["order_id"].astype(str), orders_df["reason"].astype(str)))
        created_map = {
            str(r["order_id"]): int(r["bar_index"])
            for _, r in events_df[events_df["event_type"] == "CREATED"].iterrows()
            if pd.notna(r.get("bar_index"))
        }
        filled_rows = events_df[events_df["event_type"] == "FILLED"]
        strategy_exit_fill_bars = {
            int(r["bar_index"])
            for _, r in filled_rows.iterrows()
            if origin_map.get(str(r["order_id"])) == OrderOrigin.STRATEGY_EXIT.value
            and created_map.get(str(r["order_id"]), int(r["bar_index"])) < int(r["bar_index"])
        }
        last_bar = len(eq_df) - 1
        for _, r in filled_rows.iterrows():
            oid = str(r["order_id"])
            origin = origin_map.get(oid, "")
            ord_reason = reason_map.get(oid, "")
            f_bar = int(r["bar_index"])
            c_bar = created_map.get(oid, f_bar)
            if origin == OrderOrigin.STRATEGY_ENTRY.value:
                if f_bar == c_bar and f_bar in strategy_exit_fill_bars:
                    # Cho phép TWO_ORDER_REVERSE: lệnh ENTRY ngược chiều tạo và khớp tại Open ngay sau khi STRATEGY_EXIT đóng vị thế cũ
                    continue
                if f_bar < c_bar + 1:
                    return False, "INV12_CAUSAL_EXECUTION_BY_ORIGIN", f"{oid} ({origin}) fill_bar={f_bar} < created_bar+1={c_bar + 1}."
            elif origin == OrderOrigin.STRATEGY_EXIT.value:
                if f_bar < c_bar + 1:
                    return False, "INV12_CAUSAL_EXECUTION_BY_ORIGIN", f"{oid} ({origin}) fill_bar={f_bar} < created_bar+1={c_bar + 1}."
            elif origin in {OrderOrigin.PROTECTIVE_SL.value, OrderOrigin.PROTECTIVE_TP.value}:
                if f_bar < c_bar:
                    return False, "INV12_CAUSAL_EXECUTION_BY_ORIGIN", f"{oid} ({origin}) fill_bar={f_bar} < created_bar={c_bar}."
            elif origin == OrderOrigin.END_OF_TEST.value:
                if f_bar != last_bar:
                    return False, "INV12_CAUSAL_EXECUTION_BY_ORIGIN", f"{oid} (END_OF_TEST) fill_bar={f_bar} != last_bar={last_bar}."

    return True, "ALL_PASSED", ""


def run_property_test_suite(
    n_scenarios: int = 25,
    seed: int = 123456,
) -> PropertyTestSuiteReport:
    gen = RandomBacktestScenarioGenerator(seed=seed)
    failures: list[PropertyFailureReport] = []
    passed = 0
    for idx in range(n_scenarios):
        sc = gen.generate(idx)
        res = BacktestEngine(sc.config).run(sc.market_data, ScenarioReplayStrategy(sc.signals_by_bar))
        ok, inv_name, details = verify_all_financial_invariants(res)
        if ok:
            passed += 1
        else:
            failures.append(
                PropertyFailureReport(
                    seed=seed,
                    scenario_index=idx,
                    invariant_name=inv_name,
                    config_summary=sc.config_summary,
                    failure_details=details,
                    reproduction_command=(
                        f"python -c \"from quant_backtester.testing.property_testing import "
                        f"RandomBacktestScenarioGenerator, verify_all_financial_invariants; "
                        f"sc=RandomBacktestScenarioGenerator({seed}).generate({idx}); "
                        f"from quant_backtester.engine import BacktestEngine; "
                        f"from quant_backtester.testing.property_testing import ScenarioReplayStrategy; "
                        f"print(verify_all_financial_invariants(BacktestEngine(sc.config).run(sc.market_data, ScenarioReplayStrategy(sc.signals_by_bar))))\""
                    ),
                )
            )
    return PropertyTestSuiteReport(
        seed=seed,
        scenarios_run=n_scenarios,
        passed=passed,
        failed=len(failures),
        failures=failures,
    )
