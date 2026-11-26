"""Unit tests cho I3 – 6 Hand-Calculated Golden Tests (đối chiếu từng nến & từng cent)."""
from __future__ import annotations

import pandas as pd
import pytest

from quant_backtester.analytics.drawdown import compute_drawdown_series
from quant_backtester.analytics.report import build_analytics_result
from quant_backtester.analytics.returns import compute_return_series
from quant_backtester.engine import BacktestEngine
from quant_backtester.models.order import OrderIntent, OrderSide, OrderType
from quant_backtester.risk.estimator import RiskEstimator
from quant_backtester.risk.margin import LeverageMarginModel
from quant_backtester.risk.sizing import RiskBudgetPositionSizer
from quant_backtester.tests.fixtures.golden_datasets import (
    golden_case_1_inputs,
    golden_case_2_inputs,
    golden_case_3_inputs,
    golden_case_4_inputs,
    golden_case_5_inputs,
    golden_case_6_inputs,
)
from quant_backtester.tests.fixtures.golden_expected_values import (
    GOLDEN_CASE_1_EXPECTED,
    GOLDEN_CASE_2_EXPECTED,
    GOLDEN_CASE_3_EXPECTED,
    GOLDEN_CASE_4_EXPECTED,
    GOLDEN_CASE_5_EXPECTED,
    GOLDEN_CASE_6_EXPECTED,
)


def test_golden_case_1_long_trade_spread_slippage_percentage_fee():
    df, cfg, strat = golden_case_1_inputs()
    res = BacktestEngine(cfg).run(df, strat)
    exp = GOLDEN_CASE_1_EXPECTED

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["entry_price"] == pytest.approx(exp["entry_price"], rel=1e-9, abs=1e-9)
    assert tr["exit_price"] == pytest.approx(exp["exit_price"], rel=1e-9, abs=1e-9)
    assert tr["entry_fee"] == pytest.approx(exp["entry_fee"], rel=1e-9, abs=1e-9)
    assert tr["exit_fee"] == pytest.approx(exp["exit_fee"], rel=1e-9, abs=1e-9)
    assert tr["total_fee"] == pytest.approx(exp["total_fee"], rel=1e-9, abs=1e-9)
    assert tr["gross_pnl"] == pytest.approx(exp["gross_pnl"], rel=1e-9, abs=1e-9)
    assert tr["net_pnl"] == pytest.approx(exp["net_pnl"], rel=1e-9, abs=1e-9)

    assert res.equity["balance"].tolist() == pytest.approx(exp["balances_by_bar"], rel=1e-9, abs=1e-9)
    assert res.equity["equity"].tolist() == pytest.approx(exp["equities_by_bar"], rel=1e-9, abs=1e-9)
    assert res.equity["position"].tolist() == exp["positions_by_bar"]
    assert res.metrics["total_return_pct"] == pytest.approx(exp["total_return_pct"], rel=1e-9, abs=1e-9)
    assert res.accounting_reconciliation.is_valid


def test_golden_case_2_short_trade_round_turn_commission_tp_and_r_multiple():
    df, cfg, strat = golden_case_2_inputs()
    res = BacktestEngine(cfg).run(df, strat)
    exp = GOLDEN_CASE_2_EXPECTED

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["direction"] == "SHORT"
    assert tr["entry_price"] == pytest.approx(exp["entry_price"], rel=1e-9, abs=1e-9)
    assert tr["exit_price"] == pytest.approx(exp["exit_price"], rel=1e-9, abs=1e-9)
    assert tr["entry_fee"] == pytest.approx(exp["entry_fee"], rel=1e-9, abs=1e-9)
    assert tr["exit_fee"] == pytest.approx(exp["exit_fee"], rel=1e-9, abs=1e-9)
    assert tr["gross_pnl"] == pytest.approx(exp["gross_pnl"], rel=1e-9, abs=1e-9)
    assert tr["net_pnl"] == pytest.approx(exp["net_pnl"], rel=1e-9, abs=1e-9)
    assert tr["initial_risk_amount"] == pytest.approx(exp["initial_risk_amount"], rel=1e-9, abs=1e-9)
    assert tr["r_multiple"] == pytest.approx(exp["r_multiple"], rel=1e-9, abs=1e-9)

    assert res.equity.loc[1, "balance"] == pytest.approx(exp["bar1_balance"], rel=1e-9, abs=1e-9)
    assert res.equity.loc[1, "equity"] == pytest.approx(exp["bar1_equity"], rel=1e-9, abs=1e-9)
    assert res.final_balance == pytest.approx(exp["final_balance"], rel=1e-9, abs=1e-9)
    assert res.final_equity == pytest.approx(exp["final_equity"], rel=1e-9, abs=1e-9)


def test_golden_case_3_scale_in_partial_close_and_keep_open_reconciliation():
    df, cfg, strat = golden_case_3_inputs()
    res = BacktestEngine(cfg).run(df, strat)
    exp = GOLDEN_CASE_3_EXPECTED

    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["entry_price"] == pytest.approx(exp["closed_entry_price"], rel=1e-9, abs=1e-9)
    assert tr["exit_price"] == pytest.approx(exp["closed_exit_price"], rel=1e-9, abs=1e-9)
    assert tr["quantity"] == pytest.approx(exp["closed_quantity"], rel=1e-9, abs=1e-9)
    assert tr["gross_pnl"] == pytest.approx(exp["closed_gross_pnl"], rel=1e-9, abs=1e-9)
    assert tr["entry_fee"] == pytest.approx(exp["closed_entry_fee"], rel=1e-9, abs=1e-9)
    assert tr["exit_fee"] == pytest.approx(exp["closed_exit_fee"], rel=1e-9, abs=1e-9)
    assert tr["net_pnl"] == pytest.approx(exp["closed_net_pnl"], rel=1e-9, abs=1e-9)
    assert tr["initial_risk_amount"] == pytest.approx(exp["closed_initial_risk"], rel=1e-9, abs=1e-9)
    assert tr["r_multiple"] == pytest.approx(exp["closed_r_multiple"], rel=1e-9, abs=1e-9)

    assert len(res.open_positions) == 1
    op = res.open_positions.iloc[0]
    assert op["quantity"] == pytest.approx(exp["open_quantity"], rel=1e-9, abs=1e-9)
    assert op["remaining_entry_fee"] == pytest.approx(exp["open_remaining_entry_fee"], rel=1e-9, abs=1e-9)
    assert op["remaining_risk_amount"] == pytest.approx(exp["open_remaining_risk"], rel=1e-9, abs=1e-9)
    assert op["unrealized_pnl"] == pytest.approx(exp["open_unrealized_pnl"], rel=1e-9, abs=1e-9)

    assert res.final_balance == pytest.approx(exp["final_balance"], rel=1e-9, abs=1e-9)
    assert res.final_equity == pytest.approx(exp["final_equity"], rel=1e-9, abs=1e-9)
    assert res.metrics["net_trading_profit"] == pytest.approx(exp["gate_03_net_trading_profit"], rel=1e-9, abs=1e-9)
    assert res.accounting_reconciliation.is_valid


def test_golden_case_4_two_order_reverse_long_to_short():
    df, cfg, strat = golden_case_4_inputs()
    res = BacktestEngine(cfg).run(df, strat)
    exp = GOLDEN_CASE_4_EXPECTED

    assert len(res.orders) == exp["orders_count"]
    assert len(res.trades) == exp["trades_count"]
    t1, t2 = res.trades.iloc[0], res.trades.iloc[1]
    assert t1["direction"] == exp["trade_1_direction"]
    assert t1["entry_price"] == pytest.approx(exp["trade_1_entry_price"], rel=1e-9, abs=1e-9)
    assert t1["exit_price"] == pytest.approx(exp["trade_1_exit_price"], rel=1e-9, abs=1e-9)
    assert t1["net_pnl"] == pytest.approx(exp["trade_1_net_pnl"], rel=1e-9, abs=1e-9)
    assert t2["direction"] == exp["trade_2_direction"]
    assert t2["entry_price"] == pytest.approx(exp["trade_2_entry_price"], rel=1e-9, abs=1e-9)
    assert t2["exit_price"] == pytest.approx(exp["trade_2_exit_price"], rel=1e-9, abs=1e-9)
    assert t2["net_pnl"] == pytest.approx(exp["trade_2_net_pnl"], rel=1e-9, abs=1e-9)
    assert res.final_balance == pytest.approx(exp["final_balance"], rel=1e-9, abs=1e-9)
    assert res.final_equity == pytest.approx(exp["final_equity"], rel=1e-9, abs=1e-9)


def test_golden_case_5_risk_based_position_sizing_and_margin():
    df, cfg, strat = golden_case_5_inputs()
    exp = GOLDEN_CASE_5_EXPECTED

    engine = BacktestEngine(cfg)
    estimator = RiskEstimator(
        risk_config=cfg.risk,
        fee_model=engine._build_fee_model(cfg),
        slippage_model=engine._build_slippage_model(cfg),
    )
    sizer = RiskBudgetPositionSizer(cfg.risk, estimator)
    intent = OrderIntent(symbol="XAUUSD", side=OrderSide.BUY, order_type=OrderType.MARKET, stop_loss_price=1980.0)
    qty, est, err = sizer.size_order(
        intent,
        current_balance=10_000.0,
        current_equity=10_000.0,
        instrument_config=cfg.instrument,
        reference_price=2000.0,
    )
    assert err is None
    assert qty == pytest.approx(exp["normalized_lots"], rel=1e-9, abs=1e-9)
    assert est is not None and est.total_risk == pytest.approx(exp["estimated_total_risk"], rel=1e-9, abs=1e-9)

    margin_model = LeverageMarginModel(cfg.risk, default_leverage=cfg.account.leverage)
    req_margin = margin_model.calculate_required_margin(qty * cfg.instrument.contract_size, 2000.0, cfg.instrument)
    assert req_margin == pytest.approx(exp["used_margin_at_entry"], rel=1e-9, abs=1e-9)

    res = engine.run(df, strat)
    assert res.open_positions.iloc[0]["quantity"] == pytest.approx(exp["normalized_lots"], rel=1e-9, abs=1e-9)
    assert res.equity.loc[1, "balance"] == pytest.approx(exp["bar1_balance"], rel=1e-9, abs=1e-9)
    assert res.equity.loc[1, "equity"] == pytest.approx(exp["bar1_equity"], rel=1e-9, abs=1e-9)
    free_margin_bar1 = float(res.equity.loc[1, "equity"]) - req_margin
    margin_lvl_bar1 = (float(res.equity.loc[1, "equity"]) / req_margin) * 100.0
    assert free_margin_bar1 == pytest.approx(exp["bar1_free_margin"], rel=1e-9, abs=1e-9)
    assert margin_lvl_bar1 == pytest.approx(exp["bar1_margin_level_pct"], rel=1e-9, abs=1e-9)


def test_golden_case_6_deposit_withdrawal_twr_and_dual_drawdown():
    equity_df, trades_df, ledger_df, cfg = golden_case_6_inputs()
    exp = GOLDEN_CASE_6_EXPECTED

    ret_df = compute_return_series(equity_df, ledger_df=ledger_df, initial_balance=1000.0)
    dd_df = compute_drawdown_series(equity_df, ledger_df=ledger_df, initial_balance=1000.0)
    analytics = build_analytics_result({"equity": equity_df, "trades": trades_df, "ledger": ledger_df}, cfg)

    assert ret_df["twr_return"].tolist() == pytest.approx(exp["twr_returns"], rel=1e-9, abs=1e-9)
    assert ret_df["wealth_index"].tolist() == pytest.approx(exp["wealth_index"], rel=1e-9, abs=1e-9)
    assert dd_df["drawdown_pct"].tolist() == pytest.approx(exp["performance_drawdown_pct"], rel=1e-9, abs=1e-9)
    assert dd_df["account_drawdown_pct"].tolist() == pytest.approx(exp["account_drawdown_pct"], rel=1e-9, abs=1e-9)
    assert analytics.accounting_summary.total_deposits == pytest.approx(exp["total_deposits"])
    assert analytics.accounting_summary.total_withdrawals == pytest.approx(exp["total_withdrawals"])
    assert analytics.accounting_summary.net_external_cash_flow == pytest.approx(exp["net_external_cash_flow"])
    assert analytics.metrics["twr_total_return_pct"] == pytest.approx(exp["twr_total_return_pct"], rel=1e-9, abs=1e-9)
    assert analytics.reconciliation.is_valid
