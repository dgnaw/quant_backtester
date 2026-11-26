"""Bảng đáp án tính tay ĐỘC LẬP cho 6 Golden Cases (I3 – tuyệt đối không gọi Engine để tính)."""
from __future__ import annotations

GOLDEN_CASE_1_EXPECTED = {
    "entry_price": 2000.15,        # 2000.00 + 0.10(half_spread) + 0.05(slip)
    "exit_price": 2019.85,         # 2020.00 - 0.10(half_spread) - 0.05(slip)
    "entry_fee": 2.00015,          # 2000.15 * 1.0 * 0.001
    "exit_fee": 2.01985,           # 2019.85 * 1.0 * 0.001
    "total_fee": 4.02000,
    "gross_pnl": 19.70,            # (2019.85 - 2000.15) * 1.0
    "net_pnl": 15.68,              # 19.70 - 4.02
    "balances_by_bar": [1000.0, 997.99985, 997.99985, 1015.68, 1015.68],
    "equities_by_bar": [1000.0, 1007.74985, 1017.74985, 1015.68, 1015.68],
    "positions_by_bar": [0, 1, 1, 0, 0],
    "total_return_pct": 1.568,
}

GOLDEN_CASE_2_EXPECTED = {
    "entry_price": 1999.90,        # 2000.00 - 0.10(half_spread)
    "exit_price": 1980.10,         # TP = 1980.10 (ask_low=1978.10 <= TP)
    "entry_fee": 0.10,             # 0.02 * 10.0 / 2.0
    "exit_fee": 0.10,              # 0.02 * 10.0 / 2.0
    "total_fee": 0.20,
    "gross_pnl": 39.60,            # (1999.90 - 1980.10) * 2.0
    "net_pnl": 39.40,              # 39.60 - 0.20
    "initial_risk_amount": 20.60,  # (2010.10 - 1999.90) * 2.0 + 0.10 + 0.10
    "r_multiple": 39.40 / 20.60,
    "bar1_balance": 999.90,
    "bar1_equity": 1019.50,        # 999.90 + (1999.90 - 1990.10) * 2.0
    "final_balance": 1039.40,
    "final_equity": 1039.40,
}

GOLDEN_CASE_3_EXPECTED = {
    "closed_entry_price": 2005.0,        # (2000*2 + 2010*2) / 4
    "closed_exit_price": 2025.0,
    "closed_quantity": 0.03,
    "closed_gross_pnl": 60.0,            # (2025 - 2005) * 3.0
    "closed_entry_fee": 2.10,            # 2.80 * 0.75
    "closed_exit_fee": 2.10,             # 0.03 * 70.0
    "closed_total_fee": 4.20,
    "closed_net_pnl": 55.80,
    "closed_initial_risk": 34.20,        # (22.80 + 22.80) * 0.75 = 45.60 * 0.75
    "closed_r_multiple": 55.80 / 34.20,
    "open_quantity": 0.01,
    "open_remaining_entry_fee": 0.70,    # 2.80 - 2.10
    "open_remaining_risk": 11.40,        # 45.60 - 34.20
    "open_unrealized_pnl": 30.0,         # (2035 - 2005) * 1.0
    "final_balance": 10055.10,           # 10000 - 2.80 - 2.10 + 60.0
    "final_equity": 10085.10,            # 10055.10 + 30.0
    "gate_03_net_trading_profit": 85.10, # 55.80 + 30.0 - 0.70
}

GOLDEN_CASE_4_EXPECTED = {
    "orders_count": 4,       # Entry LONG, Exit LONG, Entry SHORT, End-of-Test Close SHORT
    "trades_count": 2,
    "trade_1_direction": "LONG",
    "trade_1_entry_price": 2000.0,
    "trade_1_exit_price": 2010.0,
    "trade_1_gross_pnl": 10.0,
    "trade_1_total_fee": 1.0,            # 0.50 + 0.50
    "trade_1_net_pnl": 9.0,
    "trade_2_direction": "SHORT",
    "trade_2_entry_price": 2010.0,
    "trade_2_exit_price": 1995.0,
    "trade_2_gross_pnl": 30.0,           # (2010 - 1995) * 2.0
    "trade_2_total_fee": 2.0,            # 1.00 + 1.00
    "trade_2_net_pnl": 28.0,
    "final_balance": 1037.0,
    "final_equity": 1037.0,
}

GOLDEN_CASE_5_EXPECTED = {
    "risk_budget": 100.0,                # 10,000 * 0.01
    "raw_lots": 100.0 / 2010.0,          # 20.0*100 (price risk/lot) + 10.0 (round-turn fee/lot)
    "normalized_lots": 0.04,             # floor(0.049751, 0.01)
    "estimated_total_risk": 80.40,       # 0.04 * 2010.0
    "used_margin_at_entry": 80.0,        # (4.0 * 2000.0) / 100.0
    "bar1_balance": 9999.80,             # 10000 - 0.04 * 5.0
    "bar1_equity": 10019.80,             # 9999.80 + (2005 - 2000) * 4.0
    "bar1_free_margin": 9939.80,         # 10019.80 - 80.0
    "bar1_margin_level_pct": (10019.80 / 80.0) * 100.0,
}

GOLDEN_CASE_6_EXPECTED = {
    "total_deposits": 500.0,
    "total_withdrawals": 300.0,
    "net_external_cash_flow": 200.0,
    "twr_returns": [0.0, 0.10, -0.10, 0.0, 0.10],
    "wealth_index": [1.0, 1.10, 0.99, 0.99, 1.089],
    "performance_drawdown_pct": [0.0, 0.0, -10.0, -10.0, -1.0],
    "account_drawdown_pct": [0.0, 0.0, -6.875, -110.0 / 1300.0 * 100.0, 0.0],
    "twr_total_return_pct": 8.9,
}
