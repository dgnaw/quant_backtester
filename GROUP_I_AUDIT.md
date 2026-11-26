# GROUP I AUDIT REPORT – GIAI ĐOẠN 0: FREEZE TEST CONTRACTS

**Ngày kiểm toán:** 2026-11-16  
**Phạm vi:** Group A–H (`375/375` tests pass trước khi bắt đầu Group I)

---

## 1. Xác minh trạng thái hợp đồng API (A–H)

| Thành phần | Tình trạng | Hợp đồng thực tế đã xác minh |
|---|---|---|
| **Core Engine** (`engine.py`, `config.py`) | Đã có & Dùng được | `BacktestEngine.run()`, `EngineConfig` (`AccountConfig`, `InstrumentConfig`, `SpreadConfig`, `FeeConfig`, `SlippageConfig`, `RiskConfig`, `AnalyticsConfig`), `BacktestConfig`. `BacktestResult` cung cấp đầy đủ `equity`, `trades`, `orders`, `order_events`, `ledger`, `open_positions`, `trade_allocations`, `risk_events`, `returns_series`, `drawdown_series`, `drawdown_episodes`, `period_stats`, `monthly_return_matrix`, `benchmark_equity`, `accounting_reconciliation`, `metrics`, `signal_log`, `effective_trade_start`. |
| **Data** (`data/*`) | Đã có & Dùng được | `DataValidator`, `DataFeed`, `MultiAssetDataFeed`, `TradingCalendar`, `load_ohlc_csv`. Kiểm tra OHLC, duplicate timestamp, missing bars và timezone. |
| **Strategy** (`strategies/*`) | Đã có & Dùng được | `Strategy` / `BaseStrategy`, `StrategyMode` (`VECTORIZED`, `EVENT_DRIVEN`, `BOTH`), `ParameterSchema`, `SignalTranslator`, `StrategyRegistry`, `MeanReversionStrategy`. |
| **Execution** (`execution/*`) | Đã có & Dùng được | `Order` lưu `created_bar_index`, `eligible_from_bar`, `origin`, `status`; `OrderManager.events_to_dataframe()` lưu `CREATED`, `PENDING`, `FILLED`, `CANCELLED`, `EXPIRED`, `REJECTED` kèm `bar_index` và `timestamp`. `StandardExecutionModel` gắn `initial_risk_amount = price_risk + entry_fee + est_exit_fee_at_sl` cho lệnh có SL hợp lệ. |
| **Portfolio & Account** (`portfolio/*`) | Đã có & Dùng được | `Position`, `EntryContribution`, `TradeAllocation`, `TradeRecord`, `Account`, `Ledger`, `Portfolio.reconcile()`. Theo dõi đầy đủ `remaining_entry_fee`, `remaining_risk_amount`, `allocated_risk_amount`, `r_multiple`. |
| **Risk** (`risk/*`) | Đã có & Dùng được | `SimpleRiskManager` / `RiskManager`, `RiskBudgetPositionSizer` (`raw_lots = risk_budget ÷ est_total_risk_1_lot`, floor theo `lot_step`), `LeverageMarginModel`, `DailyLossMonitor`, `DrawdownMonitor`, `TradingHaltManager`, `RiskAuditLog`. |
| **Analytics** (`analytics/*`) | Đã có & Dùng được | `build_analytics_result()`, `calculate_metrics()`, `reconcile_report_accounting()`, `compute_return_series()` (quy ước End-of-Bar CF: `twr_t = (equity_t - CF_t) ÷ equity_{t-1} - 1`), `compute_drawdown_series()`, `analyze_trades()`. |
| **Validation** (`validation/*`) | Đã có & Dùng được | `verify_no_lookahead()`, `verify_warmup_boundary()`, `run_in_sample_out_of_sample()`, `run_walk_forward()`, `verify_reproducibility()`, `compute_input_fingerprint()`, `compute_result_fingerprint()`, `run_friction_stress_test()`, `analyze_parameter_stability()`, `analyze_market_regimes()`, `evaluate_overfitting()`, `run_integrity_suite()`. |

---

## 2. Xác minh công thức tài chính cho Golden Tests (I3)

1. **Bid/Ask Mid Spread:** `half_spread = spread_price ÷ 2.0`, `ask = mid + half_spread`, `bid = mid - half_spread`.
2. **Entry / Exit Price:**
   - Mở `LONG` / Đóng `SHORT` (`BUY`): `fill_price = ask + slippage` (trừ Limit/TP không cộng slippage).
   - Mở `SHORT` / Đóng `LONG` (`SELL`): `fill_price = bid - slippage`.
3. **Percentage Fee:** `fee = abs(fill_price × units) × fee_rate_per_side`.
4. **Fixed Round-Turn Commission:** `fee = (commission_per_lot × quantity) ÷ 2.0` mỗi chiều.
5. **Initial Risk (`1R`):** `price_risk + entry_fee + est_exit_fee_at_sl` (với `sl_exit_price = SL ± slippage`).
6. **Partial Close:** Tỷ lệ đóng `ratio = closed_units ÷ total_open_units` phân bổ tương ứng `entry_fee` và `initial_risk_amount` qua các `EntryContribution` theo FIFO.
7. **TWR Cash Flow:** `CF_t = Deposit_t - Withdrawal_t`, `twr_t = (Equity_t - CF_t) ÷ Equity_{t-1} - 1`, `W_t = W_{t-1} × (1 + twr_t)`.

---

## 3. Phân loại bổ sung thuộc Group I

- **Dependencies:** `pytest 9.2.0` đã cài sẵn; `coverage`, `pytest-cov`, `hypothesis` chưa cài trên môi trường hiện tại. Group I bổ sung `testing/property_testing.py` (dùng `np.random.Generator(PCG64)` có seed), `testing/coverage_runner.py` (ưu tiên `coverage.py` hoặc runtime tracer CPython thực tế, không giả lập tĩnh), và `testing/gate05_report.py`.
- **Chưa có trong thư mục `tests/` trước Group I:** Golden Fixtures tính tay độc lập (`tests/fixtures/`), Edge-Case Matrix tổng hợp (`test_edge_cases_matrix.py`), Property-Based 12 bất biến (`test_financial_invariants_property.py`), Full Lifecycle Traceability A–H (`test_full_lifecycle_traceability.py`), Module Completeness Manifest (`test_module_completeness.py`), Multi-Layer Determinism (`test_determinism_suite.py`), tài liệu `docs/API_AND_STRATEGY_GUIDE.md` và kiểm thử tài liệu (`test_documentation_examples.py`).
