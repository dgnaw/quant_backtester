# Quant Backtester – API Reference & Strategy Development Guide (V1.0–V1.1)

Tài liệu kỹ thuật hướng dẫn kiến trúc, API chuẩn hóa giữa các phân hệ A–I và quy trình từng bước phát triển, kiểm thử và kiểm định một chiến lược giao dịch trên `quant_backtester`.

---

## Phần A – Kiến trúc Tổng thể (Architecture A–I)

Hệ thống được phân tách trách nhiệm chặt chẽ qua 9 phân hệ:

1. **Data Layer (`quant_backtester/data/`):** Đọc CSV (`load_ohlc_csv`), đóng gói metadata (`MarketData`), kiểm tra toàn vẹn dữ liệu OHLCV (`DataValidator`), phát hiện nến khuyết tách biệt kỳ nghỉ (`MissingCandleDetector`, `TradingCalendar`), và cung cấp dữ liệu tuần tự chống Lookahead (`SingleAssetDataFeed`, `MultiAssetDataFeed`).
2. **Strategy Layer (`quant_backtester/strategies/`):** Giao diện trừu tượng `Strategy` hỗ trợ `VECTORIZED`, `EVENT_DRIVEN`, `BOTH`; định nghĩa tham số `ParameterSchema`, ngữ cảnh chỉ đọc `StrategyContext`, bộ chuyển đổi `SignalTranslator` và `StrategyRegistry`.
3. **Execution Layer (`quant_backtester/execution/`):** Quản lý vòng đời lệnh `OrderManager` (`CREATED → PENDING → FILLED / CANCELLED / EXPIRED / REJECTED`), khớp lệnh 3 pha trên mỗi nến (`StandardExecutionModel`), mô phỏng `SpreadModel`, `FeeModel`, `SlippageModel`, Gap qua SL/TP và `IntrabarConflictPolicy`.
4. **Portfolio & Account Layer (`quant_backtester/portfolio/`):** Quản lý `Account` (Balance, Currency), `Ledger` (sổ cái bất biến), `Position` (`FLAT / LONG / SHORT`, `NETTING_SINGLE / NETTING_SCALE_IN`), `EntryContribution`, `TradeAllocation`, `TradeRecord` và 7 bất biến kế toán `Portfolio.reconcile()`.
5. **Risk Management Layer (`quant_backtester/risk/`):** `SimpleRiskManager`, định cỡ lệnh theo ngân sách rủi ro (`RiskBudgetPositionSizer`), giới hạn lỗ ngày/tổng Drawdown (`DailyLossMonitor`, `DrawdownMonitor`), đòn bẩy và Margin Call/Stop-Out (`LeverageMarginModel`), kiểm soát tương quan, `TradingHaltManager` và `RiskAuditLog`.
6. **Analytics Layer (`quant_backtester/analytics/`):** Kế toán dòng tiền (`summarize_ledger_cash_flows`, đối soát Gate 03 `reconcile_report_accounting`), chuỗi lợi suất TWR (`compute_return_series`), Drawdown & Episodes (`compute_drawdown_series`), Sharpe/Sortino/Calmar/CAGR, phân tích R-Multiple & SQN (`analyze_trades`), Benchmark và phân tích theo kỳ/Regime.
7. **Validation Layer (`quant_backtester/validation/`):** Gate 04 gồm 9 trụ cột (`verify_no_lookahead`, `verify_warmup_boundary`, `run_in_sample_out_of_sample`, `run_walk_forward`, `verify_reproducibility`, `run_friction_stress_test`, `analyze_parameter_stability`, `analyze_market_regimes`, `evaluate_overfitting`, `run_integrity_suite`).
8. **Engine Orchestration (`quant_backtester/engine.py`):** Điều phối vòng lặp sự kiện `BacktestEngine.run()` theo 3 pha trên mỗi nến:
   - **Phase 1 (`OPEN`):** Kiểm tra Gap SL/TP -> Khớp `STRATEGY_EXIT` đang chờ -> Khớp `STRATEGY_ENTRY` (Market / Marketable Limit / Gapped Stop).
   - **Phase 2 (`RANGE`):** Khớp Limit/Stop trong biên độ High/Low -> Đánh giá Protective SL/TP nội nến (tuân thủ `IntrabarConflictPolicy`).
   - **Phase 3 (`CLOSE`):** Hết hạn lệnh theo Time-In-Force -> Kiểm tra Margin Stop-Out / Max Drawdown -> Đánh giá Mark-to-Market Equity -> Gọi Strategy phát tín hiệu đóng nến cho nến kế tiếp (`eligible_from_bar = i + 1`).

---

## Phần B – Strategy Interface

- `Strategy` (alias `BaseStrategy` trong `quant_backtester/strategies/base.py`):
  - `mode: ClassVar[StrategyMode]` nhận `VECTORIZED`, `EVENT_DRIVEN` hoặc `BOTH`.
  - `parameters: ClassVar[tuple[Parameter, ...]]` khai báo schema tham số (kiểu, mặc định, min/max, step, `optimizable`). Sau `__init__`, tham số được khóa bất biến (`_params_locked`).
  - `warmup_period: int` (property): số nến khởi tạo tối thiểu; Engine tự động chặn giao dịch trước `effective_trade_start = max(trade_start, warmup_period)`.
  - `state: dict[str, Any]`: lưu trạng thái nội bộ (tự động reset qua `reset()` trước mỗi lần chạy Engine).
- Chế độ `VECTORIZED`: override `generate_signals(market_data: pd.DataFrame) -> StrategySignals` tạo các cột `entry_signal` (`+1` Long, `-1` Short, `0` None), `exit_long_signal` (`bool`), `exit_short_signal` (`bool`).
- Chế độ `EVENT_DRIVEN`: override `on_bar(bar: pd.Series, context: StrategyContext) -> Signal | list[Signal] | None`. Chỉ đọc dữ liệu quá khứ qua `context.history(n)` và trạng thái vị thế qua `context.position`.
- Có thể truyền trực tiếp `quantity`, `limit_price`, `stop_price`, `stop_loss_price`, `take_profit_price`, `order_type`, `time_in_force`, `expire_after_bars` qua `Signal.metadata["directives"]` (Event-Driven) hoặc các cột cùng tên trên DataFrame (Vectorized).

---

## Phần C – Execution Model

- **Bid/Ask Convention (`QuoteBar`):** Mở `BUY` và đóng `SHORT` khớp theo `Ask`; mở `SELL` và đóng `LONG` khớp theo `Bid`.
- **Slippage:** Áp dụng bất lợi cho `MARKET`, `STOP_MARKET`, `PROTECTIVE_SL` (kể cả `STOP_GAP`) và `END_OF_TEST`. Không áp dụng cho `LIMIT` và `PROTECTIVE_TP`.
- **Commission & Fee:** `PercentageFeeModel` (`|price × units| × fee_rate_per_side`), `FixedCommissionModel` (`PER_SIDE` hoặc `ROUND_TURN`), hoặc `CompositeFeeModel`.
- **Intrabar Conflict Policy:** `WORST_CASE_SL_FIRST` (thận trọng mặc định) hoặc `BEST_CASE_TP_FIRST`.
- **End-of-Test Policy:** `force_close_at_end=True` (tất toán vị thế mở tại Close cuối kỳ và hết hạn Pending Orders) hoặc `False` (`KEEP_OPEN`).

---

## Phần D – Portfolio & Risk Management

- **Position & Trade Traceability:** Mỗi lần mở/nhồi lệnh tạo một `EntryContribution` (lưu `entry_fee` và `initial_risk_amount`). Khi đóng toàn phần hoặc một phần (`Partial Close`), hệ thống tạo `TradeAllocation` theo FIFO và kết xuất `TradeRecord` mang `initial_risk_amount` và `r_multiple = net_pnl ÷ initial_risk_amount`.
- **RiskConfig & RiskManager:**
  - `SizingMode.RISK_BASED`: tính lot sao cho tổng rủi ro dự kiến (khoảng cách SL + phí dự kiến) ≤ `risk_per_trade_pct × Basis` (hoặc `risk_per_trade_amount`), làm tròn xuống theo `lot_step`.
  - Giới hạn lỗ trên từng giao dịch (`max_risk_per_trade_pct`), lỗ ngày (`max_daily_loss_pct`), Drawdown (`max_drawdown_pct`), Exposure (`max_symbol_lots`, `max_account_notional`), Margin (`enable_margin_check`, `margin_call_level_pct`, `stop_out_level_pct`) và Tương quan (`correlation_matrix`).
  - Khi vượt ngưỡng rủi ro, `TradingHaltManager` chặn lệnh tăng rủi ro mới nhưng vẫn cho phép các lệnh đóng hoặc giảm vị thế hợp lệ.

---

## Phần E – Analytics & Validation (Gate 03 & Gate 04)

- **Analytics (`quant_backtester/analytics/`):**
  - `calculate_metrics(result, config, benchmark_data=None)` và `build_analytics_result(result, config)` tính toán bộ chỉ số tài chính chuẩn hóa trên Net PnL và chuỗi lợi suất TWR (khử Deposit/Withdrawal cuối nến).
  - `reconcile_report_accounting()` xác nhận phương trình Gate 03 (`Final_Equity - Initial_Balance - Net_CF == Closed_Trades_Net_PnL + Open_UPnL - Open_Remaining_Entry_Fee`).
- **Validation (`quant_backtester/validation/`):**
  - `verify_no_lookahead()`: kiểm tra Prefix Truncation, Future Perturbation, Order Eligibility và Prefix State Equivalence.
  - `run_in_sample_out_of_sample()`, `run_walk_forward()` (`ROLLING` / `ANCHORED`), `run_friction_stress_test()`, `analyze_parameter_stability()`, `analyze_market_regimes()`, `evaluate_overfitting()` (`PSR`, `DSR`, `WFE`, `Spearman Rank Correlation`) và `run_integrity_suite()` (Gate 04).

---

## Phần F – Quy trình 11 Bước Phát triển Một Strategy Mới

1. Tạo class kế thừa `Strategy` (ví dụ xem `examples/strategies/rsi_mean_reversion_example.py`).
2. Khai báo `name`, `mode` (`VECTORIZED`, `EVENT_DRIVEN` hoặc `BOTH`).
3. Khai báo `parameters: ClassVar[tuple[Parameter, ...]]` với giới hạn, bước nhảy và cờ `optimizable`.
4. Khai báo `@property def warmup_period(self) -> int` bằng đúng số nến lịch sử tối thiểu của chỉ báo dài nhất.
5. Triển khai `_initial_state()` nếu chiến lược dùng trạng thái nội bộ.
6. Triển khai logic tín hiệu trong `generate_signals()` và/hoặc `on_bar()` (tuyệt đối không truy cập giá tương lai hay sửa Balance/Equity).
7. Đăng ký vào `StrategyRegistry` nếu muốn tra cứu theo tên.
8. Viết Unit Test kiểm tra điều kiện vào/ra lệnh, tham số và warm-up.
9. Chạy `verify_no_lookahead(market_data, strategy, config)` để chứng minh không có Look-Ahead Bias và kiểm tra `verify_reproducibility()`.
10. Chạy `BacktestEngine(config).run(market_data, strategy)` và đối soát `accounting_reconciliation`.
11. Chạy `run_walk_forward()` và `run_integrity_suite()` (xem mẫu đầy đủ tại `examples/run_full_workflow_example.py`).
