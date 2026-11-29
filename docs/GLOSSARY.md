# Từ điển Thuật ngữ Chuyên ngành — Quant Backtester

Tài liệu này tổng hợp đầy đủ các thuật ngữ định lượng (Quantitative Finance), giao dịch (Trading), kế toán sổ cái (Portfolio Accounting), quản trị rủi ro (Risk Management), kiểm định mô hình (Validation) và kỹ thuật hệ thống được sử dụng xuyên suốt trong dự án `quant_backtester` (Nhóm A–J).

---

## Mục lục

1. [Dữ liệu Thị trường & Cấu trúc Nến (Market Data)](#1-dữ-liệu-thị-trường--cấu-trúc-nến-market-data)
2. [Chiến lược & Chỉ báo Kỹ thuật (Strategies & Indicators)](#2-chiến-lược--chỉ-báo-kỹ-thuật-strategies--indicators)
3. [Lệnh, Khớp lệnh & Chi phí Giao dịch (Orders & Execution)](#3-lệnh-khớp-lệnh--chi-phí-giao-dịch-orders--execution)
4. [Danh mục, Vị thế & Sổ cái (Portfolio & Accounting)](#4-danh-mục-vị-thế--sổ-cái-portfolio--accounting)
5. [Quản trị Rủi ro & Ký quỹ (Risk Management & Margin)](#5-quản-trị-rủi-ro--ký-quỹ-risk-management--margin)
6. [Phân tích Hiệu suất & Thống kê (Analytics & Performance)](#6-phân-tích-hiệu-suất--thống-kê-analytics--performance)
7. [Kiểm định Toàn vẹn & Chống Overfitting (Validation — Gate 04)](#7-kiểm-định-toàn-vẹn--chống-overfitting-validation--gate-04)
8. [Kiến trúc Hệ thống & Vận hành (Engine, Testing & Runtime)](#8-kiến-trúc-hệ-thống--vận-hành-engine-testing--runtime)

---

## 1. Dữ liệu Thị trường & Cấu trúc Nến (Market Data)

- **OHLC (Open – High – Low – Close):** 4 mức giá cơ bản của một cây nến (bar) trong một khung thời gian: giá mở cửa (`open`), giá cao nhất (`high`), giá thấp nhất (`low`), giá đóng cửa (`close`).
- **Bar / Candle (Nến):** Đơn vị thời gian rời rạc của dữ liệu thị trường (ví dụ: M15, H1, D1). Engine xử lý mô phỏng theo từng bar.
- **Timeframe (Khung thời gian):** Chu kỳ của mỗi cây nến (ví dụ: `M1`, `M5`, `M15`, `H1`, `H4`, `D1`), dùng để quy đổi số nến mỗi năm (`bars_per_year`) khi tính các chỉ số năm hóa.
- **QuoteBar:** Đại diện đầy đủ 2 chiều giá **Bid** và **Ask** tại một cây nến (`bid_open/high/low/close` và `ask_open/high/low/close`), được tạo từ dữ liệu OHLC thông qua `SpreadModel`.
- **Bid Price (Giá mua vào của thị trường / Giá bán ra của trader):** Mức giá trader nhận được khi thực hiện lệnh bán (`SELL`).
- **Ask Price (Giá bán ra của thị trường / Giá mua vào của trader):** Mức giá trader phải trả khi thực hiện lệnh mua (`BUY`). Luôn thỏa mãn `Ask ≥ Bid`.
- **Mid Price (Giá trung bình):** Giá nằm giữa Bid và Ask: `Mid = (Bid + Ask) ÷ 2`.
- **Instrument (Công cụ tài chính / Mã giao dịch):** Tài sản được giao dịch (ví dụ `XAUUSD`), đi kèm thông số hợp đồng trong `InstrumentConfig`:
  - **Base Currency / Quote Currency:** Đồng tiền cơ sở / đồng tiền định giá (ví dụ trong `XAUUSD`, `XAU` là base, `USD` là quote).
  - **Lot (Lô giao dịch):** Đơn vị khối lượng tiêu chuẩn đặt lệnh, bị ràng buộc bởi `min_lot`, `max_lot` và bước nhảy `lot_step`.
  - **Contract Size (Kích thước hợp đồng):** Số lượng đơn vị tài sản cơ sở trên 1 lot (ví dụ `100.0` oz/lot cho vàng).
  - **Units (Số đơn vị tài sản):** Khối lượng quy đổi ra đơn vị cơ sở: `units = lots × contract_size`.
  - **Point Size (Kích thước 1 point):** Bước biến động giá nhỏ nhất cấu hình cho mã (`point_size`, ví dụ `0.01`), dùng để quy đổi `spread_points` sang giá.
- **Trading Calendar (Lịch giao dịch):** Quy tắc xác định phiên giao dịch, ngày nghỉ, cuối tuần và phát hiện nến bị thiếu (`MissingCandleDetector`).
- **Multi-Asset Feed:** Bộ cấp dữ liệu đồng bộ nhiều mã tài sản theo trục thời gian chung (`MultiAssetDataFeed`).

---

## 2. Chiến lược & Chỉ báo Kỹ thuật (Strategies & Indicators)

- **StrategyMode:** Hai chế độ chạy chiến lược trong `strategies/base.py`:
  - **VECTORIZED:** Chiến lược tính sẵn toàn bộ cột tín hiệu trên cả DataFrame trước khi vòng lặp engine chạy (`generate_signals()`).
  - **EVENT_DRIVEN:** Chiến lược tính và phát tín hiệu từng cây nến một trong vòng lặp (`on_bar()`), phù hợp với logic phụ thuộc trạng thái lệnh/vị thế hiện tại.
- **Causal Indicator (Chỉ báo nhân quả):** Chỉ báo chỉ sử dụng dữ liệu từ quá khứ đến hiện tại (`≤ t`), tuyệt đối không dùng dữ liệu tương lai (`> t`).
- **Warm-up Period (Giai đoạn làm nóng):** Số lượng nến tối thiểu ban đầu (`warmup_period`) cần thiết để các chỉ báo (như EMA, SMA, ADX, Donchian) hội tụ ổn định. Trong giai đoạn này engine chỉ cập nhật trạng thái mà chưa cho phép vào lệnh giao dịch.
- **Signal (`SignalType`):** Tín hiệu giao dịch thuần túy do chiến lược phát ra: `LONG` (mua), `SHORT` (bán khống), `EXIT_LONG`, `EXIT_SHORT`, `EXIT_ALL`, `FLAT` (không hành động), kèm độ mạnh `strength ∈ [0.0, 1.0]`.
- **SignalTranslator:** Thành phần dịch từ `Signal` (ý định trừu tượng của chiến lược) + trạng thái vị thế hiện tại sang `OrderIntent` cụ thể, áp dụng `ReversePolicy`.
- **ReversePolicy (Chính sách đảo chiều):** Cách xử lý khi đang giữ vị thế (ví dụ LONG) mà nhận được tín hiệu ngược chiều (SHORT):
  - `IGNORE`: Bỏ qua tín hiệu ngược chiều, giữ nguyên vị thế hiện tại.
  - `REVERSE`: Đóng vị thế hiện tại trước (`STRATEGY_EXIT`), sau đó mở vị thế ngược chiều (`STRATEGY_ENTRY`).
- **Mean Reversion (Hồi quy về trung bình):** Chiến lược giả định giá lệch quá xa khỏi đường trung bình động (ví dụ vượt dải Bollinger / `std_multiplier` độ lệch chuẩn, hoặc RSI quá mua/quá bán) sẽ có xu hướng quay lại mức trung bình (`MeanReversionStrategy`).
- **Trend Following (Theo xu hướng):** Chiến lược đi theo hướng thị trường đang di chuyển bằng giao cắt trung bình động (`EmaTrendStrategy`).
- **Breakout (Phá vỡ):** Chiến lược vào lệnh khi giá phá vỡ biên trên/dưới của vùng tích lũy trong `N` phiên gần nhất (`DonchianBreakoutStrategy`).
- **Các chỉ báo tích hợp (`strategies/indicators.py`):**
  - **SMA (Simple Moving Average):** Trung bình trượt giản đơn qua `period` nến.
  - **EMA (Exponential Moving Average):** Trung bình trượt hàm mũ, đặt trọng số cao hơn cho giá gần nhất.
  - **True Range (TR) & ATR (Average True Range):** Đo độ biến động thực tế của thị trường (bao gồm cả khoảng trống giá Gap từ giá đóng cửa nến trước).
  - **ADX (Average Directional Index):** Đo sức mạnh của xu hướng (đi kèm `+DI` và `-DI`), không phân biệt hướng tăng hay giảm.
  - **Donchian Channels:** Kênh giá tạo bởi đỉnh cao nhất (`upper`) và đáy thấp nhất (`lower`) trong `N` nến gần nhất.

---

## 3. Lệnh, Khớp lệnh & Chi phí Giao dịch (Orders & Execution)

- **3-Phase Bar Execution Pipeline (`ExecutionPhase`):** Mô hình xử lý 1 cây nến chia 3 pha tuần tự `OPEN → RANGE → CLOSE` nhằm đảm bảo tính nhân quả và thứ tự khớp lệnh xác định:
  - **OPEN:** Xử lý Gap SL/TP lúc mở cửa, khớp lệnh thoát chờ từ nến trước, khớp lệnh Market/Marketable Limit.
  - **RANGE:** Kiểm tra SL/TP trong biên độ `[low, high]` và khớp lệnh `LIMIT` / `STOP_MARKET` chờ.
  - **CLOSE:** Hủy lệnh hết hạn, tính Mark-to-Market equity, kiểm tra Stop-Out/Max Drawdown, và cho phép chiến lược phát tín hiệu mới (chỉ có hiệu lực từ nến `i + 1`).
- **OrderType (Loại lệnh):**
  - `MARKET`: Khớp ngay tại giá thị trường khả dụng (lúc mở nến kế tiếp).
  - `LIMIT`: Lệnh chờ mua tại giá ≤ `limit_price` hoặc bán tại giá ≥ `limit_price`.
  - `STOP_MARKET`: Lệnh chờ kích hoạt thành Market khi giá chạm ngưỡng bất lợi/phá vỡ `stop_price`.
- **OrderStatus (Trạng thái lệnh):** Vòng đời lệnh từ `CREATED → PENDING → PARTIALLY_FILLED / FILLED` hoặc kết thúc ở `REJECTED / CANCELLED / EXPIRED`.
- **OrderOrigin (Nguồn gốc lệnh):** Phân biệt lý do tạo lệnh: `STRATEGY_ENTRY`, `STRATEGY_EXIT`, `PROTECTIVE_SL`, `PROTECTIVE_TP`, `END_OF_TEST`.
- **Time in Force (TIF):** Thời hạn hiệu lực của lệnh chờ (`GTC` — Good Till Cancelled, `IOC` — Immediate Or Cancel, `DAY` — hết hạn cuối ngày).
- **Eligible From Bar:** Chỉ số cây nến sớm nhất mà lệnh được phép khớp (`i + 1` đối với tín hiệu sinh ra ở `Close` nến `i`), là cơ chế cốt lõi chặn lookahead bias.
- **Stop Loss (SL) & Take Profit (TP):** Mức giá cắt lỗ và chốt lời bảo vệ gắn với vị thế.
- **Gap Execution (Khớp lệnh nhảy giá):** Khi giá `Open` của nến mới nhảy vọt qua mức SL, TP hoặc Stop Price của lệnh chờ, lệnh được khớp tại giá `Open` thực tế (kèm trượt giá nếu có) thay vì giá đặt lý thuyết.
- **Intrabar Conflict Policy (Xử lý xung đột trong nến):** Quy tắc quyết định khi cả SL và TP cùng nằm trong biên độ `[low, high]` của một nến:
  - `WORST_CASE_SL_FIRST`: Giả định bảo thủ — SL chạm trước (lỗ).
  - `BEST_CASE_TP_FIRST`: Giả định lạc quan — TP chạm trước (lãi).
- **Friction / Transaction Costs (Ma sát & Chi phí giao dịch):**
  - **Spread (`SpreadModel`):** Chênh lệch giữa giá Ask và Bid (`Ask - Bid`).
  - **Fee / Commission (`FeeModel`):** Phí giao dịch tính theo tỷ lệ giá trị (`fee_rate_per_side`) hoặc cố định theo lot (`commission_per_lot`), theo chế độ `PER_SIDE` (mỗi chiều vào/ra) hoặc `ROUND_TURN` (trọn vòng).
  - **Slippage (`SlippageModel`):** Độ trượt giá bất lợi giữa giá kỳ vọng và giá khớp thực tế (`slippage_price` hoặc `slippage_rate`).
- **Fill:** Bản ghi sự kiện một lệnh được khớp (toàn bộ hoặc một phần) với giá khớp, khối lượng, phí, trượt giá và timestamp.
- **Live Boundary (`assert_backtest_execution_only`):** Hàng rào bảo vệ đảm bảo module khớp lệnh mô phỏng không vô tình gọi nhầm sang cổng giao dịch thật (`LiveBrokerGateway`).

---

## 4. Danh mục, Vị thế & Sổ cái (Portfolio & Accounting)

- **Account:** Quản lý tiền mặt (`balance`), đồng tiền cơ sở (`base_currency` / `account_currency`) và sổ cái dòng tiền.
- **Balance vs. Equity:**
  - **Balance (Số dư thực hiện):** Tiền mặt hiện có sau các lệnh đã đóng và phí đã trừ (không tính lãi/lỗ tạm tính của lệnh đang mở).
  - **Equity (Vốn chủ sở hữu):** Giá trị ròng tức thời của tài khoản: `Equity = Balance + Unrealized PnL`.
- **Position (Vị thế):** Trạng thái nắm giữ hiện tại của một mã tài sản (`LONG` khi `units > 0`, `SHORT` khi `units < 0`, `FLAT` khi `units = 0`).
- **PositionMode (Chế độ quản lý vị thế):**
  - `NETTING_SINGLE`: Mỗi mã chỉ giữ tối đa 1 vị thế ròng duy nhất tại một thời điểm (không nhồi lệnh).
  - `NETTING_SCALE_IN`: Cho phép vào thêm lệnh cùng chiều (scale-in / trung bình giá) để gộp vào vị thế ròng hiện tại.
- **EntryContribution & TradeAllocation:** Theo dõi từng phần khối lượng vào lệnh (các lần fill) và phân bổ khớp cặp khi đóng vị thế (tính `Realized PnL` chính xác cho từng phần).
- **Realized PnL vs. Unrealized PnL:**
  - **Realized PnL (Lãi/lỗ đã thực hiện):** Lãi/lỗ chốt được khi đóng (một phần hoặc toàn bộ) vị thế, đã cộng/trừ vào `Balance`.
  - **Unrealized PnL (Lãi/lỗ thả nổi):** Lãi/lỗ tạm tính của vị thế đang mở theo giá thị trường hiện tại (Mark-to-Market).
- **Mark-to-Market (MTM):** Định giá lại toàn bộ vị thế đang mở theo giá đóng cửa (`Close`) của mỗi cây nến để tính `Equity` chính xác.
- **Ledger (Sổ cái kế toán):** Bảng ghi bất biến mọi bút toán dòng tiền (`INITIAL_DEPOSIT`, `REALIZED_PNL`, `FEE`, `COMMISSION`, v.v.) giúp đối soát số dư cuối kỳ.
- **Accounting Reconciliation (Đối soát kế toán — Gate 03):** Kiểm tra các bất biến tài chính (`Portfolio.reconcile()` và `reconcile_report_accounting()`), đảm bảo `Initial Balance + Σ Cash Flows = Final Balance`, không có tiền bị thất thoát hay sinh ra vô căn cứ.
- **TradeRecord:** Bản ghi một giao dịch hoàn chỉnh (từ lúc mở đến lúc đóng vị thế) gồm giá vào/ra, khối lượng, phí, PnL gộp/ròng, thời gian giữ lệnh, MAE/MFE hoặc R-multiple.

---

## 5. Quản trị Rủi ro & Ký quỹ (Risk Management & Margin)

- **Position Sizing (`SizingMode`):** Phương pháp tính khối lượng vào lệnh (`BasePositionSizer`):
  - `FIXED_LOT`: Luôn đánh một khối lượng lot cố định.
  - `RISK_BASED`: Tính lot động sao cho nếu chạm SL, số tiền lỗ không vượt quá ngân sách rủi ro (`risk_per_trade_pct` hoặc `risk_per_trade_amount` tính trên `EQUITY` hoặc `BALANCE`).
- **Per-Trade Risk Cap:** Trần rủi ro tối đa cho phép trên mỗi giao dịch đơn lẻ (`max_risk_per_trade_pct`, `max_risk_per_trade_amount`).
- **Notional Value (Giá trị danh nghĩa):** Tổng giá trị thị trường của vị thế: `Notional = |units| × price` (quy đổi về `account_currency`).
- **Exposure Limits (`ExposureMonitor`):** Giới hạn tổng mức độ phơi nhiễm rủi ro theo lot hoặc notional trên từng mã (`max_symbol_lots`, `max_symbol_notional`) và trên toàn tài khoản (`max_account_lots`, `max_account_notional`).
- **Daily Loss Limit (`DailyLossMonitor`):** Ngưỡng lỗ tối đa cho phép trong một ngày giao dịch (`max_daily_loss_pct` / `max_daily_loss_amount`); chạm ngưỡng sẽ kích hoạt tạm dừng giao dịch trong ngày.
- **Drawdown Circuit Breaker (`DrawdownMonitor`):** Ngắt mạch khẩn cấp khi mức sụt giảm tài khoản vượt ngưỡng (`max_drawdown_pct` / `max_drawdown_amount`). Có thể cấu hình `liquidate_on_max_drawdown=True` để cưỡng chế thanh lý toàn bộ vị thế đang mở.
- **Leverage & Margin (`LeverageMarginModel`):**
  - **Leverage (Đòn bẩy):** Tỷ lệ giữa giá trị danh nghĩa vị thế và vốn ký quỹ yêu cầu (ví dụ `100.0` tức 1:100).
  - **Used Margin (Ký quỹ đang dùng):** Số tiền bị phong tỏa để duy trì các vị thế đang mở (và lệnh chờ nếu `reserve_margin_for_pending_orders=True`).
  - **Free Margin (Ký quỹ khả dụng):** `Free Margin = Equity - Used Margin`.
  - **Margin Level (%):** `Margin Level = (Equity ÷ Used Margin) × 100%`.
  - **Margin Call:** Mức cảnh báo khi `Margin Level ≤ margin_call_level_pct`.
  - **Stop-Out (Cưỡng chế thanh lý):** Khi `Margin Level ≤ stop_out_level_pct`, engine tự động đóng dần các vị thế đang mở tại pha `CLOSE` để giải phóng ký quỹ.
- **Correlation Risk (`CorrelationRiskMonitor`):** Kiểm soát rủi ro tập trung khi mở nhiều vị thế trên các mã có hệ số tương quan cao (`correlation_threshold`, `max_correlated_positions`, `max_correlated_notional`).
- **Trading Halt (`TradingHaltManager`):** Trạng thái khóa giao dịch (tạm thời hoặc vĩnh viễn) khi vi phạm luật rủi ro, kèm lý do (`HaltReason`) và nhật ký kiểm toán (`RiskAuditLog`).

---

## 6. Phân tích Hiệu suất & Thống kê (Analytics & Performance)

- **Simple Return / Log Return / TWR (Time-Weighted Return):**
  - **Simple Return:** Tỷ suất sinh lời đơn từng kỳ: `r_t = (E_t ÷ E_{t-1}) - 1`.
  - **Log Return:** Tỷ suất sinh lời logarit: `ln(E_t ÷ E_{t-1})`, có tính chất cộng dồn theo thời gian.
  - **TWR:** Lợi suất theo trọng số thời gian, loại bỏ nhiễu do nạp/rút vốn (nếu có).
- **Wealth Index:** Chuỗi tăng trưởng tài sản chuẩn hóa bắt đầu từ `1.0` (hoặc `100`).
- **CAGR (Compound Annual Growth Rate):** Tốc độ tăng trưởng kép hàng năm của tài khoản.
- **Annualized Volatility:** Độ biến động năm hóa của chuỗi lợi suất: `σ_bar × √(bars_per_year)`.
- **Sharpe Ratio:** Tỷ suất lợi nhuận vượt trội (so với lãi suất phi rủi ro `risk_free_rate_annual`) trên mỗi đơn vị biến động tổng: `(R_p - R_f) ÷ σ_p`.
- **Downside Deviation & Sortino Ratio:** Tương tự Sharpe Ratio nhưng chỉ dùng độ lệch chuẩn của các kỳ **lỗ** (dưới ngưỡng mục tiêu), không phạt biến động tăng giá.
- **Drawdown & Underwater Curve:**
  - **Drawdown:** Mức sụt giảm tính từ đỉnh cao nhất lịch sử (`Peak`) đến điểm hiện tại: `(Peak - Current) ÷ Peak`.
  - **Max Drawdown (MDD):** Mức sụt giảm lớn nhất từ đỉnh xuống đáy (`Valley`) trong toàn bộ giai đoạn backtest.
  - **Drawdown Episode:** Một chu kỳ sụt giảm hoàn chỉnh gồm `Peak → Valley → Recovery` (thời điểm hồi phục lại đỉnh cũ) và thời lượng (`duration`).
- **Calmar Ratio:** Tỷ số giữa lợi suất năm hóa (CAGR) và mức sụt giảm tối đa: `CAGR ÷ Max Drawdown`.
- **Return Distribution Metrics:**
  - **Skewness (Độ lệch):** Đo tính bất đối xứng của phân phối lợi suất (lệch dương: đuôi lãi dài; lệch âm: đuôi lỗ dài).
  - **Kurtosis (Độ nhọn):** Đo độ dày của phần đuôi (fat tails) — rủi ro xuất hiện biến cố cực đoan.
- **Trade-Level Metrics (`trade_analysis.py`):**
  - **Win Rate:** Tỷ lệ phần trăm số lệnh có lãi.
  - **Profit Factor:** `Tổng lãi gộp của các lệnh thắng ÷ |Tổng lỗ gộp của các lệnh thua|`.
  - **Payoff Ratio (Avg Win / Avg Loss):** Tỷ lệ lãi trung bình trên lỗ trung bình.
  - **Expectancy (Kỳ vọng toán học):** Số tiền lãi/lỗ kỳ vọng trung bình trên mỗi lệnh.
  - **R-Multiple:** Lãi/lỗ của một lệnh quy đổi theo đơn vị rủi ro ban đầu `1R` (khoảng cách từ Entry đến SL).
  - **SQN (System Quality Number):** Chỉ số đánh giá chất lượng hệ thống của Van Tharp: `√N × (Mean_R ÷ Std_R)`.
  - **Win/Loss Streaks:** Chuỗi thắng liên tiếp và chuỗi thua liên tiếp dài nhất.
- **Benchmark (So sánh chuẩn):** Đường cơ sở để đối chiếu hiệu quả chiến lược, mặc định là **Buy & Hold** (`build_buy_and_hold_benchmark`) hoặc chuỗi ngoài (`prepare_external_benchmark`), tính kèm **Alpha**, **Beta**, **Information Ratio**, **Tracking Error**.

---

## 7. Kiểm định Toàn vẹn & Chống Overfitting (Validation — Gate 04)

- **Lookahead Bias (Lỗi nhìn trước tương lai):** Lỗi nghiêm trọng khi chiến lược hoặc engine sử dụng thông tin chưa xảy ra tại thời điểm ra quyết định. Được kiểm tra bằng `verify_no_lookahead()` (cắt tiền tố dữ liệu và làm nhiễu tương lai để xem tín hiệu quá khứ có bị thay đổi không) và `audit_order_eligibility()`.
- **Warmup Boundary Verification (`verify_warmup_boundary`):** Kiểm tra đảm bảo không có lệnh nào được khớp hoặc phát tín hiệu sai quy tắc trước mốc `effective_trade_start`.
- **In-Sample (IS) & Out-of-Sample (OOS):** Chia dữ liệu theo trình tự thời gian thành tập huấn luyện/tối ưu (`IS / Train`) và tập kiểm thử mù (`OOS / Test`) để đánh giá khả năng tổng quát hóa.
- **Walk-Forward Optimization / Analysis (`WalkForwardMode`):** Kiểm định trượt theo thời gian qua nhiều fold (`IS → OOS` nối tiếp):
  - **ROLLING:** Cửa sổ Train có độ dài cố định trượt tịnh tiến về phía trước.
  - **ANCHORED (Expanding):** Điểm bắt đầu Train cố định từ đầu dữ liệu, cửa sổ Train mở rộng dần qua từng fold.
- **Determinism & Reproducibility (Tính xác định & Tái lập):** Chạy lại cùng dữ liệu, cấu hình, chiến lược và `random_seed` phải cho ra kết quả giống hệt nhau từng bit (kiểm tra qua SHA-256 `compute_input_fingerprint` và `compute_result_fingerprint`).
- **Friction Stress Test (`run_friction_stress_test`):** Nhân hệ số chi phí (Spread, Fee, Slippage) lên `0x, 1x, 2x...` để kiểm tra độ bền chiến lược và ước lượng **Break-even Multiplier** (hệ số chi phí mà tại đó chiến lược hòa vốn).
- **Parameter Stability (`parameter_stability.py`):** Quét lưới tham số (`run_parameter_grid`) để xem hiệu suất có ổn định trên một vùng tham số rộng hay chỉ đẹp tại một điểm nhọn cô lập (dấu hiệu overfitting).
- **Market Regime Analysis (`regime_analysis.py`):** Phân tích hiệu suất chiến lược tách biệt theo từng trạng thái thị trường (ví dụ: Uptrend / Downtrend / Sideways, hoặc Biến động cao / Biến động thấp).
- **Overfitting & Multiple Testing (`overfitting.py`):**
  - **PSR (Probabilistic Sharpe Ratio):** Xác suất Sharpe Ratio thực của chiến lược lớn hơn một ngưỡng chuẩn (có tính đến Skewness, Kurtosis và độ dài mẫu).
  - **DSR (Deflated Sharpe Ratio):** Phiên bản điều chỉnh của PSR khi đã thử nghiệm qua nhiều tổ hợp tham số (`N` trials), chống sai lệch do chọn mẫu tốt nhất (selection bias / data snooping).

---

## 8. Kiến trúc Hệ thống & Vận hành (Engine, Testing & Runtime)

- **Gate 03 / Gate 04 / Gate 05:** Các cổng nghiệm thu chất lượng của dự án:
  - **Gate 03:** Đối soát kế toán sổ cái (`analytics/accounting.py`).
  - **Gate 04:** Bộ kiểm định tính toàn vẹn khoa học dữ liệu & chống overfitting (`validation/integrity_report.py`).
  - **Gate 05:** Bộ kiểm thử chất lượng phần mềm (`testing/gate05_report.py`).
- **Golden Hand-Calculated Tests:** Các test case có kết quả được tính tay chính xác từng con số làm chuẩn đối chiếu tuyệt đối cho engine.
- **Property-Based Invariants (`testing/property_testing.py`):** Kiểm thử tự động với nhiều bộ dữ liệu ngẫu nhiên có seed cố định để chứng minh các bất biến toán học/tài chính luôn đúng (ví dụ: không âm vốn, sổ cái khớp số dư, không lookahead).
- **Registry Pattern (`StrategyRegistry`, `ExecutionModelRegistry`):** Cơ chế đăng ký và tra cứu chiến lược hoặc mô hình khớp lệnh theo tên chuỗi (phục vụ CLI, config JSON, và mở rộng plugin).
- **BacktestEventHooks (`runtime/hooks.py`):** Hệ thống lắng nghe sự kiện chỉ đọc (Order, Fill, Trade, Equity) mà không làm biến đổi trạng thái bên trong engine.
- **StructuredLogger (`runtime/logging.py`):** Ghi log sự kiện có cấu trúc JSON phục vụ truy vết (`run_id`, `bar_index`, `order_id`).
- **ParallelBacktestRunner (`runtime/parallel.py`):** Chạy nhiều job backtest song song (hữu ích cho grid search / batch experiments).
- **Headless API (`BacktestService` trong `runtime/api.py`):** Giao diện lập trình thuần dữ liệu (`BacktestRequest` → `BacktestResponse`) tách khỏi CLI/UI, sẵn sàng tích hợp vào backend hoặc web API.
- **Artifact Bundle (`results/exporter.py`, `results/serializer.py`):** Đóng gói và xuất toàn bộ cấu hình, metadata phiên bản, chuỗi equity, trades, orders, metrics ra file JSON/CSV để lưu trữ hoặc tái hiện lại.
