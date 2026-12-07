# Quant Backtester (V1.0–V2.0)

Framework kiểm thử chiến lược giao dịch định lượng theo kiến trúc mô-đun **A–J (84/84 tiêu chí hoàn thành)**, tách biệt hoàn toàn logic tín hiệu (`Strategy`) khỏi mô phỏng khớp lệnh (`Execution`), quản lý tài khoản/sổ cái (`Portfolio & Ledger`), quản trị rủi ro (`Risk`), phân tích hiệu suất (`Analytics`), kiểm định toàn vẹn (`Validation`) và vận hành mở rộng (`Runtime & Results`).

---

## 1. Kiến trúc tổng thể (Nhóm A – J)

- **Group A – Core Engine:** `BacktestEngine` (`engine.py`) điều phối vòng lặp 3 pha (`OPEN → RANGE → CLOSE`), `EngineConfig` / `BacktestConfig` (`config.py`), `BacktestResult` (`models/result.py`).
- **Group B – Market Data:** `DataValidator`, `MarketData`, `SingleAssetDataFeed`, `MultiAssetDataFeed`, `TradingCalendar`, `MissingCandleDetector` (`data/`).
- **Group C – Strategy Interface:** `Strategy` (`VECTORIZED`, `EVENT_DRIVEN`, `BOTH`), `ParameterSchema`, `SignalTranslator`, `StrategyRegistry`, thư viện chỉ báo nhân quả (`indicators.py`) và bộ 15 chiến lược tích hợp sẵn thuộc 7 trường phái: `MeanReversionStrategy`, `EmaTrendStrategy`, `DonchianBreakoutStrategy`, `RsiBollingerRangeStrategy`, `SupportResistanceBoxStrategy`, `MacdRocMomentumStrategy`, `VolatilitySqueezeMomentumStrategy`, `AtrVolumeBreakoutStrategy`, `PendingStopBreakoutStrategy`, `EmaRsiPullbackStrategy`, `LimitEmaPullbackStrategy`, `GapFadeStrategy`, `GapAndGoStrategy`, `VwapEmaScalperStrategy`, `WickRejectionScalperStrategy` (`strategies/`).
- **Group D – Order & Execution:** `OrderManager`, `StandardExecutionModel`, `ExecutionModelRegistry`, `LiveBrokerGateway` boundary, `SpreadModel`, `FeeModel`, `SlippageModel`, Gap & Intrabar SL/TP (`execution/`).
- **Group E – Portfolio & Account:** `Account`, `Ledger`, `Position` (`NETTING_SINGLE`, `NETTING_SCALE_IN`), `EntryContribution`, `TradeAllocation`, `TradeRecord`, 7 bất biến `Portfolio.reconcile()` (`portfolio/`).
- **Group F – Risk Management:** Risk-based Position Sizing, Risk Cap, Daily Loss Limit, Max Drawdown Circuit Breaker, Exposure, Margin/Leverage, Correlation & Trading Halt (`risk/`).
- **Group G – Analytics:** Ledger Cash-Flow & Gate 03 Reconciliation, TWR Returns, Drawdown Episodes, Sharpe/Sortino/Calmar, R-Multiple/SQN, Benchmark & Period/Regime Breakdown (`analytics/`).
- **Group H – Validation (Gate 04):** Anti-Lookahead (`H1`), Warm-up Guard (`H2`), IS/OOS Split (`H3`), Rolling/Anchored Walk-Forward (`H4`), Determinism & SHA-256 Fingerprints (`H5`), Friction Stress Test (`H6`), Parameter Stability (`H7`), Market Regimes (`H8`), PSR/DSR/Overfitting (`H9`).
- **Group I – Quality & Testing (Gate 05):** Golden Hand-Calculated Tests (`I3`), Edge-Case Matrix (`I4`), 12 Seeded Property Invariants (`I5`), Multi-Layer Determinism (`I6`), Core Coverage Report (`I7`), Docs & Examples (`I8`).
- **Group J – Extensibility & Production Readiness:** `StrategyRegistry` & `ExecutionModelRegistry` (`J1`), Read-Only `BacktestEventHooks` (`J2`), JSON `StructuredLogger` (`J3`), Config/Result/Trade Serialization & Bundle Export (`J4`), `ParallelBacktestRunner` (`J5`), Headless `BacktestService` API (`J6`), `VersionInfo` & Data Fingerprinting (`J7`), Strict Live Execution Boundary (`J8`).
- **Regime-Adaptive Meta-Strategy (`regime/`):** `CausalRegimeDetector` (nhận diện đa đặc trưng kèm Hysteresis chống nhiễu), `RegimeStrategyTrainer` (huấn luyện song song In-Sample trên 15 chiến lược & xuất `RegimePolicyMap` JSON), `RegimeAdaptiveStrategy` (tự động đổi chiến lược theo thị trường kèm `HOLD_UNTIL_EXIT`/`CLOSE_ON_SWITCH`), và `run_regime_adaptive_walk_forward` kiểm chứng OOS.

---

## 2. Cấu trúc thư mục

```text
quant_backtester/
├── config.py                  # Account, Instrument, Spread, Fee, Slippage, Risk, Analytics Config
├── engine.py                  # BacktestEngine (3-Phase Bar Execution Pipeline)
├── versioning.py              # Engine/Config/Result Schema Version & Data SHA-256 Fingerprint
├── walk_forward.py            # Wrapper tương thích ngược sang validation/walk_forward.py
├── run_backtest.py            # CLI chạy backtest mẫu
├── models/                    # Signal, Order, Fill, QuoteBar, TradeRecord, BacktestResult
├── data/                      # Loader, Validator, MarketData, DataFeed, TradingCalendar
├── strategies/                # Strategy ABC, Parameters, Registry, Translator, MeanReversion
├── execution/                 # OrderManager, StandardExecutionModel, Registry, Live Boundary
├── portfolio/                 # Account, Ledger, Position, Portfolio
├── risk/                      # Sizing, Monitors, Margin, Halt, SimpleRiskManager
├── analytics/                 # Accounting, Returns, Drawdown, Performance, TradeAnalysis, Benchmark
├── validation/                # Lookahead, Warmup, IS/OOS, Walk-Forward, Stress, Stability, Regime, Overfitting
├── results/                   # JSON/CSV Serializer & Artifact Bundle Exporter/Loader
├── runtime/                   # Event Hooks, Structured Logger, Parallel Runner, Headless API
├── testing/                   # Property-based Invariants, Core Coverage Runner, Gate 05 Report
├── docs/                      # API_AND_STRATEGY_GUIDE.md
├── examples/                  # Dữ liệu mẫu, RSIMeanReversionExample & run_full_workflow_example.py
└── tests/                     # Bộ kiểm thử unit, integration và golden fixtures
```

---

## 3. Cài đặt & Chạy kiểm thử

Đặt terminal tại thư mục gốc chứa `quant_backtester/` (`d:\Work\Quant`):

```bash
pip install -r quant_backtester/requirements.txt
pip install pytest
```

### Chạy ví dụ & CLI

```bash
python -m quant_backtester.examples.run_full_workflow_example
python -m quant_backtester.examples.run_trend_trading_example
python -m quant_backtester.examples.run_range_trading_example
python -m quant_backtester.examples.run_momentum_trading_example
python -m quant_backtester.examples.run_breakout_trading_example
python -m quant_backtester.examples.run_pullback_trading_example
python -m quant_backtester.examples.run_gap_trading_example
python -m quant_backtester.examples.run_scalping_trading_example
python -m quant_backtester.examples.run_regime_adaptive_example
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --walk-forward
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy ema_trend --param fast_period=15 --param slow_period=45 --reverse-policy REVERSE
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy rsi_bollinger_range --param window=20 --param adx_max_threshold=25
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy macd_momentum --param fast_period=12 --param slow_period=26 --param roc_threshold=0.25
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy atr_volume_breakout --param lookback_period=20 --param min_candle_atr=1.1
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy ema_rsi_pullback --param fast_period=20 --param slow_period=50 --param rsi_period=3
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy gap_fade --param min_gap_atr=0.5 --param max_gap_atr=3.0
python -m quant_backtester.run_backtest quant_backtester/examples/sample_ohlc.csv --strategy vwap_ema_scalper --param fast_period=5 --param slow_period=13
```

### Chạy bộ kiểm thử (Gate 05)

```bash
# Toàn bộ kiểm thử (Unit + Integration A-I)
pytest quant_backtester/tests -q

# Các nhóm kiểm thử trọng tâm Group I
pytest quant_backtester/tests/unit/test_golden_hand_calculated.py -v
pytest quant_backtester/tests/integration/test_edge_cases_matrix.py -v
pytest quant_backtester/tests/unit/test_financial_invariants_property.py -v
pytest quant_backtester/tests/integration/test_full_lifecycle_traceability.py -v
pytest quant_backtester/tests/integration/test_determinism_suite.py -v
pytest quant_backtester/tests/unit/test_documentation_examples.py -v
```

### Tạo báo cáo Độ phủ Mã nguồn Core (`COVERAGE_REPORT.md`)

```bash
python -m quant_backtester.testing.coverage_runner
```

---

## 4. Tài liệu chi tiết

- Hướng dẫn API và phát triển Strategy mới (11 bước): [docs/API_AND_STRATEGY_GUIDE.md](docs/API_AND_STRATEGY_GUIDE.md)
- Báo cáo kiểm toán hợp đồng: [GROUP_I_AUDIT.md](GROUP_I_AUDIT.md)
- Đặc tả kiến trúc & Checklist nghiệm thu: [BACKTEST_CHECKLIST_AND_SPEC.md](BACKTEST_CHECKLIST_AND_SPEC.md)
- Báo cáo độ phủ phần Core: [COVERAGE_REPORT.md](COVERAGE_REPORT.md)

---

## Giao Diện Web Terminal (`QuantBacktester Pro`)

Hệ thống tích hợp sẵn Web UI (OLED Dark Mode, TradingView Lightweight Charts, kết nối toàn bộ 15 chiến lược, Regime Auto-Bot và Walk-Forward OOS) chạy trực tiếp trên Flask:

```powershell
$env:PYTHONPATH="."; python -m quant_backtester.web --host 127.0.0.1 --port 5000
```

Mở trình duyệt tại `http://127.0.0.1:5000` để sử dụng 5 màn hình: **Backtest Lab**, **Regime Auto-Bot**, **Walk-Forward OOS**, **15 Chiến Lược**, và **Lịch Sử Chạy**.

