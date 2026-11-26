"""Ví dụ End-to-End hoàn chỉnh từ Market Data -> Backtest -> Analytics -> Gate 04 Validation."""
from __future__ import annotations

from pathlib import Path
from quant_backtester.analytics import print_report
from quant_backtester.config import (
    AccountConfig,
    AnalyticsConfig,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    RiskConfig,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.data import load_ohlc_csv
from quant_backtester.engine import BacktestEngine
from quant_backtester.examples.strategies.rsi_mean_reversion_example import (
    RSIMeanReversionExample,
)
from quant_backtester.validation import ValidationConfig, run_integrity_suite


def run_example(csv_path: str | Path | None = None) -> dict:
    sample = (
        Path(csv_path)
        if csv_path is not None
        else Path(__file__).resolve().parent / "sample_ohlc.csv"
    )
    market_data = load_ohlc_csv(sample)

    config = EngineConfig(
        account=AccountConfig(initial_balance=10_000.0, base_currency="USD", leverage=100.0),
        instrument=InstrumentConfig(symbol="XAUUSD", lot_size=0.01, contract_size=100.0, point_size=0.01),
        spread=SpreadConfig(spread_price=0.20, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0, commission_per_lot=7.0),
        slippage=SlippageConfig(slippage_price=0.05),
        risk=RiskConfig(stop_loss_pct=0.01, take_profit_pct=0.02, max_drawdown_pct=0.25),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    strategy = RSIMeanReversionExample(period=14, oversold=30.0, overbought=70.0)
    result = BacktestEngine(config).run(market_data, strategy)
    report_text = print_report(result.metrics, title="RSI MEAN REVERSION EXAMPLE REPORT")

    vcfg = ValidationConfig(random_seed=42, sample_step=40, max_lookahead_samples=3, walk_forward_folds=3, min_train_trades=0)
    integrity = run_integrity_suite(
        market_data,
        strategy,
        config,
        vcfg,
        baseline_result=result,
        param_grid={"period": [10, 14], "oversold": [25.0, 30.0]},
        stress_multipliers=(0.0, 1.0, 2.0),
    )
    return {
        "result": result,
        "report_text": report_text,
        "integrity": integrity,
    }


if __name__ == "__main__":
    out = run_example()
    print("Gate 04 Status:", out["integrity"].overall_status.value)
