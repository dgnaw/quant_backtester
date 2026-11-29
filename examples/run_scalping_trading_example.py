"""End-to-End Scalping Workflow: VWAP-EMA Micro-Burst + Wick-Rejection Limit Maker + Friction Stress."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from quant_backtester.analytics import print_report
from quant_backtester.config import (
    AccountConfig,
    AnalyticsConfig,
    EngineConfig,
    FeeConfig,
    InstrumentConfig,
    RiskConfig,
    SizingMode,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.data import load_ohlc_csv
from quant_backtester.engine import BacktestEngine
from quant_backtester.strategies import (
    VwapEmaScalperStrategy,
    WickRejectionScalperStrategy,
)
from quant_backtester.validation import (
    ValidationConfig,
    analyze_market_regimes,
    run_friction_stress_test,
    verify_no_lookahead,
)


def run_scalping_example(
    csv_path: str | Path | None = None,
    *,
    max_bars: int | None = None,
) -> dict[str, Any]:
    sample = (
        Path(csv_path)
        if csv_path is not None
        else Path(__file__).resolve().parent / "sample_ohlc.csv"
    )
    market_data = load_ohlc_csv(sample)
    if max_bars is not None and len(market_data) > int(max_bars):
        market_data = market_data.iloc[: int(max_bars)].reset_index(drop=True)

    config = EngineConfig(
        account=AccountConfig(initial_balance=10_000.0, base_currency="USD", leverage=100.0),
        instrument=InstrumentConfig(
            symbol="XAUUSD",
            lot_size=0.01,
            contract_size=100.0,
            min_lot=0.01,
            max_lot=10.0,
            lot_step=0.01,
            point_size=0.01,
        ),
        spread=SpreadConfig(spread_points=10.0, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0001),
        slippage=SlippageConfig(slippage_price=0.02),
        risk=RiskConfig(
            default_sizing_mode=SizingMode.RISK_BASED,
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.015,
            max_drawdown_pct=0.20,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    vwap_scalper = VwapEmaScalperStrategy(
        vwap_period=20,
        fast_period=5,
        slow_period=13,
        atr_period=14,
        min_atr_pct=0.0003,
        min_clv=0.65,
        sl_atr_mult=1.0,
        tp_atr_mult=1.5,
    )
    wick_scalper = WickRejectionScalperStrategy(
        vwap_period=20,
        vwap_std_mult=1.5,
        rsi_period=3,
        rsi_oversold=30.0,
        rsi_overbought=70.0,
        atr_period=14,
        min_atr_pct=0.0003,
        execution_style="LIMIT",
        limit_pullback_atr=0.25,
        sl_wick_buffer_atr=0.2,
        tp_atr_mult=1.2,
        max_holding_bars=3,
    )

    vwap_res = BacktestEngine(config).run(market_data, vwap_scalper)
    wick_res = BacktestEngine(config).run(market_data, wick_scalper)

    vcfg = ValidationConfig(random_seed=42, sample_step=50, max_lookahead_samples=3)
    vwap_lookahead = verify_no_lookahead(market_data, vwap_scalper, config, vcfg)
    wick_lookahead = verify_no_lookahead(market_data, wick_scalper, config, vcfg)
    vwap_regimes = analyze_market_regimes(market_data, vwap_res)
    vwap_stress = run_friction_stress_test(
        market_data,
        vwap_scalper,
        config,
        multipliers=(0.0, 0.5, 1.0, 1.5, 2.0),
    )

    return {
        "vwap_result": vwap_res,
        "wick_result": wick_res,
        "vwap_lookahead": vwap_lookahead,
        "wick_lookahead": wick_lookahead,
        "vwap_regimes": vwap_regimes,
        "vwap_stress": vwap_stress,
    }


if __name__ == "__main__":
    out = run_scalping_example()
    print_report(out["vwap_result"].metrics, title="VWAP-EMA SCALPER REPORT")
    print_report(out["wick_result"].metrics, title="WICK REJECTION SCALPER REPORT")
    print("VWAP-EMA Anti-Lookahead:", out["vwap_lookahead"].status.value)
    print("Wick-Rejection Anti-Lookahead:", out["wick_lookahead"].status.value)
    print("\nVWAP-EMA Friction Stress Scenarios:")
    print(out["vwap_stress"].scenarios_df[["scenario_name", "net_trading_profit", "total_trades"]].to_string(index=False))
