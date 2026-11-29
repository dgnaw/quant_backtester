"""End-to-End Pullback Trading Workflow: EMA-RSI Dip Pullback + Passive LIMIT EMA Pullback."""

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
    EmaRsiPullbackStrategy,
    LimitEmaPullbackStrategy,
)
from quant_backtester.validation import (
    ValidationConfig,
    analyze_market_regimes,
    run_friction_stress_test,
    verify_no_lookahead,
)


def run_pullback_example(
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
        spread=SpreadConfig(spread_points=15.0, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0001),
        slippage=SlippageConfig(slippage_price=0.03),
        risk=RiskConfig(
            default_sizing_mode=SizingMode.RISK_BASED,
            risk_per_trade_pct=0.01,
            stop_loss_pct=0.015,
            take_profit_pct=0.04,
            max_drawdown_pct=0.25,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    ema_rsi_strat = EmaRsiPullbackStrategy(
        fast_period=15,
        slow_period=45,
        rsi_period=3,
        rsi_dip_level=28.0,
        rsi_rally_level=72.0,
        adx_period=14,
        adx_min_threshold=15.0,
        atr_period=14,
        atr_sl_multiplier=1.5,
    )
    limit_pb_strat = LimitEmaPullbackStrategy(
        fast_period=15,
        slow_period=45,
        swing_period=16,
        adx_period=14,
        adx_min_threshold=15.0,
        atr_period=14,
        min_pullback_atr=0.0,
        max_pullback_atr=3.5,
        limit_offset_atr=0.2,
        expire_after_bars=3,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
    )

    ema_rsi_res = BacktestEngine(config).run(market_data, ema_rsi_strat)
    limit_pb_res = BacktestEngine(config).run(market_data, limit_pb_strat)

    vcfg = ValidationConfig(random_seed=42, sample_step=50, max_lookahead_samples=3)
    ema_rsi_lookahead = verify_no_lookahead(market_data, ema_rsi_strat, config, vcfg)
    limit_pb_lookahead = verify_no_lookahead(market_data, limit_pb_strat, config, vcfg)
    ema_rsi_regimes = analyze_market_regimes(market_data, ema_rsi_res)
    ema_rsi_stress = run_friction_stress_test(
        market_data,
        ema_rsi_strat,
        config,
        multipliers=(0.0, 1.0, 2.0),
    )

    return {
        "ema_rsi_result": ema_rsi_res,
        "limit_pb_result": limit_pb_res,
        "ema_rsi_lookahead": ema_rsi_lookahead,
        "limit_pb_lookahead": limit_pb_lookahead,
        "ema_rsi_regimes": ema_rsi_regimes,
        "ema_rsi_stress": ema_rsi_stress,
    }


if __name__ == "__main__":
    out = run_pullback_example()
    print_report(out["ema_rsi_result"].metrics, title="EMA-RSI PULLBACK REPORT")
    print_report(out["limit_pb_result"].metrics, title="LIMIT EMA PULLBACK REPORT")
    print("EMA-RSI Anti-Lookahead:", out["ema_rsi_lookahead"].status.value)
    print("Limit-EMA Anti-Lookahead:", out["limit_pb_lookahead"].status.value)
    print("\nEMA-RSI Performance by Trend Regime:")
    print(out["ema_rsi_regimes"].trend_regime_stats.to_string(index=False))
