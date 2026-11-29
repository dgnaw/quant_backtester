"""End-to-End Trend Trading Workflow: EMA Trend + Donchian Breakout + Gate 04 Checks."""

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
    ReversePolicy,
    RiskConfig,
    SizingMode,
    SlippageConfig,
    SpreadConfig,
)
from quant_backtester.data import load_ohlc_csv
from quant_backtester.engine import BacktestEngine
from quant_backtester.strategies import DonchianBreakoutStrategy, EmaTrendStrategy
from quant_backtester.validation import (
    ValidationConfig,
    analyze_market_regimes,
    run_friction_stress_test,
    verify_no_lookahead,
)


def run_trend_example(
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
            take_profit_pct=0.06,
            max_drawdown_pct=0.25,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
        reverse_policy=ReversePolicy.REVERSE,
    )

    ema_strat = EmaTrendStrategy(
        fast_period=12,
        slow_period=36,
        adx_period=10,
        adx_threshold=18.0,
        atr_period=14,
        atr_sl_multiplier=2.0,
        reverse_signals=True,
    )
    donchian_strat = DonchianBreakoutStrategy(
        entry_period=20,
        exit_period=10,
        atr_period=14,
        atr_sl_multiplier=2.0,
        chandelier_multiplier=3.0,
    )

    ema_res = BacktestEngine(config).run(market_data, ema_strat)
    donchian_res = BacktestEngine(config).run(market_data, donchian_strat)

    vcfg = ValidationConfig(random_seed=42, sample_step=50, max_lookahead_samples=3)
    ema_lookahead = verify_no_lookahead(market_data, ema_strat, config, vcfg)
    donchian_lookahead = verify_no_lookahead(market_data, donchian_strat, config, vcfg)
    ema_regimes = analyze_market_regimes(market_data, ema_res)
    ema_stress = run_friction_stress_test(
        market_data,
        ema_strat,
        config,
        multipliers=(0.0, 1.0, 2.0),
    )

    return {
        "ema_result": ema_res,
        "donchian_result": donchian_res,
        "ema_lookahead": ema_lookahead,
        "donchian_lookahead": donchian_lookahead,
        "ema_regimes": ema_regimes,
        "ema_stress": ema_stress,
    }


if __name__ == "__main__":
    out = run_trend_example()
    print_report(out["ema_result"].metrics, title="EMA TREND FOLLOWING REPORT")
    print_report(out["donchian_result"].metrics, title="DONCHIAN BREAKOUT REPORT")
    print("EMA Anti-Lookahead:", out["ema_lookahead"].status.value)
    print("Donchian Anti-Lookahead:", out["donchian_lookahead"].status.value)
    print("\nEMA Performance by Trend Regime:")
    print(out["ema_regimes"].trend_regime_stats.to_string(index=False))
