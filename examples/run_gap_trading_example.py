"""End-to-End Gap Trading Workflow: Unfilled Gap Fade + Breakaway Gap & Go."""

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
from quant_backtester.strategies import GapAndGoStrategy, GapFadeStrategy
from quant_backtester.validation import (
    ValidationConfig,
    analyze_market_regimes,
    run_friction_stress_test,
    verify_no_lookahead,
)


def run_gap_example(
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
            take_profit_pct=0.03,
            max_drawdown_pct=0.25,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    gap_fade_strat = GapFadeStrategy(
        atr_period=14,
        min_gap_atr=0.35,
        max_gap_atr=3.0,
        require_rejection_candle=True,
        atr_sl_multiplier=1.5,
    )
    gap_go_strat = GapAndGoStrategy(
        atr_period=14,
        min_gap_atr=0.45,
        min_body_ratio=0.4,
        volume_period=20,
        min_volume_ratio=1.0,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
        max_holding_bars=16,
    )

    fade_res = BacktestEngine(config).run(market_data, gap_fade_strat)
    go_res = BacktestEngine(config).run(market_data, gap_go_strat)

    vcfg = ValidationConfig(random_seed=42, sample_step=50, max_lookahead_samples=3)
    fade_lookahead = verify_no_lookahead(market_data, gap_fade_strat, config, vcfg)
    go_lookahead = verify_no_lookahead(market_data, gap_go_strat, config, vcfg)
    fade_regimes = analyze_market_regimes(market_data, fade_res)
    fade_stress = run_friction_stress_test(
        market_data,
        gap_fade_strat,
        config,
        multipliers=(0.0, 1.0, 2.0),
    )

    return {
        "gap_fade_result": fade_res,
        "gap_and_go_result": go_res,
        "gap_fade_lookahead": fade_lookahead,
        "gap_and_go_lookahead": go_lookahead,
        "gap_fade_regimes": fade_regimes,
        "gap_fade_stress": fade_stress,
    }


if __name__ == "__main__":
    out = run_gap_example()
    print_report(out["gap_fade_result"].metrics, title="GAP FADE REPORT")
    print_report(out["gap_and_go_result"].metrics, title="GAP & GO REPORT")
    print("Gap Fade Anti-Lookahead:", out["gap_fade_lookahead"].status.value)
    print("Gap & Go Anti-Lookahead:", out["gap_and_go_lookahead"].status.value)
