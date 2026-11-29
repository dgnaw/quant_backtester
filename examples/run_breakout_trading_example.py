"""End-to-End Breakout Trading Workflow: ATR-Volume Breakout + Pending STOP_MARKET Breakout."""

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
    AtrVolumeBreakoutStrategy,
    PendingStopBreakoutStrategy,
)
from quant_backtester.validation import (
    ValidationConfig,
    analyze_market_regimes,
    run_friction_stress_test,
    verify_no_lookahead,
)


def run_breakout_example(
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
            take_profit_pct=0.05,
            max_drawdown_pct=0.25,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    atr_vol_strat = AtrVolumeBreakoutStrategy(
        lookback_period=20,
        atr_period=14,
        buffer_atr_mult=0.2,
        min_candle_atr=1.0,
        volume_period=20,
        min_volume_ratio=1.0,
        atr_sl_multiplier=2.0,
    )
    pending_stop_strat = PendingStopBreakoutStrategy(
        box_period=16,
        atr_period=14,
        max_box_atr_mult=5.5,
        buffer_atr_mult=0.15,
        expire_after_bars=3,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
    )

    atr_vol_res = BacktestEngine(config).run(market_data, atr_vol_strat)
    pending_stop_res = BacktestEngine(config).run(market_data, pending_stop_strat)

    vcfg = ValidationConfig(random_seed=42, sample_step=50, max_lookahead_samples=3)
    atr_vol_lookahead = verify_no_lookahead(market_data, atr_vol_strat, config, vcfg)
    pending_stop_lookahead = verify_no_lookahead(market_data, pending_stop_strat, config, vcfg)
    atr_vol_regimes = analyze_market_regimes(market_data, atr_vol_res)
    atr_vol_stress = run_friction_stress_test(
        market_data,
        atr_vol_strat,
        config,
        multipliers=(0.0, 1.0, 2.0),
    )

    return {
        "atr_vol_result": atr_vol_res,
        "pending_stop_result": pending_stop_res,
        "atr_vol_lookahead": atr_vol_lookahead,
        "pending_stop_lookahead": pending_stop_lookahead,
        "atr_vol_regimes": atr_vol_regimes,
        "atr_vol_stress": atr_vol_stress,
    }


if __name__ == "__main__":
    out = run_breakout_example()
    print_report(out["atr_vol_result"].metrics, title="ATR-VOLUME BREAKOUT REPORT")
    print_report(out["pending_stop_result"].metrics, title="PENDING STOP_MARKET BREAKOUT REPORT")
    print("ATR-Volume Anti-Lookahead:", out["atr_vol_lookahead"].status.value)
    print("Pending-Stop Anti-Lookahead:", out["pending_stop_lookahead"].status.value)
    print("\nATR-Volume Performance by Trend Regime:")
    print(out["atr_vol_regimes"].trend_regime_stats.to_string(index=False))
