"""End-to-End Momentum Trading Workflow: MACD-ROC Impulse + Volatility Squeeze + Gate 04 Checks."""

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
    MacdRocMomentumStrategy,
    VolatilitySqueezeMomentumStrategy,
)
from quant_backtester.validation import (
    ValidationConfig,
    analyze_market_regimes,
    run_friction_stress_test,
    verify_no_lookahead,
)


def run_momentum_example(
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
            take_profit_pct=0.045,
            max_drawdown_pct=0.25,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    macd_strat = MacdRocMomentumStrategy(
        fast_period=10,
        slow_period=24,
        signal_period=7,
        roc_period=8,
        roc_threshold=0.25,
        trend_ema_period=40,
        atr_period=14,
        atr_sl_multiplier=2.0,
        atr_tp_multiplier=0.0,
    )
    squeeze_strat = VolatilitySqueezeMomentumStrategy(
        bb_period=20,
        bb_std_mult=2.0,
        kc_atr_mult=1.5,
        atr_period=14,
        roc_period=8,
        roc_threshold=0.15,
        min_squeeze_bars=2,
        squeeze_lookback=6,
        atr_sl_multiplier=1.5,
        trailing_atr_multiplier=2.0,
        momentum_decay_bars=2,
        max_holding_bars=18,
    )

    macd_res = BacktestEngine(config).run(market_data, macd_strat)
    squeeze_res = BacktestEngine(config).run(market_data, squeeze_strat)

    vcfg = ValidationConfig(random_seed=42, sample_step=50, max_lookahead_samples=3)
    macd_lookahead = verify_no_lookahead(market_data, macd_strat, config, vcfg)
    squeeze_lookahead = verify_no_lookahead(market_data, squeeze_strat, config, vcfg)
    macd_regimes = analyze_market_regimes(market_data, macd_res)
    macd_stress = run_friction_stress_test(
        market_data,
        macd_strat,
        config,
        multipliers=(0.0, 1.0, 2.0),
    )

    return {
        "macd_result": macd_res,
        "squeeze_result": squeeze_res,
        "macd_lookahead": macd_lookahead,
        "squeeze_lookahead": squeeze_lookahead,
        "macd_regimes": macd_regimes,
        "macd_stress": macd_stress,
    }


if __name__ == "__main__":
    out = run_momentum_example()
    print_report(out["macd_result"].metrics, title="MACD-ROC MOMENTUM REPORT")
    print_report(out["squeeze_result"].metrics, title="VOLATILITY SQUEEZE MOMENTUM REPORT")
    print("MACD-ROC Anti-Lookahead:", out["macd_lookahead"].status.value)
    print("Squeeze Anti-Lookahead:", out["squeeze_lookahead"].status.value)
    print("\nMACD-ROC Performance by Volatility Regime:")
    print(out["macd_regimes"].vol_regime_stats.to_string(index=False))
