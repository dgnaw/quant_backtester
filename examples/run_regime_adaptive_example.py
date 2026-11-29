"""End-to-End Regime-Adaptive Meta-Strategy Workflow: Train IS -> Save/Load JSON -> Blind OOS & Walk-Forward."""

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
from quant_backtester.regime import (
    RegimeAdaptiveStrategy,
    RegimeDetectorConfig,
    RegimePolicyMap,
    RegimeStrategyTrainer,
    RegimeTrainerConfig,
    TransitionPolicy,
    default_strategy_candidates,
    run_regime_adaptive_walk_forward,
)
from quant_backtester.validation import ValidationConfig, verify_no_lookahead


def run_regime_adaptive_example(
    csv_path: str | Path | None = None,
    *,
    max_bars: int | None = None,
    preset: str = "core_7",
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
        spread=SpreadConfig(spread_points=12.0, price_type="MID"),
        fee=FeeConfig(fee_rate_per_side=0.0001),
        slippage=SlippageConfig(slippage_price=0.02),
        risk=RiskConfig(
            default_sizing_mode=SizingMode.RISK_BASED,
            risk_per_trade_pct=0.01,
            stop_loss_pct=0.015,
            take_profit_pct=0.04,
            max_drawdown_pct=0.25,
        ),
        analytics=AnalyticsConfig(risk_free_rate_annual=0.02, timeframe="M15"),
    )

    split_idx = int(len(market_data) * 0.65)
    train_df = market_data.iloc[:split_idx].reset_index(drop=True)

    candidates = default_strategy_candidates(preset)
    det_cfg = RegimeDetectorConfig(trend_window=20, vol_window=20, min_confirm_bars=3)
    trn_cfg = RegimeTrainerConfig(
        objective="COMPOSITE",
        min_trades_per_regime=1,
        min_score_to_trade=0.0,
        allow_cash_regime=True,
    )

    trainer = RegimeStrategyTrainer(detector_config=det_cfg, trainer_config=trn_cfg)
    policy_map = trainer.fit(train_df, candidates=candidates, engine_config=config)

    # Verify lossless JSON serialization round-trip of trained policy
    restored_policy = RegimePolicyMap.from_json(policy_map.to_json())

    meta_strategy = RegimeAdaptiveStrategy(
        policy_map=restored_policy,
        transition_policy=TransitionPolicy.HOLD_UNTIL_EXIT,
    )
    wp = meta_strategy.warmup_period
    oos_prefix_start = max(0, split_idx - wp)
    oos_df = market_data.iloc[oos_prefix_start:].reset_index(drop=True)
    oos_trade_start = split_idx - oos_prefix_start

    oos_result = BacktestEngine(config).run(oos_df, meta_strategy, trade_start=oos_trade_start)

    vcfg = ValidationConfig(random_seed=42, sample_step=60, max_lookahead_samples=2)
    lookahead_report = verify_no_lookahead(oos_df, meta_strategy, config, vcfg)

    wf_result = run_regime_adaptive_walk_forward(
        market_data,
        candidates=candidates[:3],  # lightweight subset for quick demo comparison
        engine_config=config,
        detector_config=det_cfg,
        trainer_config=trn_cfg,
        folds=2,
        train_bars=max(120, len(market_data) // 3),
        test_bars=max(80, len(market_data) // 4),
    )

    return {
        "policy_map": restored_policy,
        "oos_result": oos_result,
        "decision_log": meta_strategy.decision_log_to_dataframe(),
        "lookahead_report": lookahead_report,
        "walk_forward": wf_result,
    }


if __name__ == "__main__":
    out = run_regime_adaptive_example()
    print("\nTRAINED REGIME POLICY MAP:")
    print(out["policy_map"].to_dataframe()[["regime", "selected_candidate_id", "family", "score", "reason"]].to_string(index=False))
    print_report(out["oos_result"].metrics, title="REGIME-ADAPTIVE OOS REPORT")
    print("Anti-Lookahead Status:", out["lookahead_report"].status.value)
    print("\nWALK-FORWARD OOS BENCHMARK COMPARISON:")
    print(out["walk_forward"].benchmark_single_strategies_df.to_string(index=False))
