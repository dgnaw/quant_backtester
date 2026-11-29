"""CLI runner supporting any registered Strategy (Mean Reversion, Trend Following, Breakout)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .analytics import calculate_metrics, print_report
from .config import BacktestConfig, ReversePolicy
from .data import load_ohlc_csv
from .engine import BacktestEngine
from .strategies import StrategyRegistry
from .validation.walk_forward import run_walk_forward
from .walk_forward import walk_forward_mean_reversion


def _parse_cli_value(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_strategy_params(
    strategy_name: str,
    raw_pairs: list[str] | None,
    legacy_window: int | None,
    legacy_std_mult: float | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if strategy_name == "mean_reversion":
        if legacy_window is not None:
            params["window"] = legacy_window
        if legacy_std_mult is not None:
            params["std_multiplier"] = legacy_std_mult

    for item in raw_pairs or []:
        if "=" not in item:
            raise ValueError(f"Tham số --param '{item}' không hợp lệ. Định dạng đúng: key=value.")
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Tên tham số rỗng trong '{item}'.")
        params[key] = _parse_cli_value(val)

    strat_cls = StrategyRegistry.get_class(strategy_name)
    if getattr(strat_cls, "parameters", None):
        return strat_cls.validate_parameters(params, coerce=True)
    return params


def _default_walk_forward_grid(strategy_name: str) -> dict[str, list[Any]] | None:
    if strategy_name == "ema_trend":
        return {
            "fast_period": [10, 20],
            "slow_period": [40, 60],
            "adx_threshold": [0.0, 20.0],
        }
    if strategy_name == "donchian_breakout":
        return {
            "entry_period": [15, 25],
            "exit_period": [8, 12],
        }
    if strategy_name == "rsi_bollinger_range":
        return {
            "window": [16, 20],
            "rsi_oversold": [25.0, 30.0],
            "adx_max_threshold": [20.0, 25.0],
        }
    if strategy_name == "sr_box_range":
        return {
            "lookback_period": [20, 30],
            "touch_zone_pct": [0.15, 0.25],
        }
    if strategy_name == "macd_momentum":
        return {
            "fast_period": [8, 12],
            "slow_period": [21, 26],
            "roc_threshold": [0.2, 0.4],
        }
    if strategy_name == "squeeze_momentum":
        return {
            "bb_period": [16, 20],
            "roc_threshold": [0.15, 0.3],
        }
    if strategy_name == "atr_volume_breakout":
        return {
            "lookback_period": [15, 20],
            "min_candle_atr": [0.8, 1.2],
        }
    if strategy_name == "pending_stop_breakout":
        return {
            "box_period": [12, 20],
            "expire_after_bars": [2, 4],
        }
    if strategy_name == "ema_rsi_pullback":
        return {
            "fast_period": [15, 20],
            "slow_period": [40, 50],
            "rsi_period": [3, 4],
        }
    if strategy_name == "limit_ema_pullback":
        return {
            "fast_period": [15, 20],
            "expire_after_bars": [2, 4],
        }
    if strategy_name == "gap_fade":
        return {
            "min_gap_atr": [0.4, 0.6],
            "max_gap_atr": [2.5, 3.5],
        }
    if strategy_name == "gap_and_go":
        return {
            "min_gap_atr": [0.5, 0.8],
            "max_holding_bars": [12, 20],
        }
    if strategy_name == "vwap_ema_scalper":
        return {
            "fast_period": [5, 8],
            "slow_period": [13, 21],
        }
    if strategy_name == "wick_rejection_scalper":
        return {
            "max_holding_bars": [2, 4],
            "tp_atr_mult": [1.0, 1.5],
        }
    return None


def main(argv: list[str] | None = None) -> None:
    available = StrategyRegistry.list_strategies()
    parser = argparse.ArgumentParser(description="Extensible Quant Backtesting Framework")
    parser.add_argument("csv", help="CSV with time,open,high,low,close")
    parser.add_argument(
        "--strategy",
        choices=available,
        default="mean_reversion",
        help=f"Registered strategy name ({', '.join(available)})",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Strategy parameter override (repeatable, e.g. --param fast_period=15 --param slow_period=50)",
    )
    parser.add_argument("--window", type=int, default=None, help="Legacy window for mean_reversion")
    parser.add_argument(
        "--std-multiplier", type=float, default=None, help="Legacy std_multiplier for mean_reversion"
    )
    parser.add_argument("--initial-balance", type=float, default=1000.0)
    parser.add_argument("--lot-size", type=float, default=0.01)
    parser.add_argument("--contract-size", type=float, default=100.0)
    parser.add_argument("--fee-rate", type=float, default=0.00015)
    parser.add_argument("--slippage", type=float, default=0.0)
    parser.add_argument(
        "--reverse-policy",
        choices=["IGNORE", "REVERSE"],
        default="IGNORE",
        help="Position reversal handling when opposite entry signal arrives",
    )
    parser.add_argument("--output-dir", default="output", help="Directory for exported CSV tables")
    parser.add_argument("--walk-forward", action="store_true")
    args = parser.parse_args(argv)

    data = load_ohlc_csv(args.csv)
    rev_policy = ReversePolicy[args.reverse_policy]
    config = BacktestConfig(
        initial_balance=args.initial_balance,
        lot_size=args.lot_size,
        contract_size=args.contract_size,
        fee_rate_per_side=args.fee_rate,
        slippage_price=args.slippage,
        reverse_policy=rev_policy,
    )

    strat_params = _parse_strategy_params(
        args.strategy,
        args.param,
        args.window,
        args.std_multiplier,
    )
    strategy = StrategyRegistry.get(args.strategy, **strat_params)

    # Chronological split. Warm-up bars calculate indicators but cannot trade.
    split = int(len(data) * 0.7)
    train = data.iloc[:split].reset_index(drop=True)
    wp = strategy.warmup_period
    test = data.iloc[max(0, split - wp) :].reset_index(drop=True)

    engine = BacktestEngine(config)
    train_result = engine.run(train, strategy)
    test_result = engine.run(test, strategy, trade_start=min(wp, len(test) - 1))

    print_report(calculate_metrics(train_result, config), f"IN-SAMPLE / TRAIN ({args.strategy})")
    print_report(calculate_metrics(test_result, config), f"OUT-OF-SAMPLE / TEST ({args.strategy})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_result["trades"].to_csv(out_dir / "trades_train.csv", index=False)
    test_result["trades"].to_csv(out_dir / "trades_test.csv", index=False)
    train_result["equity"].to_csv(out_dir / "equity_train.csv", index=False)
    test_result["equity"].to_csv(out_dir / "equity_test.csv", index=False)

    if args.walk_forward:
        if args.strategy == "mean_reversion" and not args.param:
            folds, summary = walk_forward_mean_reversion(data, config)
        else:
            strat_cls = StrategyRegistry.get_class(args.strategy)
            wf_res = run_walk_forward(
                data,
                strat_cls,
                config,
                param_grid=_default_walk_forward_grid(args.strategy),
                folds=3,
            )
            folds, summary = wf_res.folds_df, wf_res.summary_df
        folds.to_csv(out_dir / "walk_forward_folds.csv", index=False)
        summary.to_csv(out_dir / "walk_forward_summary.csv", index=False)
        print("\nWALK-FORWARD FOLDS\n", folds.to_string(index=False))
        print("\nWALK-FORWARD SUMMARY\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
