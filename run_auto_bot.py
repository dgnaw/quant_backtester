"""Standalone CLI for the On-Demand MT5 Auto-Trading Bot (Exness Standard Cent XAUUSDc).

Usage examples:
  python -m quant_backtester.run_auto_bot --mode PAPER --once
  python -m quant_backtester.run_auto_bot --mode DEMO --poll-interval 30
  python -m quant_backtester.run_auto_bot --health
  python -m quant_backtester.run_auto_bot --kill-switch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from quant_backtester.live_bot import AutoBotRunner, BotMode
from quant_backtester.web.service_adapter import QuantWebAdapter


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QuantBacktester On-Demand MT5 Auto-Trading Bot (Exness Cent XAUUSDc)"
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in BotMode],
        default=None,
        help="Execution mode: PAPER, DEMO, or LIVE.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset ID to scan (default: sqlite:XAUUSD_M15).",
    )
    parser.add_argument(
        "--symbol",
        default=None,
        help="Broker symbol (default: XAUUSDc).",
    )
    parser.add_argument(
        "--policy-id",
        default=None,
        help="Policy ID from vault (empty = auto-pick newest saved policy).",
    )
    parser.add_argument(
        "--lot",
        type=float,
        default=None,
        help="Fixed lot size (default: 0.01).",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=None,
        help="Polling interval in seconds (default: 30).",
    )
    parser.add_argument(
        "--bot-dir",
        default=None,
        help="Optional directory for bot config, state, paper trades, and audit logs.",
    )
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Explicitly unlock safety.allow_live_real_money=True for LIVE real-money trading.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute a single scan/execution tick and exit.",
    )
    parser.add_argument(
        "--health",
        action="store_true",
        help="Check MT5 terminal and account health, print JSON, and exit.",
    )
    parser.add_argument(
        "--kill-switch",
        action="store_true",
        help="Trigger emergency Kill-Switch (close all bot positions and halt) and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    adapter = QuantWebAdapter()
    bot_dir = Path(args.bot_dir) if args.bot_dir else None
    runner = AutoBotRunner(adapter=adapter, bot_dir=bot_dir)

    updates: dict[str, Any] = {}
    safety_updates: dict[str, Any] = {}
    if args.mode is not None:
        updates["mode"] = args.mode
    if args.dataset is not None:
        updates["dataset_id"] = args.dataset
    if args.symbol is not None:
        updates["mt5_symbol"] = args.symbol
    if args.policy_id is not None:
        updates["policy_id"] = args.policy_id
    if args.poll_interval is not None:
        updates["poll_interval_sec"] = args.poll_interval
    if args.lot is not None:
        safety_updates["fixed_lot"] = args.lot
    if args.allow_live:
        safety_updates["allow_live_real_money"] = True
    if safety_updates:
        updates["safety"] = safety_updates

    if updates:
        runner.save_config(updates)

    if args.health:
        print(json.dumps(runner.check_mt5_health(), indent=2, ensure_ascii=False))
        return 0

    if args.kill_switch:
        res = runner.kill_switch(reason="CLI_KILL_SWITCH")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.once:
        res = runner.run_once()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    start_res = runner.start()
    print(
        json.dumps(
            {
                "event": "STARTED",
                "mode": start_res["status"]["mode"],
                "symbol": start_res["status"]["config"]["mt5_symbol"],
                "poll_interval_sec": start_res["status"]["config"]["poll_interval_sec"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    try:
        while runner.get_status()["running"]:
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop_res = runner.stop(soft=False)
        print(
            json.dumps(
                {"event": "STOPPED", "ok": stop_res.get("ok", True)},
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
