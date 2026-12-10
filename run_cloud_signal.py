"""CLI entry point for Cloud / GitHub Actions 24/5 XAUUSD Live Signal -> Telegram Bot."""

from __future__ import annotations

import argparse
import os
import sys

from quant_backtester.web.cloud_signal import run_cloud_signal_scan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Quét tín hiệu XAUUSD online (TwelveData / Yahoo) và gửi cảnh báo Telegram.")
    p.add_argument("--mode", default=os.getenv("CLOUD_SIGNAL_MODE", "POLICY_MAP"), choices=["POLICY_MAP", "SINGLE_STRATEGY"])
    p.add_argument("--policy", default=os.getenv("CLOUD_POLICY_PATH", ""), help="Đường dẫn tới RegimePolicyMap (.json); để trống sẽ lấy Policy mới nhất trong Kho")
    p.add_argument("--strategy", default=os.getenv("CLOUD_SIGNAL_STRATEGY", "ema_rsi_pullback"), help="Chiến lược dùng ở chế độ SINGLE_STRATEGY (hoặc fallback)")
    p.add_argument("--symbol", default=os.getenv("CLOUD_SYMBOL", "XAU/USD"))
    p.add_argument("--interval", default=os.getenv("CLOUD_INTERVAL", "15min"))
    p.add_argument("--sl", type=float, default=float(os.getenv("CLOUD_SL_PCT", "0.0045")))
    p.add_argument("--tp", type=float, default=float(os.getenv("CLOUD_TP_PCT", "0.011")))
    p.add_argument("--fee", type=float, default=float(os.getenv("CLOUD_FEE_RATE", "0.00015")))
    p.add_argument("--slippage", type=float, default=float(os.getenv("CLOUD_SLIPPAGE_RATE", "0.0001")))
    p.add_argument("--no-news-guard", action="store_true", help="Tắt bộ chắn tin đỏ USD")
    p.add_argument("--notify-all", action="store_true", default=os.getenv("NOTIFY_ALL", "0") in {"1", "true", "yes"}, help="Gửi Telegram kể cả trạng thái WAIT/HOLD (dùng để test)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = run_cloud_signal_scan(
        mode=args.mode,
        policy_path=args.policy or None,
        strategy_name=args.strategy,
        twelvedata_api_key=os.getenv("TWELVEDATA_API_KEY"),
        symbol=args.symbol,
        interval=args.interval,
        sl_pct=args.sl,
        tp_pct=args.tp,
        fee_rate=args.fee,
        slippage_rate=args.slippage,
        enable_news_guard=not args.no_news_guard,
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        notify_all=args.notify_all,
    )
    print(f"[Cloud Signal] source={out['data_source']} | bar={out['bar_time']} | action={out['action']} | telegram_sent={out['telegram_sent']}")
    if out.get("telegram_error"):
        print(f"[Telegram Error] {out['telegram_error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
