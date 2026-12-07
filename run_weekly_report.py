"""CLI entry point for generating Weekly Regime Audit Reports (manual or scheduled)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from quant_backtester.config import AccountConfig, EngineConfig, FeeConfig, RiskConfig, SlippageConfig
from quant_backtester.regime import (
    RegimePolicyMap,
    TransitionPolicy,
    WeeklyReportConfig,
    generate_weekly_regime_report,
    summarize_multi_week_reports,
)
from quant_backtester.web.data_sources import DatasetStore
from quant_backtester.web.mt5_updater import run_mt5_update_bridge


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Xuất Báo Cáo Tuần Đánh Giá Chất Lượng Regime (JSON + Markdown).")
    p.add_argument("--dataset", default="sqlite:XAUUSD_M15", help="Mã bộ dữ liệu (vd: sqlite:XAUUSD_M15)")
    p.add_argument("--policy", required=True, help="Đường dẫn tới file RegimePolicyMap (.json)")
    p.add_argument("--days", type=int, default=7, help="Số ngày đánh giá gần nhất (mặc định: 7)")
    p.add_argument("--warmup-bars", type=int, default=250, help="Số nến đệm warm-up trước cửa sổ tuần")
    p.add_argument("--preset", default="all_15", choices=["core_7", "all_15", "xauusd_m15"], help="Bộ chiến lược đối chiếu Counterfactual")
    p.add_argument("--transition", default="HOLD_UNTIL_EXIT", choices=["HOLD_UNTIL_EXIT", "CLOSE_ON_SWITCH"])
    p.add_argument("--sl", type=float, default=0.005, help="Stop Loss tỷ lệ thập phân (vd 0.005 = 0.5%%)")
    p.add_argument("--tp", type=float, default=0.0125, help="Take Profit tỷ lệ thập phân (vd 0.0125 = 1.25%%)")
    p.add_argument("--fee", type=float, default=0.0001, help="Phí giao dịch mỗi chiều (vd 0.0001 = 0.01%%)")
    p.add_argument("--slippage", type=float, default=0.0001, help="Trượt giá (vd 0.0001 = 0.01%%)")
    p.add_argument("--balance", type=float, default=10000.0, help="Vốn ban đầu ($)")
    p.add_argument("--out-dir", default=None, help="Thư mục lưu báo cáo (mặc định: quant_backtester/reports/weekly)")
    p.add_argument("--refresh-mt5", action="store_true", help="Kéo nến mới nhất từ MT5 trước khi xuất báo cáo")
    p.add_argument("--print-digest", action="store_true", help="In thêm tổng hợp đa tuần (tối đa 4 tuần gần nhất)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = DatasetStore()

    if args.refresh_mt5 and str(args.dataset).startswith("sqlite:"):
        table_name = str(args.dataset).split(":", 1)[1]
        rep = run_mt5_update_bridge(
            project_root=store._root,
            db_path=store._sqlite_db_path(),
            tables=[table_name],
        )
        print(f"[MT5 Refresh] ok={rep.get('ok')} summary={rep.get('summary')} error={rep.get('error')}")

    policy_path = Path(args.policy)
    if not policy_path.exists():
        print(f"Lỗi: Không tìm thấy file policy '{policy_path}'.", file=sys.stderr)
        return 1

    policy_map = RegimePolicyMap.load(policy_path)
    df = store.load(args.dataset)
    ecfg = EngineConfig(
        account=AccountConfig(initial_balance=float(args.balance)),
        risk=RiskConfig(stop_loss_pct=max(0.0, float(args.sl)), take_profit_pct=max(0.0, float(args.tp))),
        fee=FeeConfig(fee_rate_per_side=max(0.0, float(args.fee))),
        slippage=SlippageConfig(slippage_rate=max(0.0, float(args.slippage))),
    )
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "reports" / "weekly"
    rcfg = WeeklyReportConfig(
        days=int(args.days),
        warmup_bars=int(args.warmup_bars),
        transition_policy=TransitionPolicy(args.transition),
        counterfactual_preset=args.preset,
        reports_dir=out_dir,
        save_files=True,
    )

    report = generate_weekly_regime_report(
        df,
        policy_map,
        dataset_id=args.dataset,
        engine_config=ecfg,
        report_config=rcfg,
    )
    m = report.summary_metrics
    print(f"Đã xuất báo cáo tuần: {report.report_id}")
    print(f"  JSON: {report.json_path}")
    print(f"  MD  : {report.md_path}")
    print(
        f"  KPI : Return={float(m.get('total_return_pct', 0.0)):+.2f}% | "
        f"PF={float(m.get('profit_factor', 0.0)):.2f} | "
        f"Trades={int(m.get('total_trades', 0))} | "
        f"CASH={report.cash_audit['cash_time_share_pct']:.1f}%"
    )
    if report.diagnostic_flags:
        print("  Flags:", ", ".join(f["code"] for f in report.diagnostic_flags))

    if args.print_digest:
        digest = summarize_multi_week_reports(out_dir, limit=4)
        print("\n" + digest["ai_prompt_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
