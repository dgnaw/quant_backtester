"""Integration tests for QuantBacktester Pro Flask Web API & SPA."""

from __future__ import annotations

import io
import pandas as pd

from quant_backtester.web import create_app


def _make_client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_web_spa_shell_and_health_and_strategies() -> None:
    client = _make_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"QuantBacktester" in r_home.data
    assert b"lightweight-charts" in r_home.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.get_json()
    assert body["ok"] is True
    assert body["strategies_count"] >= 15

    r_strats = client.get("/api/strategies")
    assert r_strats.status_code == 200
    strats = r_strats.get_json()["strategies"]
    names = {s["name"] for s in strats}
    assert "ema_trend" in names
    assert "rsi_bollinger_range" in names
    assert "vwap_ema_scalper" in names
    ema_meta = next(s for s in strats if s["name"] == "ema_trend")
    assert len(ema_meta["parameters"]) >= 2


def test_web_datasets_list_and_csv_upload_validation() -> None:
    client = _make_client()

    r_ds = client.get("/api/datasets")
    assert r_ds.status_code == 200
    ds_list = r_ds.get_json()["datasets"]
    assert any(d["dataset_id"] == "synthetic_multi_regime_360" for d in ds_list)

    # Valid CSV upload
    times = pd.date_range("2025-02-01", periods=40, freq="1h", tz="UTC")
    csv_buf = io.StringIO()
    pd.DataFrame(
        {
            "time": times,
            "open": [100.0 + i * 0.2 for i in range(40)],
            "high": [101.0 + i * 0.2 for i in range(40)],
            "low": [99.0 + i * 0.2 for i in range(40)],
            "close": [100.5 + i * 0.2 for i in range(40)],
            "volume": [1000.0] * 40,
        }
    ).to_csv(csv_buf, index=False)

    r_up = client.post(
        "/api/datasets/upload",
        data={"file": (io.BytesIO(csv_buf.getvalue().encode("utf-8")), "custom_test.csv")},
        content_type="multipart/form-data",
    )
    assert r_up.status_code == 200
    up_meta = r_up.get_json()["dataset"]
    assert up_meta["bars"] == 40
    assert up_meta["dataset_id"].startswith("upload:")

    # Invalid CSV (missing required columns)
    r_bad = client.post(
        "/api/datasets/upload",
        data={"file": (io.BytesIO(b"foo,bar\n1,2\n"), "bad.csv")},
        content_type="multipart/form-data",
    )
    assert r_bad.status_code == 400
    assert r_bad.get_json()["ok"] is False


def test_web_single_backtest_and_history_recording() -> None:
    client = _make_client()
    r = client.post(
        "/api/backtest/run",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "max_bars": 180,
            "strategy_name": "ema_trend",
            "strategy_params": {"fast_period": 8, "slow_period": 21, "adx_threshold": 15.0},
            "run_lookahead_audit": True,
            "engine_config": {"initial_balance": 10000.0, "stop_loss_pct": 0.05, "take_profit_pct": 0.12},
        },
    )
    assert r.status_code == 200
    data = r.get_json()["data"]
    assert data["bars"] == 180
    assert len(data["candles"]) == 180
    assert len(data["equity_series"]) == 180
    assert data["lookahead_audit"]["status"] != "FAIL"
    run_id = data["run_id"]

    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200
    assert any(h["run_id"] == run_id for h in r_hist.get_json()["history"])

    r_det = client.get(f"/api/history/{run_id}")
    assert r_det.status_code == 200
    assert r_det.get_json()["item"]["run_id"] == run_id


def test_web_regime_train_and_walk_forward_endpoints() -> None:
    client = _make_client()

    r_reg = client.post(
        "/api/regime/train-and-run",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "max_bars": 240,
            "train_ratio": 0.6,
            "preset": "core_7",
            "transition_policy": "HOLD_UNTIL_EXIT",
            "engine_config": {"fee_rate": 0.0001, "slippage_rate": 0.0001, "stop_loss_pct": 0.05, "take_profit_pct": 0.12},
            "detector_config": {"granularity": "TREND_ONLY", "min_confirm_bars": 2},
            "trainer_config": {"min_trades_per_regime": 1, "min_score_to_trade": -50.0},
        },
    )
    assert r_reg.status_code == 200
    rdata = r_reg.get_json()["data"]
    assert rdata["train_bars"] == 144
    assert rdata["oos_bars"] == 96
    assert len(rdata["equity_series"]) == 96
    assert rdata["oos_metrics"]["evaluation_bars"] == 96
    assert len(rdata["policy_summary"]) >= 1
    assert len(rdata["regime_series"]) == 240
    assert "policy_by_regime" in rdata["policy_map"]

    r_wf = client.post(
        "/api/walk-forward/run",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "max_bars": 240,
            "preset": "core_7",
            "mode": "ROLLING",
            "folds": 2,
            "train_bars": 90,
            "test_bars": 60,
            "detector_config": {"granularity": "TREND_ONLY", "min_confirm_bars": 2},
            "trainer_config": {"min_trades_per_regime": 1, "min_score_to_trade": -50.0},
        },
    )
    assert r_wf.status_code == 200
    wdata = r_wf.get_json()["data"]
    assert wdata["status"] == "PASS"
    assert len(wdata["folds"]) == 2
    assert any(b["strategy_id"] == "REGIME_ADAPTIVE_BOT" for b in wdata["benchmarks"])


def test_serialize_trades_preserves_short_direction_column() -> None:
    from quant_backtester.web.service_adapter import _serialize_trades_and_markers

    df_trades = pd.DataFrame(
        [
            {
                "direction": "SHORT",
                "entry_time": pd.Timestamp("2026-10-01T10:00:00Z"),
                "exit_time": pd.Timestamp("2026-10-01T11:00:00Z"),
                "entry_price": 4500.0,
                "exit_price": 4480.0,
                "quantity": 1.0,
                "net_pnl": 20.0,
                "return_pct": 0.44,
                "reason": "TAKE_PROFIT",
            },
            {
                "direction": "LONG",
                "entry_time": pd.Timestamp("2026-10-01T12:00:00Z"),
                "exit_time": pd.Timestamp("2026-10-01T13:00:00Z"),
                "entry_price": 4480.0,
                "exit_price": 4470.0,
                "quantity": 1.0,
                "net_pnl": -10.0,
                "return_pct": -0.22,
                "reason": "STOP_LOSS",
            },
        ]
    )
    trades, markers = _serialize_trades_and_markers(df_trades)
    assert [t["side"] for t in trades] == ["SHORT", "LONG"]
    short_entry = next(m for m in markers if m["text"] == "S #1")
    long_entry = next(m for m in markers if m["text"] == "L #2")
    assert short_entry["shape"] == "arrowDown"
    assert short_entry["color"] == "#EF4444"
    assert long_entry["shape"] == "arrowUp"
    assert long_entry["color"] == "#22C55E"


def test_web_live_signal_scan_single_and_policy_map() -> None:
    client = _make_client()

    # 1. Single strategy mode
    r_single = client.post(
        "/api/signal/scan",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "mode": "SINGLE_STRATEGY",
            "strategy_name": "ema_trend",
            "refresh_mt5": False,
            "engine_config": {"stop_loss_pct": 0.005, "take_profit_pct": 0.0125},
        },
    )
    assert r_single.status_code == 200
    sdata = r_single.get_json()["data"]
    assert sdata["mode"] == "SINGLE_STRATEGY"
    assert sdata["signal"]["action"] in {"BUY", "SELL", "EXIT", "HOLD_LONG", "HOLD_SHORT", "WAIT", "CASH"}
    assert len(sdata["candles"]) == 180
    assert len(sdata["regime_series"]) == 180

    # 2. Policy map mode (train quick policy then scan)
    r_reg = client.post(
        "/api/regime/train-and-run",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "max_bars": 240,
            "train_ratio": 0.6,
            "preset": "core_7",
            "detector_config": {"granularity": "TREND_ONLY", "min_confirm_bars": 2},
            "trainer_config": {"min_trades_per_regime": 1, "min_score_to_trade": -50.0},
        },
    )
    assert r_reg.status_code == 200
    pm = r_reg.get_json()["data"]["policy_map"]

    r_pm = client.post(
        "/api/signal/scan",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "mode": "POLICY_MAP",
            "policy_map": pm,
            "refresh_mt5": False,
            "engine_config": {"stop_loss_pct": 0.005, "take_profit_pct": 0.0125},
        },
    )
    assert r_pm.status_code == 200
    pdata = r_pm.get_json()["data"]
    assert pdata["mode"] == "POLICY_MAP"
    assert pdata["signal"]["regime"] != ""
    assert pdata["signal"]["action"] in {"BUY", "SELL", "EXIT", "HOLD_LONG", "HOLD_SHORT", "WAIT", "CASH"}

    # 3. Missing policy_map returns clean 400
    r_err = client.post(
        "/api/signal/scan",
        json={"dataset_id": "synthetic_multi_regime_360", "mode": "POLICY_MAP"},
    )
    assert r_err.status_code == 400
    assert r_err.get_json()["ok"] is False

    # 4. Weekly report generate, list, and detail endpoints
    r_wk = client.post(
        "/api/reports/weekly/generate",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "policy_map": pm,
            "days": 5,
            "warmup_bars": 80,
            "counterfactual_preset": "core_7",
            "engine_config": {"fee_rate": 0.0001, "slippage_rate": 0.0001, "stop_loss_pct": 0.05, "take_profit_pct": 0.12},
        },
    )
    assert r_wk.status_code == 200
    wrep = r_wk.get_json()["data"]
    assert wrep["report_id"].startswith("weekly_regime_")
    assert wrep["eval_bars"] > 0
    assert "markdown" in wrep

    r_list = client.get("/api/reports/weekly?limit=4")
    assert r_list.status_code == 200
    ldata = r_list.get_json()["data"]
    assert any(x["report_id"] == wrep["report_id"] for x in ldata["reports"])

    r_get = client.get(f"/api/reports/weekly/{wrep['report_id']}")
    assert r_get.status_code == 200
    assert r_get.get_json()["item"]["report_id"] == wrep["report_id"]


def test_history_persists_across_adapter_restarts(tmp_path) -> None:
    from quant_backtester.web.service_adapter import QuantWebAdapter

    hist_dir = tmp_path / "history"
    a1 = QuantWebAdapter(max_history=3, history_dir=hist_dir)
    r1 = a1._record_history("BACKTEST", "Run 1", {"total_return_pct": 1.2}, {"foo": "bar"})
    r2 = a1._record_history("REGIME_BOT", "Run 2", {"total_return_pct": 2.5}, {"baz": 123})
    assert (hist_dir / f"{r1}.json").exists()
    assert (hist_dir / f"{r2}.json").exists()

    # Simulate server restart with a brand new adapter pointed at the same directory
    a2 = QuantWebAdapter(max_history=3, history_dir=hist_dir)
    ids = [h["run_id"] for h in a2.list_history()]
    assert ids == [r2, r1]
    assert a2.get_history_item(r1)["payload"] == {"foo": "bar"}


def test_policy_vault_crud_and_live_signal_reasoning(tmp_path) -> None:
    from quant_backtester.web.service_adapter import QuantWebAdapter

    adapter = QuantWebAdapter(history_dir=tmp_path / "hist", policies_dir=tmp_path / "policies")
    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    # Train a quick policy
    r_reg = client.post(
        "/api/regime/train-and-run",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "max_bars": 240,
            "train_ratio": 0.6,
            "preset": "core_7",
            "detector_config": {"granularity": "TREND_ONLY", "min_confirm_bars": 2},
            "trainer_config": {"min_trades_per_regime": 1, "min_score_to_trade": -50.0},
        },
    )
    assert r_reg.status_code == 200
    reg_data = r_reg.get_json()["data"]

    # Save into Policy Vault
    r_save = client.post(
        "/api/policies",
        json={
            "name": "Test Vault Policy",
            "dataset_id": "synthetic_multi_regime_360",
            "preset": "core_7",
            "oos_metrics": reg_data["oos_metrics"],
            "policy_map": reg_data["policy_map"],
        },
    )
    assert r_save.status_code == 200
    pol = r_save.get_json()["policy"]
    pid = pol["policy_id"]
    assert pid.startswith("POL-")
    assert pol["name"] == "Test Vault Policy"

    # List Vault
    r_list = client.get("/api/policies")
    assert r_list.status_code == 200
    assert any(p["policy_id"] == pid for p in r_list.get_json()["policies"])

    # Scan Live Signal directly by policy_id (no JSON upload needed) and verify analysis reasoning
    r_scan = client.post(
        "/api/signal/scan",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "mode": "POLICY_MAP",
            "policy_id": pid,
            "refresh_mt5": False,
            "engine_config": {"stop_loss_pct": 0.0045, "take_profit_pct": 0.011},
        },
    )
    assert r_scan.status_code == 200
    sig = r_scan.get_json()["data"]["signal"]
    analysis = sig["analysis"]
    assert isinstance(analysis["conclusion"], str) and len(analysis["conclusion"]) > 10
    assert "adx14" in analysis["indicators"]
    assert "rsi14" in analysis["indicators"]
    assert "atr14" in analysis["indicators"]
    assert len(analysis["reasons"]) >= 3

    # Delete from Vault
    r_del = client.delete(f"/api/policies/{pid}")
    assert r_del.status_code == 200
    r_after = client.get("/api/policies")
    assert all(p["policy_id"] != pid for p in r_after.get_json()["policies"])


def test_news_guard_custom_event_endpoints_and_live_signal(tmp_path) -> None:
    from datetime import datetime, timezone
    from quant_backtester.web.service_adapter import QuantWebAdapter

    adapter = QuantWebAdapter(
        history_dir=tmp_path / "hist",
        policies_dir=tmp_path / "policies",
        news_dir=tmp_path / "news",
    )
    # Pre-seed fresh empty cache so test is 100% offline & fast
    news_dir = tmp_path / "news"
    news_dir.mkdir(parents=True, exist_ok=True)
    (news_dir / "xauusd_news_cache.json").write_text(
        '{"fetched_unix": 9999999999, "fetched_at": "test", "calendar_events": [], "headlines": []}',
        encoding="utf-8",
    )

    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    # Add a HIGH-impact custom event right now -> ACTIVE_LOCK
    now_iso = datetime.now(timezone.utc).isoformat()
    r_add = client.post("/api/news/events", json={"title": "US CPI Flash", "time_iso": now_iso, "impact": "HIGH"})
    assert r_add.status_code == 200
    ev_id = r_add.get_json()["event"]["event_id"]

    r_brief = client.get("/api/news/xauusd?refresh=0&before_min=30&after_min=20")
    assert r_brief.status_code == 200
    brief = r_brief.get_json()["data"]
    assert brief["news_guard"]["status"] == "ACTIVE_LOCK"
    assert brief["news_guard"]["should_block_entry"] is True

    r_scan = client.post(
        "/api/signal/scan",
        json={
            "dataset_id": "synthetic_multi_regime_360",
            "mode": "SINGLE_STRATEGY",
            "strategy_name": "ema_trend",
            "refresh_mt5": False,
            "enable_news_guard": True,
        },
    )
    assert r_scan.status_code == 200
    sdata = r_scan.get_json()["data"]
    assert sdata["news_guard"]["status"] == "ACTIVE_LOCK"
    assert any("News Guard" in r["title"] for r in sdata["signal"]["analysis"]["reasons"])

    r_del = client.delete(f"/api/news/events/{ev_id}")
    assert r_del.status_code == 200


def test_telegram_config_endpoints(tmp_path) -> None:
    from quant_backtester.web.service_adapter import QuantWebAdapter

    adapter = QuantWebAdapter(
        history_dir=tmp_path / "hist",
        policies_dir=tmp_path / "policies",
        news_dir=tmp_path / "news",
    )
    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    r0 = client.get("/api/telegram/config")
    assert r0.status_code == 200
    assert r0.get_json()["config"]["configured"] is False

    r1 = client.post(
        "/api/telegram/config",
        json={"bot_token": "123456789:ABCDEF123456", "chat_id": "55512345", "enabled": True},
    )
    assert r1.status_code == 200
    d1 = r1.get_json()["config"]
    assert d1["configured"] is True
    assert d1["chat_id"] == "55512345"
    assert d1["bot_token_masked"].startswith("123456")

    # Updating chat_id with empty token preserves existing bot_token
    r2 = client.post(
        "/api/telegram/config",
        json={"bot_token": "", "chat_id": "55599999", "enabled": True},
    )
    assert r2.status_code == 200
    d2 = r2.get_json()["config"]
    assert d2["configured"] is True
    assert d2["chat_id"] == "55599999"


def test_history_and_weekly_report_delete_single_and_all(tmp_path) -> None:
    import json
    from quant_backtester.web.service_adapter import QuantWebAdapter

    hist_dir = tmp_path / "hist"
    wk_dir = tmp_path / "weekly"
    wk_dir.mkdir(parents=True, exist_ok=True)
    # Seed 2 fake weekly reports (.json + .md)
    for wid in ("weekly_regime_test_2026-W49", "weekly_regime_test_2026-W50"):
        (wk_dir / f"{wid}.json").write_text(
            json.dumps({"report_id": wid, "week_label": wid[-8:], "dataset_id": "test", "metrics": {}}),
            encoding="utf-8",
        )
        (wk_dir / f"{wid}.md").write_text(f"# {wid}\n", encoding="utf-8")

    adapter = QuantWebAdapter(
        history_dir=hist_dir,
        policies_dir=tmp_path / "policies",
        news_dir=tmp_path / "news",
        weekly_dir=wk_dir,
    )
    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    # Create 2 history runs via quick backtest
    for _ in range(2):
        r = client.post(
            "/api/backtest/run",
            json={"dataset_id": "synthetic_multi_regime_360", "strategy_name": "ema_trend"},
        )
        assert r.status_code == 200

    hist_before = client.get("/api/history").get_json()["history"]
    assert len(hist_before) == 2

    # Single delete history
    rid0 = hist_before[0]["run_id"]
    r_del_one = client.delete(f"/api/history/{rid0}")
    assert r_del_one.status_code == 200
    assert len(client.get("/api/history").get_json()["history"]) == 1
    assert not (hist_dir / f"{rid0}.json").exists()

    # Delete all history
    r_del_all = client.delete("/api/history")
    assert r_del_all.status_code == 200
    assert r_del_all.get_json()["deleted_count"] == 1
    assert client.get("/api/history").get_json()["history"] == []

    # Single delete weekly report (.json + .md)
    r_wk_one = client.delete("/api/reports/weekly/weekly_regime_test_2026-W49")
    assert r_wk_one.status_code == 200
    assert not (wk_dir / "weekly_regime_test_2026-W49.json").exists()
    assert not (wk_dir / "weekly_regime_test_2026-W49.md").exists()
    assert (wk_dir / "weekly_regime_test_2026-W50.json").exists()

    # Delete all weekly reports
    r_wk_all = client.delete("/api/reports/weekly")
    assert r_wk_all.status_code == 200
    assert r_wk_all.get_json()["deleted_count"] == 1
    assert not (wk_dir / "weekly_regime_test_2026-W50.json").exists()
    assert not (wk_dir / "weekly_regime_test_2026-W50.md").exists()


def test_regime_meta_labeling_atr_and_live_signal_vault_integration(tmp_path) -> None:
    import math
    from quant_backtester.web.service_adapter import QuantWebAdapter

    adapter = QuantWebAdapter(
        history_dir=tmp_path / "hist",
        policies_dir=tmp_path / "policies",
        news_dir=tmp_path / "news",
    )
    # Pre-seed empty news cache so test is 100% offline & fast
    news_dir = tmp_path / "news"
    news_dir.mkdir(parents=True, exist_ok=True)
    (news_dir / "xauusd_news_cache.json").write_text(
        '{"fetched_unix": 9999999999, "fetched_at": "test", "calendar_events": [], "headlines": []}',
        encoding="utf-8",
    )

    # Upload a 500-bar oscillating + trending synthetic CSV so meta-labeling has plenty of signals
    n = 500
    times = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    closes = [
        3000.0 + 0.35 * i + 25.0 * math.sin(i / 6.0) + 12.0 * math.cos(i / 17.0)
        for i in range(n)
    ]
    opens = [closes[max(0, i - 1)] for i in range(n)]
    csv_buf = io.StringIO()
    pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": [max(o, c) + 5.0 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 5.0 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0 + (i % 5) * 150.0 for i in range(n)],
        }
    ).to_csv(csv_buf, index=False)
    ds_meta = adapter.datasets.register_csv_bytes("meta_atr_test.csv", csv_buf.getvalue().encode("utf-8"))
    ds_id = ds_meta["dataset_id"]

    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    # 1. Train Regime Bot with Meta-Labeling ML + Dynamic ATR SL/TP + Time Barrier
    r_reg = client.post(
        "/api/regime/train-and-run",
        json={
            "dataset_id": ds_id,
            "train_ratio": 0.65,
            "preset": "core_7",
            "transition_policy": "HOLD_UNTIL_EXIT",
            "enable_meta_labeling": True,
            "meta_min_prob": 0.50,
            "engine_config": {
                "fee_rate": 0.0001,
                "slippage_rate": 0.0001,
                "stop_loss_pct": 0.005,
                "take_profit_pct": 0.012,
                "use_atr_sl_tp": True,
                "max_holding_bars": 24,
            },
            "detector_config": {"granularity": "TREND_ONLY", "min_confirm_bars": 2},
            "trainer_config": {"min_trades_per_regime": 1, "min_score_to_trade": -50.0},
        },
    )
    assert r_reg.status_code == 200
    reg_data = r_reg.get_json()["data"]
    assert reg_data["meta_labeling"]["enabled"] is True
    assert "diagnostics" in reg_data["meta_labeling"]
    assert isinstance(reg_data["meta_labeling"]["blocked_oos_signals"], int)
    pm = reg_data["policy_map"]
    assert "meta_model" in pm["metadata"]
    assert pm["metadata"]["meta_min_prob"] == 0.50

    # Ensure meta_model is fitted so scan_live_signal activates MetaFilteredStrategy
    if not pm["metadata"]["meta_model"].get("is_fitted"):
        pm["metadata"]["meta_model"]["is_fitted"] = True

    # 2. Save policy (with embedded meta_model) to Policy Vault
    r_save = client.post(
        "/api/policies",
        json={
            "name": "Meta ML + ATR Policy",
            "dataset_id": ds_id,
            "preset": "core_7",
            "oos_metrics": reg_data["oos_metrics"],
            "engine_config": {"use_atr_sl_tp": True, "max_holding_bars": 24},
            "policy_map": pm,
        },
    )
    assert r_save.status_code == 200
    pid = r_save.get_json()["policy"]["policy_id"]

    # 3. Call /api/signal/scan using saved policy_id and verify meta_labeling is active
    r_scan = client.post(
        "/api/signal/scan",
        json={
            "dataset_id": ds_id,
            "mode": "POLICY_MAP",
            "policy_id": pid,
            "refresh_mt5": False,
            "enable_news_guard": False,
            "engine_config": {"use_atr_sl_tp": True, "max_holding_bars": 24},
        },
    )
    assert r_scan.status_code == 200
    sig = r_scan.get_json()["data"]["signal"]
    assert sig["meta_labeling"]["enabled"] is True
    assert sig["meta_labeling"]["min_prob_pct"] == 50.0
    assert any(r["title"] == "Bộ lọc Meta-Labeling ML" for r in sig["analysis"]["reasons"])


def test_auto_bot_api_lifecycle(tmp_path) -> None:
    from quant_backtester.web.service_adapter import QuantWebAdapter

    news_dir = tmp_path / "news"
    news_dir.mkdir(parents=True, exist_ok=True)
    (news_dir / "xauusd_news_cache.json").write_text(
        '{"fetched_unix": 9999999999, "fetched_at": "test", "calendar_events": [], "headlines": []}',
        encoding="utf-8",
    )

    adapter = QuantWebAdapter(
        history_dir=tmp_path / "hist",
        policies_dir=tmp_path / "policies",
        news_dir=news_dir,
        bot_dir=tmp_path / "bot",
    )
    app = create_app(adapter=adapter)
    app.config["TESTING"] = True
    client = app.test_client()

    try:
        # 0. SPA shell includes Auto-Bot tab & nav pill
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert b'data-route="auto-bot"' in r_home.data
        assert b'id="bot-nav-pill"' in r_home.data

        # 1. GET default config
        r_cfg = client.get("/api/bot/config")
        assert r_cfg.status_code == 200
        cfg = r_cfg.get_json()["config"]
        assert cfg["mode"] == "PAPER"
        assert cfg["mt5_symbol"] == "XAUUSDc"
        assert cfg["safety"]["fixed_lot"] == 0.01
        assert cfg["safety"]["magic_number"] == 202612

        # 2. POST invalid config -> 400
        r_bad_cfg = client.post("/api/bot/config", json={"mode": "INVALID_MODE"})
        assert r_bad_cfg.status_code == 400
        assert r_bad_cfg.get_json()["ok"] is False

        # 3. LIVE mode without 2-step confirmation cannot start -> 400
        r_live_cfg = client.post(
            "/api/bot/config",
            json={"mode": "LIVE", "safety": {"allow_live_real_money": False}},
        )
        assert r_live_cfg.status_code == 200
        r_live_start = client.post("/api/bot/start")
        assert r_live_start.status_code == 400
        assert r_live_start.get_json()["ok"] is False

        # 4. Save valid PAPER config targeting offline synthetic dataset
        r_save = client.post(
            "/api/bot/config",
            json={
                "mode": "PAPER",
                "dataset_id": "synthetic_multi_regime_360",
                "mt5_symbol": "XAUUSDc",
                "sl_pct": 0.0045,
                "tp_pct": 0.011,
                "poll_interval_sec": 3600,
                "enable_news_guard": False,
                "notify_telegram": False,
                "safety": {
                    "fixed_lot": 0.02,
                    "max_daily_trades": 4,
                    "no_chase_on_start": False,
                    "allow_live_real_money": False,
                },
            },
        )
        assert r_save.status_code == 200
        saved_cfg = r_save.get_json()["config"]
        assert saved_cfg["mode"] == "PAPER"
        assert saved_cfg["dataset_id"] == "synthetic_multi_regime_360"
        assert saved_cfg["safety"]["fixed_lot"] == 0.02

        # 5. GET status & health
        r_st = client.get("/api/bot/status")
        assert r_st.status_code == 200
        st = r_st.get_json()["data"]
        assert st["running"] is False
        assert st["mode"] == "PAPER"
        assert st["account"]["ok"] is True
        assert st["account"]["currency"] == "USC"
        assert st["account"]["balance"] == 1000.0
        assert st["account"]["balance_usd_equiv"] == 10.0

        r_health = client.get("/api/bot/health")
        assert r_health.status_code == 200
        hdata = r_health.get_json()["data"]
        assert "mt5_available" in hdata
        assert "execution_mode" in hdata

        # 6. POST run-once (deterministic single tick in PAPER mode)
        r_once = client.post("/api/bot/run-once")
        assert r_once.status_code == 200
        once_data = r_once.get_json()["data"]
        assert once_data["ok"] is True
        assert once_data["mode"] == "PAPER"
        assert once_data["signal_action"] in {
            "BUY",
            "SELL",
            "EXIT",
            "HOLD_LONG",
            "HOLD_SHORT",
            "WAIT",
            "CASH",
        }
        assert "action_taken" in once_data

        # 7. POST start -> running=True, and mode switch while running is rejected (400)
        r_start = client.post("/api/bot/start")
        assert r_start.status_code == 200
        start_data = r_start.get_json()["data"]
        assert start_data["ok"] is True
        assert start_data["status"]["running"] is True

        r_switch_err = client.post("/api/bot/config", json={"mode": "DEMO"})
        assert r_switch_err.status_code == 400

        # Ensure an open paper position exists so soft-stop arms cleanly
        broker = adapter.bot._get_broker()
        if not broker.get_open_positions(saved_cfg["safety"]["magic_number"]):
            order_res = broker.submit_live_order(
                {
                    "side": "LONG",
                    "symbol": "XAUUSDc",
                    "volume": 0.02,
                    "price": 3000.0,
                    "sl": 2986.5,
                    "tp": 3033.0,
                    "magic": saved_cfg["safety"]["magic_number"],
                }
            )
            assert order_res["ok"] is True

        # 8. Soft-stop waits while position is open
        r_soft = client.post("/api/bot/stop", json={"soft": True})
        assert r_soft.status_code == 200
        soft_data = r_soft.get_json()["data"]
        assert soft_data["stopping_soft"] is True
        assert soft_data["status"]["running"] is True
        assert soft_data["status"]["stopping_soft"] is True

        # 9. Immediate stop terminates runner cleanly
        r_stop = client.post("/api/bot/stop", json={"soft": False})
        assert r_stop.status_code == 200
        stop_data = r_stop.get_json()["data"]
        assert stop_data["stopping_soft"] is False
        assert stop_data["status"]["running"] is False

        # 10. Kill-switch closes open bot positions and halts bot
        r_kill = client.post("/api/bot/kill-switch", json={"reason": "TEST_EMERGENCY"})
        assert r_kill.status_code == 200
        kill_data = r_kill.get_json()["data"]
        assert kill_data["ok"] is True
        assert kill_data["reason"] == "TEST_EMERGENCY"
        assert len(kill_data["closed_positions"]) >= 1
        assert kill_data["status"]["running"] is False
        assert kill_data["status"]["kill_switch_active"] is True
        assert len(kill_data["status"]["open_positions"]) == 0

        # 11. GET logs & trades
        r_logs = client.get("/api/bot/logs?limit=25")
        assert r_logs.status_code == 200
        logs = r_logs.get_json()["logs"]
        events = {entry["event"] for entry in logs}
        assert "CONFIG_SAVED" in events
        assert "BOT_STARTED" in events
        assert "BOT_SOFT_STOP_REQUESTED" in events
        assert "BOT_STOPPED" in events
        assert "KILL_SWITCH" in events

        r_trades = client.get("/api/bot/trades?limit=25")
        assert r_trades.status_code == 200
        trades = r_trades.get_json()["trades"]
        assert len(trades) >= 1
        assert any(t["reason"] == "TEST_EMERGENCY" for t in trades)
    finally:
        adapter.bot.stop(soft=False)




