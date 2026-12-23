"""Flask REST API & SPA server for QuantBacktester Pro."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from quant_backtester.versioning import ENGINE_VERSION

from .data_sources import DatasetStore
from .mt5_updater import get_mt5_status, run_mt5_update_bridge
from .service_adapter import QuantWebAdapter


def _json_error(message: str, status_code: int = 400, error_type: str = "BadRequest") -> tuple[Any, int]:
    return jsonify({"ok": False, "error": message, "error_type": error_type}), status_code


def create_app(adapter: QuantWebAdapter | None = None) -> Flask:
    """Create and configure the QuantBacktester Pro Flask web application."""
    base_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(base_dir / "templates"),
        static_folder=str(base_dir / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB CSV limit
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

    @app.after_request
    def _no_cache_static(response: Any) -> Any:
        if request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    svc = adapter or QuantWebAdapter(DatasetStore())
    app.extensions["quant_adapter"] = svc

    @app.get("/")
    def index() -> Any:
        return render_template("index.html", engine_version=ENGINE_VERSION)

    @app.get("/api/health")
    def api_health() -> Any:
        return jsonify(
            {
                "ok": True,
                "service": "QuantBacktester Pro",
                "engine_version": ENGINE_VERSION,
                "strategies_count": len(svc.list_strategies_metadata()),
            }
        )

    @app.get("/api/datasets")
    def api_datasets() -> Any:
        return jsonify({"ok": True, "datasets": svc.datasets.list_datasets()})

    @app.post("/api/datasets/upload")
    def api_dataset_upload() -> Any:
        if "file" not in request.files:
            return _json_error("Thiếu tệp tải lên (field 'file').", 400, "ValidationError")
        f = request.files["file"]
        if not f or not f.filename:
            return _json_error("Tên tệp không hợp lệ.", 400, "ValidationError")
        if not f.filename.lower().endswith(".csv"):
            return _json_error("Chỉ hỗ trợ tệp định dạng .csv.", 400, "ValidationError")
        try:
            meta = svc.datasets.register_csv_bytes(f.filename, f.read())
            return jsonify({"ok": True, "dataset": meta})
        except Exception as exc:
            return _json_error(str(exc), 400, type(exc).__name__)

    @app.get("/api/strategies")
    def api_strategies() -> Any:
        return jsonify({"ok": True, "strategies": svc.list_strategies_metadata()})

    @app.post("/api/backtest/run")
    def api_backtest_run() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.run_single_backtest(payload)
            return jsonify({"ok": True, "data": res})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/regime/detect")
    def api_regime_detect() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.run_regime_detect(payload)
            return jsonify({"ok": True, "data": res})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/regime/train-and-run")
    def api_regime_train_and_run() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.run_regime_train_and_backtest(payload)
            return jsonify({"ok": True, "data": res})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/walk-forward/run")
    def api_walk_forward_run() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.run_walk_forward_validation(payload)
            return jsonify({"ok": True, "data": res})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/signal/scan")
    def api_signal_scan() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.scan_live_signal(payload)
            return jsonify({"ok": True, "data": res})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/reports/weekly/generate")
    def api_weekly_report_generate() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.generate_weekly_report(payload)
            return jsonify({"ok": True, "data": res})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/reports/weekly")
    def api_weekly_reports_list() -> Any:
        try:
            limit = int(request.args.get("limit", 4))
            res = svc.list_weekly_reports(limit=limit)
            return jsonify({"ok": True, "data": res})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/reports/weekly/<report_id>")
    def api_weekly_report_detail(report_id: str) -> Any:
        try:
            item = svc.get_weekly_report(report_id)
            return jsonify({"ok": True, "item": item})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.delete("/api/reports/weekly/<report_id>")
    def api_weekly_report_delete(report_id: str) -> Any:
        try:
            svc.delete_weekly_report(report_id)
            return jsonify({"ok": True, "deleted": report_id})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.delete("/api/reports/weekly")
    def api_weekly_report_clear() -> Any:
        deleted_count = svc.clear_weekly_reports()
        return jsonify({"ok": True, "deleted_count": deleted_count})

    @app.get("/api/policies")
    def api_policies_list() -> Any:
        return jsonify({"ok": True, "policies": svc.list_saved_policies()})

    @app.post("/api/policies")
    def api_policies_save() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            item = svc.save_policy_to_vault(payload)
            return jsonify({"ok": True, "policy": item})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/policies/<policy_id>")
    def api_policies_detail(policy_id: str) -> Any:
        try:
            item = svc.get_saved_policy(policy_id)
            return jsonify({"ok": True, "policy": item})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.delete("/api/policies/<policy_id>")
    def api_policies_delete(policy_id: str) -> Any:
        try:
            svc.delete_saved_policy(policy_id)
            return jsonify({"ok": True, "deleted": policy_id})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.get("/api/news/xauusd")
    def api_news_xauusd() -> Any:
        try:
            refresh = str(request.args.get("refresh", "0")).lower() in {"1", "true", "yes"}
            before_min = int(request.args.get("before_min", 30))
            after_min = int(request.args.get("after_min", 20))
            brief = svc.get_xau_news_brief(
                force_refresh=refresh,
                before_min=before_min,
                after_min=after_min,
            )
            return jsonify({"ok": True, "data": brief})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/news/events")
    def api_news_add_event() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            ev = svc.add_custom_news_event(payload)
            return jsonify({"ok": True, "event": ev})
        except (KeyError, ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)

    @app.delete("/api/news/events/<event_id>")
    def api_news_delete_event(event_id: str) -> Any:
        try:
            svc.delete_custom_news_event(event_id)
            return jsonify({"ok": True, "deleted": event_id})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.get("/api/telegram/config")
    def api_telegram_get_config() -> Any:
        return jsonify({"ok": True, "config": svc.get_telegram_config()})

    @app.post("/api/telegram/config")
    def api_telegram_save_config() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            cfg = svc.save_telegram_config(payload)
            return jsonify({"ok": True, "config": cfg})
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)

    @app.post("/api/telegram/test")
    def api_telegram_test() -> Any:
        try:
            res = svc.send_telegram_test()
            return jsonify({"ok": True, "data": res})
        except Exception as exc:
            return _json_error(str(exc), 400, type(exc).__name__)

    @app.get("/api/history")
    def api_history() -> Any:
        return jsonify({"ok": True, "history": svc.list_history()})

    @app.get("/api/history/<run_id>")
    def api_history_detail(run_id: str) -> Any:
        try:
            item = svc.get_history_item(run_id)
            return jsonify({"ok": True, "item": item})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.delete("/api/history/<run_id>")
    def api_history_delete(run_id: str) -> Any:
        try:
            svc.delete_history_item(run_id)
            return jsonify({"ok": True, "deleted": run_id})
        except KeyError as exc:
            return _json_error(str(exc), 404, "NotFound")

    @app.delete("/api/history")
    def api_history_clear() -> Any:
        deleted_count = svc.clear_history()
        return jsonify({"ok": True, "deleted_count": deleted_count})

    @app.get("/api/mt5/status")
    def api_mt5_status() -> Any:
        root = svc.datasets._root
        db_path = svc.datasets._sqlite_db_path()
        return jsonify({"ok": True, "status": get_mt5_status(project_root=root, db_path=db_path)})

    @app.post("/api/mt5/update")
    def api_mt5_update() -> Any:
        payload = request.get_json(silent=True) or {}
        tables = payload.get("tables")
        include_missing = bool(payload.get("include_missing_recommended", False))
        custom_tables = payload.get("custom_tables") or []
        if isinstance(custom_tables, str):
            custom_tables = [x.strip() for x in custom_tables.split(",") if x.strip()]

        root = svc.datasets._root
        db_path = svc.datasets._sqlite_db_path()
        report = run_mt5_update_bridge(
            project_root=root,
            db_path=db_path,
            tables=tables,
            include_missing_recommended=include_missing,
            custom_tables=custom_tables,
        )
        return jsonify(
            {
                "ok": bool(report.get("ok", False)),
                "error": report.get("error"),
                "summary": report.get("summary"),
                "results": report.get("results", []),
                "datasets": svc.datasets.list_datasets(),
                "status": get_mt5_status(project_root=root, db_path=db_path),
            }
        )

    # ------------------------------------------------------------------
    # Auto-Trading Bot (MT5 / Paper) REST API
    # ------------------------------------------------------------------

    @app.get("/api/bot/status")
    def api_bot_status() -> Any:
        try:
            return jsonify({"ok": True, "data": svc.bot_status()})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/bot/config")
    def api_bot_get_config() -> Any:
        try:
            return jsonify({"ok": True, "config": svc.bot_get_config()})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/bot/config")
    def api_bot_save_config() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            cfg = svc.bot_save_config(payload)
            return jsonify({"ok": True, "config": cfg})
        except (ValueError, RuntimeError, TypeError, KeyError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/bot/start")
    def api_bot_start() -> Any:
        try:
            res = svc.bot_start()
            return jsonify({"ok": True, "data": res})
        except Exception as exc:
            return _json_error(str(exc), 400, type(exc).__name__)

    @app.post("/api/bot/stop")
    def api_bot_stop() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            res = svc.bot_stop(soft=bool(payload.get("soft", False)))
            return jsonify({"ok": True, "data": res})
        except (ValueError, RuntimeError, TypeError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/bot/kill-switch")
    def api_bot_kill_switch() -> Any:
        payload = request.get_json(silent=True) or {}
        reason = str(payload.get("reason") or "MANUAL_KILL_SWITCH")
        try:
            res = svc.bot_kill_switch(reason=reason)
            return jsonify({"ok": True, "data": res})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.post("/api/bot/run-once")
    def api_bot_run_once() -> Any:
        try:
            res = svc.bot_run_once()
            return jsonify({"ok": True, "data": res})
        except (ValueError, RuntimeError, TypeError, KeyError) as exc:
            return _json_error(str(exc), 400, type(exc).__name__)
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/bot/logs")
    def api_bot_logs() -> Any:
        try:
            limit = int(request.args.get("limit", 60))
        except (ValueError, TypeError):
            limit = 60
        try:
            return jsonify({"ok": True, "logs": svc.bot_logs(limit=limit)})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/bot/trades")
    def api_bot_trades() -> Any:
        try:
            limit = int(request.args.get("limit", 50))
        except (ValueError, TypeError):
            limit = 50
        try:
            return jsonify({"ok": True, "trades": svc.bot_trades(limit=limit)})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    @app.get("/api/bot/health")
    def api_bot_health() -> Any:
        try:
            return jsonify({"ok": True, "data": svc.bot_health()})
        except Exception as exc:
            return _json_error(str(exc), 500, type(exc).__name__)

    return app
