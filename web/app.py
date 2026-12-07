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

    return app
