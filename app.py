"""Ứng dụng Flask cho hệ thống hỗ trợ sàng lọc nguy cơ đái tháo đường (Project v2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

import config
from agents import CoordinatorAgent
from features import FEATURE_COLUMNS, FEATURE_SPECS


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def create_app(
    coordinator: CoordinatorAgent | None = None,
    audit_log_path: str | Path | None = None,
) -> Flask:
    """Khởi tạo Flask app với các route /, /api/assess, /api/audit và /api/metrics."""
    app = Flask(
        __name__,
        template_folder=str(config.TEMPLATES_DIR),
    )

    resolved_audit_path = (
        Path(audit_log_path)
        if audit_log_path
        else (config.LOGS_DIR / "audit.jsonl")
    )
    mas_coordinator = coordinator or CoordinatorAgent(
        audit_log_path=resolved_audit_path
    )
    app.config["COORDINATOR"] = mas_coordinator
    app.config["AUDIT_LOG_PATH"] = resolved_audit_path

    def _collect_dashboard_metrics() -> dict[str, Any]:
        return {
            "model_comparison": _load_json_safe(
                config.resolve_path(config.MODEL_COMPARISON_PATH)
            ),
            "model_meta": _load_json_safe(
                config.resolve_path(config.MODEL_META_PATH)
            ),
            "mas_benchmark": _load_json_safe(
                config.resolve_path(config.MAS_BENCHMARK_PATH)
            ),
        }

    @app.get("/")
    def index() -> str:
        specs = [
            {
                "name": col,
                "unit": FEATURE_SPECS[col].unit,
                "min_value": FEATURE_SPECS[col].min_value,
                "max_value": FEATURE_SPECS[col].max_value,
                "is_integer": FEATURE_SPECS[col].is_integer,
                "description": FEATURE_SPECS[col].description,
            }
            for col in FEATURE_COLUMNS
        ]
        metrics = _collect_dashboard_metrics()
        return render_template(
            "index.html",
            feature_specs=specs,
            model_comparison=metrics["model_comparison"],
            model_meta=metrics["model_meta"],
            mas_benchmark=metrics["mas_benchmark"],
        )

    @app.post("/api/assess")
    def api_assess() -> tuple[Any, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "status": "validation_error",
                        "is_valid": False,
                        "errors": ["Payload JSON không hợp lệ hoặc bị trống."],
                    }
                ),
                400,
            )

        if isinstance(payload.get("patient_data"), dict):
            patient_input = payload["patient_data"]
        else:
            patient_input = {
                key: val
                for key, val in payload.items()
                if key not in ("adherence_level", "question")
            }

        adherence_level = str(payload.get("adherence_level", "AVERAGE"))
        question = str(payload.get("question", "") or "")

        result = mas_coordinator.assess(
            patient_data=patient_input,
            adherence_level=adherence_level,
            question=question,
        )
        status_code = 200 if result.get("is_valid") else 400
        return jsonify(result), status_code

    @app.get("/api/audit")
    def api_audit() -> tuple[Any, int]:
        raw_limit = request.args.get("limit", default="20")
        try:
            limit = max(1, min(200, int(raw_limit)))
        except ValueError:
            limit = 20

        log_path: Path = app.config["AUDIT_LOG_PATH"]
        if not log_path.exists():
            return jsonify({"count": 0, "total_logged": 0, "records": []}), 200

        lines = [
            line.strip()
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records: list[dict[str, Any]] = []
        for line in reversed(lines[-limit:]):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        return (
            jsonify(
                {
                    "count": len(records),
                    "total_logged": len(lines),
                    "records": records,
                }
            ),
            200,
        )

    @app.get("/api/metrics")
    def api_metrics() -> tuple[Any, int]:
        return jsonify(_collect_dashboard_metrics()), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
