"""Ứng dụng Flask cho hệ thống hỗ trợ sàng lọc nguy cơ đái tháo đường (Project v2)."""

from __future__ import annotations

import json
import os
import time
from collections import deque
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
    os.makedirs("logs", exist_ok=True)
    os.makedirs(config.LOGS_DIR, exist_ok=True)

    app = Flask(
        __name__,
        template_folder=str(config.TEMPLATES_DIR),
    )

    resolved_audit_path = (
        Path(audit_log_path)
        if audit_log_path
        else (config.LOGS_DIR / "audit.jsonl")
    )
    os.makedirs(resolved_audit_path.parent, exist_ok=True)
    mas_coordinator = coordinator or CoordinatorAgent(
        audit_log_path=resolved_audit_path
    )
    app.config["COORDINATOR"] = mas_coordinator
    app.config["AUDIT_LOG_PATH"] = resolved_audit_path
    app_start_monotonic = time.monotonic()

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
            "ablation_results": _load_json_safe(
                config.resolve_path(config.ABLATION_RESULTS_PATH)
            )
            or {},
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
            ablation_results=metrics["ablation_results"],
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
                if key not in ("adherence_level", "question", "force_fallback", "explanation_mode")
            }

        adherence_level = str(payload.get("adherence_level", "AVERAGE")).strip().upper()
        question = str(payload.get("question", "") or "")
        explanation_mode = str(payload.get("explanation_mode", "template") or "template").strip().lower()
        raw_force = payload.get("force_fallback", False)
        if isinstance(raw_force, str):
            force_fallback = raw_force.strip().lower() in ("true", "1", "yes", "on")
        else:
            force_fallback = bool(raw_force)

        try:
            result = mas_coordinator.assess(
                patient_data=patient_input,
                adherence_level=adherence_level,
                question=question,
                force_fallback=force_fallback,
                explanation_mode=explanation_mode,
            )
        except Exception as exc:
            return (
                jsonify(
                    {
                        "status": "internal_error",
                        "is_valid": False,
                        "errors": [f"Lỗi hệ thống nội bộ: {exc}"],
                    }
                ),
                500,
            )
        status_code = 200 if result.get("is_valid") else 400
        return jsonify(result), status_code

    @app.post("/api/ask")
    def api_ask() -> tuple[Any, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "status": "validation_error",
                        "errors": ["Payload JSON không hợp lệ hoặc bị trống."],
                    }
                ),
                400,
            )

        question = str(payload.get("question", "") or "").strip()
        if not question:
            return (
                jsonify(
                    {
                        "status": "validation_error",
                        "errors": ["Vui lòng nhập câu hỏi lâm sàng không để trống."],
                    }
                ),
                400,
            )

        raw_force = payload.get("force_fallback", False)
        if isinstance(raw_force, str):
            force_fallback = raw_force.strip().lower() in ("true", "1", "yes", "on")
        else:
            force_fallback = bool(raw_force)

        try:
            result = mas_coordinator.ask_question(
                question=question,
                force_fallback=force_fallback,
            )
        except Exception as exc:
            return (
                jsonify(
                    {
                        "status": "internal_error",
                        "errors": [f"Lỗi hệ thống nội bộ: {exc}"],
                    }
                ),
                500,
            )
        return jsonify(result), 200

    @app.get("/api/audit")
    def api_audit() -> tuple[Any, int]:
        raw_limit = request.args.get("limit", default="20")
        try:
            limit = max(1, min(200, int(raw_limit)))
        except ValueError:
            limit = 20

        log_path: Path = app.config["AUDIT_LOG_PATH"]
        records: list[dict[str, Any]] = []
        total_logged = 0

        if log_path.exists():
            tail_lines: deque[str] = deque(maxlen=limit)
            with log_path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    stripped = raw_line.strip()
                    if stripped:
                        total_logged += 1
                        tail_lines.append(stripped)

            for line in reversed(tail_lines):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        audit_source = "local_jsonl"
        if not records:
            neo4j_records = mas_coordinator.kg_agent.kg_client.read_audit_logs(
                limit=limit
            )
            if neo4j_records:
                records = neo4j_records
                total_logged = len(neo4j_records)
                audit_source = "neo4j_persistent"

        return (
            jsonify(
                {
                    "count": len(records),
                    "total_logged": total_logged,
                    "audit_source": audit_source,
                    "records": records,
                }
            ),
            200,
        )

    @app.get("/health")
    def health() -> tuple[Any, int]:
        model_ready = bool(
            mas_coordinator.dl_agent._model is not None
            or mas_coordinator.dl_agent.model_path.exists()
        )
        kg_health = mas_coordinator.kg_agent.kg_client.check_health()
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_ready": model_ready,
                    "neo4j_status": kg_health["neo4j_status"],
                    "kb_entities_count": kg_health["kb_entities_count"],
                    "uptime_seconds": round(
                        time.monotonic() - app_start_monotonic, 2
                    ),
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
    os.makedirs("logs", exist_ok=True)
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
