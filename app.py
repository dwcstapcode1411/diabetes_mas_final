"""Ứng dụng Flask cho hệ thống hỗ trợ sàng lọc nguy cơ đái tháo đường (Project v2)."""

from __future__ import annotations

import csv
import io
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request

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

    # --- Batch Clinical Triage CSV (v3.6) ---
    @app.get("/api/batch_sample_csv")
    def api_batch_sample_csv() -> Response:
        sample_rows = [
            {"patient_id": "BN_001_HIGH", "Pregnancies": 5, "Glucose": 192, "BloodPressure": 88, "SkinThickness": 36, "Insulin": 220, "BMI": 37.8, "DiabetesPedigreeFunction": 1.10, "Age": 50, "adherence_level": "POOR"},
            {"patient_id": "BN_002_CONFLICT", "Pregnancies": 0, "Glucose": 165, "BloodPressure": 58, "SkinThickness": 12, "Insulin": 25, "BMI": 18.5, "DiabetesPedigreeFunction": 0.08, "Age": 21, "adherence_level": "AVERAGE"},
            {"patient_id": "BN_003_HIGH", "Pregnancies": 3, "Glucose": 158, "BloodPressure": 76, "SkinThickness": 35, "Insulin": 180, "BMI": 34.5, "DiabetesPedigreeFunction": 0.65, "Age": 48, "adherence_level": "POOR"},
            {"patient_id": "BN_004_BORDERLINE", "Pregnancies": 2, "Glucose": 124, "BloodPressure": 74, "SkinThickness": 28, "Insulin": 115, "BMI": 28.8, "DiabetesPedigreeFunction": 0.42, "Age": 34, "adherence_level": "AVERAGE"},
            {"patient_id": "BN_005_MOD", "Pregnancies": 4, "Glucose": 136, "BloodPressure": 84, "SkinThickness": 30, "Insulin": 145, "BMI": 31.2, "DiabetesPedigreeFunction": 0.52, "Age": 43, "adherence_level": "AVERAGE"},
            {"patient_id": "BN_006_LOW", "Pregnancies": 1, "Glucose": 92, "BloodPressure": 68, "SkinThickness": 20, "Insulin": 85, "BMI": 22.4, "DiabetesPedigreeFunction": 0.22, "Age": 26, "adherence_level": "GOOD"},
            {"patient_id": "BN_007_HIGH", "Pregnancies": 6, "Glucose": 176, "BloodPressure": 92, "SkinThickness": 38, "Insulin": 240, "BMI": 36.2, "DiabetesPedigreeFunction": 0.88, "Age": 54, "adherence_level": "POOR"},
            {"patient_id": "BN_008_LOW", "Pregnancies": 0, "Glucose": 88, "BloodPressure": 64, "SkinThickness": 18, "Insulin": 70, "BMI": 21.1, "DiabetesPedigreeFunction": 0.19, "Age": 23, "adherence_level": "GOOD"},
            {"patient_id": "BN_009_MOD", "Pregnancies": 3, "Glucose": 129, "BloodPressure": 80, "SkinThickness": 27, "Insulin": 130, "BMI": 29.6, "DiabetesPedigreeFunction": 0.48, "Age": 39, "adherence_level": "AVERAGE"},
            {"patient_id": "BN_010_LOW", "Pregnancies": 2, "Glucose": 98, "BloodPressure": 72, "SkinThickness": 22, "Insulin": 90, "BMI": 24.0, "DiabetesPedigreeFunction": 0.30, "Age": 29, "adherence_level": "GOOD"},
            {"patient_id": "BN_011_BORDERLINE", "Pregnancies": 1, "Glucose": 119, "BloodPressure": 78, "SkinThickness": 26, "Insulin": 125, "BMI": 29.8, "DiabetesPedigreeFunction": 0.45, "Age": 36, "adherence_level": "AVERAGE"},
            {"patient_id": "BN_012_INVALID_BMI", "Pregnancies": 1, "Glucose": 115, "BloodPressure": 70, "SkinThickness": 22, "Insulin": 90, "BMI": 500, "DiabetesPedigreeFunction": 0.35, "Age": 32, "adherence_level": "AVERAGE"},
        ]
        headers = ["patient_id", *FEATURE_COLUMNS, "adherence_level"]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=headers)
        writer.writeheader()
        writer.writerows(sample_rows)
        return Response(
            buf.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="sample_batch_patients.csv"'
            },
        )

    @app.post("/api/batch_assess")
    def api_batch_assess() -> tuple[Any, int]:
        rows: list[dict[str, Any]] = []
        force_fallback = True

        if "file" in request.files:
            uploaded = request.files["file"]
            if not uploaded or not uploaded.filename:
                return jsonify({"status": "validation_error", "errors": ["Chưa chọn tệp CSV."]}), 400
            if not uploaded.filename.lower().endswith(".csv"):
                return jsonify({"status": "validation_error", "errors": ["Chỉ hỗ trợ tệp định dạng .csv."]}), 400
            raw_bytes = uploaded.read(2 * 1024 * 1024 + 1)
            if len(raw_bytes) > 2 * 1024 * 1024:
                return jsonify({"status": "validation_error", "errors": ["Tệp CSV vượt quá giới hạn 2 MB."]}), 400
            try:
                text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                try:
                    text = raw_bytes.decode("latin-1")
                except UnicodeDecodeError:
                    return jsonify({"status": "validation_error", "errors": ["Không thể giải mã tệp CSV (yêu cầu UTF-8)."]}), 400

            reader = csv.DictReader(io.StringIO(text))
            fieldnames = [f.strip() for f in (reader.fieldnames or []) if f and f.strip()]
            if not fieldnames:
                return jsonify({"status": "validation_error", "errors": ["Tệp CSV rỗng hoặc thiếu dòng tiêu đề (header)."]}), 400
            missing_cols = [c for c in FEATURE_COLUMNS if c not in fieldnames]
            if missing_cols:
                return (
                    jsonify(
                        {
                            "status": "validation_error",
                            "errors": [
                                f"Tệp CSV thiếu cột đặc trưng bắt buộc: {', '.join(missing_cols)}"
                            ],
                        }
                    ),
                    400,
                )
            for row in reader:
                clean_row = {
                    (k.strip() if isinstance(k, str) else k): (v.strip() if isinstance(v, str) else v)
                    for k, v in row.items()
                    if k is not None
                }
                if any(str(v or "").strip() for v in clean_row.values()):
                    rows.append(clean_row)
        else:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
                return (
                    jsonify(
                        {
                            "status": "validation_error",
                            "errors": ["Cần tải tệp CSV (multipart field 'file') hoặc gửi JSON {'rows': [...]}."],
                        }
                    ),
                    400,
                )
            rows = [r for r in payload["rows"] if isinstance(r, dict)]
            if "force_fallback" in payload:
                force_fallback = bool(payload["force_fallback"])

        if not rows:
            return jsonify({"status": "validation_error", "errors": ["Danh sách bệnh nhân trong lô bị rỗng."]}), 400

        try:
            result = mas_coordinator.assess_batch(
                rows=rows, max_rows=50, force_fallback=force_fallback
            )
        except Exception as exc:
            return jsonify({"status": "internal_error", "errors": [f"Lỗi xử lý lô: {exc}"]}), 500
        return jsonify(result), 200

    # --- Dynamic RAG Document Ingestion (v3.6) ---
    @app.get("/api/kb/docs")
    def api_kb_docs() -> tuple[Any, int]:
        return jsonify(mas_coordinator.kg_agent.list_all_documents()), 200

    @app.post("/api/kb/upload")
    def api_kb_upload() -> tuple[Any, int]:
        if "file" not in request.files:
            return jsonify({"status": "validation_error", "errors": ["Thiếu trường tệp 'file' (.pdf hoặc .txt)."]}), 400
        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"status": "validation_error", "errors": ["Chưa chọn tệp tài liệu."]}), 400

        filename = Path(uploaded.filename).name
        ext = Path(filename).suffix.lower()
        if ext not in (".txt", ".pdf"):
            return jsonify({"status": "validation_error", "errors": ["Chỉ hỗ trợ tệp phác đồ .txt hoặc .pdf."]}), 400

        max_bytes = 2 * 1024 * 1024
        raw_bytes = uploaded.read(max_bytes + 1)
        if not raw_bytes:
            return jsonify({"status": "validation_error", "errors": ["Tệp tải lên bị rỗng."]}), 400
        if len(raw_bytes) > max_bytes:
            return jsonify({"status": "validation_error", "errors": ["Kích thước tệp vượt quá giới hạn tối đa 2 MB."]}), 400

        try:
            if ext == ".txt":
                extracted_text = raw_bytes.decode("utf-8-sig")
            else:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                page_texts = [
                    (page.extract_text() or "").strip() for page in reader.pages
                ]
                extracted_text = "\n\n".join(p for p in page_texts if p)
        except Exception as exc:
            return jsonify({"status": "validation_error", "errors": [f"Không thể trích xuất văn bản từ tệp: {exc}"]}), 400

        try:
            info = mas_coordinator.kg_agent.add_custom_document(
                filename=filename, text=extracted_text
            )
        except ValueError as val_err:
            return jsonify({"status": "validation_error", "errors": [str(val_err)]}), 400
        except Exception as exc:
            return jsonify({"status": "internal_error", "errors": [f"Lỗi lập chỉ mục tài liệu: {exc}"]}), 500

        return jsonify({"status": "ok", **info}), 200

    @app.delete("/api/kb/custom")
    def api_kb_clear_custom() -> tuple[Any, int]:
        res = mas_coordinator.kg_agent.clear_custom_documents()
        return jsonify({"status": "ok", **res}), 200

    return app


app = create_app()


if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
