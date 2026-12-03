"""Kiểm thử tự động cho Knowledge Graph, AgentMessage, Hệ 7 Agents, Benchmark & Flask API."""

from __future__ import annotations

import json

import config
from agents import CoordinatorAgent, KGRAGAgent
from app import create_app
from features import FEATURE_COLUMNS
from kb.kb_data import NODES, RELATIONS, SOURCES
from kb.load_kb import KnowledgeGraphClient
from schemas import AGENT_MESSAGE_FIELDS, AgentMessage


def test_1_invalid_biological_range_or_missing_field_blocked(tmp_path) -> None:
    """Test 1: Nhập sai miền sinh học (BMI = 500) hoặc thiếu trường bắt buộc -> chặn & trả về lỗi."""
    coordinator = CoordinatorAgent(audit_log_path=tmp_path / "audit_test1.jsonl")

    # 1a. Sai miền sinh học: BMI = 500
    bad_bmi_payload = {
        "Pregnancies": 1,
        "Glucose": 110,
        "BloodPressure": 70,
        "SkinThickness": 22,
        "Insulin": 85,
        "BMI": 500,
        "DiabetesPedigreeFunction": 0.35,
        "Age": 32,
    }
    res_bad_bmi = coordinator.assess(bad_bmi_payload)
    assert res_bad_bmi["is_valid"] is False
    assert res_bad_bmi["status"] == "validation_error"
    assert any("BMI" in err for err in res_bad_bmi["errors"])
    assert len(res_bad_bmi["raw_agent_messages"]) >= 1
    assert tuple(res_bad_bmi["raw_agent_messages"][0].keys()) == AGENT_MESSAGE_FIELDS

    # 1b. Thiếu trường bắt buộc (thiếu Glucose và Age)
    missing_payload = {
        "Pregnancies": 1,
        "BloodPressure": 70,
        "SkinThickness": 22,
        "Insulin": 85,
        "BMI": 24.5,
        "DiabetesPedigreeFunction": 0.35,
    }
    res_missing = coordinator.assess(missing_payload)
    assert res_missing["is_valid"] is False
    assert res_missing["status"] == "validation_error"
    assert any("Glucose" in err for err in res_missing["errors"])
    assert any("Age" in err for err in res_missing["errors"])

    # 1c. Kiểm tra qua Flask POST /api/assess trả về HTTP 400
    flask_app = create_app(coordinator=coordinator, audit_log_path=tmp_path / "audit_test1.jsonl")
    client = flask_app.test_client()
    resp = client.post("/api/assess", json=bad_bmi_payload)
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["is_valid"] is False
    assert body["errors"]


def test_2_dl_rule_conflict_triggers_human_review(tmp_path) -> None:
    """Test 2: Ca mâu thuẫn (Glucose = 165 nhưng các chỉ số khác rất thấp) -> needs_human_review=True."""
    coordinator = CoordinatorAgent(audit_log_path=tmp_path / "audit_test2.jsonl")
    conflict_case = {
        "Pregnancies": 0,
        "Glucose": 165,
        "BloodPressure": 58,
        "SkinThickness": 12,
        "Insulin": 25,
        "BMI": 18.5,
        "DiabetesPedigreeFunction": 0.08,
        "Age": 21,
    }
    result = coordinator.assess(
        conflict_case,
        adherence_level="AVERAGE",
        question="Tại sao Glucose cao nhưng các chỉ số khác lại thấp?",
    )
    assert result["is_valid"] is True
    assert result["dl_prediction"]["probability"] < 0.35
    assert result["dl_prediction"]["risk_tier"] == "LOW"
    assert len(result["dl_prediction"]["feature_contributions"]) == len(FEATURE_COLUMNS)
    assert result["rule_analysis"]["rule_risk_tier"] == "HIGH"
    assert result["needs_human_review"] is True
    assert len(result["conflict_reasons"]) >= 1
    assert result["explanation"]["human_review_alert"] is not None
    assert "needs_human_review=True" in result["explanation"]["human_review_alert"]


def test_3_kg_retrieval_always_returns_valid_sources_paths_and_docs() -> None:
    """Test 3: Hybrid RAG trả về bằng chứng KG, đường đi đồ thị và tài liệu nguồn S1/S2/S3."""
    assert len(NODES) == 49
    assert len(RELATIONS) == 55

    rule_msg = AgentMessage(
        request_id="req-kg-test",
        agent="RuleBasedAgent",
        status="ok",
        payload={
            "triggered_rules": [
                {
                    "rule_id": "GLUCOSE_DIABETIC",
                    "feature": "Glucose",
                    "severity": "HIGH",
                    "message": "Glucose >= 126 mg/dL đạt ngưỡng đái tháo đường",
                    "source_id": "S2",
                    "kb_ids": ["BIO_GLUCOSE_DIABETIC", "COND_T2D"],
                }
            ],
            "kb_ids": ["BIO_GLUCOSE_DIABETIC", "COND_T2D", "RF_OBESE_BMI"],
        },
        evidence=[],
    )
    patient_msg = AgentMessage(
        request_id="req-kg-test",
        agent="PatientDataAgent",
        status="ok",
        payload={"cleaned_data": {"Glucose": 150, "BMI": 32.0, "BloodPressure": 85}},
        evidence=[],
    )

    valid_sources = set(SOURCES.keys())  # {'S1', 'S2', 'S3'}
    assert valid_sources == {"S1", "S2", "S3"}

    # 3a. Kết nối mặc định (Neo4j Desktop hoặc fallback)
    kg_agent = KGRAGAgent()
    try:
        kg_msg = kg_agent.run(
            rule_msg, patient_msg, question="Nguy cơ biến chứng tim mạch và thận?"
        )
        assert tuple(kg_msg.to_dict().keys()) == AGENT_MESSAGE_FIELDS
        kg_res = kg_msg.payload
        assert kg_res["storage_mode"] in {"neo4j", "local_fallback"}
        assert len(kg_res["evidences"]) > 0
        assert len(kg_res["graph_paths"]) > 0
        assert any(" -[" in gp["path_str"] and "]-> " in gp["path_str"] for gp in kg_res["graph_paths"])
        assert len(kg_res["doc_passages"]) > 0
        for ev in kg_res["evidences"]:
            assert ev["source_id"] in valid_sources
            assert str(ev["citation"]).strip()
        for doc in kg_res["doc_passages"]:
            assert doc["source_id"] in valid_sources
            assert doc["filename"].endswith(".txt")
    finally:
        kg_agent.kg_client.close()

    # 3b. Ép cổng không tồn tại để xác minh LocalGraphStore (NetworkX) fallback tự động
    fallback_client = KnowledgeGraphClient(
        uri="bolt://127.0.0.1:65432", connection_timeout=0.5
    )
    kg_fallback_agent = KGRAGAgent(kg_client=fallback_client)
    kg_fb_msg = kg_fallback_agent.run(
        rule_msg, patient_msg, question="Khuyến cáo dinh dưỡng và vận động WHO"
    )
    kg_fb_res = kg_fb_msg.payload
    assert kg_fb_res["storage_mode"] == "local_fallback"
    assert len(kg_fb_res["evidences"]) > 0
    assert len(kg_fb_res["graph_paths"]) > 0
    assert len(kg_fb_res["doc_passages"]) > 0
    for ev in kg_fb_res["evidences"]:
        assert ev["source_id"] in valid_sources


def test_4_coordinator_end_to_end_protocol_and_audit_log() -> None:
    """Test 4: Chạy toàn bộ CoordinatorAgent end-to-end, kiểm tra AgentMessage & ghi logs/audit.jsonl."""
    audit_path = config.LOGS_DIR / "audit.jsonl"
    before_lines = (
        len(audit_path.read_text(encoding="utf-8").splitlines())
        if audit_path.exists()
        else 0
    )

    coordinator = CoordinatorAgent()
    try:
        high_risk_case = {
            "Pregnancies": 5,
            "Glucose": 192,
            "BloodPressure": 88,
            "SkinThickness": 36,
            "Insulin": 220,
            "BMI": 37.8,
            "DiabetesPedigreeFunction": 1.1,
            "Age": 50,
        }
        result = coordinator.assess(
            high_risk_case,
            adherence_level="POOR",
            question="Cần xét nghiệm gì để khẳng định và phòng biến chứng?",
        )

        assert result["status"] == "ok"
        assert result["is_valid"] is True
        assert result["dl_prediction"]["risk_tier"] == "HIGH"
        assert "optimal_threshold" in result["dl_prediction"]
        assert len(result["dl_prediction"]["feature_contributions"]) == 8
        assert result["rule_analysis"]["rule_risk_tier"] == "HIGH"
        assert result["kg_evidence"]["storage_mode"] in {"neo4j", "local_fallback"}
        assert len(result["kg_evidence"]["evidences"]) > 0
        assert len(result["kg_evidence"]["graph_paths"]) > 0
        assert len(result["kg_evidence"]["doc_passages"]) > 0
        assert result["rl_simulation"]["state"] == "HIGH|POOR"
        assert result["rl_simulation"]["recommended_action"] == "PRIORITY_SPECIALIST_REMINDER"
        assert len(result["trace"]) == 7
        assert all(step["duration_ms"] >= 0 for step in result["trace"])

        # Kiểm tra chuẩn AgentMessage 6 trường cho tất cả message
        raw_msgs = result["raw_agent_messages"]
        assert len(raw_msgs) == 8  # 7 tác tử + thông điệp tổng hợp CoordinatorAgent
        for msg_dict in raw_msgs:
            assert tuple(msg_dict.keys()) == AGENT_MESSAGE_FIELDS
            assert msg_dict["request_id"] == result["session_id"]
            AgentMessage.from_dict(msg_dict)

        # Giải thích tiếng Việt có trích dẫn [S1]/[S2]/[S3] và không tự kê đơn
        full_text = result["explanation"]["full_text"]
        assert any(tag in full_text for tag in ("[S1]", "[S2]", "[S3]"))
        assert "KHÔNG tự ý kê đơn thuốc" in full_text

        # Kiểm tra file logs/audit.jsonl đã được ghi dòng mới hợp lệ
        assert audit_path.exists()
        lines = [
            ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        assert len(lines) == before_lines + 1
        last_record = json.loads(lines[-1])
        assert last_record["session_id"] == result["session_id"]
        assert last_record["status"] == "ok"

        # Kiểm tra artifacts nâng cấp & các route Flask GET /, /api/audit, /api/metrics
        assert config.resolve_path(config.MODEL_META_PATH).exists()
        assert config.resolve_path(config.MAS_BENCHMARK_PATH).exists()

        flask_app = create_app(coordinator=coordinator)
        client = flask_app.test_client()
        assert client.get("/").status_code == 200
        audit_resp = client.get("/api/audit?limit=5")
        assert audit_resp.status_code == 200
        assert audit_resp.get_json()["records"][0]["session_id"] == result["session_id"]

        metrics_resp = client.get("/api/metrics")
        assert metrics_resp.status_code == 200
        metrics_data = metrics_resp.get_json()
        assert metrics_data["model_comparison"] is not None
        assert metrics_data["model_meta"] is not None
        assert metrics_data["mas_benchmark"]["n_samples"] == 50
    finally:
        coordinator.kg_agent.kg_client.close()
