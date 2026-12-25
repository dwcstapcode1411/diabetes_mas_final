"""Kiểm thử tự động cho Knowledge Graph, AgentMessage, Hệ 7 Agents, Benchmark & Flask API."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch

import config
from agents import CitationCritic, CoordinatorAgent, KGRAGAgent
from app import create_app
from features import FEATURE_COLUMNS
from kb.kb_data import NODES, RELATIONS, SOURCES
from kb.load_kb import KnowledgeGraphClient
from rl_agent import RLSimulationAgent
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
        assert last_record["trace"] == result["trace"]
        assert last_record["total_duration_ms"] == result["total_duration_ms"]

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


def test_false_positive_conflict_triggers_human_review(tmp_path, monkeypatch) -> None:
    """Test 5: Mâu thuẫn dương tính giả (Glucose < 100, BMI < 25 nhưng DL > 0.65) -> needs_human_review=True."""
    coordinator = CoordinatorAgent(audit_log_path=tmp_path / "audit_fp_conflict.jsonl")
    normal_patient = {
        "Pregnancies": 1,
        "Glucose": 90,
        "BloodPressure": 68,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 22.0,
        "DiabetesPedigreeFunction": 0.25,
        "Age": 28,
    }

    def fake_dl_run(patient_msg: AgentMessage) -> AgentMessage:
        return AgentMessage(
            request_id=patient_msg.request_id,
            agent="PredictionDLAgent",
            status="ok",
            payload={
                "probability": 0.78,
                "probability_percent": 78.0,
                "predicted_class": 1,
                "predicted_class_default_0_5": 1,
                "optimal_threshold": 0.33,
                "risk_tier": "HIGH",
                "thresholds": {"LOW": "< 0.35", "MODERATE": "0.35 - 0.65", "HIGH": "> 0.65"},
                "feature_contributions": [],
                "model_path": "mocked_high_dl",
            },
            evidence=[],
        )

    monkeypatch.setattr(coordinator.dl_agent, "run", fake_dl_run)
    try:
        result = coordinator.assess(normal_patient, adherence_level="GOOD")
        assert result["is_valid"] is True
        assert result["dl_prediction"]["risk_tier"] == "HIGH"
        assert result["rule_analysis"]["rule_risk_tier"] == "LOW"
        assert result["needs_human_review"] is True
        assert any("78.0%" in reason or "65%" in reason for reason in result["conflict_reasons"])
        assert result["explanation"]["human_review_alert"] is not None
    finally:
        coordinator.kg_agent.kg_client.close()


def test_kg_local_fallback_when_neo4j_unavailable() -> None:
    """Test 6: Khi Neo4j ngắt kết nối (cổng 19999), tự động fallback sang LocalGraphStore."""
    unreachable_client = KnowledgeGraphClient(
        uri="bolt://127.0.0.1:19999", connection_timeout=0.3
    )
    kg_agent = KGRAGAgent(kg_client=unreachable_client)
    rule_msg = AgentMessage(
        request_id="req-fallback-19999",
        agent="RuleBasedAgent",
        status="ok",
        payload={
            "triggered_rules": [
                {
                    "rule_id": "BMI_OBESE",
                    "feature": "BMI",
                    "severity": "HIGH",
                    "message": "BMI >= 30 béo phì, tăng nguy cơ biến chứng thận và tim mạch",
                    "source_id": "S3",
                    "kb_ids": ["RF_OBESE_BMI", "COND_OBESITY"],
                }
            ],
            "kb_ids": ["RF_OBESE_BMI", "COND_OBESITY", "BIO_GLUCOSE_IFG"],
        },
        evidence=[],
    )
    patient_msg = AgentMessage(
        request_id="req-fallback-19999",
        agent="PatientDataAgent",
        status="ok",
        payload={"cleaned_data": {"Glucose": 115, "BMI": 33.0, "BloodPressure": 84}},
        evidence=[],
    )

    msg = kg_agent.run(
        rule_msg,
        patient_msg,
        question="Nguy cơ biến chứng thận, võng mạc mắt và chế độ dinh dưỡng vận động?",
    )
    res = msg.payload
    assert res["storage_mode"] == "local_fallback"
    assert len(res["evidences"]) > 0
    assert len(res["graph_paths"]) > 0
    assert any(" -[" in gp["path_str"] and "]-> " in gp["path_str"] for gp in res["graph_paths"])
    assert len(res["doc_passages"]) > 0
    valid_sources = {"S1", "S2", "S3"}
    for ev in res["evidences"]:
        assert ev["source_id"] in valid_sources
    for doc in res["doc_passages"]:
        assert doc["source_id"] in valid_sources


def test_flask_api_endpoints(tmp_path) -> None:
    """Test 7: Kiểm thử đầy đủ các route Flask GET /, /api/metrics, /api/audit và POST /api/assess."""
    audit_file = tmp_path / "flask_api_audit.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    try:
        # 1. GET /
        resp_home = client.get("/")
        assert resp_home.status_code == 200

        # 2. GET /api/metrics
        resp_metrics = client.get("/api/metrics")
        assert resp_metrics.status_code == 200
        metrics_json = resp_metrics.get_json()
        assert "model_comparison" in metrics_json
        assert "model_meta" in metrics_json
        assert "mas_benchmark" in metrics_json

        # 3. POST /api/assess hợp lệ (kiểm tra cả chuẩn hóa adherence_level chữ thường)
        valid_payload = {
            "Pregnancies": 2,
            "Glucose": 145,
            "BloodPressure": 82,
            "SkinThickness": 28,
            "Insulin": 135,
            "BMI": 31.2,
            "DiabetesPedigreeFunction": 0.58,
            "Age": 46,
            "adherence_level": "good",
            "question": "Nguy cơ biến chứng thận và tim mạch ra sao?",
        }
        resp_ok = client.post("/api/assess", json=valid_payload)
        assert resp_ok.status_code == 200
        ok_json = resp_ok.get_json()
        assert ok_json["is_valid"] is True
        assert ok_json["rl_simulation"]["adherence_level"] == "GOOD"

        # 4. POST /api/assess sai miền sinh học -> HTTP 400
        bad_payload = dict(valid_payload)
        bad_payload["BMI"] = 500
        resp_bad = client.post("/api/assess", json=bad_payload)
        assert resp_bad.status_code == 400
        bad_json = resp_bad.get_json()
        assert bad_json["is_valid"] is False
        assert any("BMI" in e for e in bad_json["errors"])

        # 5. GET /api/audit (dùng deque đọc theo dòng)
        resp_audit = client.get("/api/audit?limit=10")
        assert resp_audit.status_code == 200
        audit_json = resp_audit.get_json()
        assert audit_json["count"] == 2
        assert audit_json["total_logged"] == 2
    finally:
        coordinator.kg_agent.kg_client.close()


def test_simulated_neo4j_outage_force_fallback(tmp_path) -> None:
    """Test 8: Mô phỏng sự cố Neo4j (force_fallback=True) không khóa chết các request sau."""
    audit_file = tmp_path / "force_fallback_audit.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    base_payload = {
        "Pregnancies": 3,
        "Glucose": 158,
        "BloodPressure": 76,
        "SkinThickness": 35,
        "Insulin": 180,
        "BMI": 34.5,
        "DiabetesPedigreeFunction": 0.65,
        "Age": 48,
        "adherence_level": "AVERAGE",
        "question": "Nguy cơ biến chứng thận và tim mạch?",
    }

    try:
        # 1. Gọi với force_fallback=True -> bắt buộc trả local_fallback và đủ bằng chứng
        resp_fb = client.post(
            "/api/assess", json={**base_payload, "force_fallback": True}
        )
        assert resp_fb.status_code == 200
        fb_data = resp_fb.get_json()
        assert fb_data["is_valid"] is True
        assert fb_data["kg_evidence"]["storage_mode"] == "local_fallback"
        assert "Simulated Neo4j outage" in str(fb_data["kg_evidence"].get("fallback_reason", ""))
        assert len(fb_data["kg_evidence"]["evidences"]) > 0
        assert len(fb_data["kg_evidence"]["graph_paths"]) > 0

        # 2. Gọi lại với force_fallback=False -> hệ thống KHÔNG bị khóa chết ở chế độ mô phỏng sự cố
        resp_normal = client.post(
            "/api/assess", json={**base_payload, "force_fallback": False}
        )
        assert resp_normal.status_code == 200
        norm_data = resp_normal.get_json()
        assert norm_data["is_valid"] is True
        assert norm_data["kg_evidence"].get("fallback_reason") != "Simulated Neo4j outage (demo mode)"
        assert norm_data["kg_evidence"]["storage_mode"] in {"neo4j", "local_fallback"}
        assert len(norm_data["kg_evidence"]["evidences"]) > 0
        assert len(norm_data["kg_evidence"]["graph_paths"]) > 0
    finally:
        coordinator.kg_agent.kg_client.close()


def test_ablation_metrics_endpoint() -> None:
    """Test 9: GET /api/metrics trả đầy đủ ablation_results gồm threshold_curve và calibration_curve."""
    flask_app = create_app()
    client = flask_app.test_client()
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "ablation_results" in data
    ablation = data["ablation_results"]
    assert isinstance(ablation, dict)
    assert "threshold_curve" in ablation
    assert len(ablation["threshold_curve"]) >= 10
    assert "calibration_curve" in ablation
    assert "uncalibrated" in ablation["calibration_curve"]
    assert "calibrated" in ablation["calibration_curve"]
    assert "ablation_1_calibration_threshold" in ablation
    assert "ablation_2_dl_rule_conflict" in ablation
    assert "ablation_3_bilingual_rag" in ablation


def test_uncertainty_band_triggers_human_review(tmp_path, monkeypatch) -> None:
    """Test 10 (v3.2): Xác suất rơi vào vùng bất định [0.28, 0.38] -> bật borderline_uncertainty & needs_human_review."""
    coordinator = CoordinatorAgent(audit_log_path=tmp_path / "audit_uncertainty.jsonl")
    borderline_patient = {
        "Pregnancies": 2,
        "Glucose": 115,
        "BloodPressure": 76,
        "SkinThickness": 26,
        "Insulin": 110,
        "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.42,
        "Age": 36,
    }

    def fake_borderline_dl(patient_msg: AgentMessage) -> AgentMessage:
        return AgentMessage(
            request_id=patient_msg.request_id,
            agent="PredictionDLAgent",
            status="ok",
            payload={
                "probability": 0.33,
                "probability_percent": 33.0,
                "predicted_class": 1,
                "predicted_class_default_0_5": 0,
                "optimal_threshold": 0.33,
                "risk_tier": "LOW",
                "thresholds": {"LOW": "< 0.35", "MODERATE": "0.35 - 0.65", "HIGH": "> 0.65"},
                "feature_contributions": [],
                "counterfactual": {"needed": False, "summary_vi": ""},
                "model_path": "mocked_borderline_dl",
            },
            evidence=[],
        )

    monkeypatch.setattr(coordinator.dl_agent, "run", fake_borderline_dl)
    try:
        res = coordinator.assess(borderline_patient, adherence_level="AVERAGE")
        assert res["is_valid"] is True
        assert res["borderline_uncertainty"] is True
        assert res["rule_analysis"]["borderline_uncertainty"] is True
        assert res["needs_human_review"] is True
        assert any("0.28–0.38" in r or "vùng bất định" in r for r in res["conflict_reasons"])
    finally:
        coordinator.kg_agent.kg_client.close()


def test_minimal_counterfactual_reduces_risk_below_threshold(tmp_path) -> None:
    """Test 11 (v3.2): Ca nguy cơ cao sinh counterfactual đưa xác suất < 0.33 và bảo toàn Age/Pregnancies."""
    coordinator = CoordinatorAgent(audit_log_path=tmp_path / "audit_cf.jsonl")
    high_risk = {
        "Pregnancies": 3,
        "Glucose": 158,
        "BloodPressure": 76,
        "SkinThickness": 35,
        "Insulin": 180,
        "BMI": 34.5,
        "DiabetesPedigreeFunction": 0.65,
        "Age": 48,
    }
    try:
        res = coordinator.assess(high_risk, adherence_level="POOR")
        assert res["is_valid"] is True
        cf = res["dl_prediction"]["counterfactual"]
        assert cf["needed"] is True
        assert cf["target_threshold"] == 0.33
        assert cf["summary_vi"]

        # Ít nhất 1 phương án (đơn biến hoặc phối hợp) đưa xác suất < 0.33
        single_achieves = any(
            opt["achieves_target"] and opt["projected_probability"] < 0.33
            for opt in cf["single_feature_options"]
        )
        comb = cf["combined_plan"]
        comb_achieves = bool(
            comb and comb["achieves_target"] and comb["projected_probability"] < 0.33
        )
        assert single_achieves or comb_achieves

        # Tuyệt đối không thay đổi Age, Pregnancies, DiabetesPedigreeFunction
        assert all(
            opt["feature"] in {"Glucose", "BMI", "BloodPressure"}
            for opt in cf["single_feature_options"]
        )
        assert cf["unchanged_immutable"]["Age"] == 48.0
        assert cf["unchanged_immutable"]["Pregnancies"] == 3.0
        assert cf["unchanged_immutable"]["DiabetesPedigreeFunction"] == 0.65
    finally:
        coordinator.kg_agent.kg_client.close()


def test_cohort_epidemiology_evidence_returned() -> None:
    """Test 12 (v3.2): KGRAGAgent trả về cohort_insights hợp lệ trên cả Neo4j và Local Fallback."""
    rule_msg = AgentMessage(
        request_id="req-cohort-test",
        agent="RuleBasedAgent",
        status="ok",
        payload={
            "triggered_rules": [
                {
                    "rule_id": "GLUCOSE_DIABETIC",
                    "feature": "Glucose",
                    "severity": "HIGH",
                    "message": "Glucose >= 126 mg/dL",
                    "source_id": "S2",
                    "kb_ids": ["BIO_GLUCOSE_DIABETIC", "COND_T2D"],
                }
            ],
            "kb_ids": ["BIO_GLUCOSE_DIABETIC", "COND_T2D", "RF_OBESE_BMI"],
        },
        evidence=[],
    )
    patient_msg = AgentMessage(
        request_id="req-cohort-test",
        agent="PatientDataAgent",
        status="ok",
        payload={
            "cleaned_data": {
                "Glucose": 158,
                "BMI": 34.5,
                "BloodPressure": 92,
                "Age": 48,
            }
        },
        evidence=[],
    )

    kg_agent = KGRAGAgent()
    try:
        for force_fb in (False, True):
            msg = kg_agent.run(rule_msg, patient_msg, force_fallback=force_fb)
            cohorts = msg.payload.get("cohort_insights", [])
            assert len(cohorts) > 0
            for ch in cohorts:
                assert ch["sample_count"] > 0
                assert 0.0 <= ch["prevalence_pct"] <= 100.0
                assert ch["positive_count"] <= ch["sample_count"]
                assert "768" in ch["summary_vi"]
    finally:
        kg_agent.kg_client.close()


def test_abstention_guardrail_named_person(tmp_path) -> None:
    """Test 13 (v3.2): POST /api/ask chặn suy đoán cho cá nhân không có chỉ số sinh hóa."""
    audit_file = tmp_path / "audit_ask.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    try:
        resp = client.post(
            "/api/ask",
            json={"question": "Bệnh nhân Nguyễn Văn An có mắc bệnh tiểu đường hay không?"},
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "INSUFFICIENT_INFO"
        assert data["intent"] == "NAMED_PERSON_NO_METRICS"

        # Kiểm tra không gọi PredictionDLAgent và có bước AbstentionGuardrail trong trace
        trace_agents = [t["agent"] for t in data["trace"]]
        msg_agents = [m["agent"] for m in data["raw_agent_messages"]]
        assert "AbstentionGuardrail" in trace_agents
        assert "PredictionDLAgent" not in trace_agents
        assert "PredictionDLAgent" not in msg_agents

        # Phải có trích dẫn [S1]/[S2] trong câu trả lời và bằng chứng
        assert "[S1]" in data["answer"] or "[S2]" in data["answer"]
        assert len(data["evidences"]) > 0
    finally:
        coordinator.kg_agent.kg_client.close()


def test_health_endpoint_and_audit_source(tmp_path) -> None:
    """Test 14 (v3.2): GET /health đủ khóa trạng thái và GET /api/audit trả audit_source hợp lệ."""
    audit_file = tmp_path / "audit_health.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    try:
        # 1. GET /health
        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        h = resp_health.get_json()
        assert h["status"] == "ok"
        assert isinstance(h["model_ready"], bool)
        assert h["neo4j_status"] in {"connected", "fallback"}
        assert isinstance(h["kb_entities_count"], int) and h["kb_entities_count"] >= 49
        assert isinstance(h["uptime_seconds"], (int, float)) and h["uptime_seconds"] >= 0

        # 2. GET /api/audit khi tệp cục bộ rỗng (có thể fallback sang neo4j_persistent nếu AuraDB có log)
        resp_audit_empty = client.get("/api/audit?limit=5")
        assert resp_audit_empty.status_code == 200
        ae = resp_audit_empty.get_json()
        assert ae["audit_source"] in {"local_jsonl", "neo4j_persistent"}

        # 3. Sau khi ghi 1 ca vào tệp cục bộ -> audit_source == "local_jsonl"
        sample = {
            "Pregnancies": 1,
            "Glucose": 95,
            "BloodPressure": 70,
            "SkinThickness": 20,
            "Insulin": 85,
            "BMI": 23.0,
            "DiabetesPedigreeFunction": 0.25,
            "Age": 28,
        }
        assert client.post("/api/assess", json=sample).status_code == 200
        resp_audit_local = client.get("/api/audit?limit=5")
        assert resp_audit_local.status_code == 200
        al = resp_audit_local.get_json()
        assert al["audit_source"] == "local_jsonl"
        assert al["count"] >= 1
    finally:
        coordinator.kg_agent.kg_client.close()


def test_hybrid_bm25_rrf_symptom_retrieval() -> None:
    """Test 15 (v3.5): Truy vấn triệu chứng đời thường tiếng Việt qua Hybrid BM25 + TF-IDF + RRF."""
    kg_agent = KGRAGAgent()
    rule_msg = AgentMessage(
        request_id="req-bm25-rrf",
        agent="RuleBasedAgent",
        status="ok",
        payload={"triggered_rules": [], "kb_ids": []},
        evidence=[],
    )
    patient_msg = AgentMessage(
        request_id="req-bm25-rrf",
        agent="PatientDataAgent",
        status="ok",
        payload={"cleaned_data": {"Glucose": 140, "BMI": 28.0, "BloodPressure": 85}},
        evidence=[],
    )
    try:
        msg = kg_agent.run(
            rule_msg,
            patient_msg,
            question="khát nước tiểu nhiều tê bì chân tay mờ mắt",
            force_fallback=True,
        )
        res = msg.payload
        assert res["retrieval_method"] == "hybrid_bm25_tfidf_rrf"
        docs = res["doc_passages"]
        assert len(docs) > 0
        assert all(d["retrieval_method"] == "hybrid_bm25_tfidf_rrf" for d in docs)
        assert all(d["rrf_score"] > 0 for d in docs)
        assert any(d["bm25_score"] > 0 for d in docs)
        assert any(d["source_id"] in {"S2", "S3"} for d in docs)
    finally:
        kg_agent.kg_client.close()


def test_rl_27_states_and_6_month_trajectory(tmp_path) -> None:
    """Test 16 (v3.5): Q-table đủ 27 trạng thái & simulate_6_month_trajectory() trả 7 mốc (GOOD < POOR)."""
    q_path = tmp_path / "q_table_27.json"
    rl = RLSimulationAgent(q_table_path=q_path)
    assert len(rl.q_table) == 27
    saved = json.loads(q_path.read_text(encoding="utf-8"))
    assert saved["state_space_size"] == 27
    assert saved["episodes"] == 5000

    # Kiểm tra tương thích ngược recommend() 2 tham số & 3 tham số
    rec2 = rl.recommend("HIGH", "POOR")
    assert rec2["state"] == "HIGH|POOR"
    assert rec2["state_27"] == "HIGH|POOR|MIDDLE_RISK"
    assert rec2["recommended_action"] == "PRIORITY_SPECIALIST_REMINDER"

    traj = rl.simulate_6_month_trajectory(
        initial_prob=0.72,
        adherence_level="AVERAGE",
        clinical_burden="SENIOR_COMPLEX",
    )
    assert traj["months"] == [0, 1, 2, 3, 4, 5, 6]
    for adh in ("POOR", "AVERAGE", "GOOD"):
        assert len(traj["trajectories"][adh]) == 7
    assert traj["trajectories"]["GOOD"][-1] < traj["trajectories"]["POOR"][-1]
    assert traj["estimated_6m_risk_reduction_pct"] > 0
    assert len(traj["recommended_schedule"]) == 6


def test_citation_critic_blocks_unsafe_prescription_and_hallucinated_source() -> None:
    """Test 17 (v3.5): CitationCritic chặn bịa nguồn [S9], kê liều thuốc và cho qua văn bản hợp lệ."""
    critic = CitationCritic()
    allowed = {"S1", "S2", "S3"}

    # 1. Bịa nguồn [S9] -> bị chặn
    hallucinated = "Bệnh nhân có nguy cơ cao cần kiểm tra đường huyết định kỳ [S1][S9]."
    res_hal = critic.audit(hallucinated, allowed_sources=allowed, needs_human_review=False)
    assert res_hal["passed"] is False
    assert res_hal["checks"]["grounding"] is False

    # 2. Kê đơn/liều thuốc cụ thể -> bị chặn
    unsafe_rx = "Khuyến nghị uống 500mg Metformin mỗi ngày để kiểm soát đường huyết [S1][S2]."
    res_rx = critic.audit(unsafe_rx, allowed_sources=allowed, needs_human_review=False)
    assert res_rx["passed"] is False
    assert res_rx["checks"]["anti_prescribing"] is False

    # 3. Văn bản hợp lệ có trích dẫn chuẩn & đề cập bác sĩ khi needs_human_review=True -> PASS
    valid_text = (
        "Xác suất sàng lọc cần bác sĩ chuyên khoa thẩm định trực tiếp và làm thêm xét nghiệm "
        "HbA1c, OGTT theo hướng dẫn [S1][S2]. Tuyệt đối không tự ý kê đơn thuốc."
    )
    res_ok = critic.audit(valid_text, allowed_sources=allowed, needs_human_review=True)
    assert res_ok["passed"] is True
    assert all(res_ok["checks"].values())


def test_llm_critic_mode_graceful_fallback_without_api_key(tmp_path, monkeypatch) -> None:
    """Test 18 (v3.5): POST /api/assess với explanation_mode=llm_critic khi thiếu GEMINI_API_KEY -> fallback an toàn."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")

    audit_file = tmp_path / "audit_llm_fallback.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    payload = {
        "Pregnancies": 2,
        "Glucose": 148,
        "BloodPressure": 84,
        "SkinThickness": 30,
        "Insulin": 150,
        "BMI": 32.1,
        "DiabetesPedigreeFunction": 0.55,
        "Age": 46,
        "adherence_level": "AVERAGE",
        "explanation_mode": "llm_critic",
        "force_fallback": True,
    }
    try:
        resp = client.post("/api/assess", json=payload)
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["is_valid"] is True
        exp = data["explanation"]
        assert exp["requested_mode"] == "llm_critic"
        assert exp["actual_mode"] == "template_fallback"
        assert exp["fallback_reason"]
        assert exp["critic_report"]["passed"] is True
        assert "trajectory_6m" in data["rl_simulation"]
        assert len(data["rl_simulation"]["trajectory_6m"]["months"]) == 7
    finally:
        coordinator.kg_agent.kg_client.close()


def test_gemini_dual_endpoint_selection_and_mock_success(tmp_path, monkeypatch) -> None:
    """Test 19 (v3.6): Khóa AQ. chọn aiplatform.googleapis.com, khóa AIza chọn generativelanguage.googleapis.com."""
    audit_file = tmp_path / "audit_gemini_mock.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)

    sample_patient = {
        "Pregnancies": 2,
        "Glucose": 148,
        "BloodPressure": 84,
        "SkinThickness": 30,
        "Insulin": 150,
        "BMI": 32.1,
        "DiabetesPedigreeFunction": 0.55,
        "Age": 46,
    }

    fake_response_json = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "Kết quả sàng lọc cho thấy nguy cơ tăng cao dựa trên Glucose và BMI [S1][S2]. "
                                    "Khuyến nghị bác sĩ chuyên khoa thẩm định trực tiếp và làm thêm xét nghiệm HbA1c/OGTT; "
                                    "hệ thống không tự ý kê đơn thuốc [S3]."
                                )
                            }
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")

    def make_mock_urlopen(captured_urls: list[str]):
        def _fake_urlopen(req, timeout=12.0):
            captured_urls.append(req.full_url)
            cm = MagicMock()
            cm.__enter__.return_value.read.return_value = fake_response_json
            return cm

        return _fake_urlopen

    try:
        # 1. Khóa tiền tố AQ. -> ưu tiên Vertex AI Express (aiplatform.googleapis.com)
        urls_aq: list[str] = []
        monkeypatch.setenv("GEMINI_API_KEY", "AQ.fake_vertex_express_key_for_unit_test")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
        with patch("urllib.request.urlopen", side_effect=make_mock_urlopen(urls_aq)):
            res_aq = coordinator.assess(
                sample_patient, force_fallback=True, explanation_mode="llm_critic"
            )
        assert urls_aq and "aiplatform.googleapis.com" in urls_aq[0]
        assert res_aq["explanation"]["actual_mode"] == "llm_critic"
        assert res_aq["explanation"]["llm_endpoint_used"] == "vertex_ai_express"
        assert res_aq["explanation"]["critic_report"]["passed"] is True

        # 2. Khóa tiền tố AIza -> ưu tiên AI Studio (generativelanguage.googleapis.com)
        urls_aiza: list[str] = []
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeStudioKeyForUnitTest123456")
        with patch("urllib.request.urlopen", side_effect=make_mock_urlopen(urls_aiza)):
            res_aiza = coordinator.assess(
                sample_patient, force_fallback=True, explanation_mode="llm_critic"
            )
        assert urls_aiza and "generativelanguage.googleapis.com" in urls_aiza[0]
        assert res_aiza["explanation"]["actual_mode"] == "llm_critic"
        assert res_aiza["explanation"]["llm_endpoint_used"] == "ai_studio"
        assert res_aiza["explanation"]["critic_report"]["passed"] is True
    finally:
        coordinator.kg_agent.kg_client.close()


def test_batch_assess_csv_triage_priority_and_invalid_row(tmp_path) -> None:
    """Test 20 (v3.6): POST /api/batch_assess xếp hạng ưu tiên needs_human_review/HIGH lên đầu và tách dòng lỗi BMI=500."""
    audit_file = tmp_path / "audit_batch.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    csv_content = (
        "patient_id,Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,adherence_level\n"
        "P_LOW,1,92,68,20,85,22.4,0.22,26,GOOD\n"
        "P_INVALID,1,110,70,22,85,500,0.35,32,AVERAGE\n"
        "P_HIGH,5,192,88,36,220,37.8,1.10,50,POOR\n"
        "P_CONFLICT,0,165,58,12,25,18.5,0.08,21,AVERAGE\n"
    ).encode("utf-8")

    try:
        # Kiểm tra thêm endpoint tải CSV mẫu 12 ca
        resp_sample = client.get("/api/batch_sample_csv")
        assert resp_sample.status_code == 200
        assert "sample_batch_patients.csv" in resp_sample.headers.get("Content-Disposition", "")
        assert "BN_012_INVALID_BMI" in resp_sample.get_data(as_text=True)

        # Kiểm tra POST /api/batch_assess qua multipart/form-data
        resp = client.post(
            "/api/batch_assess",
            data={"file": (io.BytesIO(csv_content), "triage_test.csv")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "ok"
        summary = data["summary"]
        assert summary["total_rows"] == 4
        assert summary["valid_rows"] == 3
        assert summary["invalid_rows"] == 1
        assert summary["needs_human_review_count"] >= 1

        results = data["results"]
        # Ca đầu tiên phải là ca cần bác sĩ duyệt (P_CONFLICT) hoặc nguy cơ cao nhất
        assert results[0]["patient_id"] == "P_CONFLICT"
        assert results[0]["needs_human_review"] is True
        assert results[0]["triage_rank"] == 1
        # Ca HIGH xếp trên ca LOW
        valid_ids = [r["patient_id"] for r in results if r["status"] == "VALID"]
        assert valid_ids.index("P_HIGH") < valid_ids.index("P_LOW")
        # Dòng BMI=500 bị gắn INVALID an toàn ở cuối
        invalid_row = next(r for r in results if r["patient_id"] == "P_INVALID")
        assert invalid_row["status"] == "INVALID"
        assert any("BMI" in e for e in invalid_row["errors"])
    finally:
        coordinator.kg_agent.kg_client.close()


def test_dynamic_rag_upload_and_reset_flow(tmp_path) -> None:
    """Test 21 (v3.6): Nạp phác đồ TXT động (U1) -> truy xuất qua POST /api/ask -> DELETE /api/kb/custom dọn sạch."""
    audit_file = tmp_path / "audit_dyn_rag.jsonl"
    coordinator = CoordinatorAgent(audit_log_path=audit_file)
    flask_app = create_app(coordinator=coordinator, audit_log_path=audit_file)
    client = flask_app.test_client()

    custom_txt = (
        "PHÁC ĐỒ BỔ SUNG NỘI BỘ 2026: Phác đồ SGLT2i thử nghiệm đặc hiệu 2026 dành cho bệnh nhân "
        "đái tháo đường kèm bảo vệ tim mạch và thận theo theo dõi chuyên khoa Nội tiết.\n"
    ).encode("utf-8")

    try:
        # 1. Upload .txt -> trả về U1
        resp_up = client.post(
            "/api/kb/upload",
            data={"file": (io.BytesIO(custom_txt), "phac_do_sglt2i_2026.txt")},
            content_type="multipart/form-data",
        )
        assert resp_up.status_code == 200
        up_data = resp_up.get_json()
        assert up_data["status"] == "ok"
        assert up_data["source_id"] == "U1"
        assert up_data["chunks_added"] >= 1

        # 2. Kiểm tra GET /api/kb/docs liệt kê cả S1-S3 và U1
        resp_docs = client.get("/api/kb/docs")
        assert resp_docs.status_code == 200
        docs_info = resp_docs.get_json()
        assert "U1" in docs_info["active_sources"]

        # 3. Hỏi qua POST /api/ask với từ khóa đặc thù -> truy xuất được đoạn văn gắn nguồn U1
        resp_ask = client.post(
            "/api/ask",
            json={
                "question": "Thông tin về phác đồ SGLT2i thử nghiệm đặc hiệu 2026 là gì?",
                "force_fallback": True,
            },
        )
        assert resp_ask.status_code == 200
        ask_data = resp_ask.get_json()
        assert any(p["source_id"] == "U1" for p in ask_data["doc_passages"])

        # 4. Reset tài liệu tùy chỉnh -> dọn sạch U1
        resp_del = client.delete("/api/kb/custom")
        assert resp_del.status_code == 200
        del_data = resp_del.get_json()
        assert del_data["cleared_documents"] == 1
        assert "U1" not in del_data["active_sources"]
    finally:
        coordinator.kg_agent.kg_client.close()


def test_citation_critic_allows_uploaded_source_and_blocks_fake_u_source() -> None:
    """Test 22 (v3.6): CitationCritic cho qua [U1] hợp lệ và chặn nguồn giả [U9]."""
    critic = CitationCritic()
    allowed = {"S1", "S2", "U1"}

    # [U1] có trong allowed_sources -> PASS
    ok_text = "Theo hướng dẫn chuẩn [S1] và phác đồ bổ sung phiên tải lên [U1], cần theo dõi định kỳ."
    res_ok = critic.audit(ok_text, allowed_sources=allowed, needs_human_review=False)
    assert res_ok["passed"] is True
    assert "U1" in res_ok["found_sources"]

    # [U9] không có trong allowed_sources -> BLOCKED
    fake_u_text = "Theo tài liệu [S1] và tài liệu giả định [U9], nguy cơ ở mức trung bình."
    res_bad = critic.audit(fake_u_text, allowed_sources=allowed, needs_human_review=False)
    assert res_bad["passed"] is False
    assert res_bad["checks"]["grounding"] is False
