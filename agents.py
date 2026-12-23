"""Hệ 7 tác tử chuẩn hóa AgentMessage (Project v2) với Hybrid RAG & Feature Contributions."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from features import FEATURE_COLUMNS, FEATURE_SPECS, prepare_patient_dataframe, validate_patient_data
from kb.kb_data import SOURCES
from kb.load_kb import KnowledgeGraphClient
from rl_agent import RLSimulationAgent
from schemas import AgentMessage, PROTOCOL_VERSION


def _risk_tier_from_prob(probability: float) -> str:
    """Phân tầng nguy cơ DL: LOW < 0.35, MODERATE 0.35-0.65, HIGH > 0.65."""
    if probability < 0.35:
        return "LOW"
    if probability <= 0.65:
        return "MODERATE"
    return "HIGH"


class PatientDataAgent:
    """Agent 1: Kiểm tra tính hợp lệ và chuẩn hóa 8 đặc trưng đầu vào của bệnh nhân."""

    name = "PatientDataAgent"

    def run(
        self, raw_data: dict[str, Any], request_id: str | None = None
    ) -> AgentMessage:
        req_id = request_id or str(uuid.uuid4())
        validation = validate_patient_data(raw_data, allow_missing=False)
        if not validation["is_valid"]:
            return AgentMessage(
                request_id=req_id,
                agent=self.name,
                status="validation_error",
                payload={
                    "is_valid": False,
                    "errors": validation["errors"],
                    "warnings": validation["warnings"],
                    "cleaned_data": validation["cleaned_data"],
                },
                evidence=[],
                version=PROTOCOL_VERSION,
            )

        return AgentMessage(
            request_id=req_id,
            agent=self.name,
            status="ok",
            payload={
                "is_valid": True,
                "errors": [],
                "warnings": validation["warnings"],
                "cleaned_data": validation["cleaned_data"],
            },
            evidence=[
                {
                    "type": "validated_features",
                    "feature_count": len(validation["cleaned_data"]),
                    "features": list(validation["cleaned_data"].keys()),
                }
            ],
            version=PROTOCOL_VERSION,
        )


class PredictionDLAgent:
    """Agent 2: Dự đoán xác suất hiệu chỉnh, phân tầng nguy cơ & đóng góp từng chỉ số."""

    name = "PredictionDLAgent"

    def __init__(
        self,
        model_path: str | Path | None = None,
        meta_path: str | Path | None = None,
    ) -> None:
        self.model_path = config.resolve_path(model_path or config.MODEL_PATH)
        self.meta_path = config.resolve_path(meta_path or config.MODEL_META_PATH)
        self._model: Any = None
        self._meta: dict[str, Any] | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            if not self.model_path.exists():
                from train_model import train_and_save_model

                pipeline, _ = train_and_save_model(
                    model_path=self.model_path,
                    meta_path=self.meta_path,
                )
                self._model = pipeline
            else:
                self._model = joblib.load(self.model_path)
        return self._model

    @property
    def meta(self) -> dict[str, Any]:
        if self._meta is None:
            if not self.meta_path.exists() and not self.model_path.exists():
                _ = self.model
            if self.meta_path.exists():
                self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            else:
                imputer = self.model.named_steps["imputer"]
                scaler = self.model.named_steps["scaler"]
                self._meta = {
                    "optimal_threshold": 0.5,
                    "feature_medians": {
                        c: float(v) for c, v in zip(FEATURE_COLUMNS, imputer.statistics_)
                    },
                    "feature_means": {
                        c: float(v) for c, v in zip(FEATURE_COLUMNS, scaler.mean_)
                    },
                    "feature_stds": {
                        c: float(v) for c, v in zip(FEATURE_COLUMNS, scaler.scale_)
                    },
                    "permutation_importance": [],
                }
        return self._meta

    def _compute_feature_contributions(
        self,
        patient_df: pd.DataFrame,
        cleaned_data: dict[str, Any],
        full_prob: float,
    ) -> list[dict[str, Any]]:
        """Đo mức độ đóng góp từng chỉ số so với trung vị chuẩn của tập huấn luyện."""
        medians = self.meta.get("feature_medians", {})
        means = self.meta.get("feature_means", {})
        stds = self.meta.get("feature_stds", {})
        perm_map = {
            row["feature"]: row["importance_mean"]
            for row in self.meta.get("permutation_importance", [])
        }

        # Đánh giá hàng loạt (batch 8 dòng) để tốc độ cực nhanh
        perturbed_rows: list[dict[str, float]] = []
        base_row = patient_df.iloc[0].to_dict()
        for col in FEATURE_COLUMNS:
            row_copy = dict(base_row)
            row_copy[col] = float(medians.get(col, base_row[col]))
            perturbed_rows.append(row_copy)

        perturbed_df = pd.DataFrame(perturbed_rows, columns=FEATURE_COLUMNS)
        perturbed_probs = self.model.predict_proba(perturbed_df)[:, 1]

        contributions: list[dict[str, Any]] = []
        for idx, col in enumerate(FEATURE_COLUMNS):
            val = float(cleaned_data[col])
            med = float(medians.get(col, val))
            mean_val = float(means.get(col, med))
            std_val = float(stds.get(col, 1.0)) or 1.0
            delta_median = val - med
            z_score = (val - mean_val) / std_val
            marginal_effect = full_prob - float(perturbed_probs[idx])

            if marginal_effect > 0.005:
                direction = "Tăng nguy cơ"
            elif marginal_effect < -0.005:
                direction = "Giảm nguy cơ"
            else:
                direction = "Trung tính"

            contributions.append(
                {
                    "feature": col,
                    "unit": FEATURE_SPECS[col].unit,
                    "patient_value": round(val, 4),
                    "median_value": round(med, 4),
                    "delta_from_median": round(delta_median, 4),
                    "z_score": round(z_score, 3),
                    "marginal_effect": round(marginal_effect, 6),
                    "marginal_effect_percent": round(marginal_effect * 100.0, 2),
                    "global_importance": round(float(perm_map.get(col, 0.0)), 6),
                    "direction": direction,
                }
            )

        contributions.sort(key=lambda item: abs(item["marginal_effect"]), reverse=True)
        return contributions

    def run(self, patient_msg: AgentMessage) -> AgentMessage:
        cleaned_data = patient_msg.payload["cleaned_data"]
        patient_df = prepare_patient_dataframe(cleaned_data, allow_missing=False)

        probs = self.model.predict_proba(patient_df)
        prob_pos = float(probs[0, 1])
        risk_tier = _risk_tier_from_prob(prob_pos)
        opt_threshold = float(self.meta.get("optimal_threshold", 0.5))

        contributions = self._compute_feature_contributions(
            patient_df, cleaned_data, prob_pos
        )

        payload = {
            "probability": round(prob_pos, 6),
            "probability_percent": round(prob_pos * 100.0, 2),
            "predicted_class": int(prob_pos >= opt_threshold),
            "predicted_class_default_0_5": int(prob_pos >= 0.5),
            "optimal_threshold": round(opt_threshold, 2),
            "risk_tier": risk_tier,
            "thresholds": {
                "LOW": "< 0.35",
                "MODERATE": "0.35 - 0.65",
                "HIGH": "> 0.65",
                "optimal_binary_threshold": round(opt_threshold, 2),
            },
            "feature_contributions": contributions,
            "model_path": str(self.model_path),
        }

        return AgentMessage(
            request_id=patient_msg.request_id,
            agent=self.name,
            status="ok",
            payload=payload,
            evidence=contributions[:4],
            version=PROTOCOL_VERSION,
        )


class RuleBasedAgent:
    """Agent 3: Áp dụng bộ luật lâm sàng ADA/WHO trên 8 đặc trưng & phát hiện mâu thuẫn DL."""

    name = "RuleBasedAgent"

    def run(
        self, patient_msg: AgentMessage, dl_msg: AgentMessage
    ) -> AgentMessage:
        cleaned_data = patient_msg.payload["cleaned_data"]
        dl_result = dl_msg.payload

        glucose = float(cleaned_data["Glucose"])
        bmi = float(cleaned_data["BMI"])
        bp = float(cleaned_data["BloodPressure"])
        insulin = float(cleaned_data["Insulin"])
        skin = float(cleaned_data["SkinThickness"])
        dpf = float(cleaned_data["DiabetesPedigreeFunction"])
        pregnancies = int(cleaned_data["Pregnancies"])
        age = int(cleaned_data["Age"])

        triggered_rules: list[dict[str, Any]] = []
        kb_ids: list[str] = []

        def add_rule(
            rule_id: str,
            feature: str,
            severity: str,
            message: str,
            source_id: str,
            node_ids: list[str],
        ) -> None:
            triggered_rules.append(
                {
                    "rule_id": rule_id,
                    "feature": feature,
                    "severity": severity,
                    "message": message,
                    "source_id": source_id,
                    "kb_ids": node_ids,
                }
            )
            kb_ids.extend(node_ids)

        if glucose >= 160:
            add_rule(
                "GLUCOSE_SEVERE",
                "Glucose",
                "HIGH",
                f"Glucose = {glucose:g} mg/dL (>= 160 mg/dL): tăng đường huyết rõ rệt, vượt ngưỡng đái tháo đường (>= 126 mg/dL).",
                "S1",
                [
                    "BIO_GLUCOSE_SEVERE",
                    "BIO_GLUCOSE_DIABETIC",
                    "COND_T2D",
                    "GL_ADA_DIAGNOSIS",
                    "INT_SPECIALIST_CONSULT",
                    "INT_COMPLICATION_SCREENING",
                ],
            )
        elif glucose >= 126:
            add_rule(
                "GLUCOSE_DIABETIC",
                "Glucose",
                "HIGH",
                f"Glucose = {glucose:g} mg/dL (>= 126 mg/dL): đạt ngưỡng nghi ngờ đái tháo đường theo ADA/WHO, cần xét nghiệm khẳng định.",
                "S2",
                [
                    "BIO_GLUCOSE_DIABETIC",
                    "COND_T2D",
                    "GL_ADA_DIAGNOSIS",
                    "INT_SPECIALIST_CONSULT",
                ],
            )
        elif glucose >= 100:
            add_rule(
                "GLUCOSE_PREDIABETIC",
                "Glucose",
                "MODERATE",
                f"Glucose = {glucose:g} mg/dL (100–125 mg/dL): ngưỡng tiền đái tháo đường (IFG), cần can thiệp lối sống.",
                "S2",
                ["BIO_GLUCOSE_IFG", "COND_PREDIABETES", "GL_ADA_LIFESTYLE"],
            )
        elif glucose < 70:
            add_rule(
                "GLUCOSE_LOW",
                "Glucose",
                "MODERATE",
                f"Glucose = {glucose:g} mg/dL (< 70 mg/dL): đường huyết thấp, cần theo dõi nguy cơ hạ đường huyết.",
                "S2",
                ["COND_HYPOGLYCEMIA", "INT_GLUCOSE_MONITORING"],
            )
        else:
            add_rule(
                "GLUCOSE_NORMAL",
                "Glucose",
                "LOW",
                f"Glucose = {glucose:g} mg/dL (< 100 mg/dL): nằm trong ngưỡng đường huyết bình thường.",
                "S2",
                ["BIO_GLUCOSE_NORMAL", "GL_ADA_DIAGNOSIS"],
            )

        if bmi >= 30:
            add_rule(
                "BMI_OBESE",
                "BMI",
                "HIGH",
                f"BMI = {bmi:g} kg/m² (>= 30): béo phì, làm tăng mạnh tình trạng kháng insulin và nguy cơ ĐTĐ típ 2.",
                "S3",
                ["RF_OBESE_BMI", "COND_OBESITY", "INT_WEIGHT_MANAGEMENT"],
            )
        elif bmi >= 25:
            add_rule(
                "BMI_OVERWEIGHT",
                "BMI",
                "MODERATE",
                f"BMI = {bmi:g} kg/m² (25.0–29.9): thừa cân theo chuẩn WHO, khuyến nghị kiểm soát cân nặng giảm 5–7%.",
                "S3",
                ["RF_OVERWEIGHT", "BIO_BMI_HIGH", "INT_WEIGHT_MANAGEMENT"],
            )

        if bp >= 90:
            add_rule(
                "BP_HIGH",
                "BloodPressure",
                "HIGH",
                f"Huyết áp tâm trương = {bp:g} mmHg (>= 90 mmHg): ngưỡng tăng huyết áp, làm gia tăng biến chứng tim mạch và thận.",
                "S1",
                ["BIO_BP_DIASTOLIC_HIGH", "COND_HYPERTENSION", "INT_BP_CONTROL"],
            )
        elif bp >= 80:
            add_rule(
                "BP_ELEVATED",
                "BloodPressure",
                "MODERATE",
                f"Huyết áp tâm trương = {bp:g} mmHg (80–89 mmHg): cận ngưỡng tăng huyết áp, cần theo dõi định kỳ và giảm muối.",
                "S2",
                ["BIO_BP_ELEVATED", "GL_ADA_BP_LIPID"],
            )

        if insulin >= 150:
            add_rule(
                "INSULIN_HIGH",
                "Insulin",
                "MODERATE",
                f"Insulin = {insulin:g} mu U/mL (>= 150): gợi ý tình trạng tăng tiết insulin bù trừ / kháng insulin.",
                "S2",
                ["BIO_INSULIN_ELEVATED", "COND_INSULIN_RESISTANCE", "INT_PHYSICAL_ACTIVITY"],
            )
        elif insulin < 30 and glucose >= 126:
            add_rule(
                "INSULIN_LOW_WITH_HYPERGLYCEMIA",
                "Insulin",
                "HIGH",
                f"Insulin thấp ({insulin:g} mu U/mL) khi Glucose cao ({glucose:g} mg/dL): gợi ý suy giảm bài tiết insulin tế bào beta.",
                "S2",
                ["BIO_INSULIN_LOW", "COND_T2D"],
            )

        if skin >= 35:
            add_rule(
                "SKINFOLD_THICK",
                "SkinThickness",
                "MODERATE",
                f"SkinThickness = {skin:g} mm (>= 35 mm): tích lũy mỡ dưới da cao, liên quan lối sống ít vận động và kháng insulin.",
                "S3",
                ["BIO_SKINFOLD_THICK", "RF_SEDENTARY_METABOLIC", "INT_PHYSICAL_ACTIVITY"],
            )

        if dpf >= 0.8:
            add_rule(
                "DPF_HIGH",
                "DiabetesPedigreeFunction",
                "MODERATE",
                f"DiabetesPedigreeFunction = {dpf:g} (>= 0.8): yếu tố nguy cơ di truyền gia đình cao.",
                "S2",
                ["RF_FAMILY_HISTORY_DPF", "GL_MOH_VN_SCREENING"],
            )
        elif dpf >= 0.5:
            add_rule(
                "DPF_MODERATE",
                "DiabetesPedigreeFunction",
                "LOW",
                f"DiabetesPedigreeFunction = {dpf:g} (0.5–0.79): có yếu tố tiền sử gia đình mức trung bình.",
                "S2",
                ["RF_FAMILY_HISTORY_MOD"],
            )

        if pregnancies >= 4:
            add_rule(
                "HIGH_PARITY",
                "Pregnancies",
                "MODERATE",
                f"Pregnancies = {pregnancies} (>= 4 lần): nhóm nguy cơ cao hơn về rối loạn dung nạp đường huyết thai kỳ/hậu sản.",
                "S1",
                ["RF_HIGH_PARITY", "COND_GDM", "RF_PRIOR_GDM_RISK", "INT_PRENATAL_SCREENING"],
            )

        if age >= 45:
            add_rule(
                "AGE_45_PLUS",
                "Age",
                "MODERATE",
                f"Tuổi = {age} (>= 45 tuổi): thuộc nhóm tuổi cần tầm soát đái tháo đường định kỳ theo ADA và Bộ Y tế.",
                "S2",
                ["RF_AGE_45_PLUS", "GL_ADA_DIAGNOSIS"],
            )

        if not any(r["severity"] in ("MODERATE", "HIGH") for r in triggered_rules):
            kb_ids.extend(["INT_NUTRITION_MNT", "GL_WHO_NCD_PEN"])

        high_count = sum(1 for r in triggered_rules if r["severity"] == "HIGH")
        mod_count = sum(1 for r in triggered_rules if r["severity"] == "MODERATE")

        if glucose >= 126 or high_count >= 2 or (high_count >= 1 and mod_count >= 2):
            rule_risk_tier = "HIGH"
        elif high_count >= 1 or mod_count >= 1:
            rule_risk_tier = "MODERATE"
        else:
            rule_risk_tier = "LOW"

        dl_prob = float(dl_result["probability"])
        dl_tier = str(dl_result["risk_tier"])
        conflict_reasons: list[str] = []

        if glucose >= 140 and dl_prob < 0.35:
            conflict_reasons.append(
                f"Mâu thuẫn nghiêm trọng DL-Rule: Glucose = {glucose:g} mg/dL (>= 140 mg/dL, "
                f"ngưỡng đái tháo đường) nhưng mô hình DL chỉ dự đoán {dl_prob:.1%} (< 35%, tầng LOW)."
            )
        elif glucose >= 126 and dl_prob < 0.35:
            conflict_reasons.append(
                f"Mâu thuẫn DL-Rule: Glucose = {glucose:g} mg/dL (>= 126 mg/dL theo tiêu chuẩn ADA) "
                f"nhưng mô hình DL dự đoán xác suất thấp ({dl_prob:.1%} < 35%)."
            )

        if glucose < 100 and bmi < 25 and dl_prob > 0.65:
            conflict_reasons.append(
                f"Mâu thuẫn DL-Rule: Glucose = {glucose:g} mg/dL (< 100) và BMI = {bmi:g} (< 25) "
                f"trong ngưỡng bình thường nhưng mô hình DL dự đoán nguy cơ cao ({dl_prob:.1%} > 65%)."
            )

        if (
            (rule_risk_tier == "HIGH" and dl_tier == "LOW")
            or (rule_risk_tier == "LOW" and dl_tier == "HIGH")
        ) and not conflict_reasons:
            conflict_reasons.append(
                f"Chênh lệch phân tầng lớn giữa Luật lâm sàng ({rule_risk_tier}) "
                f"và Deep Learning ({dl_tier}, {dl_prob:.1%})."
            )

        needs_human_review = len(conflict_reasons) > 0
        if needs_human_review and "INT_SPECIALIST_CONSULT" not in kb_ids:
            kb_ids.append("INT_SPECIALIST_CONSULT")

        unique_kb_ids = list(dict.fromkeys(kb_ids))
        payload = {
            "rule_risk_tier": rule_risk_tier,
            "triggered_rules": triggered_rules,
            "kb_ids": unique_kb_ids,
            "needs_human_review": needs_human_review,
            "conflict_reasons": conflict_reasons,
        }
        return AgentMessage(
            request_id=patient_msg.request_id,
            agent=self.name,
            status="warning" if needs_human_review else "ok",
            payload=payload,
            evidence=triggered_rules,
            version=PROTOCOL_VERSION,
        )


class KGRAGAgent:
    """Agent 4: Hybrid RAG — Đường đi đồ thị Neo4j/NetworkX + Tài liệu kb/medical_docs/."""

    name = "KGRAGAgent"

    _VI_EN_MEDICAL_SYNONYMS: dict[str, str] = {
        "tiểu đường": "diabetes mellitus diabetic",
        "đái tháo đường": "diabetes mellitus diabetic",
        "tiền đái tháo đường": "prediabetes impaired fasting glucose",
        "thai kỳ": "gestational pregnancy gdm",
        "mang thai": "pregnancy pregnancies gestational",
        "đường huyết": "glucose plasma glycemic",
        "tăng đường huyết": "hyperglycemia elevated glucose",
        "hạ đường huyết": "hypoglycemia low glucose",
        "thận": "nephropathy kidney renal",
        "võng mạc": "retinopathy eye retinal",
        "mắt": "retinopathy eye visual",
        "thần kinh": "neuropathy nerve",
        "bàn chân": "diabetic foot ulcer",
        "tim mạch": "cardiovascular ascvd heart stroke",
        "béo phì": "obesity obese bmi",
        "thừa cân": "overweight bmi",
        "huyết áp": "hypertension blood pressure diastolic",
        "tăng huyết áp": "hypertension blood pressure",
        "kháng insulin": "insulin resistance hyperinsulinemia",
        "insulin": "insulin serum beta-cell",
        "nếp gấp da": "skinfold subcutaneous adiposity",
        "di truyền": "family pedigree genetic",
        "gia đình": "family pedigree",
        "tuổi": "age screening",
        "dinh dưỡng": "nutrition diet mnt fiber carbohydrate",
        "ăn uống": "nutrition diet food",
        "vận động": "physical activity exercise",
        "thể dục": "physical activity exercise",
        "cân nặng": "weight management loss",
        "giảm cân": "weight loss",
        "biến chứng": "complication microvascular macrovascular",
        "xét nghiệm": "screening test diagnostic fpg ogtt hba1c",
        "muối": "salt sodium",
    }

    @classmethod
    def _expand_bilingual_query(cls, query_text: str) -> str:
        """Mở rộng truy vấn tiếng Việt với từ đồng nghĩa y khoa tiếng Anh cho TF-IDF RAG."""
        lower_q = query_text.lower()
        expansions: list[str] = []
        for vi_term, en_terms in cls._VI_EN_MEDICAL_SYNONYMS.items():
            if vi_term in lower_q:
                expansions.append(en_terms)
        if not expansions:
            return query_text
        return f"{query_text} {' '.join(expansions)}".strip()

    def __init__(
        self,
        kg_client: KnowledgeGraphClient | None = None,
        docs_dir: str | Path | None = None,
    ) -> None:
        self.kg_client = kg_client or KnowledgeGraphClient()
        self.docs_dir = Path(docs_dir) if docs_dir else (config.KB_DIR / "medical_docs")
        self._doc_chunks: list[dict[str, str]] | None = None
        self._doc_vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None
        self._node_vectorizer: TfidfVectorizer | None = None
        self._node_matrix: Any = None
        self._cached_node_ids: list[str] | None = None

    def _load_doc_chunks(self) -> list[dict[str, str]]:
        if self._doc_chunks is not None:
            return self._doc_chunks

        chunks: list[dict[str, str]] = []
        if self.docs_dir.exists():
            for txt_path in sorted(self.docs_dir.glob("*.txt")):
                prefix = txt_path.stem.split("_")[0].upper()
                source_id = prefix if prefix in SOURCES else "S1"
                raw_text = txt_path.read_text(encoding="utf-8")
                paragraphs = [
                    p.strip() for p in raw_text.split("\n\n") if p.strip()
                ]
                header = paragraphs[0] if paragraphs else txt_path.name
                for idx, para in enumerate(paragraphs):
                    # Bỏ qua dòng tiêu đề thuần túy nếu dài ngắn hơn 60 ký tự và có đoạn sau
                    if idx == 0 and len(paragraphs) > 1 and len(para) < 120:
                        continue
                    lines = para.splitlines()
                    title = lines[0].strip() if lines else header
                    chunks.append(
                        {
                            "doc_id": f"{txt_path.stem}#p{idx}",
                            "filename": txt_path.name,
                            "source_id": source_id,
                            "title": title,
                            "text": para,
                        }
                    )

        self._doc_chunks = chunks
        if chunks:
            self._doc_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._doc_matrix = self._doc_vectorizer.fit_transform(
                [c["text"] for c in chunks]
            )
        return chunks

    def _retrieve_doc_passages(
        self, query_text: str, top_n: int = 3
    ) -> list[dict[str, Any]]:
        chunks = self._load_doc_chunks()
        if not chunks or self._doc_vectorizer is None or self._doc_matrix is None:
            return []

        q_vec = self._doc_vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self._doc_matrix).flatten()
        ranked_indices = sims.argsort()[::-1][:top_n]
        passages: list[dict[str, Any]] = []
        for idx in ranked_indices:
            chunk = chunks[int(idx)]
            passages.append(
                {
                    "doc_id": chunk["doc_id"],
                    "filename": chunk["filename"],
                    "source_id": chunk["source_id"],
                    "title": chunk["title"],
                    "snippet": chunk["text"],
                    "cosine_score": round(float(sims[int(idx)]), 4),
                    "citation": SOURCES[chunk["source_id"]]["reference"],
                }
            )
        return passages

    def _score_nodes_tfidf(
        self, all_nodes: list[dict[str, Any]], query_text: str
    ) -> dict[str, float]:
        if not all_nodes:
            return {}
        node_ids = [n["id"] for n in all_nodes]
        if self._node_vectorizer is None or self._cached_node_ids != node_ids:
            corpus = [
                f"{n.get('label', '')} {n.get('name', '')} "
                f"{n.get('description', '')} {n.get('citation', '')}"
                for n in all_nodes
            ]
            self._node_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._node_matrix = self._node_vectorizer.fit_transform(corpus)
            self._cached_node_ids = node_ids

        q_vec = self._node_vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self._node_matrix).flatten()
        return {node["id"]: float(sim_score) for node, sim_score in zip(all_nodes, sims)}

    def run(
        self,
        rule_msg: AgentMessage,
        patient_msg: AgentMessage,
        question: str = "",
        top_k: int = 8,
        force_fallback: bool = False,
        use_bilingual_expansion: bool = True,
    ) -> AgentMessage:
        rule_result = rule_msg.payload
        cleaned_data = patient_msg.payload["cleaned_data"]
        seed_ids: list[str] = list(rule_result.get("kb_ids", []))
        subgraph = self.kg_client.query_subgraph(
            seed_ids, force_fallback=force_fallback
        )

        all_nodes: list[dict[str, Any]] = subgraph["all_nodes"]
        seed_nodes: list[dict[str, Any]] = subgraph["seed_nodes"]
        neighbor_nodes: list[dict[str, Any]] = subgraph["neighbor_nodes"]
        relations: list[dict[str, str]] = subgraph["relations"]
        graph_paths: list[dict[str, Any]] = subgraph.get("graph_paths", [])
        storage_mode: str = subgraph["storage_mode"]

        rule_texts = [r["message"] for r in rule_result.get("triggered_rules", [])]
        query_parts = [question.strip()] if question and question.strip() else []
        query_parts.extend(rule_texts)
        if not query_parts:
            query_parts.append(
                f"Glucose {cleaned_data.get('Glucose')} BMI {cleaned_data.get('BMI')} "
                "sàng lọc nguy cơ đái tháo đường"
            )
        query_text = " ".join(query_parts)
        expanded_query = (
            self._expand_bilingual_query(query_text)
            if use_bilingual_expansion
            else query_text
        )

        tfidf_scores = self._score_nodes_tfidf(all_nodes, expanded_query)
        doc_passages = self._retrieve_doc_passages(expanded_query, top_n=3)

        merged: dict[str, dict[str, Any]] = {}

        def upsert_node(node: dict[str, Any], method: str, bonus: float) -> None:
            nid = node["id"]
            sim = tfidf_scores.get(nid, 0.0)
            score = round(sim + bonus, 4)
            if nid not in merged:
                merged[nid] = {
                    "id": nid,
                    "label": node["label"],
                    "name": node["name"],
                    "description": node["description"],
                    "source_id": node["source_id"],
                    "citation": node["citation"],
                    "retrieval_methods": [method],
                    "tfidf_cosine": round(sim, 4),
                    "relevance_score": score,
                }
            else:
                if method not in merged[nid]["retrieval_methods"]:
                    merged[nid]["retrieval_methods"].append(method)
                merged[nid]["relevance_score"] = max(
                    merged[nid]["relevance_score"], score
                )

        for node in seed_nodes:
            upsert_node(node, "graph_seed", 1.0)
        for node in neighbor_nodes:
            upsert_node(node, "graph_1hop", 0.5)

        top_tfidf_nodes = sorted(
            all_nodes,
            key=lambda n: tfidf_scores.get(n["id"], 0.0),
            reverse=True,
        )[:6]
        for node in top_tfidf_nodes:
            if tfidf_scores.get(node["id"], 0.0) > 0:
                upsert_node(node, "tfidf_cosine", 0.25)

        ranked_evidences = sorted(
            merged.values(),
            key=lambda item: item["relevance_score"],
            reverse=True,
        )[:top_k]

        sources_used = sorted(
            (
                {item["source_id"] for item in ranked_evidences}
                | {p["source_id"] for p in doc_passages}
            )
            & set(SOURCES.keys())
        )

        payload = {
            "storage_mode": storage_mode,
            "fallback_reason": subgraph.get("fallback_reason"),
            "evidences": ranked_evidences,
            "relations": relations[:12],
            "graph_paths": graph_paths,
            "doc_passages": doc_passages,
            "sources_used": {sid: SOURCES[sid] for sid in sources_used},
            "seed_count": len(seed_nodes),
            "neighbor_count": len(neighbor_nodes),
        }

        combined_evidence = [
            *ranked_evidences,
            *[
                {
                    "id": p["doc_id"],
                    "label": "MedicalDoc",
                    "name": f"{p['filename']} — {p['title']}",
                    "source_id": p["source_id"],
                    "citation": p["citation"],
                    "cosine_score": p["cosine_score"],
                }
                for p in doc_passages
            ],
        ]

        return AgentMessage(
            request_id=patient_msg.request_id,
            agent=self.name,
            status="ok",
            payload=payload,
            evidence=combined_evidence,
            version=PROTOCOL_VERSION,
        )


class ExplanationAgent:
    """Agent 5: Tổng hợp giải thích tiếng Việt có trích dẫn [S1], [S2], [S3] và đường đi đồ thị."""

    name = "ExplanationAgent"

    def run(
        self,
        patient_msg: AgentMessage,
        dl_msg: AgentMessage,
        rule_msg: AgentMessage,
        kg_msg: AgentMessage,
        question: str = "",
    ) -> AgentMessage:
        cleaned_data = patient_msg.payload["cleaned_data"]
        dl_result = dl_msg.payload
        rule_result = rule_msg.payload
        kg_result = kg_msg.payload

        prob_pct = dl_result["probability_percent"]
        dl_tier = dl_result["risk_tier"]
        rule_tier = rule_result["rule_risk_tier"]
        needs_review = rule_result["needs_human_review"]
        conflict_reasons = rule_result["conflict_reasons"]
        evidences = kg_result.get("evidences", [])
        graph_paths = kg_result.get("graph_paths", [])
        doc_passages = kg_result.get("doc_passages", [])
        contributions = dl_result.get("feature_contributions", [])

        ev_by_label: dict[str, list[dict[str, Any]]] = {}
        for ev in evidences:
            ev_by_label.setdefault(ev["label"], []).append(ev)

        def fmt_ev_line(ev: dict[str, Any]) -> str:
            return f"{ev['name']}: {ev['description']} [{ev['source_id']}]"

        tier_vi = {
            "LOW": "NGUY CƠ THẤP (< 35%)",
            "MODERATE": "NGUY CƠ TRUNG BÌNH (35%–65%)",
            "HIGH": "NGUY CƠ CAO (> 65%)",
        }

        headline = (
            f"Đánh giá sàng lọc: Mô hình Deep Learning (MLP Calibrated) ước tính xác suất "
            f"{prob_pct:.2f}% ({tier_vi.get(dl_tier, dl_tier)}; ngưỡng phân loại tối ưu CV = "
            f"{dl_result.get('optimal_threshold', 0.5):.2f}), trong khi bộ luật lâm sàng phân tầng ở mức {rule_tier}."
        )

        human_review_alert: str | None = None
        if needs_review:
            reasons_joined = " ".join(conflict_reasons)
            human_review_alert = (
                "CẢNH BÁO ĐỎ – YÊU CẦU BÁC SĨ XEM XÉT TRỰC TIẾP (needs_human_review=True): "
                f"Phát hiện mâu thuẫn giữa dự đoán học máy và tiêu chuẩn lâm sàng. {reasons_joined} "
                "Tuyệt đối không kết luận âm tính giả hoặc chủ quan; cần bác sĩ chuyên khoa "
                "chỉ định xét nghiệm khẳng định (Glucose lúc đói, HbA1c, OGTT 2 giờ) [S1][S2]."
            )

        # Mục 1: Đóng góp chỉ số DL & đối chiếu luật
        contrib_bullets = [
            f"- {c['feature']} = {c['patient_value']:g} {c['unit']} "
            f"(trung vị chuẩn {c['median_value']:g}): {c['direction']} "
            f"({c['marginal_effect_percent']:+.2f}% xác suất)"
            for c in contributions[:4]
        ]
        rule_bullets = [
            f"- {r['message']} [{r['source_id']}]"
            for r in rule_result.get("triggered_rules", [])
        ]

        # Mục 2: Bằng chứng Knowledge Graph + Đường đi suy luận + Trích đoạn tài liệu
        kg_bullets: list[str] = []
        for grp in ("Condition", "Biomarker", "RiskFactor", "Complication"):
            for ev in ev_by_label.get(grp, [])[:2]:
                kg_bullets.append(f"- ({grp}) {fmt_ev_line(ev)}")
        for gp in graph_paths[:3]:
            tags = "".join(f"[{sid}]" for sid in gp.get("source_ids", []))
            kg_bullets.append(f"- Đường đi suy luận đồ thị: {gp['path_str']} {tags}")
        for doc in doc_passages[:2]:
            kg_bullets.append(
                f"- Tài liệu {doc['filename']} ({doc['title']}): {doc['snippet'][:220]}... [{doc['source_id']}]"
            )

        # Mục 3: Định hướng chăm sóc không dùng thuốc
        care_bullets: list[str] = []
        for grp in ("Intervention", "Guideline"):
            for ev in ev_by_label.get(grp, [])[:3]:
                care_bullets.append(f"- {fmt_ev_line(ev)}")
        if not care_bullets:
            care_bullets.append(
                "- Duy trì dinh dưỡng cân bằng, vận động >= 150 phút/tuần và kiểm tra đường huyết định kỳ [S2][S3]."
            )

        question_answer: str | None = None
        if question and question.strip():
            top_refs = evidences[:3]
            ref_tags = "".join(
                f"[{sid}]" for sid in sorted({e["source_id"] for e in top_refs})
            ) or "[S1][S2]"
            ref_names = "; ".join(e["name"] for e in top_refs)
            question_answer = (
                f"Với câu hỏi \"{question.strip()}\": Dựa trên bộ chỉ số hiện tại "
                f"(Glucose={cleaned_data['Glucose']} mg/dL, BMI={cleaned_data['BMI']} kg/m², "
                f"Huyết áp={cleaned_data['BloodPressure']} mmHg), tài liệu hướng dẫn và tri thức "
                f"liên quan ({ref_names}), hệ thống khuyến nghị trao đổi trực tiếp với bác sĩ "
                f"chuyên khoa để được đánh giá lâm sàng chính xác {ref_tags}."
            )

        disclaimer = (
            "LƯU Ý AN TOÀN Y KHOA: Hệ thống chỉ đóng vai trò hỗ trợ sàng lọc nguy cơ và cung cấp "
            "thông tin tham khảo theo [S1] Bộ Y tế Việt Nam, [S2] ADA Standards of Care và [S3] WHO. "
            "Hệ thống tuyệt đối KHÔNG thay thế chẩn đoán của bác sĩ và KHÔNG tự ý kê đơn thuốc."
        )

        sections = [
            {"title": "1. Đóng góp chỉ số DL & đối chiếu luật lâm sàng", "items": contrib_bullets + rule_bullets},
            {"title": "2. Bằng chứng Knowledge Graph, Đường đi suy luận & Tài liệu RAG", "items": kg_bullets},
            {"title": "3. Khuyến nghị theo dõi & điều chỉnh lối sống", "items": care_bullets},
        ]

        text_parts = [headline]
        if human_review_alert:
            text_parts.append(human_review_alert)
        for sec in sections:
            text_parts.append(sec["title"])
            text_parts.extend(sec["items"])
        if question_answer:
            text_parts.append("4. Giải đáp câu hỏi của bạn")
            text_parts.append(question_answer)
        text_parts.append(disclaimer)

        citations_used = sorted(
            (
                {ev["source_id"] for ev in evidences}
                | {p["source_id"] for p in doc_passages}
                | {r["source_id"] for r in rule_result.get("triggered_rules", [])}
            )
            & set(SOURCES.keys())
        )
        citations_payload = [{"source_id": sid, **SOURCES[sid]} for sid in citations_used]

        payload = {
            "headline": headline,
            "human_review_alert": human_review_alert,
            "sections": sections,
            "question_answer": question_answer,
            "citations_used": citations_payload,
            "disclaimer": disclaimer,
            "full_text": "\n".join(text_parts),
        }

        return AgentMessage(
            request_id=patient_msg.request_id,
            agent=self.name,
            status="warning" if needs_review else "ok",
            payload=payload,
            evidence=citations_payload,
            version=PROTOCOL_VERSION,
        )


class MonitoringAgent:
    """Agent 6: Đo độ trễ từng agent (ms) vào trace và ghi nhật ký phiên khám ra logs/audit.jsonl."""

    name = "MonitoringAgent"
    _write_lock: threading.Lock = threading.Lock()

    def __init__(self, audit_log_path: str | Path | None = None) -> None:
        self.audit_log_path = Path(audit_log_path) if audit_log_path else (
            config.LOGS_DIR / "audit.jsonl"
        )

    def record_audit(self, audit_record: dict[str, Any]) -> Path:
        with self._write_lock:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(audit_record, ensure_ascii=False)
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        return self.audit_log_path

    def run(
        self,
        request_id: str,
        audit_record: dict[str, Any],
    ) -> AgentMessage:
        log_path = self.record_audit(audit_record)
        return AgentMessage(
            request_id=request_id,
            agent=self.name,
            status="ok",
            payload={
                "logged": True,
                "audit_log_path": str(log_path),
                "total_duration_ms": audit_record.get("total_duration_ms", 0.0),
            },
            evidence=[{"log_file": str(log_path), "session_id": request_id}],
            version=PROTOCOL_VERSION,
        )


class CoordinatorAgent:
    """Agent 7: Điều phối tuần tự quy trình qua AgentMessage chuẩn hóa và tích hợp RL tách biệt."""

    name = "CoordinatorAgent"

    def __init__(
        self,
        model_path: str | Path | None = None,
        meta_path: str | Path | None = None,
        kg_client: KnowledgeGraphClient | None = None,
        rl_agent: RLSimulationAgent | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.patient_agent = PatientDataAgent()
        self.dl_agent = PredictionDLAgent(model_path=model_path, meta_path=meta_path)
        self.rule_agent = RuleBasedAgent()
        self.kg_agent = KGRAGAgent(kg_client=kg_client)
        self.explanation_agent = ExplanationAgent()
        self.monitoring_agent = MonitoringAgent(audit_log_path=audit_log_path)
        self.rl_agent = rl_agent or RLSimulationAgent()

    @staticmethod
    def _timed_call(fn: Any, *args: Any, **kwargs: Any) -> tuple[AgentMessage, float]:
        t0 = time.perf_counter()
        msg: AgentMessage = fn(*args, **kwargs)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return msg, duration_ms

    def assess(
        self,
        patient_data: dict[str, Any],
        adherence_level: str = "AVERAGE",
        question: str = "",
        force_fallback: bool = False,
    ) -> dict[str, Any]:
        """Chạy toàn bộ quy trình đa tác tử chuẩn hóa AgentMessage cho một phiên đánh giá."""
        overall_start = time.perf_counter()
        session_id = str(uuid.uuid4())
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        trace: list[dict[str, Any]] = []
        messages: list[AgentMessage] = []

        # 1. PatientDataAgent
        patient_msg, data_ms = self._timed_call(
            self.patient_agent.run, patient_data, request_id=session_id
        )
        messages.append(patient_msg)

        if not patient_msg.payload["is_valid"]:
            trace.append(
                {
                    "agent": self.patient_agent.name,
                    "status": patient_msg.status,
                    "duration_ms": data_ms,
                    "detail": "; ".join(patient_msg.payload["errors"]),
                }
            )
            mon_start = time.perf_counter()
            mon_entry = {
                "agent": self.monitoring_agent.name,
                "status": "ok",
                "duration_ms": 0.0,
                "detail": f"Đã ghi audit log vào {self.monitoring_agent.audit_log_path.name}",
            }
            trace.append(mon_entry)
            mon_entry["duration_ms"] = round((time.perf_counter() - mon_start) * 1000.0, 3)
            total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
            audit_payload = {
                "session_id": session_id,
                "timestamp_utc": timestamp_utc,
                "status": "validation_error",
                "raw_input": patient_data if isinstance(patient_data, dict) else {},
                "errors": patient_msg.payload["errors"],
                "trace": trace,
                "total_duration_ms": total_ms,
            }
            mon_msg = self.monitoring_agent.run(session_id, audit_payload)
            messages.append(mon_msg)
            return {
                "session_id": session_id,
                "timestamp_utc": timestamp_utc,
                "status": "validation_error",
                "is_valid": False,
                "errors": patient_msg.payload["errors"],
                "warnings": patient_msg.payload["warnings"],
                "trace": trace,
                "raw_agent_messages": [m.to_dict() for m in messages],
                "total_duration_ms": total_ms,
            }

        trace.append(
            {
                "agent": self.patient_agent.name,
                "status": patient_msg.status,
                "duration_ms": data_ms,
                "detail": "Đã xác thực hợp lệ 8 đặc trưng sinh học.",
            }
        )
        cleaned_data = patient_msg.payload["cleaned_data"]

        # 2. PredictionDLAgent
        dl_msg, dl_ms = self._timed_call(self.dl_agent.run, patient_msg)
        messages.append(dl_msg)
        dl_res = dl_msg.payload
        trace.append(
            {
                "agent": self.dl_agent.name,
                "status": dl_msg.status,
                "duration_ms": dl_ms,
                "detail": f"Xác suất={dl_res['probability_percent']}%, Tầng={dl_res['risk_tier']}",
            }
        )

        # 3. RuleBasedAgent
        rule_msg, rule_ms = self._timed_call(self.rule_agent.run, patient_msg, dl_msg)
        messages.append(rule_msg)
        rule_res = rule_msg.payload
        trace.append(
            {
                "agent": self.rule_agent.name,
                "status": rule_msg.status,
                "duration_ms": rule_ms,
                "detail": (
                    f"RuleTier={rule_res['rule_risk_tier']}, "
                    f"Rules={len(rule_res['triggered_rules'])}, "
                    f"HumanReview={rule_res['needs_human_review']}"
                ),
            }
        )

        # 4. KGRAGAgent
        kg_msg, kg_ms = self._timed_call(
            self.kg_agent.run,
            rule_msg,
            patient_msg,
            question=question,
            force_fallback=force_fallback,
        )
        messages.append(kg_msg)
        kg_res = kg_msg.payload
        trace.append(
            {
                "agent": self.kg_agent.name,
                "status": kg_msg.status,
                "duration_ms": kg_ms,
                "detail": (
                    f"Mode={kg_res['storage_mode']}, "
                    f"Nodes={len(kg_res['evidences'])}, "
                    f"Paths={len(kg_res['graph_paths'])}, "
                    f"Docs={len(kg_res['doc_passages'])}"
                ),
            }
        )

        # 5. ExplanationAgent
        exp_msg, exp_ms = self._timed_call(
            self.explanation_agent.run,
            patient_msg,
            dl_msg,
            rule_msg,
            kg_msg,
            question=question,
        )
        messages.append(exp_msg)
        exp_res = exp_msg.payload
        trace.append(
            {
                "agent": self.explanation_agent.name,
                "status": exp_msg.status,
                "duration_ms": exp_ms,
                "detail": f"Citations={[c['source_id'] for c in exp_res['citations_used']]}",
            }
        )

        # 6. RLSimulationAgent (khối tách biệt khỏi luồng chẩn đoán)
        rl_t0 = time.perf_counter()
        tier_rank = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
        sim_risk_tier = (
            rule_res["rule_risk_tier"]
            if tier_rank[rule_res["rule_risk_tier"]] >= tier_rank[dl_res["risk_tier"]]
            else dl_res["risk_tier"]
        )
        rl_res = self.rl_agent.recommend(
            risk_tier=sim_risk_tier, adherence_level=adherence_level
        )
        rl_ms = round((time.perf_counter() - rl_t0) * 1000.0, 3)
        rl_msg = AgentMessage(
            request_id=session_id,
            agent="RLSimulationAgent",
            status="ok",
            payload=rl_res,
            evidence=[{"state": rl_res["state"], "action": rl_res["recommended_action"]}],
            version=PROTOCOL_VERSION,
        )
        messages.append(rl_msg)
        trace.append(
            {
                "agent": "RLSimulationAgent",
                "status": rl_msg.status,
                "duration_ms": rl_ms,
                "detail": f"State={rl_res['state']}, Action={rl_res['recommended_action']}",
            }
        )

        # 7. MonitoringAgent: Khởi tạo và gắn trace trước khi ghi để audit_record và return đồng nhất
        mon_start = time.perf_counter()
        mon_entry = {
            "agent": self.monitoring_agent.name,
            "status": "ok",
            "duration_ms": 0.0,
            "detail": f"Đã ghi audit log vào {self.monitoring_agent.audit_log_path.name}",
        }
        trace.append(mon_entry)
        audit_record = {
            "session_id": session_id,
            "timestamp_utc": timestamp_utc,
            "protocol_version": PROTOCOL_VERSION,
            "status": "ok",
            "patient_data": cleaned_data,
            "adherence_level": rl_res["adherence_level"],
            "question": question.strip() if question else "",
            "dl_prediction": {
                "probability": dl_res["probability"],
                "probability_percent": dl_res["probability_percent"],
                "risk_tier": dl_res["risk_tier"],
                "optimal_threshold": dl_res["optimal_threshold"],
            },
            "rule_analysis": {
                "rule_risk_tier": rule_res["rule_risk_tier"],
                "triggered_rule_ids": [r["rule_id"] for r in rule_res["triggered_rules"]],
                "needs_human_review": rule_res["needs_human_review"],
                "conflict_reasons": rule_res["conflict_reasons"],
            },
            "kg_evidence": {
                "storage_mode": kg_res["storage_mode"],
                "evidence_ids": [e["id"] for e in kg_res["evidences"]],
                "graph_paths_count": len(kg_res["graph_paths"]),
                "doc_passages_ids": [p["doc_id"] for p in kg_res["doc_passages"]],
                "sources_used": list(kg_res["sources_used"].keys()),
            },
            "rl_simulation": {
                "state": rl_res["state"],
                "recommended_action": rl_res["recommended_action"],
            },
            "trace": trace,
            "total_duration_ms": 0.0,
        }
        mon_entry["duration_ms"] = round((time.perf_counter() - mon_start) * 1000.0, 3)
        total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
        audit_record["total_duration_ms"] = total_ms
        mon_msg = self.monitoring_agent.run(session_id, audit_record)
        messages.append(mon_msg)

        # Tạo thêm thông điệp tổng hợp của CoordinatorAgent
        coord_msg = AgentMessage(
            request_id=session_id,
            agent=self.name,
            status="warning" if rule_res["needs_human_review"] else "ok",
            payload={
                "dl_risk_tier": dl_res["risk_tier"],
                "rule_risk_tier": rule_res["rule_risk_tier"],
                "needs_human_review": rule_res["needs_human_review"],
                "rl_action": rl_res["recommended_action"],
                "total_duration_ms": total_ms,
            },
            evidence=[{"sources_used": list(kg_res["sources_used"].keys())}],
            version=PROTOCOL_VERSION,
        )
        messages.append(coord_msg)

        return {
            "session_id": session_id,
            "timestamp_utc": timestamp_utc,
            "protocol_version": PROTOCOL_VERSION,
            "status": "ok",
            "is_valid": True,
            "warnings": patient_msg.payload["warnings"],
            "patient_data": cleaned_data,
            "dl_prediction": dl_res,
            "rule_analysis": rule_res,
            "needs_human_review": rule_res["needs_human_review"],
            "conflict_reasons": rule_res["conflict_reasons"],
            "kg_evidence": kg_res,
            "explanation": exp_res,
            "rl_simulation": rl_res,
            "trace": trace,
            "raw_agent_messages": [m.to_dict() for m in messages],
            "total_duration_ms": total_ms,
        }
