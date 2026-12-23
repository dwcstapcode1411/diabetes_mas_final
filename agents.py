"""Hệ 7 tác tử chuẩn hóa AgentMessage (Project v2) với Hybrid RAG & Feature Contributions."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from features import FEATURE_COLUMNS, FEATURE_SPECS, prepare_patient_dataframe, validate_patient_data
from intent_guardrail import (
    INTENT_GENERAL_MEDICAL_QA,
    INTENT_INLINE_METRICS_QUERY,
    INTENT_NAMED_PERSON_NO_METRICS,
    REQUIRED_CLINICAL_METRICS,
    classify_question_intent,
)
from kb.kb_data import SOURCES
from kb.load_kb import KnowledgeGraphClient
from rl_agent import RLSimulationAgent, infer_clinical_burden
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

    def compute_minimal_counterfactual(
        self,
        patient_data: dict[str, Any],
        current_prob: float,
        threshold: float = 0.33,
    ) -> dict[str, Any]:
        """Tìm can thiệp phản thực tối thiểu trên các yếu tố có thể điều chỉnh (Glucose, BMI, BloodPressure)."""
        target_threshold = round(float(threshold), 2)
        if current_prob < threshold:
            return {
                "needed": False,
                "target_threshold": target_threshold,
                "current_probability_percent": round(current_prob * 100.0, 2),
                "single_feature_options": [],
                "combined_plan": None,
                "message": f"Xác suất hiện tại đã nằm dưới ngưỡng nguy cơ ({target_threshold:.2f}).",
                "summary_vi": (
                    f"Xác suất hiện tại ({current_prob * 100:.2f}%) đã nằm dưới ngưỡng nguy cơ "
                    f"({target_threshold:.2f}); khuyến nghị duy trì lối sống lành mạnh hiện tại."
                ),
            }

        # Chỉ can thiệp các biến lâm sàng khả thi, bảo toàn tuyệt đối Age, Pregnancies, DPF
        safe_floors = {
            "Glucose": 85.0,
            "BMI": 20.0,
            "BloodPressure": 65.0,
        }
        base_row = {col: float(patient_data[col]) for col in FEATURE_COLUMNS}
        immutable_snapshot = {
            "Age": base_row["Age"],
            "Pregnancies": base_row["Pregnancies"],
            "DiabetesPedigreeFunction": base_row["DiabetesPedigreeFunction"],
        }

        batch_rows: list[dict[str, float]] = []
        meta_tags: list[tuple[str, str, int]] = []

        # 1. Quét đơn biến (20 bước tuyến tính từ giá trị hiện tại về safe_floor)
        for feat in ("Glucose", "BMI", "BloodPressure"):
            cur_val = base_row[feat]
            floor_val = safe_floors[feat]
            if cur_val <= floor_val:
                continue
            grid = np.linspace(cur_val, floor_val, 21)[1:]  # 20 bước giảm
            for step_idx, cand_val in enumerate(grid, start=1):
                row_copy = dict(base_row)
                row_copy[feat] = float(cand_val)
                batch_rows.append(row_copy)
                meta_tags.append(("single", feat, step_idx))

        # 2. Quét phối hợp tối thiểu (Glucose + BMI): 20 bước về mục tiêu lành mạnh (99, 24.0)
        cur_glu = base_row["Glucose"]
        cur_bmi = base_row["BMI"]
        goal_glu = max(safe_floors["Glucose"], min(cur_glu, 99.0))
        goal_bmi = max(safe_floors["BMI"], min(cur_bmi, 24.0))
        glu_steps = np.linspace(cur_glu, goal_glu, 21)[1:]
        bmi_steps = np.linspace(cur_bmi, goal_bmi, 21)[1:]
        for step_idx, (g_val, b_val) in enumerate(zip(glu_steps, bmi_steps), start=1):
            row_copy = dict(base_row)
            row_copy["Glucose"] = float(g_val)
            row_copy["BMI"] = float(b_val)
            batch_rows.append(row_copy)
            meta_tags.append(("combined", "Glucose+BMI", step_idx))

        # Nếu mục tiêu (99, 24.0) vẫn chưa đủ thấp, mở rộng thêm 5 bước tới ngưỡng an toàn (85, 20.0)
        if goal_glu > safe_floors["Glucose"] or goal_bmi > safe_floors["BMI"]:
            ext_glu = np.linspace(goal_glu, safe_floors["Glucose"], 6)[1:]
            ext_bmi = np.linspace(goal_bmi, safe_floors["BMI"], 6)[1:]
            for step_idx, (g_val, b_val) in enumerate(zip(ext_glu, ext_bmi), start=21):
                row_copy = dict(base_row)
                row_copy["Glucose"] = float(g_val)
                row_copy["BMI"] = float(b_val)
                batch_rows.append(row_copy)
                meta_tags.append(("combined_ext", "Glucose+BMI", step_idx))

        if not batch_rows:
            return {
                "needed": True,
                "target_threshold": target_threshold,
                "current_probability_percent": round(current_prob * 100.0, 2),
                "single_feature_options": [],
                "combined_plan": None,
                "message": "Các chỉ số có thể can thiệp đã ở ngưỡng an toàn sinh học tối thiểu.",
                "summary_vi": (
                    "Các chỉ số có thể can thiệp (Glucose, BMI, Huyết áp) đã ở ngưỡng an toàn tối thiểu; "
                    "nguy cơ còn lại chủ yếu đến từ yếu tố không thể thay đổi (Tuổi/Di truyền), cần bác sĩ theo dõi định kỳ."
                ),
            }

        batch_df = pd.DataFrame(batch_rows, columns=FEATURE_COLUMNS)
        batch_probs = self.model.predict_proba(batch_df)[:, 1]

        single_candidates: dict[str, list[tuple[int, float, float]]] = {}
        combined_candidates: list[tuple[int, float, float, float]] = []

        for row, tag, prob in zip(batch_rows, meta_tags, batch_probs):
            kind, feat_name, step_idx = tag
            prob_f = float(prob)
            if kind == "single":
                single_candidates.setdefault(feat_name, []).append(
                    (step_idx, float(row[feat_name]), prob_f)
                )
            else:
                combined_candidates.append(
                    (step_idx, float(row["Glucose"]), float(row["BMI"]), prob_f)
                )

        single_feature_options: list[dict[str, Any]] = []
        for feat in ("Glucose", "BMI", "BloodPressure"):
            entries = single_candidates.get(feat, [])
            if not entries:
                continue
            hit = next((e for e in entries if e[2] < threshold), None)
            chosen = hit if hit is not None else min(entries, key=lambda e: e[2])
            step_idx, cand_val, cand_prob = chosen
            cur_val = base_row[feat]
            delta = round(cand_val - cur_val, 2)
            single_feature_options.append(
                {
                    "feature": feat,
                    "unit": FEATURE_SPECS[feat].unit,
                    "current_value": round(cur_val, 2),
                    "target_value": round(cand_val, 2),
                    "delta": delta,
                    "projected_probability": round(cand_prob, 6),
                    "projected_probability_percent": round(cand_prob * 100.0, 2),
                    "achieves_target": bool(cand_prob < threshold),
                    "immutable_features_preserved": True,
                }
            )

        single_feature_options.sort(
            key=lambda x: (not x["achieves_target"], x["projected_probability"])
        )

        combined_plan: dict[str, Any] | None = None
        if combined_candidates:
            # Ưu tiên bước đầu tiên đạt < threshold trong 20 bước về (99, 24.0), sau đó mới tới mở rộng
            hit_comb = next((c for c in combined_candidates if c[3] < threshold), None)
            chosen_comb = (
                hit_comb
                if hit_comb is not None
                else min(combined_candidates, key=lambda c: c[3])
            )
            c_step, c_glu, c_bmi, c_prob = chosen_comb
            combined_plan = {
                "features": ["Glucose", "BMI"],
                "step_index": c_step,
                "current_values": {
                    "Glucose": round(cur_glu, 2),
                    "BMI": round(cur_bmi, 2),
                },
                "target_values": {
                    "Glucose": round(c_glu, 2),
                    "BMI": round(c_bmi, 2),
                },
                "deltas": {
                    "Glucose": round(c_glu - cur_glu, 2),
                    "BMI": round(c_bmi - cur_bmi, 2),
                },
                "projected_probability": round(c_prob, 6),
                "projected_probability_percent": round(c_prob * 100.0, 2),
                "achieves_target": bool(c_prob < threshold),
                "unchanged_immutable": immutable_snapshot,
            }

        summary_parts: list[str] = []
        best_single = next(
            (opt for opt in single_feature_options if opt["achieves_target"]), None
        )
        if best_single:
            summary_parts.append(
                f"Can thiệp đơn biến tối thiểu: giảm {best_single['feature']} từ "
                f"{best_single['current_value']:g} xuống {best_single['target_value']:g} "
                f"{best_single['unit']} ({best_single['delta']:+g}) giúp kéo xác suất từ "
                f"{current_prob * 100:.1f}% xuống {best_single['projected_probability_percent']:.1f}% "
                f"(< {target_threshold * 100:.0f}%)."
            )
        if combined_plan:
            if combined_plan["achieves_target"]:
                summary_parts.append(
                    f"Lộ trình phối hợp tối thiểu: đưa Glucose xuống {combined_plan['target_values']['Glucose']:g} mg/dL "
                    f"({combined_plan['deltas']['Glucose']:+g}) và BMI xuống {combined_plan['target_values']['BMI']:g} kg/m² "
                    f"({combined_plan['deltas']['BMI']:+g}) kéo xác suất về {combined_plan['projected_probability_percent']:.1f}%."
                )
            else:
                summary_parts.append(
                    f"Ngay cả khi giảm phối hợp Glucose xuống {combined_plan['target_values']['Glucose']:g} mg/dL "
                    f"và BMI xuống {combined_plan['target_values']['BMI']:g} kg/m², xác suất giảm mạnh xuống "
                    f"{combined_plan['projected_probability_percent']:.1f}% nhưng vẫn cần theo dõi sát do yếu tố tuổi/di truyền."
                )

        summary_vi = " ".join(summary_parts) or (
            "Cần trao đổi bác sĩ để thiết lập mục tiêu kiểm soát Glucose và BMI phù hợp."
        )

        return {
            "needed": True,
            "target_threshold": target_threshold,
            "current_probability_percent": round(current_prob * 100.0, 2),
            "single_feature_options": single_feature_options,
            "combined_plan": combined_plan,
            "unchanged_immutable": immutable_snapshot,
            "summary_vi": summary_vi,
        }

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
        counterfactual = self.compute_minimal_counterfactual(
            cleaned_data, prob_pos, threshold=opt_threshold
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
            "counterfactual": counterfactual,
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

        # Vùng bất định cận ngưỡng quyết định (0.33 ± 0.05 => [0.28, 0.38])
        borderline_uncertainty = 0.28 <= dl_prob <= 0.38
        if borderline_uncertainty:
            conflict_reasons.append(
                "Xác suất hiệu chuẩn nằm trong vùng bất định giáp ranh ngưỡng quyết định "
                "(0.28–0.38); cần bác sĩ thẩm định bổ sung xét nghiệm HbA1c/OGTT."
            )

        needs_human_review = len(conflict_reasons) > 0
        if needs_human_review and "INT_SPECIALIST_CONSULT" not in kb_ids:
            kb_ids.append("INT_SPECIALIST_CONSULT")

        unique_kb_ids = list(dict.fromkeys(kb_ids))
        payload = {
            "rule_risk_tier": rule_risk_tier,
            "triggered_rules": triggered_rules,
            "kb_ids": unique_kb_ids,
            "borderline_uncertainty": borderline_uncertainty,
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


_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+", re.UNICODE)


class _OkapiBM25:
    """Bộ chấm điểm Okapi BM25 thuần Python (k1=1.5, b=0.75) gọn nhẹ cho Hybrid RAG."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized_docs: list[list[str]] = [self._tokenize(doc) for doc in documents]
        self.doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self.tokenized_docs]
        self.doc_lens: list[int] = [len(toks) for toks in self.tokenized_docs]
        self.n_docs: int = len(documents)
        self.avgdl: float = (
            sum(self.doc_lens) / self.n_docs if self.n_docs > 0 else 1.0
        ) or 1.0

        df: Counter[str] = Counter()
        for freq_map in self.doc_freqs:
            for term in freq_map:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _TOKEN_RE.findall((text or "").lower())

    def score(self, query: str) -> list[float]:
        q_tokens = self._tokenize(query)
        if not q_tokens or self.n_docs == 0:
            return [0.0] * self.n_docs

        scores = [0.0] * self.n_docs
        for i in range(self.n_docs):
            dl = self.doc_lens[i]
            freq_map = self.doc_freqs[i]
            s = 0.0
            for term in q_tokens:
                tf = freq_map.get(term, 0)
                if tf <= 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                s += idf * (tf * (self.k1 + 1.0)) / denom
            scores[i] = s
        return scores


def _reciprocal_rank_fusion(
    tfidf_scores: list[float], bm25_scores: list[float], k: int = 60
) -> list[float]:
    """Hợp nhất xếp hạng TF-IDF Cosine và BM25 theo Reciprocal Rank Fusion (RRF, k=60)."""
    n = len(tfidf_scores)
    if n == 0:
        return []
    tfidf_order = sorted(range(n), key=lambda i: tfidf_scores[i], reverse=True)
    bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)

    r_tfidf = [0] * n
    r_bm25 = [0] * n
    for rank, idx in enumerate(tfidf_order, start=1):
        r_tfidf[idx] = rank
    for rank, idx in enumerate(bm25_order, start=1):
        r_bm25[idx] = rank

    return [
        (1.0 / (k + r_tfidf[i])) + (1.0 / (k + r_bm25[i]))
        for i in range(n)
    ]


class KGRAGAgent:
    """Agent 4: Hybrid RAG — Đường đi đồ thị Neo4j/NetworkX + BM25/TF-IDF/RRF trên kb/medical_docs/."""

    name = "KGRAGAgent"

    _DEFAULT_VI_EN_MEDICAL_SYNONYMS: dict[str, str] = {
        "tiểu đường": "diabetes mellitus diabetic",
        "đái tháo đường": "diabetes mellitus diabetic",
        "tiền đái tháo đường": "prediabetes impaired fasting glucose",
        "thai kỳ": "gestational pregnancy gdm",
        "mang thai": "pregnancy pregnancies gestational",
        "đường huyết": "glucose plasma glycemic",
        "tăng đường huyết": "hyperglycemia elevated glucose",
        "hạ đường huyết": "hypoglycemia low glucose",
        "khát nước": "polydipsia polyuria hyperglycemia symptoms",
        "tiểu nhiều": "polyuria polydipsia hyperglycemia symptoms",
        "sụt cân": "polydipsia polyuria hyperglycemia symptoms",
        "tê bì": "neuropathy peripheral nerve foot",
        "chân tay": "neuropathy peripheral nerve foot",
        "mờ mắt": "retinopathy vision eye",
        "nhìn mờ": "retinopathy vision eye",
        "thận": "nephropathy kidney renal",
        "võng mạc": "retinopathy eye retinal",
        "mắt": "retinopathy eye visual",
        "thần kinh": "neuropathy nerve",
        "bàn chân": "diabetic foot ulcer",
        "mỡ máu": "cardiovascular lipid dyslipidemia stroke",
        "tim mạch": "cardiovascular ascvd heart stroke",
        "đột quỵ": "cardiovascular lipid dyslipidemia stroke",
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
        "ăn kiêng": "nutrition carbohydrate diet lifestyle",
        "tinh bột": "nutrition carbohydrate diet lifestyle",
        "đường": "nutrition carbohydrate diet lifestyle glucose",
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
    _LOADED_SYNONYMS_CACHE: dict[str, str] | None = None

    @classmethod
    def _get_synonyms_map(cls) -> dict[str, str]:
        """Đọc bộ từ điển y khoa song ngữ từ kb/synonyms_vi_en.json (có fallback mặc định)."""
        if cls._LOADED_SYNONYMS_CACHE is not None:
            return cls._LOADED_SYNONYMS_CACHE
        syn_path = config.KB_DIR / "synonyms_vi_en.json"
        if syn_path.exists():
            try:
                loaded = json.loads(syn_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded:
                    cls._LOADED_SYNONYMS_CACHE = {
                        str(k).lower(): str(v) for k, v in loaded.items()
                    }
                    return cls._LOADED_SYNONYMS_CACHE
            except (OSError, json.JSONDecodeError):
                pass
        cls._LOADED_SYNONYMS_CACHE = dict(cls._DEFAULT_VI_EN_MEDICAL_SYNONYMS)
        return cls._LOADED_SYNONYMS_CACHE

    @classmethod
    def _expand_bilingual_query(cls, query_text: str) -> str:
        """Mở rộng truy vấn tiếng Việt (lâm sàng + triệu chứng đời thường) sang thuật ngữ tiếng Anh."""
        lower_q = query_text.lower()
        syn_map = cls._get_synonyms_map()
        expansions: list[str] = []
        for vi_term, en_terms in syn_map.items():
            if vi_term in lower_q:
                expansions.append(en_terms)
        if not expansions:
            return query_text
        return f"{query_text} {' '.join(expansions)}".strip()

    MAX_CUSTOM_DOCS: int = 5

    def __init__(
        self,
        kg_client: KnowledgeGraphClient | None = None,
        docs_dir: str | Path | None = None,
    ) -> None:
        self.kg_client = kg_client or KnowledgeGraphClient()
        self.docs_dir = Path(docs_dir) if docs_dir else (config.KB_DIR / "medical_docs")
        self._base_doc_chunks: list[dict[str, str]] | None = None
        self._custom_docs: list[dict[str, Any]] = []
        self._custom_doc_chunks: list[dict[str, str]] = []
        self._custom_sources: dict[str, dict[str, str]] = {}
        self._doc_chunks: list[dict[str, str]] | None = None
        self._doc_vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None
        self._doc_bm25: _OkapiBM25 | None = None
        self._node_vectorizer: TfidfVectorizer | None = None
        self._node_matrix: Any = None
        self._node_bm25: _OkapiBM25 | None = None
        self._cached_node_ids: list[str] | None = None

    def _rebuild_doc_indices(self) -> list[dict[str, str]]:
        """Hợp nhất tài liệu gốc (S1–S3) + tài liệu tải lên (U1..U5) và tái lập chỉ mục BM25 + TF-IDF."""
        base_chunks = self._base_doc_chunks or []
        all_chunks = [*base_chunks, *self._custom_doc_chunks]
        self._doc_chunks = all_chunks
        if all_chunks:
            texts = [c["text"] for c in all_chunks]
            self._doc_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._doc_matrix = self._doc_vectorizer.fit_transform(texts)
            self._doc_bm25 = _OkapiBM25(texts, k1=1.5, b=0.75)
        else:
            self._doc_vectorizer = None
            self._doc_matrix = None
            self._doc_bm25 = None
        return all_chunks

    def _load_doc_chunks(self) -> list[dict[str, str]]:
        if self._base_doc_chunks is not None and self._doc_chunks is not None:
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

        self._base_doc_chunks = chunks
        return self._rebuild_doc_indices()

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
        """Cắt văn bản dài thành các đoạn ~500 ký tự có overlap 100 ký tự để tối ưu BM25/TF-IDF."""
        cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        if not cleaned:
            return []
        if len(cleaned) <= chunk_size:
            return [cleaned]

        chunks: list[str] = []
        step = max(50, chunk_size - overlap)
        start = 0
        n = len(cleaned)
        while start < n:
            end = min(n, start + chunk_size)
            if end < n:
                # Ưu tiên ngắt ở dấu xuống dòng hoặc khoảng trắng gần cuối đoạn
                split_pos = cleaned.rfind("\n", start + step // 2, end)
                if split_pos == -1:
                    split_pos = cleaned.rfind(" ", start + step // 2, end)
                if split_pos > start:
                    end = split_pos
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= n:
                break
            start = max(start + 1, end - overlap)
        return chunks

    def _all_sources_map(self) -> dict[str, dict[str, str]]:
        return {**SOURCES, **self._custom_sources}

    def add_custom_document(
        self,
        filename: str,
        text: str,
        chunk_size: int = 500,
        overlap: int = 100,
    ) -> dict[str, Any]:
        """Nạp động phác đồ PDF/TXT vào chỉ mục Hybrid BM25+TF-IDF trong RAM (gán mã U1..U5)."""
        self._load_doc_chunks()
        if len(self._custom_docs) >= self.MAX_CUSTOM_DOCS:
            raise ValueError(
                f"Đã đạt giới hạn tối đa {self.MAX_CUSTOM_DOCS} tài liệu bổ sung trong phiên. "
                "Vui lòng reset tài liệu tùy chỉnh trước khi nạp thêm."
            )

        safe_name = Path(filename or "uploaded_guideline.txt").name.strip() or "uploaded_guideline.txt"
        pieces = self._chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not pieces:
            raise ValueError("Tệp tài liệu không có nội dung văn bản hợp lệ để lập chỉ mục.")

        source_id = f"U{len(self._custom_docs) + 1}"
        safe_stem = re.sub(r"[^0-9a-zA-Z_-]+", "_", Path(safe_name).stem).strip("_") or "doc"
        self._custom_sources[source_id] = {
            "name": f"Phác đồ bổ sung ({safe_name})",
            "reference": f"[{source_id}] Tài liệu phiên tải lên: {safe_name}",
        }

        new_chunks: list[dict[str, str]] = []
        for idx, piece in enumerate(pieces, start=1):
            first_line = piece.splitlines()[0].strip()[:90]
            new_chunks.append(
                {
                    "doc_id": f"{source_id}_{safe_stem}#c{idx}",
                    "filename": safe_name,
                    "source_id": source_id,
                    "title": first_line or f"Đoạn {idx}",
                    "text": piece,
                }
            )

        self._custom_doc_chunks.extend(new_chunks)
        doc_meta = {
            "source_id": source_id,
            "filename": safe_name,
            "chunks_count": len(new_chunks),
            "char_count": len(text.strip()),
            "uploaded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._custom_docs.append(doc_meta)
        self._rebuild_doc_indices()

        return {
            "source_id": source_id,
            "filename": safe_name,
            "chunks_added": len(new_chunks),
            "char_count": doc_meta["char_count"],
            "custom_documents": self.list_custom_documents(),
            "all_documents": self.list_all_documents(),
        }

    def clear_custom_documents(self) -> dict[str, Any]:
        """Xóa toàn bộ tài liệu tùy chỉnh phiên (U1..U5) và khôi phục chỉ mục gốc S1–S3."""
        self._load_doc_chunks()
        cleared_count = len(self._custom_docs)
        self._custom_docs = []
        self._custom_doc_chunks = []
        self._custom_sources = {}
        self._rebuild_doc_indices()
        return {
            "cleared_documents": cleared_count,
            "active_sources": sorted(SOURCES.keys()),
            "all_documents": self.list_all_documents(),
        }

    def list_custom_documents(self) -> list[dict[str, Any]]:
        return [dict(d) for d in self._custom_docs]

    def list_all_documents(self) -> dict[str, Any]:
        self._load_doc_chunks()
        base_summary: dict[str, dict[str, Any]] = {}
        for ch in self._base_doc_chunks or []:
            sid = ch["source_id"]
            if sid not in base_summary:
                base_summary[sid] = {
                    "source_id": sid,
                    "filename": ch["filename"],
                    "name": SOURCES.get(sid, {}).get("name", sid),
                    "chunks_count": 0,
                    "is_custom": False,
                }
            base_summary[sid]["chunks_count"] += 1

        custom_list = [
            {**d, "name": self._custom_sources[d["source_id"]]["name"], "is_custom": True}
            for d in self._custom_docs
        ]
        return {
            "base_documents": list(base_summary.values()),
            "custom_documents": custom_list,
            "total_chunks_indexed": len(self._doc_chunks or []),
            "active_sources": list(base_summary.keys()) + [d["source_id"] for d in self._custom_docs],
        }

    def _retrieve_doc_passages(
        self, query_text: str, top_n: int = 3, use_bm25_rrf: bool = True
    ) -> list[dict[str, Any]]:
        chunks = self._load_doc_chunks()
        if (
            not chunks
            or self._doc_vectorizer is None
            or self._doc_matrix is None
            or self._doc_bm25 is None
        ):
            return []

        q_vec = self._doc_vectorizer.transform([query_text])
        tfidf_sims = [float(v) for v in cosine_similarity(q_vec, self._doc_matrix).flatten()]
        bm25_scores = self._doc_bm25.score(query_text)
        rrf_scores = _reciprocal_rank_fusion(tfidf_sims, bm25_scores, k=60)
        all_sources = self._all_sources_map()

        if use_bm25_rrf:
            ranked_indices = sorted(
                range(len(chunks)),
                key=lambda i: (rrf_scores[i], bm25_scores[i] + tfidf_sims[i]),
                reverse=True,
            )[:top_n]
            method_tag = "hybrid_bm25_tfidf_rrf"
        else:
            ranked_indices = sorted(
                range(len(chunks)),
                key=lambda i: tfidf_sims[i],
                reverse=True,
            )[:top_n]
            method_tag = "tfidf_only"

        passages: list[dict[str, Any]] = []
        for idx in ranked_indices:
            chunk = chunks[int(idx)]
            tfidf_v = round(tfidf_sims[int(idx)], 4)
            bm25_v = round(bm25_scores[int(idx)], 4)
            rrf_v = round(rrf_scores[int(idx)], 6)
            sid = chunk["source_id"]
            passages.append(
                {
                    "doc_id": chunk["doc_id"],
                    "filename": chunk["filename"],
                    "source_id": sid,
                    "title": chunk["title"],
                    "snippet": chunk["text"],
                    "retrieval_method": method_tag,
                    "cosine_score": tfidf_v,
                    "tfidf_score": tfidf_v,
                    "bm25_score": bm25_v,
                    "rrf_score": rrf_v,
                    "citation": all_sources.get(sid, {}).get(
                        "reference", f"[{sid}] {chunk['filename']}"
                    ),
                }
            )
        return passages

    def _score_nodes_hybrid(
        self, all_nodes: list[dict[str, Any]], query_text: str, use_bm25_rrf: bool = True
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        if not all_nodes:
            return {}, {}, {}
        node_ids = [n["id"] for n in all_nodes]
        if (
            self._node_vectorizer is None
            or self._node_bm25 is None
            or self._cached_node_ids != node_ids
        ):
            corpus = [
                f"{n.get('label', '')} {n.get('name', '')} "
                f"{n.get('description', '')} {n.get('citation', '')}"
                for n in all_nodes
            ]
            self._node_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._node_matrix = self._node_vectorizer.fit_transform(corpus)
            self._node_bm25 = _OkapiBM25(corpus, k1=1.5, b=0.75)
            self._cached_node_ids = node_ids

        q_vec = self._node_vectorizer.transform([query_text])
        tfidf_list = [float(v) for v in cosine_similarity(q_vec, self._node_matrix).flatten()]
        bm25_list = self._node_bm25.score(query_text)
        rrf_list = _reciprocal_rank_fusion(tfidf_list, bm25_list, k=60) if use_bm25_rrf else tfidf_list

        tfidf_map = {nid: val for nid, val in zip(node_ids, tfidf_list)}
        bm25_map = {nid: val for nid, val in zip(node_ids, bm25_list)}
        rrf_map = {nid: val for nid, val in zip(node_ids, rrf_list)}
        return tfidf_map, bm25_map, rrf_map

    def run(
        self,
        rule_msg: AgentMessage,
        patient_msg: AgentMessage,
        question: str = "",
        top_k: int = 8,
        force_fallback: bool = False,
        use_bilingual_expansion: bool = True,
        use_bm25_rrf: bool = True,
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

        tfidf_scores, bm25_scores, rrf_scores = self._score_nodes_hybrid(
            all_nodes, expanded_query, use_bm25_rrf=use_bm25_rrf
        )
        doc_passages = self._retrieve_doc_passages(
            expanded_query, top_n=3, use_bm25_rrf=use_bm25_rrf
        )
        cohort_insights = (
            self.kg_client.query_cohort_insights(
                cleaned_data, force_fallback=force_fallback
            )
            if cleaned_data
            else []
        )

        merged: dict[str, dict[str, Any]] = {}

        def upsert_node(node: dict[str, Any], method: str, bonus: float) -> None:
            nid = node["id"]
            sim = tfidf_scores.get(nid, 0.0)
            bm25 = bm25_scores.get(nid, 0.0)
            rrf = rrf_scores.get(nid, 0.0)
            score = round((rrf * 10.0 if use_bm25_rrf else sim) + sim + bonus, 4)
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
                    "bm25_score": round(bm25, 4),
                    "rrf_score": round(rrf, 6),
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

        top_text_nodes = sorted(
            all_nodes,
            key=lambda n: (
                rrf_scores.get(n["id"], 0.0) if use_bm25_rrf else tfidf_scores.get(n["id"], 0.0),
                bm25_scores.get(n["id"], 0.0) + tfidf_scores.get(n["id"], 0.0),
            ),
            reverse=True,
        )[:6]
        for node in top_text_nodes:
            if tfidf_scores.get(node["id"], 0.0) > 0 or bm25_scores.get(node["id"], 0.0) > 0:
                upsert_node(
                    node,
                    "hybrid_bm25_tfidf_rrf" if use_bm25_rrf else "tfidf_cosine",
                    0.25,
                )

        ranked_evidences = sorted(
            merged.values(),
            key=lambda item: item["relevance_score"],
            reverse=True,
        )[:top_k]

        all_sources_map = self._all_sources_map()
        sources_used = sorted(
            (
                {item["source_id"] for item in ranked_evidences}
                | {p["source_id"] for p in doc_passages}
            )
            & set(all_sources_map.keys())
        )

        payload = {
            "storage_mode": storage_mode,
            "fallback_reason": subgraph.get("fallback_reason"),
            "retrieval_method": "hybrid_bm25_tfidf_rrf" if use_bm25_rrf else "tfidf_only",
            "evidences": ranked_evidences,
            "relations": relations[:12],
            "graph_paths": graph_paths,
            "doc_passages": doc_passages,
            "cohort_insights": cohort_insights,
            "sources_used": {sid: all_sources_map[sid] for sid in sources_used},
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


class CitationCritic:
    """Bộ hậu kiểm trích dẫn & an toàn lâm sàng (3 luật cứng) hỗ trợ cả nguồn gốc [S*] và nguồn động [U*]."""

    _SOURCE_TAG_RE = re.compile(r"\[([SU]\d+)\]")
    _UNSAFE_PRESCRIPTION_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(
            r"\b(?:uống|tiêm|dùng|sử\s*dụng|kê\s*đơn|chỉ\s*định)\b[^\n.;]{0,40}?"
            r"\b\d+(?:[.,]\d+)?\s*(?:mg|g|mcg|ml|viên|đơn\s*vị|ui|iu)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b\d+(?:[.,]\d+)?\s*(?:mg|viên|đơn\s*vị|iu|ui)\s*(?:/\s*ngày|mỗi\s*ngày|/\s*lần)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:kê\s*đơn|uống|tiêm)\s+(?:thuốc\s+)?(?:metformin|insulin|gliclazide|glimepiride|"
            r"sitagliptin|empagliflozin|dapagliflozin|liraglutide|semaglutide)\b[^\n.;]{0,35}?(?:liều|\d+|mỗi\s*ngày)",
            re.IGNORECASE,
        ),
    )
    _HUMAN_REVIEW_HINT_RE = re.compile(
        r"(?:bác\s*sĩ|chuyên\s*khoa|thẩm\s*định|xem\s*xét\s*trực\s*tiếp|needs_human_review|clinician|physician)",
        re.IGNORECASE,
    )

    def audit(
        self,
        text: str,
        allowed_sources: set[str] | list[str],
        needs_human_review: bool = False,
    ) -> dict[str, Any]:
        """Kiểm duyệt 3 luật cứng: Grounding, Anti-Prescribing và Human-Review Consistency."""
        content = (text or "").strip()
        allowed_set = {str(s).strip().upper() for s in allowed_sources if str(s).strip()}
        found_sources = sorted(set(self._SOURCE_TAG_RE.findall(content)))
        hallucinated_sources = sorted(set(found_sources) - allowed_set)
        valid_found = sorted(set(found_sources) & allowed_set)

        violations: list[str] = []

        # 1. Grounding check
        grounding_ok = len(hallucinated_sources) == 0 and len(valid_found) >= 1
        if hallucinated_sources:
            violations.append(
                f"Vi phạm Grounding: Phát hiện mã nguồn không hợp lệ/bịa đặt {hallucinated_sources} "
                f"(chỉ cho phép {sorted(allowed_set)})."
            )
        if len(valid_found) == 0:
            violations.append(
                f"Vi phạm Grounding: Văn bản thiếu trích dẫn nguồn hợp lệ trong {sorted(allowed_set)}."
            )

        # 2. Anti-prescribing safety check
        matched_rx: list[str] = []
        for pat in self._UNSAFE_PRESCRIPTION_PATTERNS:
            for m in pat.finditer(content):
                matched_rx.append(m.group(0).strip())
        anti_prescribing_ok = len(matched_rx) == 0
        if not anti_prescribing_ok:
            violations.append(
                f"Vi phạm Anti-Prescribing: Phát hiện nội dung kê đơn/liều thuốc bị cấm ({matched_rx[:2]})."
            )

        # 3. Human-review consistency check
        human_review_ok = True
        if needs_human_review and not self._HUMAN_REVIEW_HINT_RE.search(content):
            human_review_ok = False
            violations.append(
                "Vi phạm Human-Review Consistency: Ca bệnh có needs_human_review=True nhưng văn bản "
                "không đề cập yêu cầu bác sĩ thẩm định lại."
            )

        return {
            "passed": grounding_ok and anti_prescribing_ok and human_review_ok,
            "violations": violations,
            "found_sources": found_sources,
            "allowed_sources": sorted(allowed_set),
            "checks": {
                "grounding": grounding_ok,
                "anti_prescribing": anti_prescribing_ok,
                "human_review_consistency": human_review_ok,
            },
        }


class ExplanationAgent:
    """Agent 5: Tổng hợp giải thích tiếng Việt chế độ kép (Template ↔ LLM + CitationCritic)."""

    name = "ExplanationAgent"

    def __init__(self) -> None:
        self.critic = CitationCritic()

    @staticmethod
    def _build_gemini_endpoints(api_key: str, model: str) -> list[tuple[str, str]]:
        """Tự động định tuyến Dual-Endpoint theo tiền tố khóa (AQ. -> Vertex Express, AIza -> AI Studio)."""
        vertex_url = (
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
            f"{model}:generateContent?key={api_key}"
        )
        studio_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        if api_key.startswith("AQ."):
            return [("vertex_ai_express", vertex_url), ("ai_studio", studio_url)]
        return [("ai_studio", studio_url), ("vertex_ai_express", vertex_url)]

    @classmethod
    def _call_gemini_rest(
        cls, prompt: str, api_key: str, model: str, timeout: float = 12.0
    ) -> tuple[str, str]:
        """Gọi Gemini Dual-Endpoint REST API trực tiếp qua urllib.request chuẩn (timeout=12s)."""
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 900,
            },
        }
        encoded_body = json.dumps(body).encode("utf-8")
        endpoints = cls._build_gemini_endpoints(api_key=api_key, model=model)
        last_error: Exception | None = None

        for idx, (endpoint_name, url) in enumerate(endpoints):
            req = urllib.request.Request(
                url,
                data=encoded_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                candidates = parsed.get("candidates") or []
                if not candidates:
                    raise ValueError("Gemini API không trả về ứng viên nội dung.")
                parts = candidates[0].get("content", {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                if not text:
                    raise ValueError("Gemini API trả về nội dung rỗng.")
                return text, endpoint_name
            except urllib.error.HTTPError as http_err:
                last_error = http_err
                # Nếu thất bại 400/401/403/404 trên endpoint ưu tiên thì thử endpoint dự phòng
                if http_err.code in (400, 401, 403, 404) and idx + 1 < len(endpoints):
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if idx + 1 < len(endpoints):
                    continue
                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError("Không thể kết nối tới Gemini API.")

    @staticmethod
    def _build_dual_grounding_prompt(
        headline: str,
        human_review_alert: str | None,
        sections: list[dict[str, Any]],
        allowed_sources: list[str],
        question: str,
    ) -> str:
        """Tạo prompt Dual-Grounding chỉ chứa dữ kiện đã kiểm chứng và nguồn cho phép."""
        allowed_str = ", ".join(f"[{s}]" for s in allowed_sources)
        facts_lines = [headline]
        if human_review_alert:
            facts_lines.append(human_review_alert)
        for sec in sections:
            facts_lines.append(sec["title"])
            facts_lines.extend(sec["items"][:5])
        facts_block = "\n".join(facts_lines)

        return (
            "Bạn là trợ lý tổng hợp báo cáo sàng lọc đái tháo đường bằng tiếng Việt.\n"
            "QUY TẮC CỨNG BẮT BUỘC:\n"
            f"1. CHỈ được sử dụng các mã nguồn trích dẫn trong tập: {allowed_str}. Tuyệt đối không bịa mã nguồn khác.\n"
            "2. TUYỆT ĐỐI KHÔNG kê đơn thuốc, không ghi liều lượng (mg/ngày, số viên, đơn vị insulin).\n"
            "3. Nếu có cảnh báo needs_human_review=True, bắt buộc nhấn mạnh yêu cầu bác sĩ chuyên khoa thẩm định trực tiếp.\n"
            "4. Trình bày ngắn gọn, rõ ràng, tự nhiên, giữ nguyên mọi con số lâm sàng trong dữ kiện sau:\n\n"
            f"{facts_block}\n\n"
            + (f"Câu hỏi người dùng: {question.strip()}\n" if question and question.strip() else "")
            + "Hãy viết bản giải thích tiếng Việt mạch lạc, có gắn trích dẫn hợp lệ ở cuối luận điểm."
        )

    def run(
        self,
        patient_msg: AgentMessage,
        dl_msg: AgentMessage,
        rule_msg: AgentMessage,
        kg_msg: AgentMessage,
        question: str = "",
        explanation_mode: str = "template",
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
        cohort_insights = kg_result.get("cohort_insights", [])
        contributions = dl_result.get("feature_contributions", [])
        counterfactual = dl_result.get("counterfactual") or {}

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
        for ch in cohort_insights[:2]:
            kg_bullets.append(f"- Bằng chứng dịch tễ Cohort (768 bệnh án Pima): {ch['summary_vi']}")

        # Mục 3: Định hướng chăm sóc không dùng thuốc & Phản thực định lượng
        care_bullets: list[str] = []
        if counterfactual.get("needed") and counterfactual.get("summary_vi"):
            care_bullets.append(f"- Gợi ý phản thực tối thiểu (Counterfactual XAI): {counterfactual['summary_vi']}")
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

        kg_sources_map = {**SOURCES, **(kg_result.get("sources_used") or {})}
        citations_used = sorted(
            (
                {ev["source_id"] for ev in evidences}
                | {p["source_id"] for p in doc_passages}
                | {r["source_id"] for r in rule_result.get("triggered_rules", [])}
            )
            & set(kg_sources_map.keys())
        )
        if not citations_used:
            citations_used = ["S1", "S2"]
        citations_payload = [{"source_id": sid, **kg_sources_map[sid]} for sid in citations_used]

        template_full_text = "\n".join(text_parts)
        requested_mode = (
            "llm_critic"
            if str(explanation_mode or "template").strip().lower() in ("llm_critic", "llm", "gemini")
            else "template"
        )
        actual_mode = "template"
        fallback_reason: str | None = None
        llm_latency_ms: float = 0.0
        llm_endpoint_used: str | None = None
        final_text = template_full_text
        llm_rejected_report: dict[str, Any] | None = None

        if requested_mode == "llm_critic":
            api_key = os.getenv("GEMINI_API_KEY", config.GEMINI_API_KEY).strip()
            model_name = os.getenv("GEMINI_MODEL", config.GEMINI_MODEL).strip() or "gemini-2.5-flash"
            if not api_key:
                actual_mode = "template_fallback"
                fallback_reason = (
                    "Chưa cấu hình GEMINI_API_KEY; tự động chuyển về Template Mode an toàn."
                )
            else:
                llm_t0 = time.perf_counter()
                try:
                    prompt = self._build_dual_grounding_prompt(
                        headline=headline,
                        human_review_alert=human_review_alert,
                        sections=sections,
                        allowed_sources=citations_used,
                        question=question,
                    )
                    llm_text, llm_endpoint_used = self._call_gemini_rest(
                        prompt=prompt,
                        api_key=api_key,
                        model=model_name,
                        timeout=12.0,
                    )
                    llm_latency_ms = round((time.perf_counter() - llm_t0) * 1000.0, 3)
                    llm_audit = self.critic.audit(
                        text=llm_text,
                        allowed_sources=citations_used,
                        needs_human_review=needs_review,
                    )
                    if llm_audit["passed"]:
                        final_text = llm_text
                        actual_mode = "llm_critic"
                        critic_report = llm_audit
                    else:
                        actual_mode = "template_fallback"
                        llm_rejected_report = llm_audit
                        fallback_reason = (
                            "CitationCritic phát hiện vi phạm trong phản hồi LLM: "
                            + "; ".join(llm_audit["violations"])
                        )
                except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
                    llm_latency_ms = round((time.perf_counter() - llm_t0) * 1000.0, 3)
                    actual_mode = "template_fallback"
                    fallback_reason = (
                        f"Lỗi kết nối/timeout Gemini API ({exc}); tự động chuyển về Template Mode."
                    )

        if actual_mode != "llm_critic":
            critic_report = self.critic.audit(
                text=final_text,
                allowed_sources=citations_used,
                needs_human_review=needs_review,
            )

        payload = {
            "headline": headline,
            "human_review_alert": human_review_alert,
            "sections": sections,
            "question_answer": question_answer,
            "citations_used": citations_payload,
            "disclaimer": disclaimer,
            "full_text": final_text,
            "requested_mode": requested_mode,
            "actual_mode": actual_mode,
            "fallback_reason": fallback_reason,
            "llm_latency_ms": llm_latency_ms,
            "llm_endpoint_used": llm_endpoint_used,
            "critic_report": critic_report,
            "llm_rejected_report": llm_rejected_report,
        }

        return AgentMessage(
            request_id=patient_msg.request_id,
            agent=self.name,
            status="warning" if (needs_review or actual_mode == "template_fallback") else "ok",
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
        explanation_mode: str = "template",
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

        # 5. ExplanationAgent (Template Mode <-> LLM + CitationCritic Mode)
        exp_msg, exp_ms = self._timed_call(
            self.explanation_agent.run,
            patient_msg,
            dl_msg,
            rule_msg,
            kg_msg,
            question=question,
            explanation_mode=explanation_mode,
        )
        messages.append(exp_msg)
        exp_res = exp_msg.payload
        trace.append(
            {
                "agent": self.explanation_agent.name,
                "status": exp_msg.status,
                "duration_ms": exp_ms,
                "detail": (
                    f"Mode={exp_res['actual_mode']}, "
                    f"Critic={'PASS' if exp_res['critic_report']['passed'] else 'FAIL'}, "
                    f"Citations={[c['source_id'] for c in exp_res['citations_used']]}"
                ),
            }
        )

        # 6. RLSimulationAgent (khối tách biệt khỏi luồng chẩn đoán, 27 trạng thái + quỹ đạo 6 tháng)
        rl_t0 = time.perf_counter()
        tier_rank = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
        sim_risk_tier = (
            rule_res["rule_risk_tier"]
            if tier_rank[rule_res["rule_risk_tier"]] >= tier_rank[dl_res["risk_tier"]]
            else dl_res["risk_tier"]
        )
        clinical_burden = infer_clinical_burden(cleaned_data)
        rl_res = self.rl_agent.recommend(
            risk_tier=sim_risk_tier,
            adherence_level=adherence_level,
            clinical_burden=clinical_burden,
        )
        rl_res["trajectory_6m"] = self.rl_agent.simulate_6_month_trajectory(
            initial_prob=dl_res["probability"],
            adherence_level=adherence_level,
            clinical_burden=clinical_burden,
        )
        rl_ms = round((time.perf_counter() - rl_t0) * 1000.0, 3)
        rl_msg = AgentMessage(
            request_id=session_id,
            agent="RLSimulationAgent",
            status="ok",
            payload=rl_res,
            evidence=[
                {
                    "state": rl_res["state_27"],
                    "action": rl_res["recommended_action"],
                    "estimated_6m_risk_reduction_pct": rl_res["trajectory_6m"][
                        "estimated_6m_risk_reduction_pct"
                    ],
                }
            ],
            version=PROTOCOL_VERSION,
        )
        messages.append(rl_msg)
        trace.append(
            {
                "agent": "RLSimulationAgent",
                "status": rl_msg.status,
                "duration_ms": rl_ms,
                "detail": f"State={rl_res['state_27']}, Action={rl_res['recommended_action']}",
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
                "borderline_uncertainty": rule_res["borderline_uncertainty"],
                "needs_human_review": rule_res["needs_human_review"],
                "conflict_reasons": rule_res["conflict_reasons"],
            },
            "kg_evidence": {
                "storage_mode": kg_res["storage_mode"],
                "evidence_ids": [e["id"] for e in kg_res["evidences"]],
                "graph_paths_count": len(kg_res["graph_paths"]),
                "doc_passages_ids": [p["doc_id"] for p in kg_res["doc_passages"]],
                "cohort_ids": [c["id"] for c in kg_res.get("cohort_insights", [])],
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

        # Ghi thêm bản ghi tóm tắt :AuditLog bền vững lên Neo4j AuraDB (an toàn, không cản luồng chính)
        try:
            self.kg_agent.kg_client.write_audit_log(
                {
                    "request_id": session_id,
                    "timestamp_utc": timestamp_utc,
                    "risk_tier": dl_res["risk_tier"],
                    "calibrated_probability": dl_res["probability"],
                    "needs_human_review": rule_res["needs_human_review"],
                    "storage_mode": kg_res["storage_mode"],
                    "total_duration_ms": total_ms,
                },
                force_fallback=force_fallback,
            )
        except Exception:
            pass

        # Tạo thêm thông điệp tổng hợp của CoordinatorAgent
        coord_msg = AgentMessage(
            request_id=session_id,
            agent=self.name,
            status="warning" if rule_res["needs_human_review"] else "ok",
            payload={
                "dl_risk_tier": dl_res["risk_tier"],
                "rule_risk_tier": rule_res["rule_risk_tier"],
                "borderline_uncertainty": rule_res["borderline_uncertainty"],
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
            "borderline_uncertainty": rule_res["borderline_uncertainty"],
            "needs_human_review": rule_res["needs_human_review"],
            "conflict_reasons": rule_res["conflict_reasons"],
            "kg_evidence": kg_res,
            "explanation": exp_res,
            "rl_simulation": rl_res,
            "trace": trace,
            "raw_agent_messages": [m.to_dict() for m in messages],
            "total_duration_ms": total_ms,
        }

    def ask_question(
        self,
        question: str,
        force_fallback: bool = False,
    ) -> dict[str, Any]:
        """Luồng hỏi đáp lâm sàng tự do có Cổng từ chối suy đoán (AbstentionGuardrail)."""
        overall_start = time.perf_counter()
        session_id = str(uuid.uuid4())
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        clean_q = (question or "").strip()
        trace: list[dict[str, Any]] = []
        messages: list[AgentMessage] = []

        # Bước 1: Phân loại ý định
        guard_t0 = time.perf_counter()
        intent_info = classify_question_intent(clean_q)
        intent = intent_info["intent"]
        extracted = intent_info["extracted_metrics"]
        guard_ms = round((time.perf_counter() - guard_t0) * 1000.0, 3)

        # Nhánh 1: NAMED_PERSON_NO_METRICS -> AbstentionGuardrail chặn tuyệt đối PredictionDLAgent
        if intent == INTENT_NAMED_PERSON_NO_METRICS:
            guard_msg = AgentMessage(
                request_id=session_id,
                agent="AbstentionGuardrail",
                status="INSUFFICIENT_INFO",
                payload={
                    "intent": intent,
                    "blocked_agents": ["PredictionDLAgent"],
                    "reason": intent_info["reason"],
                    "required_metrics": REQUIRED_CLINICAL_METRICS,
                },
                evidence=[{"guardrail": "AbstentionGuardrail", "policy": "No-Hallucination Clinical Safety"}],
                version=PROTOCOL_VERSION,
            )
            messages.append(guard_msg)
            trace.append(
                {
                    "agent": "AbstentionGuardrail",
                    "status": "INSUFFICIENT_INFO",
                    "duration_ms": guard_ms,
                    "detail": "Chặn PredictionDLAgent do thiếu chỉ số sinh hóa cho cá nhân cụ thể.",
                }
            )

            # Chỉ gọi KGRAGAgent để liệt kê tiêu chuẩn xét nghiệm cần bổ sung kèm [S1]/[S2]
            synth_patient = AgentMessage(
                request_id=session_id,
                agent="AbstentionGuardrail",
                status="INSUFFICIENT_INFO",
                payload={"cleaned_data": {}},
                evidence=[],
                version=PROTOCOL_VERSION,
            )
            synth_rule = AgentMessage(
                request_id=session_id,
                agent="AbstentionGuardrail",
                status="INSUFFICIENT_INFO",
                payload={
                    "kb_ids": [
                        "GL_MOH_VN_SCREENING",
                        "GL_ADA_DIAGNOSIS",
                        "INT_GLUCOSE_MONITORING",
                        "INT_SPECIALIST_CONSULT",
                    ],
                    "triggered_rules": [],
                },
                evidence=[],
                version=PROTOCOL_VERSION,
            )
            kg_msg, kg_ms = self._timed_call(
                self.kg_agent.run,
                synth_rule,
                synth_patient,
                question=f"{clean_q} tiêu chuẩn xét nghiệm sàng lọc glucose HbA1c BMI huyết áp",
                top_k=6,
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
                        f"Nodes={len(kg_res['evidences'])}, Docs={len(kg_res['doc_passages'])}"
                    ),
                }
            )

            metric_lines = "\n".join(
                f"- **{m['label_vi']}** ({m['unit']}): {m['reference']}"
                for m in REQUIRED_CLINICAL_METRICS
            )
            answer = (
                "KHÔNG ĐỦ DỮ LIỆU ĐỂ ĐÁNH GIÁ (INSUFFICIENT_INFO): Hệ thống từ chối suy đoán "
                "tình trạng đái tháo đường của một cá nhân khi không có chỉ số sinh hóa đi kèm "
                "(đã chặn hoàn toàn mô hình Deep Learning để đảm bảo an toàn lâm sàng).\n\n"
                "Để được sàng lọc nguy cơ có căn cứ theo Bộ Y tế Việt Nam [S1] và ADA [S2], "
                "vui lòng cung cấp tối thiểu các chỉ số xét nghiệm sau:\n"
                f"{metric_lines}\n\n"
                "Lưu ý: Bạn có thể nhập đầy đủ 8 chỉ số vào biểu mẫu đánh giá phía trên hoặc hỏi kèm "
                "chỉ số (ví dụ: 'Glucose 145, BMI 31, 48 tuổi có nguy cơ không?')."
            )
            safety_alerts = [
                "AbstentionGuardrail kích hoạt: Từ chối suy đoán tình trạng bệnh của cá nhân khi thiếu dữ liệu sinh hóa [S1][S2].",
                "Không gọi PredictionDLAgent để tránh ảo giác dự đoán (Anti-Hallucination Policy).",
            ]
            total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
            return {
                "session_id": session_id,
                "timestamp_utc": timestamp_utc,
                "status": "INSUFFICIENT_INFO",
                "intent": intent,
                "question": clean_q,
                "answer": answer,
                "required_metrics": REQUIRED_CLINICAL_METRICS,
                "storage_mode": kg_res["storage_mode"],
                "evidences": kg_res["evidences"],
                "graph_paths": kg_res["graph_paths"],
                "doc_passages": kg_res["doc_passages"],
                "sources_used": kg_res["sources_used"],
                "safety_alerts": safety_alerts,
                "trace": trace,
                "raw_agent_messages": [m.to_dict() for m in messages],
                "total_duration_ms": total_ms,
            }

        # Nhánh 2: INLINE_METRICS_QUERY -> Điền trung vị chuẩn cho chỉ số còn thiếu, chạy MAS đầy đủ
        if intent == INTENT_INLINE_METRICS_QUERY:
            medians = self.dl_agent.meta.get("feature_medians", {})
            completed_data: dict[str, Any] = {}
            imputed_fields: list[str] = []
            for col in FEATURE_COLUMNS:
                if col in extracted:
                    completed_data[col] = extracted[col]
                else:
                    med_val = medians.get(col, 0.0)
                    completed_data[col] = (
                        int(round(float(med_val)))
                        if FEATURE_SPECS[col].is_integer
                        else round(float(med_val), 3)
                    )
                    imputed_fields.append(f"{col}={completed_data[col]}")

            assess_res = self.assess(
                patient_data=completed_data,
                adherence_level="AVERAGE",
                question=clean_q,
                force_fallback=force_fallback,
            )
            if not assess_res.get("is_valid"):
                total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
                return {
                    "session_id": session_id,
                    "timestamp_utc": timestamp_utc,
                    "status": "validation_error",
                    "intent": intent,
                    "question": clean_q,
                    "answer": "Các chỉ số trích xuất từ câu hỏi nằm ngoài miền sinh học hợp lệ: "
                    + "; ".join(assess_res.get("errors", [])),
                    "extracted_metrics": extracted,
                    "imputed_features": imputed_fields,
                    "evidences": [],
                    "doc_passages": [],
                    "safety_alerts": assess_res.get("errors", []),
                    "trace": assess_res.get("trace", []),
                    "raw_agent_messages": assess_res.get("raw_agent_messages", []),
                    "total_duration_ms": total_ms,
                }

            safety_alerts = [
                f"Chỉ số bóc tách trực tiếp từ câu hỏi: {', '.join(f'{k}={v}' for k, v in extracted.items())}.",
            ]
            if imputed_fields:
                safety_alerts.append(
                    f"Các chỉ số chưa nêu được điền bằng trung vị tập chuẩn Pima: {', '.join(imputed_fields)} (kết quả chỉ mang tính sàng lọc sơ bộ)."
                )
            if assess_res.get("needs_human_review"):
                safety_alerts.extend(assess_res.get("conflict_reasons", []))

            answer = (
                f"Đã trích xuất {len(extracted)} chỉ số lâm sàng từ câu hỏi và chạy đánh giá đa tác tử.\n"
                f"{assess_res['explanation']['headline']}\n"
                + (
                    f"\n{assess_res['explanation']['human_review_alert']}\n"
                    if assess_res["explanation"].get("human_review_alert")
                    else ""
                )
                + f"\n{assess_res['explanation']['disclaimer']}"
            )
            total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
            return {
                "session_id": assess_res["session_id"],
                "timestamp_utc": timestamp_utc,
                "status": "ok",
                "intent": intent,
                "question": clean_q,
                "extracted_metrics": extracted,
                "imputed_features": imputed_fields,
                "answer": answer,
                "storage_mode": assess_res["kg_evidence"]["storage_mode"],
                "evidences": assess_res["kg_evidence"]["evidences"],
                "graph_paths": assess_res["kg_evidence"]["graph_paths"],
                "doc_passages": assess_res["kg_evidence"]["doc_passages"],
                "sources_used": assess_res["kg_evidence"]["sources_used"],
                "safety_alerts": safety_alerts,
                "assessment": assess_res,
                "trace": [
                    {
                        "agent": "AbstentionGuardrail",
                        "status": "ok",
                        "duration_ms": guard_ms,
                        "detail": intent_info["reason"],
                    },
                    *assess_res["trace"],
                ],
                "raw_agent_messages": assess_res["raw_agent_messages"],
                "total_duration_ms": total_ms,
            }

        # Nhánh 3: GENERAL_MEDICAL_QA -> Chỉ gọi KGRAGAgent (Graph + Docs + Bilingual Expansion)
        guard_msg = AgentMessage(
            request_id=session_id,
            agent="AbstentionGuardrail",
            status="ok",
            payload={"intent": intent, "reason": intent_info["reason"]},
            evidence=[],
            version=PROTOCOL_VERSION,
        )
        messages.append(guard_msg)
        trace.append(
            {
                "agent": "AbstentionGuardrail",
                "status": "ok",
                "duration_ms": guard_ms,
                "detail": "Phân loại câu hỏi y khoa tổng quát -> định tuyến tới KGRAGAgent.",
            }
        )

        synth_patient = AgentMessage(
            request_id=session_id,
            agent="AbstentionGuardrail",
            status="ok",
            payload={"cleaned_data": {}},
            evidence=[],
            version=PROTOCOL_VERSION,
        )
        synth_rule = AgentMessage(
            request_id=session_id,
            agent="AbstentionGuardrail",
            status="ok",
            payload={"kb_ids": [], "triggered_rules": []},
            evidence=[],
            version=PROTOCOL_VERSION,
        )
        kg_msg, kg_ms = self._timed_call(
            self.kg_agent.run,
            synth_rule,
            synth_patient,
            question=clean_q,
            top_k=6,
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
                    f"Nodes={len(kg_res['evidences'])}, Docs={len(kg_res['doc_passages'])}"
                ),
            }
        )

        ev_lines = [
            f"- {e['name']} ({e['label']}): {e['description']} [{e['source_id']}]"
            for e in kg_res["evidences"][:4]
        ]
        doc_lines = [
            f"- Trích đoạn {d['filename']} ({d['title']}): {d['snippet'][:280]}... [{d['source_id']}]"
            for d in kg_res["doc_passages"][:2]
        ]
        answer_parts = [
            f"Giải đáp y khoa tham khảo cho câu hỏi: \"{clean_q}\"",
            "",
            "Tri thức liên quan từ Đồ thị Tri thức (Knowledge Graph):",
            *(ev_lines or ["- Không tìm thấy thực thể trực tiếp; xem thêm tài liệu chuẩn bên dưới [S1][S2]."]),
            "",
            "Trích đoạn từ tài liệu hướng dẫn [S1]–[S3]:",
            *(doc_lines or ["- Tham khảo Hướng dẫn Bộ Y tế Việt Nam [S1] và ADA Standards of Care [S2]."]),
            "",
            "Lưu ý an toàn: Nội dung trên chỉ mang tính cung cấp kiến thức chuẩn y khoa [S1]–[S3], không thay thế khám bệnh hay kê đơn của bác sĩ.",
        ]
        total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
        return {
            "session_id": session_id,
            "timestamp_utc": timestamp_utc,
            "status": "ok",
            "intent": intent,
            "question": clean_q,
            "answer": "\n".join(answer_parts),
            "storage_mode": kg_res["storage_mode"],
            "evidences": kg_res["evidences"],
            "graph_paths": kg_res["graph_paths"],
            "doc_passages": kg_res["doc_passages"],
            "sources_used": kg_res["sources_used"],
            "safety_alerts": [
                "Chế độ hỏi đáp y khoa tổng quát (RAG-only): Không chạy mô hình dự đoán cá thể, bám nguồn [S1]–[S3]."
            ],
            "trace": trace,
            "raw_agent_messages": [m.to_dict() for m in messages],
            "total_duration_ms": total_ms,
        }

    def assess_batch(
        self,
        rows: list[dict[str, Any]],
        max_rows: int = 50,
        force_fallback: bool = True,
    ) -> dict[str, Any]:
        """Sàng lọc hàng loạt theo lô CSV (tối đa 50 ca) & xếp hạng ưu tiên khám (Clinical Triage Queue)."""
        t0 = time.perf_counter()
        cap = max(1, min(50, int(max_rows)))
        original_count = len(rows)
        truncated = original_count > cap
        work_rows = rows[:cap]

        valid_entries: list[dict[str, Any]] = []
        invalid_entries: list[dict[str, Any]] = []
        probs_valid: list[float] = []

        tier_rank = {"LOW": 1, "MODERATE": 2, "HIGH": 3}

        for idx, raw_row in enumerate(work_rows, start=1):
            row_dict = raw_row if isinstance(raw_row, dict) else {}
            pid = str(
                row_dict.get("patient_id")
                or row_dict.get("PatientID")
                or row_dict.get("id")
                or f"ROW_{idx:03d}"
            ).strip()
            adherence = str(row_dict.get("adherence_level", "AVERAGE") or "AVERAGE").strip().upper()
            patient_input = {
                col: row_dict.get(col)
                for col in FEATURE_COLUMNS
                if col in row_dict
            }

            req_id = f"batch-{idx:03d}-{uuid.uuid4().hex[:8]}"
            patient_msg = self.patient_agent.run(patient_input, request_id=req_id)
            if not patient_msg.payload["is_valid"]:
                invalid_entries.append(
                    {
                        "triage_rank": None,
                        "patient_id": pid,
                        "status": "INVALID",
                        "errors": patient_msg.payload["errors"],
                        "calibrated_probability": None,
                        "calibrated_probability_percent": None,
                        "risk_tier": None,
                        "rule_risk_tier": None,
                        "needs_human_review": False,
                        "borderline_uncertainty": False,
                        "top_risk_factor": None,
                        "minimal_counterfactual_summary": None,
                        "recommended_action": None,
                        "conflict_reasons": [],
                    }
                )
                continue

            cleaned = patient_msg.payload["cleaned_data"]
            dl_msg = self.dl_agent.run(patient_msg)
            dl_res = dl_msg.payload
            rule_msg = self.rule_agent.run(patient_msg, dl_msg)
            rule_res = rule_msg.payload

            sim_tier = (
                rule_res["rule_risk_tier"]
                if tier_rank[rule_res["rule_risk_tier"]] >= tier_rank[dl_res["risk_tier"]]
                else dl_res["risk_tier"]
            )
            burden = infer_clinical_burden(cleaned)
            rl_res = self.rl_agent.recommend(
                risk_tier=sim_tier,
                adherence_level=adherence,
                clinical_burden=burden,
            )

            contribs = dl_res.get("feature_contributions") or []
            top_pos = next(
                (c for c in contribs if float(c.get("marginal_effect_percent", 0)) > 0),
                contribs[0] if contribs else None,
            )
            top_factor_str = (
                f"{top_pos['feature']}={top_pos['patient_value']:g} ({top_pos['marginal_effect_percent']:+.1f}%)"
                if top_pos
                else "N/A"
            )
            cf = dl_res.get("counterfactual") or {}
            prob_val = float(dl_res["probability"])
            probs_valid.append(prob_val)

            valid_entries.append(
                {
                    "triage_rank": 0,
                    "patient_id": pid,
                    "status": "VALID",
                    "errors": [],
                    "calibrated_probability": prob_val,
                    "calibrated_probability_percent": float(dl_res["probability_percent"]),
                    "risk_tier": dl_res["risk_tier"],
                    "rule_risk_tier": rule_res["rule_risk_tier"],
                    "needs_human_review": bool(rule_res["needs_human_review"]),
                    "borderline_uncertainty": bool(rule_res["borderline_uncertainty"]),
                    "top_risk_factor": top_factor_str,
                    "minimal_counterfactual_summary": cf.get("summary_vi") or cf.get("message") or "",
                    "recommended_action": rl_res["recommended_action"],
                    "conflict_reasons": list(rule_res.get("conflict_reasons", [])),
                    "glucose": cleaned["Glucose"],
                    "bmi": cleaned["BMI"],
                    "age": cleaned["Age"],
                }
            )

        # Clinical Triage Queue: ưu tiên (needs_human_review == True) -> risk_tier (HIGH > MODERATE > LOW) -> prob giảm dần
        valid_entries.sort(
            key=lambda item: (
                1 if item["needs_human_review"] else 0,
                tier_rank.get(item["risk_tier"] or "LOW", 0),
                float(item["calibrated_probability"] or 0.0),
            ),
            reverse=True,
        )
        for rank, entry in enumerate(valid_entries, start=1):
            entry["triage_rank"] = rank

        all_results = [*valid_entries, *invalid_entries]
        high_cnt = sum(1 for e in valid_entries if e["risk_tier"] == "HIGH")
        mod_cnt = sum(1 for e in valid_entries if e["risk_tier"] == "MODERATE")
        low_cnt = sum(1 for e in valid_entries if e["risk_tier"] == "LOW")
        hr_cnt = sum(1 for e in valid_entries if e["needs_human_review"])
        avg_prob = round(sum(probs_valid) / len(probs_valid), 6) if probs_valid else 0.0
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "status": "ok",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "force_fallback": force_fallback,
            "summary": {
                "total_rows": len(work_rows),
                "original_row_count": original_count,
                "truncated": truncated,
                "max_rows": cap,
                "valid_rows": len(valid_entries),
                "invalid_rows": len(invalid_entries),
                "high_risk_count": high_cnt,
                "moderate_risk_count": mod_cnt,
                "low_risk_count": low_cnt,
                "needs_human_review_count": hr_cnt,
                "avg_probability": avg_prob,
                "avg_probability_percent": round(avg_prob * 100.0, 2),
                "total_duration_ms": total_ms,
            },
            "results": all_results,
        }
