"""Thực nghiệm Ablation Study, Calibration Curve & Threshold Curve cho Diabetes MAS v2/v3."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from agents import KGRAGAgent, RuleBasedAgent, _risk_tier_from_prob
from features import FEATURE_COLUMNS, load_and_split_dataset
from schemas import AgentMessage
from train_model import build_mlp_calibrated_pipeline

BILINGUAL_TEST_QUERIES: list[str] = [
    "biến chứng thận và võng mạc ở người đái tháo đường",
    "béo phì kháng insulin và hội chứng chuyển hóa",
    "tăng huyết áp tâm trương và nguy cơ tim mạch",
    "đái tháo đường thai kỳ và tiền sử mang thai nhiều lần",
    "chế độ dinh dưỡng và vận động thể lực phòng ngừa",
    "tiền đái tháo đường và mục tiêu giảm cân",
    "bệnh thần kinh ngoại biên và biến chứng bàn chân",
    "xét nghiệm đường huyết lúc đói và ngưỡng chẩn đoán",
    "tiền sử gia đình di truyền và tầm soát theo tuổi",
    "hạ đường huyết và giảm muối kiểm soát huyết áp",
]

EVERYDAY_SYMPTOM_QUERIES: list[str] = [
    "khát nước đi tiểu nhiều và sụt cân nhanh có phải tiểu đường không",
    "tê bì chân tay cảm giác kiến bò bàn chân lâu lành vết thương",
    "mắt hay nhìn mờ và mờ mắt khi đường huyết tăng cao",
    "ăn kiêng tinh bột giảm đường và tập thể dục phòng tiểu đường",
    "bị mỡ máu cao dễ đột quỵ và bệnh tim mạch không",
    "hay chóng mặt run tay mệt mỏi có phải hạ đường huyết không",
    "béo bụng ít vận động dễ kháng insulin như thế nào",
    "hay ăn mặn huyết áp cao có hại cho thận không",
    "đi tiểu đêm nhiều và suy thận ở người đường huyết cao",
    "mang thai nhiều lần có dễ bị tiểu đường thai kỳ không",
]


def _build_raw_mlp_pipeline(random_state: int = config.RANDOM_STATE) -> Pipeline:
    """Pipeline MLP gốc không qua hiệu chuẩn Isotonic (Config A)."""
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.15,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", mlp),
        ]
    )


def _compute_binary_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 6),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 6),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _run_ablation_1_calibration_and_threshold(
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
    optimal_threshold: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, Pipeline]:
    """Ablation 1: So sánh MLP Raw (0.50) vs Calibrated (0.50) vs Calibrated (0.33)."""
    raw_pipeline = _build_raw_mlp_pipeline(random_state=config.RANDOM_STATE)
    raw_pipeline.fit(X_train, y_train)
    raw_probs = raw_pipeline.predict_proba(X_test)[:, 1]

    model_path = config.resolve_path(config.MODEL_PATH)
    if model_path.exists():
        cal_pipeline = joblib.load(model_path)
    else:
        cal_pipeline = build_mlp_calibrated_pipeline(random_state=config.RANDOM_STATE)
        cal_pipeline.fit(X_train, y_train)
    cal_probs = cal_pipeline.predict_proba(X_test)[:, 1]

    y_arr = np.asarray(y_test, dtype=int)
    cfg_a = {
        "config": "A. MLP Raw (Uncalibrated, t=0.50)",
        **_compute_binary_metrics(y_arr, raw_probs, 0.50),
    }
    cfg_b = {
        "config": "B. MLP Calibrated (Isotonic, t=0.50)",
        **_compute_binary_metrics(y_arr, cal_probs, 0.50),
    }
    cfg_c = {
        "config": f"C. MLP Calibrated (Isotonic, t={optimal_threshold:.2f})",
        **_compute_binary_metrics(y_arr, cal_probs, optimal_threshold),
    }

    fn_reduction_vs_raw = cfg_a["fn"] - cfg_c["fn"]
    fn_reduction_vs_cal_05 = cfg_b["fn"] - cfg_c["fn"]

    result = {
        "n_test": int(len(y_arr)),
        "positive_count": int(y_arr.sum()),
        "negative_count": int((1 - y_arr).sum()),
        "configs": [cfg_a, cfg_b, cfg_c],
        "fn_reduction_vs_raw_0_50": int(fn_reduction_vs_raw),
        "fn_reduction_vs_cal_0_50": int(fn_reduction_vs_cal_05),
        "brier_improvement_after_calibration": round(
            cfg_a["brier_score"] - cfg_b["brier_score"], 6
        ),
    }
    return result, raw_probs, cal_probs, cal_pipeline


def _run_ablation_2_dl_rule_conflict_control(
    X_test: Any,
    y_test: Any,
    cal_probs: np.ndarray,
    cal_pipeline: Pipeline,
    optimal_threshold: float,
) -> dict[str, Any]:
    """Ablation 2: Tác động của cơ chế kiểm soát mâu thuẫn DL + RuleBasedAgent trên tập Test."""
    rule_agent = RuleBasedAgent()
    imputer: SimpleImputer = cal_pipeline.named_steps["imputer"]
    medians = {
        col: float(val) for col, val in zip(FEATURE_COLUMNS, imputer.statistics_)
    }

    y_arr = np.asarray(y_test, dtype=int)
    total_pos = int(y_arr.sum())

    dl_tp_opt = 0
    dl_fn_opt = 0
    dl_tp_05 = 0
    dl_fn_05 = 0

    flagged_total = 0
    flagged_dl_neg_opt = 0
    flagged_dl_neg_glucose_140 = 0
    fn_caught_at_opt = 0
    fn_caught_at_05 = 0
    flagged_cases_detail: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(X_test.iterrows()):
        cleaned = {
            col: (
                int(round(medians[col] if np.isnan(row[col]) else float(row[col])))
                if col in ("Pregnancies", "Age")
                else float(medians[col] if np.isnan(row[col]) else float(row[col]))
            )
            for col in FEATURE_COLUMNS
        }
        prob = float(cal_probs[idx])
        y_true = int(y_arr[idx])

        p_msg = AgentMessage(
            request_id=f"ablation2-{idx}",
            agent="PatientDataAgent",
            status="ok",
            payload={"cleaned_data": cleaned},
        )
        d_msg = AgentMessage(
            request_id=f"ablation2-{idx}",
            agent="PredictionDLAgent",
            status="ok",
            payload={
                "probability": prob,
                "probability_percent": round(prob * 100.0, 2),
                "risk_tier": _risk_tier_from_prob(prob),
                "optimal_threshold": optimal_threshold,
            },
        )
        r_msg = rule_agent.run(p_msg, d_msg)
        r_res = r_msg.payload
        flagged = bool(r_res["needs_human_review"])

        pred_opt = int(prob >= optimal_threshold)
        pred_05 = int(prob >= 0.50)

        if y_true == 1:
            if pred_opt == 1:
                dl_tp_opt += 1
            else:
                dl_fn_opt += 1
            if pred_05 == 1:
                dl_tp_05 += 1
            else:
                dl_fn_05 += 1

        if flagged:
            flagged_total += 1
            if pred_opt == 0:
                flagged_dl_neg_opt += 1
                if cleaned["Glucose"] >= 140:
                    flagged_dl_neg_glucose_140 += 1
                if y_true == 1:
                    fn_caught_at_opt += 1
            if pred_05 == 0 and y_true == 1:
                fn_caught_at_05 += 1

            flagged_cases_detail.append(
                {
                    "test_index": int(idx),
                    "y_true": y_true,
                    "glucose": cleaned["Glucose"],
                    "bmi": cleaned["BMI"],
                    "dl_prob": round(prob, 4),
                    "dl_tier": _risk_tier_from_prob(prob),
                    "rule_tier": r_res["rule_risk_tier"],
                    "reasons": r_res["conflict_reasons"],
                }
            )

    dl_recall_opt = dl_tp_opt / max(total_pos, 1)
    effective_tp_opt = dl_tp_opt + fn_caught_at_opt
    effective_fn_opt = dl_fn_opt - fn_caught_at_opt
    effective_recall_opt = effective_tp_opt / max(total_pos, 1)

    dl_recall_05 = dl_tp_05 / max(total_pos, 1)
    effective_tp_05 = dl_tp_05 + fn_caught_at_05
    effective_recall_05 = effective_tp_05 / max(total_pos, 1)

    return {
        "n_test": int(len(y_arr)),
        "total_positives": total_pos,
        "optimal_threshold": round(optimal_threshold, 2),
        "dl_only_at_optimal": {
            "tp": dl_tp_opt,
            "fn": dl_fn_opt,
            "recall": round(dl_recall_opt, 6),
        },
        "dl_plus_rule_at_optimal": {
            "flagged_human_review_total": flagged_total,
            "flagged_when_dl_negative": flagged_dl_neg_opt,
            "flagged_dl_negative_glucose_ge_140": flagged_dl_neg_glucose_140,
            "fn_caught_by_human_review": fn_caught_at_opt,
            "effective_tp": effective_tp_opt,
            "effective_fn": effective_fn_opt,
            "effective_recall": round(effective_recall_opt, 6),
            "recall_gain": round(effective_recall_opt - dl_recall_opt, 6),
        },
        "dl_vs_dl_plus_rule_at_0_50": {
            "dl_only_recall": round(dl_recall_05, 6),
            "fn_caught_by_human_review": fn_caught_at_05,
            "effective_recall": round(effective_recall_05, 6),
            "recall_gain": round(effective_recall_05 - dl_recall_05, 6),
        },
        "flagged_cases_sample": flagged_cases_detail[:10],
    }


def _run_ablation_3_bilingual_expansion() -> dict[str, Any]:
    """Ablation 3: Tác động của mở rộng từ đồng nghĩa song ngữ Việt–Anh trong KGRAGAgent."""
    kg_agent = KGRAGAgent()
    empty_rule = AgentMessage(
        request_id="ablation3",
        agent="RuleBasedAgent",
        status="ok",
        payload={"triggered_rules": [], "kb_ids": []},
    )
    stub_patient = AgentMessage(
        request_id="ablation3",
        agent="PatientDataAgent",
        status="ok",
        payload={"cleaned_data": {"Glucose": 130, "BMI": 28.0, "BloodPressure": 85}},
    )

    english_files = {"S2_ada_care.txt", "S3_who_guidelines.txt"}

    def eval_mode(enable_bilingual: bool) -> dict[str, Any]:
        all_doc_cosines: list[float] = []
        eng_doc_cosines: list[float] = []
        node_cosines: list[float] = []
        eng_hits_total = 0
        queries_with_eng_hit = 0
        per_query: list[dict[str, Any]] = []

        for idx, q in enumerate(BILINGUAL_TEST_QUERIES):
            msg = kg_agent.run(
                empty_rule,
                stub_patient,
                question=q,
                top_k=5,
                force_fallback=True,
                use_bilingual_expansion=enable_bilingual,
            )
            payload = msg.payload
            docs = payload["doc_passages"]
            evs = payload["evidences"]

            doc_scores = [float(d["cosine_score"]) for d in docs]
            eng_scores = [
                float(d["cosine_score"])
                for d in docs
                if d["filename"] in english_files and float(d["cosine_score"]) > 0.0
            ]
            # Chấm điểm trung bình các tài liệu tiếng Anh (kể cả khi score = 0)
            all_eng_in_top3 = [
                float(d["cosine_score"])
                for d in docs
                if d["filename"] in english_files
            ]
            node_scores = [float(e["tfidf_cosine"]) for e in evs[:5]]

            all_doc_cosines.append(statistics.mean(doc_scores) if doc_scores else 0.0)
            eng_doc_cosines.append(
                statistics.mean(all_eng_in_top3) if all_eng_in_top3 else 0.0
            )
            node_cosines.append(statistics.mean(node_scores) if node_scores else 0.0)
            eng_hits_total += len(eng_scores)
            if len(eng_scores) > 0:
                queries_with_eng_hit += 1

            per_query.append(
                {
                    "query_id": idx + 1,
                    "query": q,
                    "top3_doc_mean_cosine": round(
                        statistics.mean(doc_scores) if doc_scores else 0.0, 4
                    ),
                    "english_doc_hits": len(eng_scores),
                    "english_doc_max_cosine": round(
                        max(all_eng_in_top3) if all_eng_in_top3 else 0.0, 4
                    ),
                    "top_files": [
                        f"{d['filename']} ({d['cosine_score']:.3f})" for d in docs
                    ],
                }
            )

        return {
            "bilingual_expansion_enabled": enable_bilingual,
            "n_queries": len(BILINGUAL_TEST_QUERIES),
            "avg_top3_doc_cosine": round(statistics.mean(all_doc_cosines), 4),
            "avg_english_doc_cosine": round(statistics.mean(eng_doc_cosines), 4),
            "avg_top5_kg_node_cosine": round(statistics.mean(node_cosines), 4),
            "english_doc_hits_total": eng_hits_total,
            "queries_with_english_doc_hit": queries_with_eng_hit,
            "per_query": per_query,
        }

    off_res = eval_mode(enable_bilingual=False)
    on_res = eval_mode(enable_bilingual=True)
    kg_agent.kg_client.close()

    return {
        "n_queries": len(BILINGUAL_TEST_QUERIES),
        "bilingual_off": off_res,
        "bilingual_on": on_res,
        "delta": {
            "avg_top3_doc_cosine_gain": round(
                on_res["avg_top3_doc_cosine"] - off_res["avg_top3_doc_cosine"], 4
            ),
            "avg_english_doc_cosine_gain": round(
                on_res["avg_english_doc_cosine"] - off_res["avg_english_doc_cosine"], 4
            ),
            "english_doc_hits_gain": on_res["english_doc_hits_total"]
            - off_res["english_doc_hits_total"],
            "queries_with_english_hit_gain": on_res["queries_with_english_doc_hit"]
            - off_res["queries_with_english_doc_hit"],
        },
    }


def _run_ablation_4_bm25_rrf_on_everyday_symptoms() -> dict[str, Any]:
    """Ablation 4: So sánh TF-IDF thuần vs Hybrid BM25 + RRF trên 10 câu hỏi triệu chứng đời thường tiếng Việt."""
    kg_agent = KGRAGAgent()
    empty_rule = AgentMessage(
        request_id="ablation4",
        agent="RuleBasedAgent",
        status="ok",
        payload={"triggered_rules": [], "kb_ids": []},
    )
    stub_patient = AgentMessage(
        request_id="ablation4",
        agent="PatientDataAgent",
        status="ok",
        payload={"cleaned_data": {"Glucose": 135, "BMI": 29.0, "BloodPressure": 86}},
    )
    english_files = {"S2_ada_care.txt", "S3_who_guidelines.txt"}

    def eval_retriever(use_bm25_rrf: bool, use_bilingual: bool) -> dict[str, Any]:
        tfidf_means: list[float] = []
        bm25_means: list[float] = []
        rrf_means: list[float] = []
        eng_hits_total = 0
        queries_with_eng_hit = 0
        per_query: list[dict[str, Any]] = []

        for idx, q in enumerate(EVERYDAY_SYMPTOM_QUERIES):
            msg = kg_agent.run(
                empty_rule,
                stub_patient,
                question=q,
                top_k=5,
                force_fallback=True,
                use_bilingual_expansion=use_bilingual,
                use_bm25_rrf=use_bm25_rrf,
            )
            docs = msg.payload["doc_passages"]
            t_scores = [float(d.get("tfidf_score", d.get("cosine_score", 0.0))) for d in docs]
            b_scores = [float(d.get("bm25_score", 0.0)) for d in docs]
            r_scores = [float(d.get("rrf_score", 0.0)) for d in docs]
            eng_hits = [
                d for d in docs
                if d["filename"] in english_files
                and (float(d.get("bm25_score", 0.0)) > 0.0 or float(d.get("tfidf_score", 0.0)) > 0.0)
            ]

            tfidf_means.append(statistics.mean(t_scores) if t_scores else 0.0)
            bm25_means.append(statistics.mean(b_scores) if b_scores else 0.0)
            rrf_means.append(statistics.mean(r_scores) if r_scores else 0.0)
            eng_hits_total += len(eng_hits)
            if eng_hits:
                queries_with_eng_hit += 1

            per_query.append(
                {
                    "query_id": idx + 1,
                    "query": q,
                    "retrieval_method": docs[0]["retrieval_method"] if docs else "none",
                    "english_doc_hits": len(eng_hits),
                    "top1_file": docs[0]["filename"] if docs else "",
                    "top1_bm25": docs[0]["bm25_score"] if docs else 0.0,
                    "top1_rrf": docs[0]["rrf_score"] if docs else 0.0,
                }
            )

        return {
            "mode": "hybrid_bm25_tfidf_rrf" if use_bm25_rrf else "tfidf_only",
            "bilingual_synonyms_enabled": use_bilingual,
            "n_queries": len(EVERYDAY_SYMPTOM_QUERIES),
            "avg_tfidf_score": round(statistics.mean(tfidf_means), 4),
            "avg_bm25_score": round(statistics.mean(bm25_means), 4),
            "avg_rrf_score": round(statistics.mean(rrf_means), 6),
            "english_doc_hits_total": eng_hits_total,
            "queries_with_english_doc_hit": queries_with_eng_hit,
            "per_query": per_query,
        }

    # So sánh TF-IDF thuần (không đồng nghĩa triệu chứng + không BM25/RRF) vs Hybrid BM25+RRF (có kb/synonyms_vi_en.json)
    tfidf_only_res = eval_retriever(use_bm25_rrf=False, use_bilingual=False)
    hybrid_res = eval_retriever(use_bm25_rrf=True, use_bilingual=True)
    kg_agent.kg_client.close()

    return {
        "n_queries": len(EVERYDAY_SYMPTOM_QUERIES),
        "tfidf_only": tfidf_only_res,
        "hybrid_bm25_rrf": hybrid_res,
        "delta": {
            "english_doc_hits_gain": hybrid_res["english_doc_hits_total"]
            - tfidf_only_res["english_doc_hits_total"],
            "queries_with_english_hit_gain": hybrid_res["queries_with_english_doc_hit"]
            - tfidf_only_res["queries_with_english_doc_hit"],
            "avg_bm25_gain": round(
                hybrid_res["avg_bm25_score"] - tfidf_only_res["avg_bm25_score"], 4
            ),
            "avg_tfidf_gain": round(
                hybrid_res["avg_tfidf_score"] - tfidf_only_res["avg_tfidf_score"], 4
            ),
        },
    }


def _compute_curves(
    y_test: Any,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    optimal_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tính dữ liệu Calibration Curve (Reliability) và Precision-Recall-F1 theo ngưỡng."""
    y_arr = np.asarray(y_test, dtype=int)

    frac_raw, mean_raw = calibration_curve(
        y_arr, raw_probs, n_bins=8, strategy="uniform"
    )
    frac_cal, mean_cal = calibration_curve(
        y_arr, cal_probs, n_bins=8, strategy="uniform"
    )

    cal_curve_data = {
        "n_bins": 8,
        "strategy": "uniform",
        "uncalibrated": {
            "mean_predicted_value": [round(float(x), 4) for x in mean_raw],
            "fraction_of_positives": [round(float(x), 4) for x in frac_raw],
            "brier_score": round(float(brier_score_loss(y_arr, raw_probs)), 6),
        },
        "calibrated": {
            "mean_predicted_value": [round(float(x), 4) for x in mean_cal],
            "fraction_of_positives": [round(float(x), 4) for x in frac_cal],
            "brier_score": round(float(brier_score_loss(y_arr, cal_probs)), 6),
        },
    }

    threshold_curve: list[dict[str, Any]] = []
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        m = _compute_binary_metrics(y_arr, cal_probs, float(t))
        threshold_curve.append(
            {
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1_score"],
                "fn": m["fn"],
                "fp": m["fp"],
            }
        )

    return cal_curve_data, threshold_curve


def _export_figures_if_matplotlib_available(
    cal_curve_data: dict[str, Any],
    threshold_curve: list[dict[str, Any]],
    optimal_threshold: float,
) -> list[str]:
    """Xuất 2 biểu đồ 300 DPI vào docs/figures/ nếu matplotlib có sẵn trong môi trường."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    fig_dir = config.BASE_DIR / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    # Biểu đồ 1: Calibration Reliability Diagram
    cal_path = fig_dir / "calibration_reliability.png"
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Hiệu chuẩn lý tưởng (y = x)")
    raw_d = cal_curve_data["uncalibrated"]
    cal_d = cal_curve_data["calibrated"]
    ax.plot(
        raw_d["mean_predicted_value"],
        raw_d["fraction_of_positives"],
        "s-",
        color="#dc2626",
        linewidth=2.0,
        markersize=6,
        label=f"MLP Raw (Brier = {raw_d['brier_score']:.4f})",
    )
    ax.plot(
        cal_d["mean_predicted_value"],
        cal_d["fraction_of_positives"],
        "o-",
        color="#1d4ed8",
        linewidth=2.2,
        markersize=6.5,
        label=f"MLP Calibrated - Isotonic (Brier = {cal_d['brier_score']:.4f})",
    )
    ax.set_title("Reliability Diagram: Trước và Sau Hiệu chuẩn Isotonic (Test n=154)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Xác suất dự đoán trung bình (Mean Predicted Probability)")
    ax.set_ylabel("Tỷ lệ dương tính thực tế (Fraction of Positives)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(cal_path, dpi=300)
    plt.close(fig)
    exported.append(str(cal_path))

    # Biểu đồ 2: Precision - Recall - F1 theo Ngưỡng Quyết định
    pr_path = fig_dir / "precision_recall_threshold.png"
    thresholds = [pt["threshold"] for pt in threshold_curve]
    precisions = [pt["precision"] for pt in threshold_curve]
    recalls = [pt["recall"] for pt in threshold_curve]
    f1s = [pt["f1"] for pt in threshold_curve]

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    ax.plot(thresholds, recalls, "o-", color="#dc2626", linewidth=2.2, label="Recall (Độ nhạy)")
    ax.plot(thresholds, f1s, "s-", color="#1d4ed8", linewidth=2.2, label="F1-score")
    ax.plot(thresholds, precisions, "^-", color="#059669", linewidth=2.0, label="Precision")
    ax.axvline(
        x=optimal_threshold,
        color="#7c3aed",
        linestyle="--",
        linewidth=1.8,
        label=f"Ngưỡng tối ưu CV (τ = {optimal_threshold:.2f})",
    )
    ax.axvline(
        x=0.50,
        color="#64748b",
        linestyle=":",
        linewidth=1.3,
        label="Ngưỡng mặc định (τ = 0.50)",
    )
    ax.set_title("Biến thiên Precision – Recall – F1 theo Ngưỡng Quyết định τ ∈ [0.10, 0.90]", fontsize=11.2, fontweight="bold")
    ax.set_xlabel("Ngưỡng quyết định (Decision Threshold τ)")
    ax.set_ylabel("Giá trị chỉ số (Score)")
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(pr_path, dpi=300)
    plt.close(fig)
    exported.append(str(pr_path))

    return exported


def run_ablation_study(
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ 3 thực nghiệm Ablation Study, xuất JSON và biểu đồ 300 DPI."""
    X_train, X_test, y_train, y_test, _ = load_and_split_dataset(
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )

    meta_path = config.resolve_path(config.MODEL_META_PATH)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        optimal_threshold = float(meta.get("optimal_threshold", 0.33))
    else:
        optimal_threshold = 0.33

    ablation_1, raw_probs, cal_probs, cal_pipeline = (
        _run_ablation_1_calibration_and_threshold(
            X_train, X_test, y_train, y_test, optimal_threshold
        )
    )
    ablation_2 = _run_ablation_2_dl_rule_conflict_control(
        X_test, y_test, cal_probs, cal_pipeline, optimal_threshold
    )
    ablation_3 = _run_ablation_3_bilingual_expansion()
    ablation_4 = _run_ablation_4_bm25_rrf_on_everyday_symptoms()
    cal_curve_data, threshold_curve = _compute_curves(
        y_test, raw_probs, cal_probs, optimal_threshold
    )
    exported_figures = _export_figures_if_matplotlib_available(
        cal_curve_data, threshold_curve, optimal_threshold
    )

    report: dict[str, Any] = {
        "dataset": str(config.resolve_path(config.DATA_PATH)),
        "split": {
            "test_size": config.TEST_SIZE,
            "random_state": config.RANDOM_STATE,
            "stratified": True,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        },
        "optimal_threshold": round(optimal_threshold, 2),
        "ablation_1_calibration_threshold": ablation_1,
        "ablation_2_dl_rule_conflict": ablation_2,
        "ablation_3_bilingual_rag": ablation_3,
        "ablation_4_bm25_rrf": ablation_4,
        "calibration_curve": cal_curve_data,
        "threshold_curve": threshold_curve,
        "exported_figures": exported_figures,
    }

    target_path = config.resolve_path(output_path or config.ABLATION_RESULTS_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    report = run_ablation_study()
    print("=== ABLATION STUDY — DIABETES MAS V3 ===")
    print("\n[Ablation 1] Hiệu chuẩn Isotonic & Tối ưu Ngưỡng (Test n=154):")
    header = (
        f"{'Configuration':<40} | {'AUC':>6} | {'F1':>6} | {'Rec':>6} | "
        f"{'Prec':>6} | {'Brier':>6} | {'FN':>3} | {'FP':>3}"
    )
    print(header)
    print("-" * len(header))
    for row in report["ablation_1_calibration_threshold"]["configs"]:
        print(
            f"{row['config']:<40} | {row['roc_auc']:>6.4f} | {row['f1_score']:>6.4f} | "
            f"{row['recall']:>6.4f} | {row['precision']:>6.4f} | "
            f"{row['brier_score']:>6.4f} | {row['fn']:>3d} | {row['fp']:>3d}"
        )

    ab2 = report["ablation_2_dl_rule_conflict"]
    print("\n[Ablation 2] Kiểm soát Mâu thuẫn DL + RuleBasedAgent (Test n=154):")
    print(
        f"  - Tại ngưỡng tối ưu ({ab2['optimal_threshold']:.2f}): "
        f"DL Recall={ab2['dl_only_at_optimal']['recall']:.4f} (FN={ab2['dl_only_at_optimal']['fn']}) -> "
        f"Gắn cờ Review={ab2['dl_plus_rule_at_optimal']['flagged_human_review_total']} ca "
        f"(Glucose>=140 & DL âm: {ab2['dl_plus_rule_at_optimal']['flagged_dl_negative_glucose_ge_140']} ca, "
        f"Bắt lại FN={ab2['dl_plus_rule_at_optimal']['fn_caught_by_human_review']}) -> "
        f"Effective Recall={ab2['dl_plus_rule_at_optimal']['effective_recall']:.4f}"
    )
    print(
        f"  - Tại ngưỡng mặc định (0.50): "
        f"DL Recall={ab2['dl_vs_dl_plus_rule_at_0_50']['dl_only_recall']:.4f} -> "
        f"Bắt lại FN={ab2['dl_vs_dl_plus_rule_at_0_50']['fn_caught_by_human_review']} -> "
        f"Effective Recall={ab2['dl_vs_dl_plus_rule_at_0_50']['effective_recall']:.4f}"
    )

    ab3 = report["ablation_3_bilingual_rag"]
    print("\n[Ablation 3] Mở rộng Thuật ngữ Song ngữ Việt-Anh (10 truy vấn lâm sàng):")
    print(
        f"  - Tắt song ngữ : Avg Top3 Doc Cosine={ab3['bilingual_off']['avg_top3_doc_cosine']:.4f} | "
        f"Avg EN Doc Cosine={ab3['bilingual_off']['avg_english_doc_cosine']:.4f} | "
        f"EN Doc Hits={ab3['bilingual_off']['english_doc_hits_total']}/30 "
        f"({ab3['bilingual_off']['queries_with_english_doc_hit']}/10 câu)"
    )
    print(
        f"  - Bật song ngữ : Avg Top3 Doc Cosine={ab3['bilingual_on']['avg_top3_doc_cosine']:.4f} | "
        f"Avg EN Doc Cosine={ab3['bilingual_on']['avg_english_doc_cosine']:.4f} | "
        f"EN Doc Hits={ab3['bilingual_on']['english_doc_hits_total']}/30 "
        f"({ab3['bilingual_on']['queries_with_english_doc_hit']}/10 câu)"
    )

    ab4 = report["ablation_4_bm25_rrf"]
    print("\n[Ablation 4] TF-IDF thuần vs Hybrid BM25 + RRF (10 câu hỏi triệu chứng đời thường):")
    print(
        f"  - TF-IDF thuần    : Avg TF-IDF={ab4['tfidf_only']['avg_tfidf_score']:.4f} | "
        f"Avg BM25={ab4['tfidf_only']['avg_bm25_score']:.4f} | "
        f"EN Doc Hits={ab4['tfidf_only']['english_doc_hits_total']}/30 "
        f"({ab4['tfidf_only']['queries_with_english_doc_hit']}/10 câu)"
    )
    print(
        f"  - Hybrid BM25+RRF : Avg TF-IDF={ab4['hybrid_bm25_rrf']['avg_tfidf_score']:.4f} | "
        f"Avg BM25={ab4['hybrid_bm25_rrf']['avg_bm25_score']:.4f} | "
        f"Avg RRF={ab4['hybrid_bm25_rrf']['avg_rrf_score']:.6f} | "
        f"EN Doc Hits={ab4['hybrid_bm25_rrf']['english_doc_hits_total']}/30 "
        f"({ab4['hybrid_bm25_rrf']['queries_with_english_doc_hit']}/10 câu)"
    )
    print(f"\nĐã lưu JSON tại: {config.resolve_path(config.ABLATION_RESULTS_PATH)}")
    if report["exported_figures"]:
        print("Đã xuất biểu đồ 300 DPI:")
        for fp in report["exported_figures"]:
            print(f"  - {fp}")


if __name__ == "__main__":
    main()
