"""Đánh giá benchmark 50 bệnh án trên cả Neo4j AuraDB Live và Local Graph Fallback."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

import config
from agents import CoordinatorAgent
from features import (
    FEATURE_COLUMNS,
    extract_features_and_target,
    load_raw_dataset,
    sanitize_biological_outliers,
)


def sample_50_valid_patients(
    csv_path: str | Path | None = None,
    n_samples: int = 50,
    random_state: int = config.RANDOM_STATE,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Chọn 50 mẫu bệnh án hợp lệ phân tầng từ dữ liệu thật data/diabetes_dataset.csv."""
    raw_df = load_raw_dataset(csv_path)
    X_raw, y_all = extract_features_and_target(raw_df)
    X_clean, _ = sanitize_biological_outliers(X_raw)

    valid_mask = X_clean.notna().all(axis=1)
    X_valid = X_clean.loc[valid_mask].copy()
    y_valid = y_all.loc[valid_mask].copy()

    if len(X_valid) < n_samples:
        raise ValueError(
            f"Chỉ có {len(X_valid)} mẫu đầy đủ không thiếu giá trị, nhỏ hơn {n_samples}."
        )

    _, X_sample, _, y_sample = train_test_split(
        X_valid,
        y_valid,
        test_size=n_samples,
        random_state=random_state,
        stratify=y_valid,
    )

    records: list[dict[str, Any]] = []
    for _, row in X_sample.iterrows():
        rec = {
            col: (int(row[col]) if col in ("Pregnancies", "Age") else float(row[col]))
            for col in FEATURE_COLUMNS
        }
        records.append(rec)

    return records, [int(val) for val in y_sample.tolist()]


def _benchmark_mode(
    samples: list[dict[str, Any]],
    y_true: list[int],
    force_fallback: bool,
    audit_log_path: Path,
) -> dict[str, Any]:
    """Chạy 50 mẫu bệnh án qua CoordinatorAgent theo 1 chế độ (Live Neo4j hoặc Local Fallback)."""
    if audit_log_path.exists():
        audit_log_path.unlink()

    coordinator = CoordinatorAgent(audit_log_path=audit_log_path)
    adherence_cycle = ("GOOD", "AVERAGE", "POOR")
    questions = (
        "Đánh giá nguy cơ đái tháo đường và khuyến cáo theo dõi?",
        "Các chỉ số hiện tại có liên quan biến chứng tim mạch hay thận không?",
        "Cần xét nghiệm gì thêm và điều chỉnh lối sống ra sao?",
    )

    total_durations: list[float] = []
    agent_latencies: dict[str, list[float]] = {}
    storage_modes: Counter[str] = Counter()
    dl_tiers: Counter[str] = Counter()
    rule_tiers: Counter[str] = Counter()
    rl_actions: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    graph_paths_counts: list[int] = []
    doc_passages_counts: list[int] = []
    evidences_counts: list[int] = []

    success_count = 0
    human_review_count = 0
    citation_covered_count = 0
    dl_probs: list[float] = []
    dl_preds_tuned: list[int] = []

    try:
        for idx, patient in enumerate(samples):
            adherence = adherence_cycle[idx % len(adherence_cycle)]
            question = questions[idx % len(questions)]
            res = coordinator.assess(
                patient,
                adherence_level=adherence,
                question=question,
                force_fallback=force_fallback,
            )
            if not res.get("is_valid"):
                continue

            success_count += 1
            total_durations.append(float(res["total_duration_ms"]))
            for step in res["trace"]:
                agent_latencies.setdefault(step["agent"], []).append(
                    float(step["duration_ms"])
                )

            dl_res = res["dl_prediction"]
            rule_res = res["rule_analysis"]
            kg_res = res["kg_evidence"]
            exp_res = res["explanation"]
            rl_res = res["rl_simulation"]

            dl_probs.append(float(dl_res["probability"]))
            dl_preds_tuned.append(int(dl_res["predicted_class"]))
            dl_tiers[dl_res["risk_tier"]] += 1
            rule_tiers[rule_res["rule_risk_tier"]] += 1
            rl_actions[rl_res["recommended_action"]] += 1
            storage_modes[kg_res["storage_mode"]] += 1

            if res["needs_human_review"]:
                human_review_count += 1

            used_sids = [c["source_id"] for c in exp_res.get("citations_used", [])]
            for sid in used_sids:
                source_counts[sid] += 1

            has_citation_tags = any(
                tag in exp_res.get("full_text", "") for tag in ("[S1]", "[S2]", "[S3]")
            )
            has_kg_ev = len(kg_res.get("evidences", [])) > 0
            has_docs = len(kg_res.get("doc_passages", [])) > 0
            if used_sids and has_citation_tags and has_kg_ev and has_docs:
                citation_covered_count += 1

            graph_paths_counts.append(len(kg_res.get("graph_paths", [])))
            doc_passages_counts.append(len(kg_res.get("doc_passages", [])))
            evidences_counts.append(len(kg_res.get("evidences", [])))
    finally:
        coordinator.kg_agent.kg_client.close()

    agent_avg_latencies = {
        agent: round(statistics.mean(vals), 3)
        for agent, vals in agent_latencies.items()
    }

    return {
        "n_samples": len(samples),
        "success_count": success_count,
        "success_rate": round(success_count / len(samples), 4),
        "positive_samples": int(sum(y_true)),
        "negative_samples": int(len(y_true) - sum(y_true)),
        "storage_modes": dict(storage_modes),
        "latency_ms": {
            "avg_total_ms": round(statistics.mean(total_durations), 3) if total_durations else 0.0,
            "median_total_ms": round(statistics.median(total_durations), 3) if total_durations else 0.0,
            "p95_total_ms": round(float(np.percentile(total_durations, 95)), 3) if total_durations else 0.0,
            "min_total_ms": round(min(total_durations), 3) if total_durations else 0.0,
            "max_total_ms": round(max(total_durations), 3) if total_durations else 0.0,
            "agent_avg_ms": agent_avg_latencies,
        },
        "needs_human_review_count": human_review_count,
        "needs_human_review_rate": round(human_review_count / max(success_count, 1), 4),
        "citation_coverage_count": citation_covered_count,
        "citation_coverage_rate": round(citation_covered_count / max(success_count, 1), 4),
        "source_coverage_counts": dict(source_counts),
        "rag_stats": {
            "avg_kg_evidences_per_case": round(statistics.mean(evidences_counts), 2) if evidences_counts else 0.0,
            "avg_graph_paths_per_case": round(statistics.mean(graph_paths_counts), 2) if graph_paths_counts else 0.0,
            "avg_doc_passages_per_case": round(statistics.mean(doc_passages_counts), 2) if doc_passages_counts else 0.0,
        },
        "dl_tier_distribution": dict(dl_tiers),
        "rule_tier_distribution": dict(rule_tiers),
        "rl_action_distribution": dict(rl_actions),
        "dl_metrics_on_benchmark": {
            "roc_auc": round(float(roc_auc_score(y_true, dl_probs)), 6) if dl_probs else 0.0,
            "f1_score_tuned": round(float(f1_score(y_true, dl_preds_tuned, zero_division=0)), 6) if dl_preds_tuned else 0.0,
            "recall_tuned": round(float(recall_score(y_true, dl_preds_tuned, zero_division=0)), 6) if dl_preds_tuned else 0.0,
        },
    }


def run_mas_benchmark(
    n_samples: int = 50,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Chạy benchmark 50 mẫu trên Neo4j AuraDB Live và đối chiếu với Local Graph Fallback."""
    samples, y_true = sample_50_valid_patients(n_samples=n_samples)

    live_report = _benchmark_mode(
        samples,
        y_true,
        force_fallback=False,
        audit_log_path=config.LOGS_DIR / "benchmark_audit.jsonl",
    )
    fallback_report = _benchmark_mode(
        samples,
        y_true,
        force_fallback=True,
        audit_log_path=config.LOGS_DIR / "benchmark_fallback_audit.jsonl",
    )

    live_used_neo4j = live_report["storage_modes"].get("neo4j", 0) > 0
    report: dict[str, Any] = {
        **live_report,
        "neo4j_uri_configured": config.NEO4J_URI,
        "neo4j_database_configured": config.NEO4J_DATABASE,
        "primary_mode": "neo4j_auradb_live" if live_used_neo4j else "local_fallback",
        "local_fallback_comparison": {
            "storage_modes": fallback_report["storage_modes"],
            "latency_ms": fallback_report["latency_ms"],
            "needs_human_review_count": fallback_report["needs_human_review_count"],
            "needs_human_review_rate": fallback_report["needs_human_review_rate"],
            "citation_coverage_rate": fallback_report["citation_coverage_rate"],
            "rag_stats": fallback_report["rag_stats"],
        },
    }

    target_path = config.resolve_path(output_path or config.MAS_BENCHMARK_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    report = run_mas_benchmark(n_samples=50)
    fb = report["local_fallback_comparison"]
    print("=== BENCHMARK HỆ THỐNG MAS (50 MẪU — NEO4J AURADB LIVE vs LOCAL FALLBACK) ===")
    print(f"Chế độ chính (Live) : {report['primary_mode']} | {report['storage_modes']}")
    print(
        f"Thành công          : {report['success_count']}/{report['n_samples']} "
        f"({report['success_rate']:.1%})"
    )
    print(
        f"Độ trễ Live (ms)    : Avg={report['latency_ms']['avg_total_ms']} ms | "
        f"Median={report['latency_ms']['median_total_ms']} ms | "
        f"P95={report['latency_ms']['p95_total_ms']} ms"
    )
    print(
        f"Độ trễ Fallback (ms): Avg={fb['latency_ms']['avg_total_ms']} ms | "
        f"Median={fb['latency_ms']['median_total_ms']} ms | "
        f"P95={fb['latency_ms']['p95_total_ms']} ms"
    )
    print(
        f"Needs Human Review  : {report['needs_human_review_count']}/{report['success_count']} "
        f"({report['needs_human_review_rate']:.1%})"
    )
    print(
        f"Độ phủ trích dẫn    : {report['citation_coverage_count']}/{report['success_count']} "
        f"({report['citation_coverage_rate']:.1%}) | Sources={report['source_coverage_counts']}"
    )
    print("\nSo sánh độ trễ trung bình từng Agent (ms):")
    print(f"  {'Agent':<20} | {'Live (ms)':>10} | {'Fallback (ms)':>13}")
    print("  " + "-" * 49)
    for agent_name, live_ms in report["latency_ms"]["agent_avg_ms"].items():
        fb_ms = fb["latency_ms"]["agent_avg_ms"].get(agent_name, 0.0)
        print(f"  {agent_name:<20} | {live_ms:>10.3f} | {fb_ms:>13.3f}")
    print(f"\nĐã lưu benchmark tại: {config.resolve_path(config.MAS_BENCHMARK_PATH)}")


if __name__ == "__main__":
    main()
