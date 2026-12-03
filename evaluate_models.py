"""Đối chiếu MLP Calibrated, RandomForestClassifier và LogisticRegression với ngưỡng tối ưu."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import FEATURE_COLUMNS, load_and_split_dataset
from train_model import build_mlp_calibrated_pipeline, tune_classification_threshold


def build_baseline_pipeline(estimator: Any) -> Pipeline:
    """Tạo Pipeline tiền xử lý đồng nhất cho các mô hình đối chiếu."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def compute_classification_metrics(
    y_true: Any, y_pred: Any, y_prob: Any
) -> dict[str, float]:
    """Tính 5 chỉ số đánh giá chuẩn cho bài toán phân loại và hiệu chỉnh xác suất."""
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
    }


def evaluate_all_models(
    csv_path: str | Path | None = None,
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Đánh giá các mô hình trên cùng tập test với ngưỡng tối ưu và lưu JSON kết quả."""
    X_train, X_test, y_train, y_test, outlier_counts = load_and_split_dataset(
        csv_path=csv_path,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )

    saved_mlp_path = config.resolve_path(model_path or config.MODEL_PATH)
    saved_meta_path = config.resolve_path(meta_path or config.MODEL_META_PATH)
    if saved_mlp_path.exists():
        mlp_pipeline = joblib.load(saved_mlp_path)
        mlp_source = str(saved_mlp_path)
    else:
        mlp_pipeline = build_mlp_calibrated_pipeline(random_state=config.RANDOM_STATE)
        mlp_pipeline.fit(X_train, y_train)
        mlp_source = "trained_in_memory"

    if saved_meta_path.exists():
        mlp_meta = json.loads(saved_meta_path.read_text(encoding="utf-8"))
        mlp_threshold_info = mlp_meta.get("threshold_tuning") or {
            "optimal_threshold": float(mlp_meta.get("optimal_threshold", 0.5))
        }
    else:
        mlp_threshold_info = tune_classification_threshold(
            build_mlp_calibrated_pipeline(random_state=config.RANDOM_STATE),
            X_train,
            y_train,
            cv_folds=5,
            random_state=config.RANDOM_STATE,
        )

    models_to_evaluate: dict[str, dict[str, Any]] = {
        "MLP Calibrated": {
            "pipeline": mlp_pipeline,
            "is_pretrained": True,
            "threshold_info": mlp_threshold_info,
        },
        "RandomForestClassifier": {
            "pipeline": build_baseline_pipeline(
                RandomForestClassifier(random_state=config.RANDOM_STATE)
            ),
            "is_pretrained": False,
            "threshold_info": None,
        },
        "LogisticRegression": {
            "pipeline": build_baseline_pipeline(
                LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)
            ),
            "is_pretrained": False,
            "threshold_info": None,
        },
    }

    results: dict[str, dict[str, Any]] = {}
    comparison_table: list[dict[str, Any]] = []

    for model_name, spec in models_to_evaluate.items():
        pipeline: Pipeline = spec["pipeline"]
        t_info = spec["threshold_info"]
        if t_info is None:
            t_info = tune_classification_threshold(
                pipeline,
                X_train,
                y_train,
                cv_folds=5,
                random_state=config.RANDOM_STATE,
            )

        if not spec["is_pretrained"]:
            pipeline.fit(X_train, y_train)

        opt_threshold = float(t_info["optimal_threshold"])
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred_tuned = (y_prob >= opt_threshold).astype(int)
        y_pred_default = (y_prob >= 0.5).astype(int)

        tuned_metrics = compute_classification_metrics(y_test, y_pred_tuned, y_prob)
        default_metrics = compute_classification_metrics(y_test, y_pred_default, y_prob)

        model_entry = {
            "optimal_threshold": round(opt_threshold, 2),
            **tuned_metrics,
            "default_threshold_0_5": default_metrics,
        }
        results[model_name] = model_entry
        comparison_table.append(
            {
                "model": model_name,
                "optimal_threshold": round(opt_threshold, 2),
                **tuned_metrics,
            }
        )

    report: dict[str, Any] = {
        "dataset_path": str(config.resolve_path(csv_path or config.DATA_PATH)),
        "mlp_model_source": mlp_source,
        "evaluation_mode": "Tuned optimal threshold (5-fold OOF CV on train split)",
        "features": list(FEATURE_COLUMNS),
        "split": {
            "test_size": config.TEST_SIZE,
            "random_state": config.RANDOM_STATE,
            "stratified": True,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_positive_count": int(y_test.sum()),
            "test_negative_count": int((1 - y_test).sum()),
        },
        "outliers_converted_to_nan": outlier_counts,
        "models": results,
        "comparison_table": comparison_table,
    }

    target_output_path = config.resolve_path(output_path or config.MODEL_COMPARISON_PATH)
    target_output_path.parent.mkdir(parents=True, exist_ok=True)
    target_output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    """Điểm chạy CLI cho quá trình đối chiếu mô hình."""
    report = evaluate_all_models()
    print("=== ĐỐI CHIẾU HIỆU NĂNG MÔ HÌNH VỚI NGƯỠNG TỐI ƯU ===")
    print(
        f"Test set: {report['split']['n_test']} mẫu "
        f"(Outcome=1: {report['split']['test_positive_count']}, "
        f"Outcome=0: {report['split']['test_negative_count']})"
    )
    print(f"MLP model source: {report['mlp_model_source']}\n")
    header = (
        f"{'Model':<24} | {'Thresh':>6} | {'ROC-AUC':>8} | {'F1-score':>8} | "
        f"{'Recall':>8} | {'Precision':>9} | {'Brier Score':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in report["comparison_table"]:
        print(
            f"{row['model']:<24} | "
            f"{row['optimal_threshold']:>6.2f} | "
            f"{row['roc_auc']:>8.4f} | "
            f"{row['f1_score']:>8.4f} | "
            f"{row['recall']:>8.4f} | "
            f"{row['precision']:>9.4f} | "
            f"{row['brier_score']:>11.4f}"
        )
    print(f"\nĐã lưu kết quả vào: {config.resolve_path(config.MODEL_COMPARISON_PATH)}")


if __name__ == "__main__":
    main()
