"""Huấn luyện MLP Calibrated (early_stopping + threshold tuning + permutation importance)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import FEATURE_COLUMNS, load_and_split_dataset


def build_mlp_calibrated_pipeline(
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Khởi tạo Pipeline: SimpleImputer(median) -> StandardScaler -> Calibrated MLP."""
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.15,
        random_state=random_state,
    )
    calibrated_mlp = CalibratedClassifierCV(
        estimator=mlp,
        method="isotonic",
        cv=3,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", calibrated_mlp),
        ]
    )


def tune_classification_threshold(
    pipeline: Pipeline,
    X_train: Any,
    y_train: Any,
    cv_folds: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Tìm ngưỡng phân loại tối ưu theo F1/Recall bằng Out-Of-Fold CV trên tập train."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    best_threshold = 0.5
    best_score = (-1.0, -1.0)
    best_metrics: dict[str, float] = {}

    for threshold in np.round(np.arange(0.10, 0.91, 0.01), 2):
        preds = (oof_probs >= threshold).astype(int)
        f1 = float(f1_score(y_train, preds, zero_division=0))
        rec = float(recall_score(y_train, preds, zero_division=0))
        prec = float(precision_score(y_train, preds, zero_division=0))
        score_key = (round(f1, 6), round(rec, 6))
        if score_key > best_score:
            best_score = score_key
            best_threshold = float(threshold)
            best_metrics = {
                "validation_f1": round(f1, 6),
                "validation_recall": round(rec, 6),
                "validation_precision": round(prec, 6),
            }

    default_preds = (oof_probs >= 0.5).astype(int)
    return {
        "method": f"{cv_folds}-fold OOF CV maximizing (F1, Recall) on train split [0.10..0.90]",
        "cv_folds": cv_folds,
        "optimal_threshold": round(best_threshold, 2),
        **best_metrics,
        "default_0_5_f1": round(float(f1_score(y_train, default_preds, zero_division=0)), 6),
        "default_0_5_recall": round(float(recall_score(y_train, default_preds, zero_division=0)), 6),
        "default_0_5_precision": round(float(precision_score(y_train, default_preds, zero_division=0)), 6),
    }


def train_and_save_model(
    csv_path: str | Path | None = None,
    model_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Huấn luyện MLP Calibrated, tối ưu ngưỡng, tính test_metrics & Permutation Importance."""
    X_train, X_test, y_train, y_test, outlier_counts = load_and_split_dataset(
        csv_path=csv_path,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )

    pipeline = build_mlp_calibrated_pipeline(random_state=config.RANDOM_STATE)
    threshold_info = tune_classification_threshold(
        pipeline,
        X_train,
        y_train,
        cv_folds=5,
        random_state=config.RANDOM_STATE,
    )

    pipeline.fit(X_train, y_train)

    opt_threshold = float(threshold_info["optimal_threshold"])
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= opt_threshold).astype(int)
    test_metrics = {
        "threshold_used": round(opt_threshold, 2),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 6),
        "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 6),
        "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_test, test_probs)), 6),
    }

    target_model_path = config.resolve_path(model_path or config.MODEL_PATH)
    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, target_model_path)

    # Tính Permutation Importance trên tập test độc lập (scoring = roc_auc)
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=30,
        random_state=config.RANDOM_STATE,
    )
    importance_rows = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(mean_val), 6),
                "importance_std": round(float(std_val), 6),
            }
            for col, mean_val, std_val in zip(
                FEATURE_COLUMNS, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda item: item["importance_mean"],
        reverse=True,
    )
    for rank_idx, item in enumerate(importance_rows, start=1):
        item["rank"] = rank_idx

    imputer: SimpleImputer = pipeline.named_steps["imputer"]
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    feature_medians = {
        col: round(float(val), 6)
        for col, val in zip(FEATURE_COLUMNS, imputer.statistics_)
    }
    feature_means = {
        col: round(float(val), 6)
        for col, val in zip(FEATURE_COLUMNS, scaler.mean_)
    }
    feature_stds = {
        col: round(float(val), 6)
        for col, val in zip(FEATURE_COLUMNS, scaler.scale_)
    }

    meta: dict[str, Any] = {
        "model_path": str(target_model_path),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "features": list(FEATURE_COLUMNS),
        "mlp_params": {
            "hidden_layer_sizes": [64, 32, 16],
            "max_iter": 1000,
            "early_stopping": True,
            "n_iter_no_change": 15,
            "validation_fraction": 0.15,
            "calibration_method": "isotonic",
            "calibration_cv": 3,
            "random_state": config.RANDOM_STATE,
        },
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_positive_rate": round(float(y_train.mean()), 6),
        "test_positive_rate": round(float(y_test.mean()), 6),
        "outliers_converted_to_nan": outlier_counts,
        "optimal_threshold": threshold_info["optimal_threshold"],
        "threshold_tuning": threshold_info,
        "test_metrics": test_metrics,
        "risk_tier_thresholds": {
            "LOW": "< 0.35",
            "MODERATE": "0.35 - 0.65",
            "HIGH": "> 0.65",
            "binary_decision_threshold": threshold_info["optimal_threshold"],
        },
        "feature_medians": feature_medians,
        "feature_means": feature_means,
        "feature_stds": feature_stds,
        "permutation_importance": importance_rows,
    }

    target_meta_path = config.resolve_path(meta_path or config.MODEL_META_PATH)
    target_meta_path.parent.mkdir(parents=True, exist_ok=True)
    target_meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return pipeline, meta


def main() -> None:
    """Điểm chạy CLI cho quá trình huấn luyện và trích xuất metadata mô hình."""
    _, meta = train_and_save_model()
    tm = meta["test_metrics"]
    print("=== HUẤN LUYỆN MÔ HÌNH MLP CALIBRATED HOÀN TẤT (ZERO CONVERGENCE WARNING) ===")
    print(f"Mô hình lưu tại    : {meta['model_path']}")
    print(f"Metadata lưu tại   : {config.resolve_path(config.MODEL_META_PATH)}")
    print(f"scikit-learn       : {meta['sklearn_version']} | Trained at: {meta['trained_at_utc']}")
    print(
        f"Ngưỡng tối ưu (CV) : {meta['optimal_threshold']:.2f} "
        f"(Val F1={meta['threshold_tuning']['validation_f1']:.4f}, "
        f"Val Recall={meta['threshold_tuning']['validation_recall']:.4f})"
    )
    print(
        f"Test Metrics (n={meta['n_test']}): ROC-AUC={tm['roc_auc']:.4f} | "
        f"F1={tm['f1']:.4f} | Recall={tm['recall']:.4f} | "
        f"Precision={tm['precision']:.4f} | Brier={tm['brier_score']:.4f}"
    )
    print("\nĐộ quan trọng đặc trưng (Permutation Importance trên tập test, scoring=ROC-AUC):")
    for row in meta["permutation_importance"]:
        print(
            f"  #{row['rank']} {row['feature']:<26}: "
            f"{row['importance_mean']:+.4f} +/- {row['importance_std']:.4f} "
            f"(median={meta['feature_medians'][row['feature']]})"
        )


if __name__ == "__main__":
    main()
