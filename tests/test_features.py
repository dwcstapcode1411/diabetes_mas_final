"""Kiểm thử cho module features và pipeline huấn luyện/đánh giá."""

from __future__ import annotations

import json

import joblib
import pandas as pd

import config
from features import (
    BIOLOGICAL_RANGES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    extract_features_and_target,
    inspect_dataset,
    prepare_patient_dataframe,
    sanitize_biological_outliers,
    validate_patient_data,
)


def test_dataset_schema_and_no_leakage() -> None:
    summary = inspect_dataset()
    assert summary["shape"] == (768, 9)
    assert summary["feature_columns"] == FEATURE_COLUMNS
    assert "Outcome" in summary["detected_leakage_columns"]

    df_with_fake_leakage = pd.read_csv(config.resolve_path(config.DATA_PATH))
    df_with_fake_leakage["diabetes_stage"] = "type_2"
    df_with_fake_leakage["diabetes_risk_score"] = 99.9

    X, y = extract_features_and_target(df_with_fake_leakage)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y) == 768
    for col in LEAKAGE_COLUMNS:
        assert col not in X.columns


def test_sanitize_biological_outliers_converts_invalid_zeros_to_nan() -> None:
    raw = pd.DataFrame(
        [
            {
                "Pregnancies": 0,
                "Glucose": 0,
                "BloodPressure": 0,
                "SkinThickness": 0,
                "Insulin": 0,
                "BMI": 0.0,
                "DiabetesPedigreeFunction": 0.5,
                "Age": 35,
            }
        ]
    )
    cleaned, counts = sanitize_biological_outliers(raw)
    assert cleaned.loc[0, "Pregnancies"] == 0.0
    assert counts["Pregnancies"] == 0
    for zero_missing_col in ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"):
        assert pd.isna(cleaned.loc[0, zero_missing_col])
        assert counts[zero_missing_col] == 1


def test_validate_patient_data_valid_and_invalid_cases() -> None:
    valid_payload = {
        "Pregnancies": 2,
        "Glucose": 130,
        "BloodPressure": 76,
        "SkinThickness": 25,
        "Insulin": 110,
        "BMI": 28.4,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 34,
    }
    res = validate_patient_data(valid_payload)
    assert res["is_valid"] is True
    assert res["errors"] == []
    assert set(res["cleaned_data"].keys()) == set(FEATURE_COLUMNS)

    df_one = prepare_patient_dataframe(valid_payload)
    assert list(df_one.columns) == FEATURE_COLUMNS
    assert df_one.shape == (1, len(FEATURE_COLUMNS))

    # Ngoài khoảng sinh học + kiểu không hợp lệ
    invalid_payload = {
        "Pregnancies": 1.5,
        "Glucose": 0,
        "BloodPressure": 400,
        "SkinThickness": -3,
        "Insulin": True,
        "BMI": 5.0,
        "DiabetesPedigreeFunction": 9.0,
        "Age": 150,
    }
    res_bad = validate_patient_data(invalid_payload)
    assert res_bad["is_valid"] is False
    assert len(res_bad["errors"]) == len(FEATURE_COLUMNS)

    # Kiểm tra khoảng sinh học đã định nghĩa cho đủ 8 cột
    assert set(BIOLOGICAL_RANGES.keys()) == set(FEATURE_COLUMNS)


def test_trained_artifacts_exist_and_predict() -> None:
    model_path = config.resolve_path(config.MODEL_PATH)
    comp_path = config.resolve_path(config.MODEL_COMPARISON_PATH)
    assert model_path.exists()
    assert comp_path.exists()

    model = joblib.load(model_path)
    sample = prepare_patient_dataframe(
        {
            "Pregnancies": 2,
            "Glucose": 145,
            "BloodPressure": 80,
            "SkinThickness": 30,
            "Insulin": 140,
            "BMI": 33.5,
            "DiabetesPedigreeFunction": 0.52,
            "Age": 45,
        }
    )
    probs = model.predict_proba(sample)
    assert probs.shape == (1, 2)
    assert 0.0 <= float(probs[0, 1]) <= 1.0

    comparison = json.loads(comp_path.read_text(encoding="utf-8"))
    assert "MLP Calibrated" in comparison["models"]
    assert "RandomForestClassifier" in comparison["models"]
    assert "LogisticRegression" in comparison["models"]
