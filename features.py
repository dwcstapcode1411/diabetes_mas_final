"""Ánh xạ đặc trưng, làm sạch ngoại lai sinh học và kiểm tra nhập liệu bệnh nhân."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


@dataclass(frozen=True)
class FeatureSpec:
    """Đặc tả sinh học và kiểu dữ liệu cho một đặc trưng đầu vào."""

    name: str
    dtype: str
    unit: str
    min_value: float
    max_value: float
    zero_is_missing: bool
    is_integer: bool
    description: str


# Các cột nhãn / điểm rủi ro gây rò rỉ dữ liệu phải loại bỏ triệt để khỏi X
LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "Outcome",
        "outcome",
        "target",
        "label",
        "diabetes_stage",
        "diabetes_risk_score",
        "diagnosed_diabetes",
        "risk_score",
    }
)

TARGET_COLUMN: str = "Outcome"

# Ánh xạ chính xác 8 cột đặc trưng đầu vào từ data/diabetes_dataset.csv
FEATURE_SPECS: dict[str, FeatureSpec] = {
    "Pregnancies": FeatureSpec(
        name="Pregnancies",
        dtype="int64",
        unit="lần",
        min_value=0.0,
        max_value=20.0,
        zero_is_missing=False,
        is_integer=True,
        description="Số lần mang thai (0 là hợp lệ)",
    ),
    "Glucose": FeatureSpec(
        name="Glucose",
        dtype="float64",
        unit="mg/dL",
        min_value=20.0,
        max_value=600.0,
        zero_is_missing=True,
        is_integer=False,
        description="Nồng độ glucose huyết tương sau 2 giờ nghiệm pháp dung nạp",
    ),
    "BloodPressure": FeatureSpec(
        name="BloodPressure",
        dtype="float64",
        unit="mmHg",
        min_value=20.0,
        max_value=250.0,
        zero_is_missing=True,
        is_integer=False,
        description="Huyết áp tâm trương",
    ),
    "SkinThickness": FeatureSpec(
        name="SkinThickness",
        dtype="float64",
        unit="mm",
        min_value=1.0,
        max_value=120.0,
        zero_is_missing=True,
        is_integer=False,
        description="Độ dày nếp gấp da cơ tam đầu",
    ),
    "Insulin": FeatureSpec(
        name="Insulin",
        dtype="float64",
        unit="mu U/mL",
        min_value=1.0,
        max_value=1500.0,
        zero_is_missing=True,
        is_integer=False,
        description="Nồng độ insulin huyết thanh sau 2 giờ",
    ),
    "BMI": FeatureSpec(
        name="BMI",
        dtype="float64",
        unit="kg/m^2",
        min_value=10.0,
        max_value=100.0,
        zero_is_missing=True,
        is_integer=False,
        description="Chỉ số khối cơ thể (BMI)",
    ),
    "DiabetesPedigreeFunction": FeatureSpec(
        name="DiabetesPedigreeFunction",
        dtype="float64",
        unit="điểm",
        min_value=0.0,
        max_value=5.0,
        zero_is_missing=False,
        is_integer=False,
        description="Chỉ số tiền sử gia đình (Diabetes Pedigree Function)",
    ),
    "Age": FeatureSpec(
        name="Age",
        dtype="int64",
        unit="tuổi",
        min_value=1.0,
        max_value=120.0,
        zero_is_missing=True,
        is_integer=True,
        description="Tuổi của bệnh nhân",
    ),
}

FEATURE_COLUMNS: list[str] = list(FEATURE_SPECS.keys())

BIOLOGICAL_RANGES: dict[str, tuple[float, float]] = {
    name: (spec.min_value, spec.max_value) for name, spec in FEATURE_SPECS.items()
}

ZERO_AS_MISSING_COLUMNS: tuple[str, ...] = tuple(
    name for name, spec in FEATURE_SPECS.items() if spec.zero_is_missing
)


def inspect_dataset(csv_path: str | Path | None = None) -> dict[str, Any]:
    """Đọc nhanh header, kiểu dữ liệu và thống kê thiếu/0 của bộ dữ liệu CSV."""
    path = config.resolve_path(csv_path or config.DATA_PATH)
    df = pd.read_csv(path)
    leakage_lower = {col.lower() for col in LEAKAGE_COLUMNS}
    detected_leakage = [col for col in df.columns if col.lower() in leakage_lower]
    selected_features = [col for col in FEATURE_COLUMNS if col in df.columns]

    return {
        "path": str(path),
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": {col: int(df[col].isna().sum()) for col in df.columns},
        "zero_counts": {col: int((df[col] == 0).sum()) for col in df.columns},
        "detected_leakage_columns": detected_leakage,
        "feature_columns": selected_features,
    }


def load_raw_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Đọc tệp CSV dữ liệu gốc từ đường dẫn cấu hình."""
    path = config.resolve_path(csv_path or config.DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu tại: {path}")
    return pd.read_csv(path)


def extract_features_and_target(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Tách X và y, loại bỏ triệt để mọi cột nhãn hoặc điểm rủi ro gây rò rỉ dữ liệu."""
    if target_col not in df.columns:
        raise ValueError(f"Thiếu cột nhãn '{target_col}' trong dữ liệu đầu vào.")

    y = pd.to_numeric(df[target_col], errors="raise").astype(int)

    leakage_lower = {col.lower() for col in LEAKAGE_COLUMNS}
    leakage_lower.add(target_col.lower())

    non_leakage_cols = [col for col in df.columns if col.lower() not in leakage_lower]
    missing_features = [col for col in FEATURE_COLUMNS if col not in non_leakage_cols]
    if missing_features:
        raise ValueError(
            f"Thiếu các cột đặc trưng bắt buộc trong dữ liệu: {missing_features}"
        )

    X = df[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X, y


def sanitize_biological_outliers(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Chuyển các giá trị ngoại lai bất hợp lý về NaN để SimpleImputer xử lý."""
    cleaned = df[FEATURE_COLUMNS].copy()
    outlier_counts: dict[str, int] = {}

    for col in FEATURE_COLUMNS:
        spec = FEATURE_SPECS[col]
        series = pd.to_numeric(cleaned[col], errors="coerce").astype(float)
        series = series.replace([np.inf, -np.inf], np.nan)

        invalid_mask = pd.Series(False, index=series.index)
        if spec.zero_is_missing:
            invalid_mask |= series == 0
        invalid_mask |= (series < spec.min_value) | (series > spec.max_value)

        n_outliers = int(invalid_mask.sum())
        outlier_counts[col] = n_outliers
        series = series.mask(invalid_mask, np.nan)
        cleaned[col] = series

    return cleaned, outlier_counts


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def validate_patient_data(
    data: dict[str, Any], allow_missing: bool = False
) -> dict[str, Any]:
    """Kiểm tra hợp lệ kiểu dữ liệu và khoảng giá trị sinh học cho dữ liệu bệnh nhân.

    Args:
        data: Từ điển chứa các chỉ số đầu vào của bệnh nhân.
        allow_missing: Nếu True, cho phép thiếu/trống giá trị (gán None để bộ imputer
            điền median); nếu False, mọi đặc trưng đầu vào đều bắt buộc hợp lệ.

    Returns:
        Từ điển gồm: ``is_valid`` (bool), ``errors`` (list[str]),
        ``warnings`` (list[str]), ``cleaned_data`` (dict[str, float | int | None]).
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned_data: dict[str, float | int | None] = {}

    if not isinstance(data, dict):
        return {
            "is_valid": False,
            "errors": ["Dữ liệu bệnh nhân phải là một dict hợp lệ."],
            "warnings": [],
            "cleaned_data": {},
        }

    leakage_lower = {col.lower() for col in LEAKAGE_COLUMNS}
    leakage_present = [key for key in data.keys() if str(key).lower() in leakage_lower]
    if leakage_present:
        warnings.append(
            f"Đã loại bỏ cột nhãn/rò rỉ dữ liệu khỏi đầu vào: {leakage_present}"
        )

    for col in FEATURE_COLUMNS:
        spec = FEATURE_SPECS[col]
        if col not in data or _is_missing_value(data[col]):
            if allow_missing:
                cleaned_data[col] = None
                warnings.append(
                    f"Thiếu giá trị '{col}'; mô hình sẽ tự động nội suy bằng median."
                )
            else:
                errors.append(
                    f"Thiếu giá trị bắt buộc cho '{col}' ({spec.description})."
                )
            continue

        raw_val = data[col]
        if isinstance(raw_val, bool):
            errors.append(f"Giá trị '{col}' không hợp lệ (không chấp nhận kiểu bool).")
            continue

        try:
            if isinstance(raw_val, str):
                parsed = float(raw_val.strip())
            else:
                parsed = float(raw_val)
        except (TypeError, ValueError):
            errors.append(
                f"Giá trị '{col}={raw_val!r}' không thể chuyển đổi sang số."
            )
            continue

        if not math.isfinite(parsed):
            errors.append(f"Giá trị '{col}' phải là số hữu hạn.")
            continue

        if spec.is_integer and not parsed.is_integer():
            errors.append(
                f"Giá trị '{col}={raw_val!r}' phải là số nguyên ({spec.unit})."
            )
            continue

        if parsed < spec.min_value or parsed > spec.max_value:
            errors.append(
                f"Giá trị '{col}={parsed:g}' ngoài khoảng sinh học hợp lệ "
                f"[{spec.min_value:g}, {spec.max_value:g}] {spec.unit}."
            )
            continue

        cleaned_data[col] = int(parsed) if spec.is_integer else float(parsed)

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "cleaned_data": cleaned_data,
    }


def prepare_patient_dataframe(
    data: dict[str, Any], allow_missing: bool = False
) -> pd.DataFrame:
    """Kiểm tra dữ liệu bệnh nhân và trả về DataFrame 1 dòng đúng thứ tự đặc trưng."""
    validation = validate_patient_data(data, allow_missing=allow_missing)
    if not validation["is_valid"]:
        raise ValueError("; ".join(validation["errors"]))

    row = {
        col: (np.nan if validation["cleaned_data"][col] is None else float(validation["cleaned_data"][col]))
        for col in FEATURE_COLUMNS
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def load_and_split_dataset(
    csv_path: str | Path | None = None,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, int]]:
    """Đọc dữ liệu, loại bỏ cột rò rỉ, chuyển ngoại lai thành NaN và chia train/test."""
    raw_df = load_raw_dataset(csv_path)
    X_raw, y = extract_features_and_target(raw_df)
    X_clean, outlier_counts = sanitize_biological_outliers(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, outlier_counts


if __name__ == "__main__":
    summary = inspect_dataset()
    print(f"Dataset: {summary['path']}")
    print(f"Shape: {summary['shape']}")
    print("Columns & Dtypes:")
    for col_name, col_dtype in summary["dtypes"].items():
        print(
            f"  - {col_name}: {col_dtype} "
            f"(nulls={summary['null_counts'][col_name]}, "
            f"zeros={summary['zero_counts'][col_name]})"
        )
    print(f"Leakage columns detected & excluded: {summary['detected_leakage_columns']}")
    print(f"Input feature columns ({len(summary['feature_columns'])}): {summary['feature_columns']}")
