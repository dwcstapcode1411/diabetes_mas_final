"""Cổng phân loại ý định & chống suy đoán khi thiếu dữ liệu lâm sàng (v3.2)."""

from __future__ import annotations

import re
from typing import Any

INTENT_NAMED_PERSON_NO_METRICS = "NAMED_PERSON_NO_METRICS"
INTENT_INLINE_METRICS_QUERY = "INLINE_METRICS_QUERY"
INTENT_GENERAL_MEDICAL_QA = "GENERAL_MEDICAL_QA"

REQUIRED_CLINICAL_METRICS: list[dict[str, str]] = [
    {
        "metric": "Glucose",
        "label_vi": "Đường huyết lúc đói (FPG / Glucose)",
        "unit": "mg/dL",
        "reference": "Bình thường < 100; Tiền ĐTĐ 100–125; Nghi ngờ ĐTĐ >= 126 mg/dL [S1][S2]",
    },
    {
        "metric": "HbA1c",
        "label_vi": "HbA1c (đường huyết trung bình 2–3 tháng)",
        "unit": "%",
        "reference": "Bình thường < 5.7%; Tiền ĐTĐ 5.7–6.4%; Ngưỡng ĐTĐ >= 6.5% [S1][S2]",
    },
    {
        "metric": "BMI",
        "label_vi": "Chỉ số khối cơ thể (BMI)",
        "unit": "kg/m²",
        "reference": "Thừa cân >= 25.0 (WHO) / >= 23.0 (Châu Á); Béo phì >= 30.0 kg/m² [S1][S3]",
    },
    {
        "metric": "BloodPressure",
        "label_vi": "Huyết áp tâm trương (BloodPressure)",
        "unit": "mmHg",
        "reference": "Cận ngưỡng 80–89 mmHg; Tăng huyết áp >= 90 mmHg [S1][S2]",
    },
    {
        "metric": "Age",
        "label_vi": "Tuổi (Age)",
        "unit": "năm",
        "reference": "Nhóm >= 45 tuổi khuyến nghị tầm soát định kỳ [S1][S2]",
    },
]

_METRIC_PATTERNS: list[tuple[str, re.Pattern[str], bool]] = [
    (
        "Glucose",
        re.compile(
            r"(?:glucose|đường\s*huyết(?:\s*lúc\s*đói)?|fpg)\s*(?:=|là|:|khoảng|ở\s*mức)?\s*(\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "BMI",
        re.compile(
            r"\bbmi\s*(?:=|là|:|khoảng)?\s*(\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "BloodPressure",
        re.compile(
            r"(?:blood\s*pressure|huyết\s*áp(?:\s*tâm\s*trương)?|\bbp\b)\s*(?:=|là|:|khoảng)?\s*(?:\d+\s*/\s*)?(\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "Insulin",
        re.compile(
            r"\binsulin\s*(?:=|là|:|khoảng)?\s*(\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "SkinThickness",
        re.compile(
            r"(?:skinthickness|skin\s*thickness|nếp\s*gấp\s*da)\s*(?:=|là|:)?\s*(\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "DiabetesPedigreeFunction",
        re.compile(
            r"(?:diabetespedigreefunction|\bdpf\b|chỉ\s*số\s*di\s*truyền)\s*(?:=|là|:)?\s*(\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "Pregnancies",
        re.compile(
            r"(?:pregnancies|số\s*lần\s*mang\s*thai|mang\s*thai)\s*(?:=|là|:)?\s*(\d{1,2})\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "Age",
        re.compile(
            r"(?:\b(?:tuổi|age)\s*(?:=|là|:)?\s*(\d{1,3})\b|\b(\d{1,3})\s*(?:tuổi|years?\s*old)\b)",
            re.IGNORECASE,
        ),
        True,
    ),
]

_VI_HONORIFIC_PERSON_RE = re.compile(
    r"\b(?:thầy|cô|bác|chú|anh|chị|ông|bà|em|cháu|cậu|dì|dượng|bố|mẹ|ba|má)\s+"
    r"[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹa-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]{2,}",
    re.IGNORECASE,
)
_VI_NAMED_PATIENT_RE = re.compile(
    r"\b[Bb]ệnh\s*[Nn]hân\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ][a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]{1,}"
)
_VI_FIRST_PERSON_RE = re.compile(r"\b(?:tôi|mình|em)\b", re.IGNORECASE)
_VI_DIAGNOSIS_ASK_RE = re.compile(
    r"(?:có\s*(?:mắc|bị|nguy\s*cơ|khả\s*năng)|bị\s*(?:tiểu\s*đường|đái\s*tháo\s*đường)\s*(?:không|hay\s*không|chưa)|"
    r"mắc\s*(?:bệnh\s*)?(?:tiểu\s*đường|đái\s*tháo\s*đường)\s*(?:không|hay\s*không|chưa)|"
    r"(?:chẩn\s*đoán|đánh\s*giá)\s*(?:giúp|cho)|có\s*phải\s*(?:bị|mắc))",
    re.IGNORECASE,
)
_EN_NAMED_PERSON_RE = re.compile(
    r"\b(?:does|is|will|has)\s+(?:(?:mr|mrs|ms|dr|prof)\.?\s+)?[A-Z][a-z]+\b.*\b(?:diabetes|diabetic|prediabetes|risk)\b"
)
_EN_SELF_PERSON_RE = re.compile(
    r"\b(?:do\s+i|am\s+i|does\s+my\s+\w+|is\s+my\s+\w+)\b.*\b(?:diabetes|diabetic|prediabetes|risk)\b",
    re.IGNORECASE,
)


def extract_inline_metrics(question: str) -> dict[str, Any]:
    """Bóc tách các chỉ số sinh hóa xuất hiện trực tiếp trong câu hỏi."""
    extracted: dict[str, Any] = {}
    if not question:
        return extracted

    for feature_name, pattern, is_int in _METRIC_PATTERNS:
        match = pattern.search(question)
        if not match:
            continue
        raw_num = next((g for g in match.groups() if g is not None), None)
        if raw_num is None:
            continue
        try:
            val = float(raw_num.replace(",", "."))
            extracted[feature_name] = int(round(val)) if is_int else val
        except ValueError:
            continue
    return extracted


def classify_question_intent(question: str) -> dict[str, Any]:
    """Phân loại câu hỏi thành 1 trong 3 ý định: NAMED_PERSON_NO_METRICS, INLINE_METRICS_QUERY, GENERAL_MEDICAL_QA."""
    text = (question or "").strip()
    extracted = extract_inline_metrics(text)

    if len(extracted) >= 2:
        return {
            "intent": INTENT_INLINE_METRICS_QUERY,
            "extracted_metrics": extracted,
            "reason": f"Phát hiện {len(extracted)} chỉ số sinh hóa trong câu hỏi ({', '.join(extracted.keys())}).",
        }

    is_vi_named = bool(
        (_VI_HONORIFIC_PERSON_RE.search(text) or _VI_NAMED_PATIENT_RE.search(text))
        and _VI_DIAGNOSIS_ASK_RE.search(text)
    )
    is_vi_self = bool(
        _VI_FIRST_PERSON_RE.search(text) and _VI_DIAGNOSIS_ASK_RE.search(text)
    )
    is_en_person = bool(
        _EN_NAMED_PERSON_RE.search(text) or _EN_SELF_PERSON_RE.search(text)
    )

    if is_vi_named or is_vi_self or is_en_person:
        return {
            "intent": INTENT_NAMED_PERSON_NO_METRICS,
            "extracted_metrics": extracted,
            "reason": (
                "Câu hỏi yêu cầu xác định tình trạng đái tháo đường của một cá nhân cụ thể "
                "nhưng không cung cấp đủ chỉ số sinh hóa tối thiểu (>= 2 chỉ số lâm sàng)."
            ),
        }

    return {
        "intent": INTENT_GENERAL_MEDICAL_QA,
        "extracted_metrics": extracted,
        "reason": "Câu hỏi kiến thức y khoa tổng quát; truy xuất Hybrid RAG từ Đồ thị tri thức và tài liệu [S1]–[S3].",
    }
