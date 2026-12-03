"""Dữ liệu Knowledge Graph y khoa chuẩn hóa (49 thực thể, 55 quan hệ có hướng).

Bao phủ đầy đủ 8 đặc trưng thực tế từ bộ dữ liệu Pima / features.py:
Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
DiabetesPedigreeFunction, Age cùng các biến chứng và khuyến cáo S1/S2/S3.
"""

from __future__ import annotations

from typing import Any

SOURCES: dict[str, dict[str, str]] = {
    "S1": {
        "source_id": "S1",
        "name": "Hướng dẫn Bộ Y tế Việt Nam",
        "reference": "Bộ Y tế Việt Nam - Quyết định 5481/QĐ-BYT: Hướng dẫn chẩn đoán và điều trị Đái tháo đường típ 2",
    },
    "S2": {
        "source_id": "S2",
        "name": "Tiêu chuẩn ADA Standards of Care",
        "reference": "American Diabetes Association (ADA) - Standards of Care in Diabetes (2024/2025)",
    },
    "S3": {
        "source_id": "S3",
        "name": "Khuyến cáo WHO",
        "reference": "World Health Organization (WHO) - Classification of Diabetes Mellitus & HEARTS/PEN Guidelines",
    },
}

VALID_NODE_LABELS: frozenset[str] = frozenset(
    {
        "Condition",
        "Biomarker",
        "RiskFactor",
        "Complication",
        "Intervention",
        "Guideline",
    }
)

VALID_RELATION_TYPES: frozenset[str] = frozenset(
    {
        "INDICATES",
        "INCREASES_RISK_OF",
        "CAUSES",
        "MANAGED_BY",
        "RECOMMENDED_FOR",
    }
)

# 49 thực thể (nodes) thuộc 6 nhóm: Condition (8), Biomarker (10), RiskFactor (8),
# Complication (8), Intervention (10), Guideline (5) -> Tổng = 49 nodes.
NODES: list[dict[str, Any]] = [
    # --- Condition (8) ---
    {
        "id": "COND_T2D",
        "label": "Condition",
        "name": "Đái tháo đường típ 2 (Type 2 Diabetes Mellitus)",
        "description": "Rối loạn chuyển hóa mạn tính đặc trưng bởi tăng đường huyết kéo dài do kháng insulin kết hợp suy giảm bài tiết insulin tương đối.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT, Mục 1-2): Định nghĩa và phân loại Đái tháo đường típ 2.",
    },
    {
        "id": "COND_PREDIABETES",
        "label": "Condition",
        "name": "Tiền đái tháo đường (Prediabetes / IFG / IGT)",
        "description": "Trạng thái đường huyết cao hơn bình thường nhưng chưa đạt ngưỡng chẩn đoán đái tháo đường, có nguy cơ cao tiến triển thành ĐTĐ típ 2 và bệnh tim mạch.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 2: Criteria for Testing for Diabetes or Prediabetes.",
    },
    {
        "id": "COND_GDM",
        "label": "Condition",
        "name": "Đái tháo đường thai kỳ (Gestational Diabetes Mellitus)",
        "description": "Rối loạn dung nạp glucose khởi phát hoặc được phát hiện lần đầu trong thai kỳ; làm tăng nguy cơ tiến triển thành ĐTĐ típ 2 sau sinh.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Sàng lọc và theo dõi Đái tháo đường thai kỳ và nguy cơ hậu sản.",
    },
    {
        "id": "COND_METABOLIC_SYNDROME",
        "label": "Condition",
        "name": "Hội chứng chuyển hóa (Metabolic Syndrome)",
        "description": "Tập hợp các rối loạn chuyển hóa gồm béo phì trung tâm, tăng đường huyết, tăng huyết áp và đề kháng insulin, làm tăng mạnh nguy cơ tim mạch và ĐTĐ.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 10: Cardiovascular Disease and Risk Management.",
    },
    {
        "id": "COND_INSULIN_RESISTANCE",
        "label": "Condition",
        "name": "Kháng Insulin (Insulin Resistance)",
        "description": "Tình trạng tế bào cơ, mỡ và gan đáp ứng kém với insulin, buộc tuyến tụy phải tăng tiết insulin bù trừ và thúc đẩy tăng đường huyết.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Pathophysiology of Type 2 Diabetes and Insulin Resistance.",
    },
    {
        "id": "COND_HYPERTENSION",
        "label": "Condition",
        "name": "Tăng huyết áp (Hypertension)",
        "description": "Tình trạng huyết áp tâm thu >= 140 mmHg hoặc huyết áp tâm trương >= 90 mmHg kéo dài, thường đồng mắc và làm nặng thêm biến chứng đái tháo đường.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT & QĐ 3192/QĐ-BYT): Quản lý tăng huyết áp đồng mắc đái tháo đường.",
    },
    {
        "id": "COND_OBESITY",
        "label": "Condition",
        "name": "Béo phì (Obesity)",
        "description": "Tích tụ mỡ cơ thể quá mức (BMI >= 30 kg/m² theo WHO quốc tế; >= 25 kg/m² theo ngưỡng châu Á-Thái Bình Dương), gây viêm mạn tính và kháng insulin.",
        "source_id": "S3",
        "citation": "WHO Fact Sheet & Asia-Pacific Obesity Classification: Obesity and Overweight.",
    },
    {
        "id": "COND_HYPOGLYCEMIA",
        "label": "Condition",
        "name": "Hạ đường huyết (Hypoglycemia)",
        "description": "Nồng độ glucose huyết tương giảm dưới 70 mg/dL (< 3.9 mmol/L), cần đánh giá nguyên nhân và theo dõi triệu chứng thần kinh tự chủ.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 6: Glycemic Goals and Hypoglycemia (< 70 mg/dL).",
    },
    # --- Biomarker (10) ---
    {
        "id": "BIO_GLUCOSE_NORMAL",
        "label": "Biomarker",
        "name": "Glucose huyết tương bình thường (< 100 mg/dL)",
        "description": "Chỉ số đường huyết lúc đói dưới 100 mg/dL (< 5.6 mmol/L) nằm trong giới hạn sinh lý bình thường theo ADA/WHO.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Table 2.2: Normal Fasting Plasma Glucose < 100 mg/dL.",
    },
    {
        "id": "BIO_GLUCOSE_IFG",
        "label": "Biomarker",
        "name": "Glucose ngưỡng tiền đái tháo đường (100–125 mg/dL)",
        "description": "Glucose huyết tương từ 100 đến 125 mg/dL (5.6–6.9 mmol/L) phản ánh rối loạn đường huyết đói (IFG) hoặc cần nghiệm pháp dung nạp glucose 2 giờ.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 2: Prediabetes Criteria (FPG 100–125 mg/dL).",
    },
    {
        "id": "BIO_GLUCOSE_DIABETIC",
        "label": "Biomarker",
        "name": "Glucose ngưỡng chẩn đoán đái tháo đường (>= 126 mg/dL)",
        "description": "Glucose huyết tương lúc đói >= 126 mg/dL (7.0 mmol/L) hoặc sau 2 giờ nghiệm pháp OGTT >= 200 mg/dL là ngưỡng cảnh báo cao Đái tháo đường.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Table 2.1: Criteria for the Diagnosis of Diabetes (FPG >= 126 mg/dL / 2h-PG >= 200 mg/dL).",
    },
    {
        "id": "BIO_GLUCOSE_SEVERE",
        "label": "Biomarker",
        "name": "Tăng đường huyết mức độ nặng (>= 160 mg/dL)",
        "description": "Glucose huyết tương tăng cao rõ rệt (>= 160–200 mg/dL), đòi hỏi bác sĩ đánh giá khẩn trương xét nghiệm HbA1c, đường huyết đói lặp lại và nguy cơ biến chứng cấp.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Đánh giá tăng đường huyết rõ rệt và chỉ định xét nghiệm khẳng định.",
    },
    {
        "id": "BIO_BP_DIASTOLIC_HIGH",
        "label": "Biomarker",
        "name": "Huyết áp tâm trương tăng (>= 90 mmHg)",
        "description": "Huyết áp tâm trương >= 90 mmHg phản ánh tăng sức cản mạch máu ngoại vi, tiêu chuẩn cảnh báo tăng huyết áp và gánh nặng tim mạch.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN & WHO HEARTS: Ngưỡng chẩn đoán tăng huyết áp tâm trương >= 90 mmHg.",
    },
    {
        "id": "BIO_BP_ELEVATED",
        "label": "Biomarker",
        "name": "Huyết áp tâm trương cận ngưỡng (80–89 mmHg)",
        "description": "Huyết áp tâm trương từ 80 đến 89 mmHg là vùng cận tăng huyết áp (Stage 1 theo ACC/AHA, cận ngưỡng theo Bộ Y tế), cần theo dõi sát và giảm muối.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 10: Blood Pressure Management Targets.",
    },
    {
        "id": "BIO_INSULIN_ELEVATED",
        "label": "Biomarker",
        "name": "Tăng Insulin máu sau 2 giờ (>= 150 mu U/mL)",
        "description": "Nồng độ insulin huyết thanh tăng cao (>= 150 mu U/mL) phản ánh tình trạng tăng tiết bù trừ do đề kháng insulin ngoại vi.",
        "source_id": "S2",
        "citation": "ADA Pathophysiology Consensus: Compensatory Hyperinsulinemia in Early Insulin Resistance.",
    },
    {
        "id": "BIO_INSULIN_LOW",
        "label": "Biomarker",
        "name": "Giảm tiết Insulin tương đối (< 30 mu U/mL khi đường huyết cao)",
        "description": "Insulin huyết thanh thấp trong bối cảnh đường huyết tăng cao gợi ý suy giảm chức năng tế bào beta đảo tụy hoặc thiếu hụt insulin.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 2: Beta-cell Dysfunction in Diabetes Progression.",
    },
    {
        "id": "BIO_SKINFOLD_THICK",
        "label": "Biomarker",
        "name": "Độ dày nếp gấp da cơ tam đầu tăng (>= 35 mm)",
        "description": "SkinThickness >= 35 mm phản ánh lượng mỡ dưới da tích lũy cao, liên quan mật thiết đến béo phì và giảm nhạy cảm insulin.",
        "source_id": "S3",
        "citation": "WHO Anthropometric Reference: Triceps Skinfold Thickness and Subcutaneous Adiposity.",
    },
    {
        "id": "BIO_BMI_HIGH",
        "label": "Biomarker",
        "name": "Chỉ số khối cơ thể BMI tăng (>= 25 kg/m²)",
        "description": "Chỉ số BMI từ 25 kg/m² trở lên biểu thị tình trạng thừa cân hoặc béo phì, tương quan thuận với nguy cơ ĐTĐ típ 2.",
        "source_id": "S3",
        "citation": "WHO Global Health Observatory: Body Mass Index (BMI) Cutoff >= 25 kg/m².",
    },
    # --- RiskFactor (8) ---
    {
        "id": "RF_OVERWEIGHT",
        "label": "RiskFactor",
        "name": "Thừa cân (BMI 25.0–29.9 kg/m²)",
        "description": "Tình trạng thừa cân làm tăng tải chuyển hóa và đề kháng insulin; ở người châu Á nguy cơ chuyển hóa xuất hiện ngay từ BMI >= 23 kg/m².",
        "source_id": "S3",
        "citation": "WHO & Bộ Y tế VN: Phân loại thừa cân và khuyến cáo sàng lọc ĐTĐ ở BMI >= 23–25 kg/m².",
    },
    {
        "id": "RF_OBESE_BMI",
        "label": "RiskFactor",
        "name": "Béo phì (BMI >= 30.0 kg/m²)",
        "description": "BMI >= 30 kg/m² là yếu tố nguy cơ mạnh hàng đầu gây kháng insulin, hội chứng chuyển hóa và đái tháo đường típ 2.",
        "source_id": "S3",
        "citation": "WHO Classification: Obesity BMI >= 30.0 kg/m² as Primary Risk Factor for T2D.",
    },
    {
        "id": "RF_FAMILY_HISTORY_DPF",
        "label": "RiskFactor",
        "name": "Nguy cơ di truyền gia đình cao (DPF >= 0.8)",
        "description": "Chỉ số DiabetesPedigreeFunction >= 0.8 biểu thị mật độ tiền sử gia đình mắc đái tháo đường cao, làm tăng rõ rệt tính nhạy cảm di truyền.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 2: First-Degree Family History Risk Factor for Diabetes.",
    },
    {
        "id": "RF_FAMILY_HISTORY_MOD",
        "label": "RiskFactor",
        "name": "Tiền sử gia đình mức trung bình (DPF 0.5–0.79)",
        "description": "Chỉ số DiabetesPedigreeFunction trung bình (0.5–0.79) cho thấy có yếu tố nền tảng gia đình cần kết hợp theo dõi định kỳ.",
        "source_id": "S2",
        "citation": "ADA Screening Risk Assessment: Familial Aggregation in Type 2 Diabetes.",
    },
    {
        "id": "RF_HIGH_PARITY",
        "label": "RiskFactor",
        "name": "Mang thai nhiều lần (Pregnancies >= 4)",
        "description": "Số lần mang thai nhiều (>= 4 lần) có liên quan đến tích lũy thay đổi chuyển hóa thai kỳ, tăng cân sau sinh và nguy cơ đái tháo đường.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Yếu tố nguy cơ sản khoa và sàng lọc Đái tháo đường ở phụ nữ.",
    },
    {
        "id": "RF_AGE_45_PLUS",
        "label": "RiskFactor",
        "name": "Tuổi trung niên và cao tuổi (Age >= 45)",
        "description": "Từ 45 tuổi trở lên, chức năng tế bào beta suy giảm dần và khối cơ giảm khiến tỷ lệ mắc tiền đái tháo đường và ĐTĐ típ 2 tăng mạnh.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 2: Universal Screening Recommended Starting at Age 35–45.",
    },
    {
        "id": "RF_SEDENTARY_METABOLIC",
        "label": "RiskFactor",
        "name": "Tích tụ mỡ dưới da và lối sống ít vận động",
        "description": "Tích tụ mỡ ngoại vi/trung tâm kết hợp ít hoạt động thể lực làm giảm hấp thu glucose qua kênh GLUT4 ở cơ vân.",
        "source_id": "S3",
        "citation": "WHO Global Recommendations on Physical Activity for Health & NCD Prevention.",
    },
    {
        "id": "RF_PRIOR_GDM_RISK",
        "label": "RiskFactor",
        "name": "Nguy cơ rối loạn đường huyết liên quan thai kỳ",
        "description": "Phụ nữ mang thai nhiều lần hoặc có tiền sử đái tháo đường thai kỳ có nguy cơ cao mắc ĐTĐ típ 2 trong vòng 5–10 năm.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN & ADA: Theo dõi sau sinh và tầm soát định kỳ mỗi 1–3 năm.",
    },
    # --- Complication (8) ---
    {
        "id": "COMP_CVD",
        "label": "Complication",
        "name": "Biến chứng tim mạch (Bệnh mạch vành, Đột quỵ)",
        "description": "Tăng đường huyết và tăng huyết áp mạn tính thúc đẩy xơ vữa động mạch lớn, nhồi máu cơ tim, suy tim và đột quỵ.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 10: Atherosclerotic Cardiovascular Disease (ASCVD) in Diabetes.",
    },
    {
        "id": "COMP_NEPHROPATHY",
        "label": "Complication",
        "name": "Bệnh thận đái tháo đường (Diabetic Nephropathy)",
        "description": "Tổn thương cầu thận do tăng đường huyết và tăng huyết áp kéo dài, biểu hiện qua albumin niệu và giảm mức lọc cầu thận (eGFR).",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Tầm soát và quản lý biến chứng thận đái tháo đường.",
    },
    {
        "id": "COMP_RETINOPATHY",
        "label": "Complication",
        "name": "Bệnh võng mạc đái tháo đường (Diabetic Retinopathy)",
        "description": "Tổn thương vi mạch võng mạc do tăng đường huyết kéo dài, là nguyên nhân hàng đầu gây suy giảm thị lực và mù lòa ở người trưởng thành.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Khám đáy mắt định kỳ phát hiện bệnh võng mạc.",
    },
    {
        "id": "COMP_NEUROPATHY",
        "label": "Complication",
        "name": "Bệnh thần kinh ngoại biên đái tháo đường",
        "description": "Tổn thương sợi thần kinh ngoại vi gây tê bì, dị cảm hoặc mất cảm giác bảo vệ ở bàn chân và chi dưới.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 12: Diabetic Neuropathy Screening.",
    },
    {
        "id": "COMP_DIABETIC_FOOT",
        "label": "Complication",
        "name": "Biến chứng bàn chân đái tháo đường",
        "description": "Hệ quả phối hợp giữa bệnh thần kinh ngoại biên và bệnh mạch máu ngoại biên dẫn đến loét, nhiễm trùng bàn chân.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Chăm sóc và dự phòng loét bàn chân đái tháo đường.",
    },
    {
        "id": "COMP_MICROANGIOPATHY",
        "label": "Complication",
        "name": "Tổn thương vi mạch toàn thân",
        "description": "Stress oxy hóa do đường huyết cao gây dày màng đáy mao mạch ở mắt, thận và hệ thần kinh.",
        "source_id": "S3",
        "citation": "WHO PEN Protocol: Prevention of Microvascular Complications in Diabetes.",
    },
    {
        "id": "COMP_DKA_HHS",
        "label": "Complication",
        "name": "Biến chứng cấp tăng đường huyết (DKA / HHS)",
        "description": "Tăng đường huyết nặng kèm thiếu hụt insulin tương đối/tuyệt đối có thể dẫn đến nhiễm toan ceton (DKA) hoặc tăng áp lực thẩm thấu (HHS).",
        "source_id": "S2",
        "citation": "ADA Hyperglycemic Crises Consensus: DKA and HHS Recognition and Referral.",
    },
    {
        "id": "COMP_PREECLAMPSIA",
        "label": "Complication",
        "name": "Biến chứng tăng huyết áp và tiền sản giật thai kỳ",
        "description": "Tăng đường huyết và huyết áp cao ở phụ nữ mang thai làm tăng nguy cơ tiền sản giật, thai to và biến chứng chu sinh.",
        "source_id": "S3",
        "citation": "WHO Recommendations on Antenatal Care: Gestational Hypertension and GDM Risks.",
    },
    # --- Intervention (10) ---
    {
        "id": "INT_NUTRITION_MNT",
        "label": "Intervention",
        "name": "Can thiệp dinh dưỡng trị liệu (Medical Nutrition Therapy)",
        "description": "Xây dựng chế độ ăn cân bằng, giảm đường đơn và tinh bột tinh chế, tăng chất xơ hòa tan, rau xanh và chất béo không bão hòa.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 5: Facilitating Positive Health Behaviors and Nutrition Therapy.",
    },
    {
        "id": "INT_PHYSICAL_ACTIVITY",
        "label": "Intervention",
        "name": "Vận động thể lực >= 150 phút/tuần",
        "description": "Tập luyện hiếu khí cường độ trung bình tối thiểu 150 phút/tuần kết hợp 2–3 buổi kháng lực giúp cải thiện rõ rệt độ nhạy insulin.",
        "source_id": "S3",
        "citation": "WHO Physical Activity Guidelines & ADA Section 5: >= 150 min/week Moderate Exercise.",
    },
    {
        "id": "INT_WEIGHT_MANAGEMENT",
        "label": "Intervention",
        "name": "Quản lý cân nặng (Giảm 5–7% trọng lượng cơ thể)",
        "description": "Giảm từ 5% đến 7% cân nặng ban đầu ở người thừa cân/béo phì giúp giảm đáng kể tỷ lệ tiến triển từ tiền ĐTĐ sang ĐTĐ típ 2.",
        "source_id": "S2",
        "citation": "ADA Diabetes Prevention Program (DPP): 5–7% Weight Loss Target.",
    },
    {
        "id": "INT_GLUCOSE_MONITORING",
        "label": "Intervention",
        "name": "Theo dõi đường huyết và xét nghiệm HbA1c định kỳ",
        "description": "Thực hiện xét nghiệm đường huyết lúc đói (FPG), HbA1c hoặc nghiệm pháp OGTT định kỳ để đánh giá diễn tiến chuyển hóa.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Theo dõi đường huyết đói và HbA1c mỗi 3–6 tháng.",
    },
    {
        "id": "INT_BP_CONTROL",
        "label": "Intervention",
        "name": "Kiểm soát huyết áp và giảm muối (< 5g/ngày)",
        "description": "Theo dõi huyết áp tại nhà, hạn chế natri (< 5g muối/ngày theo WHO), quản lý stress để bảo vệ tim mạch và cầu thận.",
        "source_id": "S3",
        "citation": "WHO SHAKE Technical Package & HEARTS: Salt Reduction < 5g/day and BP Control.",
    },
    {
        "id": "INT_COMPLICATION_SCREENING",
        "label": "Intervention",
        "name": "Tầm soát định kỳ biến chứng mắt, thận, bàn chân",
        "description": "Khám đáy mắt, xét nghiệm tỷ số albumin/creatinin niệu (ACR), ước tính eGFR và kiểm tra bàn chân hằng năm.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Quy trình tầm soát biến chứng mạn tính ĐTĐ.",
    },
    {
        "id": "INT_SPECIALIST_CONSULT",
        "label": "Intervention",
        "name": "Khám bác sĩ chuyên khoa Nội tiết khẳng định chẩn đoán",
        "description": "Khi có dấu hiệu nghi ngờ hoặc mâu thuẫn chỉ số, người bệnh cần được bác sĩ chuyên khoa khám và làm xét nghiệm chuẩn xác nhận.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Quy trình chuyển tuyến và khẳng định chẩn đoán lâm sàng.",
    },
    {
        "id": "INT_DSMES_EDUCATION",
        "label": "Intervention",
        "name": "Giáo dục tự quản lý đái tháo đường (DSMES)",
        "description": "Trang bị kiến thức tự theo dõi đường huyết, nhận biết dấu hiệu cảnh báo tăng/hạ đường huyết và duy trì tuân thủ lâu dài.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 5: Diabetes Self-Management Education and Support (DSMES).",
    },
    {
        "id": "INT_CLINICAL_PHARMACOTHERAPY",
        "label": "Intervention",
        "name": "Đánh giá chỉ định điều trị nội khoa bởi bác sĩ (Không tự kê đơn)",
        "description": "Bác sĩ chuyên khoa sẽ cân nhắc phác đồ phù hợp (nếu đủ tiêu chuẩn chẩn đoán) dựa trên chức năng thận, tim mạch; hệ thống tuyệt đối không tự kê đơn thuốc.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Nguyên tắc cá thể hóa điều trị thuốc bởi bác sĩ chuyên khoa.",
    },
    {
        "id": "INT_PRENATAL_SCREENING",
        "label": "Intervention",
        "name": "Sàng lọc và theo dõi đường huyết thai kỳ & hậu sản",
        "description": "Đánh giá nghiệm pháp dung nạp glucose ở phụ nữ có nguy cơ sản khoa cao và tái kiểm tra đường huyết sau sinh 4–12 tuần.",
        "source_id": "S1",
        "citation": "Bộ Y tế VN (QĐ 5481/QĐ-BYT): Quản lý và tái đánh giá sau đái tháo đường thai kỳ.",
    },
    # --- Guideline (5) ---
    {
        "id": "GL_MOH_VN_SCREENING",
        "label": "Guideline",
        "name": "Hướng dẫn Bộ Y tế Việt Nam (QĐ 5481/QĐ-BYT)",
        "description": "Chuẩn quốc gia hướng dẫn sàng lọc đối tượng nguy cơ cao, chẩn đoán xác định bằng FPG/OGTT/HbA1c và quản lý toàn diện ĐTĐ típ 2.",
        "source_id": "S1",
        "citation": "Bộ Y tế Việt Nam (2020) - Quyết định 5481/QĐ-BYT.",
    },
    {
        "id": "GL_ADA_DIAGNOSIS",
        "label": "Guideline",
        "name": "Tiêu chuẩn ADA: Chẩn đoán và Phân tầng nguy cơ",
        "description": "Quy định ngưỡng đường huyết lúc đói, 2 giờ OGTT, HbA1c và tiêu chí tầm soát theo tuổi (>= 35–45), BMI và tiền sử gia đình.",
        "source_id": "S2",
        "citation": "ADA Standards of Care in Diabetes - Section 2: Diagnosis and Classification.",
    },
    {
        "id": "GL_ADA_LIFESTYLE",
        "label": "Guideline",
        "name": "Tiêu chuẩn ADA: Phòng ngừa và Thay đổi lối sống",
        "description": "Khuyến cáo chương trình thay đổi lối sống cấu trúc (giảm 5–7% cân nặng, vận động >= 150 phút/tuần) giúp giảm 58% nguy cơ tiến triển từ tiền ĐTĐ.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 3: Prevention or Delay of Diabetes.",
    },
    {
        "id": "GL_WHO_NCD_PEN",
        "label": "Guideline",
        "name": "Khuyến cáo WHO PEN về Bệnh không lây nhiễm",
        "description": "Gói can thiệp thiết yếu cho tuyến y tế cơ sở về kiểm soát đường huyết, huyết áp, cân nặng và tư vấn hành vi giảm nguy cơ.",
        "source_id": "S3",
        "citation": "WHO Package of Essential Noncommunicable (PEN) Disease Interventions.",
    },
    {
        "id": "GL_ADA_BP_LIPID",
        "label": "Guideline",
        "name": "Tiêu chuẩn ADA/WHO: Kiểm soát đa yếu tố Tim mạch - Huyết áp",
        "description": "Phối hợp kiểm soát đồng thời đường huyết, huyết áp và cân nặng để giảm tối đa biến cố tim mạch và bệnh thận ở người nguy cơ cao.",
        "source_id": "S2",
        "citation": "ADA Standards of Care - Section 10 & WHO HEARTS Technical Package.",
    },
]

# 55 quan hệ có hướng (INDICATES, INCREASES_RISK_OF, CAUSES, MANAGED_BY, RECOMMENDED_FOR)
RELATIONS: list[dict[str, str]] = [
    # Biomarker -> Condition (INDICATES) [11]
    {
        "start": "BIO_GLUCOSE_DIABETIC",
        "type": "INDICATES",
        "end": "COND_T2D",
        "description": "Glucose >= 126 mg/dL (hoặc 2h OGTT >= 200 mg/dL) chỉ điểm mạnh nguy cơ Đái tháo đường típ 2.",
    },
    {
        "start": "BIO_GLUCOSE_SEVERE",
        "type": "INDICATES",
        "end": "COND_T2D",
        "description": "Tăng đường huyết >= 160 mg/dL cảnh báo cao tình trạng Đái tháo đường cần xác nhận khẩn.",
    },
    {
        "start": "BIO_GLUCOSE_IFG",
        "type": "INDICATES",
        "end": "COND_PREDIABETES",
        "description": "Glucose 100–125 mg/dL chỉ điểm trạng thái Tiền đái tháo đường.",
    },
    {
        "start": "BIO_GLUCOSE_NORMAL",
        "type": "INDICATES",
        "end": "GL_ADA_DIAGNOSIS",
        "description": "Glucose < 100 mg/dL nằm trong ngưỡng bình thường theo tiêu chuẩn ADA.",
    },
    {
        "start": "BIO_BP_DIASTOLIC_HIGH",
        "type": "INDICATES",
        "end": "COND_HYPERTENSION",
        "description": "Huyết áp tâm trương >= 90 mmHg chỉ điểm tình trạng Tăng huyết áp.",
    },
    {
        "start": "BIO_BP_ELEVATED",
        "type": "INDICATES",
        "end": "COND_METABOLIC_SYNDROME",
        "description": "Huyết áp cận ngưỡng 80–89 mmHg góp phần vào nguy cơ Hội chứng chuyển hóa.",
    },
    {
        "start": "BIO_INSULIN_ELEVATED",
        "type": "INDICATES",
        "end": "COND_INSULIN_RESISTANCE",
        "description": "Insulin huyết thanh >= 150 mu U/mL phản ánh tình trạng Kháng Insulin bù trừ.",
    },
    {
        "start": "BIO_INSULIN_LOW",
        "type": "INDICATES",
        "end": "COND_T2D",
        "description": "Insulin thấp khi đường huyết cao gợi ý suy giảm tế bào beta trong Đái tháo đường.",
    },
    {
        "start": "BIO_BMI_HIGH",
        "type": "INDICATES",
        "end": "COND_OBESITY",
        "description": "Chỉ số BMI tăng cao chỉ điểm nguy cơ thừa cân/béo phì.",
    },
    {
        "start": "BIO_SKINFOLD_THICK",
        "type": "INDICATES",
        "end": "RF_SEDENTARY_METABOLIC",
        "description": "Độ dày nếp gấp da cơ tam đầu >= 35 mm phản ánh tích tụ mỡ dưới da.",
    },
    {
        "start": "BIO_GLUCOSE_SEVERE",
        "type": "CAUSES",
        "end": "COMP_DKA_HHS",
        "description": "Tăng đường huyết mức độ nặng kéo dài có thể dẫn tới biến chứng cấp DKA/HHS.",
    },
    # RiskFactor & Condition -> Condition / Complication (INCREASES_RISK_OF) [14]
    {
        "start": "RF_OVERWEIGHT",
        "type": "INCREASES_RISK_OF",
        "end": "COND_INSULIN_RESISTANCE",
        "description": "Thừa cân làm tăng tình trạng đề kháng insulin ở mô ngoại vi.",
    },
    {
        "start": "RF_OVERWEIGHT",
        "type": "INCREASES_RISK_OF",
        "end": "COND_PREDIABETES",
        "description": "Thừa cân làm tăng nguy cơ tiến triển sang Tiền đái tháo đường.",
    },
    {
        "start": "RF_OBESE_BMI",
        "type": "INCREASES_RISK_OF",
        "end": "COND_OBESITY",
        "description": "BMI >= 30 kg/m² xác lập nhóm nguy cơ Béo phì lâm sàng.",
    },
    {
        "start": "RF_OBESE_BMI",
        "type": "INCREASES_RISK_OF",
        "end": "COND_T2D",
        "description": "Béo phì là yếu tố nguy cơ hàng đầu thúc đẩy Đái tháo đường típ 2.",
    },
    {
        "start": "RF_OBESE_BMI",
        "type": "INCREASES_RISK_OF",
        "end": "COND_METABOLIC_SYNDROME",
        "description": "Béo phì gắn liền với Hội chứng chuyển hóa.",
    },
    {
        "start": "RF_FAMILY_HISTORY_DPF",
        "type": "INCREASES_RISK_OF",
        "end": "COND_T2D",
        "description": "Chỉ số DPF >= 0.8 làm tăng mạnh nguy cơ mắc Đái tháo đường típ 2 do di truyền.",
    },
    {
        "start": "RF_FAMILY_HISTORY_MOD",
        "type": "INCREASES_RISK_OF",
        "end": "COND_PREDIABETES",
        "description": "Tiền sử gia đình mức trung bình làm tăng nhạy cảm mắc Tiền đái tháo đường.",
    },
    {
        "start": "RF_HIGH_PARITY",
        "type": "INCREASES_RISK_OF",
        "end": "COND_GDM",
        "description": "Mang thai nhiều lần (>= 4) làm tăng nguy cơ Đái tháo đường thai kỳ.",
    },
    {
        "start": "RF_PRIOR_GDM_RISK",
        "type": "INCREASES_RISK_OF",
        "end": "COND_T2D",
        "description": "Tiền sử rối loạn đường huyết thai kỳ làm tăng nguy cơ ĐTĐ típ 2 về sau.",
    },
    {
        "start": "RF_AGE_45_PLUS",
        "type": "INCREASES_RISK_OF",
        "end": "COND_T2D",
        "description": "Tuổi >= 45 làm tăng nguy cơ mắc Đái tháo đường típ 2 theo ADA/Bộ Y tế.",
    },
    {
        "start": "RF_SEDENTARY_METABOLIC",
        "type": "INCREASES_RISK_OF",
        "end": "COND_INSULIN_RESISTANCE",
        "description": "Lối sống ít vận động và tích tụ mỡ dưới da làm giảm nhạy cảm insulin.",
    },
    {
        "start": "COND_PREDIABETES",
        "type": "INCREASES_RISK_OF",
        "end": "COND_T2D",
        "description": "Tiền đái tháo đường không được can thiệp có nguy cơ cao tiến triển thành ĐTĐ típ 2.",
    },
    {
        "start": "COND_GDM",
        "type": "INCREASES_RISK_OF",
        "end": "COMP_PREECLAMPSIA",
        "description": "Đái tháo đường thai kỳ làm tăng nguy cơ tăng huyết áp thai kỳ và tiền sản giật.",
    },
    {
        "start": "COND_INSULIN_RESISTANCE",
        "type": "INCREASES_RISK_OF",
        "end": "COND_METABOLIC_SYNDROME",
        "description": "Kháng insulin là cơ chế trung tâm của Hội chứng chuyển hóa.",
    },
    # Condition -> Complication (CAUSES) [9]
    {
        "start": "COND_T2D",
        "type": "CAUSES",
        "end": "COMP_CVD",
        "description": "ĐTĐ típ 2 làm tăng gấp 2–4 lần nguy cơ biến chứng tim mạch và đột quỵ.",
    },
    {
        "start": "COND_T2D",
        "type": "CAUSES",
        "end": "COMP_NEPHROPATHY",
        "description": "Tăng đường huyết mạn tính gây tổn thương cầu thận và bệnh thận ĐTĐ.",
    },
    {
        "start": "COND_T2D",
        "type": "CAUSES",
        "end": "COMP_RETINOPATHY",
        "description": "Tăng đường huyết kéo dài gây tổn thương vi mạch võng mạc.",
    },
    {
        "start": "COND_T2D",
        "type": "CAUSES",
        "end": "COMP_NEUROPATHY",
        "description": "Đái tháo đường kéo dài gây tổn thương dây thần kinh ngoại biên.",
    },
    {
        "start": "COND_T2D",
        "type": "CAUSES",
        "end": "COMP_MICROANGIOPATHY",
        "description": "Rối loạn chuyển hóa glucose gây tổn thương vi mạch toàn thân.",
    },
    {
        "start": "COMP_NEUROPATHY",
        "type": "CAUSES",
        "end": "COMP_DIABETIC_FOOT",
        "description": "Mất cảm giác bảo vệ do thần kinh ngoại biên dễ dẫn đến loét bàn chân ĐTĐ.",
    },
    {
        "start": "COND_HYPERTENSION",
        "type": "CAUSES",
        "end": "COMP_CVD",
        "description": "Tăng huyết áp thúc đẩy suy tim, bệnh mạch vành và tai biến mạch máu não.",
    },
    {
        "start": "COND_HYPERTENSION",
        "type": "CAUSES",
        "end": "COMP_NEPHROPATHY",
        "description": "Tăng huyết áp phối hợp đường huyết cao làm suy giảm nhanh chức năng thận.",
    },
    {
        "start": "COND_OBESITY",
        "type": "CAUSES",
        "end": "COND_INSULIN_RESISTANCE",
        "description": "Béo phì tiết cytokine viêm gây đề kháng insulin trực tiếp.",
    },
    # Condition / Complication -> Intervention (MANAGED_BY) [12]
    {
        "start": "COND_T2D",
        "type": "MANAGED_BY",
        "end": "INT_SPECIALIST_CONSULT",
        "description": "Nghi ngờ ĐTĐ típ 2 cần khám bác sĩ Nội tiết khẳng định chẩn đoán.",
    },
    {
        "start": "COND_T2D",
        "type": "MANAGED_BY",
        "end": "INT_GLUCOSE_MONITORING",
        "description": "ĐTĐ cần theo dõi đường huyết và HbA1c định kỳ.",
    },
    {
        "start": "COND_T2D",
        "type": "MANAGED_BY",
        "end": "INT_COMPLICATION_SCREENING",
        "description": "ĐTĐ cần tầm soát định kỳ đáy mắt, chức năng thận và bàn chân.",
    },
    {
        "start": "COND_T2D",
        "type": "MANAGED_BY",
        "end": "INT_CLINICAL_PHARMACOTHERAPY",
        "description": "Mọi chỉ định thuốc điều trị ĐTĐ phải do bác sĩ chuyên khoa quyết định.",
    },
    {
        "start": "COND_T2D",
        "type": "MANAGED_BY",
        "end": "INT_DSMES_EDUCATION",
        "description": "Người bệnh cần giáo dục tự quản lý bệnh đái tháo đường (DSMES).",
    },
    {
        "start": "COND_PREDIABETES",
        "type": "MANAGED_BY",
        "end": "INT_NUTRITION_MNT",
        "description": "Tiền đái tháo đường được kiểm soát hiệu quả bằng dinh dưỡng trị liệu.",
    },
    {
        "start": "COND_PREDIABETES",
        "type": "MANAGED_BY",
        "end": "INT_PHYSICAL_ACTIVITY",
        "description": "Vận động >= 150 phút/tuần giúp đảo ngược hoặc làm chậm Tiền đái tháo đường.",
    },
    {
        "start": "COND_OBESITY",
        "type": "MANAGED_BY",
        "end": "INT_WEIGHT_MANAGEMENT",
        "description": "Béo phì được quản lý trọng tâm qua mục tiêu giảm 5–7% cân nặng bền vững.",
    },
    {
        "start": "COND_HYPERTENSION",
        "type": "MANAGED_BY",
        "end": "INT_BP_CONTROL",
        "description": "Tăng huyết áp cần kiểm soát huyết áp, giảm muối và theo dõi tim mạch.",
    },
    {
        "start": "COND_GDM",
        "type": "MANAGED_BY",
        "end": "INT_PRENATAL_SCREENING",
        "description": "Đái tháo đường thai kỳ cần sàng lọc chặt chẽ trong thai kỳ và sau sinh.",
    },
    {
        "start": "COND_INSULIN_RESISTANCE",
        "type": "MANAGED_BY",
        "end": "INT_PHYSICAL_ACTIVITY",
        "description": "Vận động cơ vân cải thiện trực tiếp nhạy cảm insulin.",
    },
    {
        "start": "COND_HYPOGLYCEMIA",
        "type": "MANAGED_BY",
        "end": "INT_GLUCOSE_MONITORING",
        "description": "Đường huyết thấp cần theo dõi sát triệu chứng và kiểm tra lại đường huyết.",
    },
    # Guideline -> Intervention / Condition (RECOMMENDED_FOR) [9]
    {
        "start": "GL_MOH_VN_SCREENING",
        "type": "RECOMMENDED_FOR",
        "end": "INT_SPECIALIST_CONSULT",
        "description": "Bộ Y tế VN khuyến cáo chuyển khám chuyên khoa để khẳng định chẩn đoán FPG/OGTT/HbA1c.",
    },
    {
        "start": "GL_MOH_VN_SCREENING",
        "type": "RECOMMENDED_FOR",
        "end": "INT_COMPLICATION_SCREENING",
        "description": "Bộ Y tế VN khuyến cáo tầm soát định kỳ mắt, thận, bàn chân cho nhóm nguy cơ/ĐTĐ.",
    },
    {
        "start": "GL_ADA_DIAGNOSIS",
        "type": "RECOMMENDED_FOR",
        "end": "INT_GLUCOSE_MONITORING",
        "description": "ADA khuyến cáo xét nghiệm lặp lại đường huyết và HbA1c định kỳ ở người >= 45 tuổi hoặc có yếu tố nguy cơ.",
    },
    {
        "start": "GL_ADA_LIFESTYLE",
        "type": "RECOMMENDED_FOR",
        "end": "INT_WEIGHT_MANAGEMENT",
        "description": "ADA khuyến cáo mục tiêu giảm 5–7% cân nặng cho người tiền đái tháo đường thừa cân/béo phì.",
    },
    {
        "start": "GL_ADA_LIFESTYLE",
        "type": "RECOMMENDED_FOR",
        "end": "INT_NUTRITION_MNT",
        "description": "ADA khuyến cáo dinh dưỡng trị liệu cá thể hóa kiểm soát carbohydrate và chất xơ.",
    },
    {
        "start": "GL_WHO_NCD_PEN",
        "type": "RECOMMENDED_FOR",
        "end": "INT_PHYSICAL_ACTIVITY",
        "description": "WHO PEN khuyến cáo tối thiểu 150 phút vận động thể lực cường độ trung bình mỗi tuần.",
    },
    {
        "start": "GL_WHO_NCD_PEN",
        "type": "RECOMMENDED_FOR",
        "end": "INT_BP_CONTROL",
        "description": "WHO PEN khuyến cáo giảm muối < 5g/ngày và theo dõi huyết áp thường quy.",
    },
    {
        "start": "GL_ADA_BP_LIPID",
        "type": "RECOMMENDED_FOR",
        "end": "COMP_CVD",
        "description": "Hướng dẫn đa yếu tố ADA/WHO giúp phòng ngừa biến chứng tim mạch ở người nguy cơ cao.",
    },
    {
        "start": "GL_ADA_LIFESTYLE",
        "type": "RECOMMENDED_FOR",
        "end": "INT_DSMES_EDUCATION",
        "description": "ADA khuyến cáo giáo dục tự quản lý DSMES nhằm nâng cao tuân thủ điều trị.",
    },
]


def validate_kb_integrity() -> None:
    """Xác thực toàn vẹn cấu trúc 49 nodes và 55 relations của Knowledge Graph."""
    assert len(NODES) == 49, f"Yêu cầu đúng 49 nodes, hiện có {len(NODES)}"
    assert len(RELATIONS) == 55, f"Yêu cầu đúng 55 relations, hiện có {len(RELATIONS)}"

    node_ids: set[str] = set()
    for node in NODES:
        nid = node["id"]
        assert nid not in node_ids, f"Trùng id node: {nid}"
        node_ids.add(nid)
        assert node["label"] in VALID_NODE_LABELS, f"Nhãn không hợp lệ: {node['label']}"
        assert node["source_id"] in SOURCES, f"source_id không hợp lệ ở {nid}: {node['source_id']}"
        assert str(node["citation"]).strip(), f"Thiếu citation ở node {nid}"

    seen_edges: set[tuple[str, str, str]] = set()
    for rel in RELATIONS:
        assert rel["start"] in node_ids, f"Thiếu node nguồn: {rel['start']}"
        assert rel["end"] in node_ids, f"Thiếu node đích: {rel['end']}"
        assert rel["type"] in VALID_RELATION_TYPES, f"Loại quan hệ không hợp lệ: {rel['type']}"
        edge_key = (rel["start"], rel["type"], rel["end"])
        assert edge_key not in seen_edges, f"Trùng cạnh: {edge_key}"
        seen_edges.add(edge_key)


validate_kb_integrity()
