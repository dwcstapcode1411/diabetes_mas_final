# BÁO CÁO KỸ THUẬT DỰ ÁN (PROJECT V2)

**Đề tài:** Xây dựng Hệ Đa Tác Tử Hỗ trợ Sàng lọc Nguy cơ Bệnh Đái tháo đường kết hợp Deep Learning Hiệu chỉnh Xác suất, Luật Lâm sàng, Knowledge Graph Hybrid RAG và Học tăng cường Mô phỏng (`diabetes_mas_final`)

---

## CHƯƠNG 1. GIỚI THIỆU & ĐẶT VẤN ĐỀ

### 1.1. Bối cảnh và động lực nghiên cứu
Đái tháo đường (Diabetes Mellitus) là một trong những bệnh mạn tính không lây nhiễm có tốc độ gia tăng nhanh và gây gánh nặng lớn lên hệ thống y tế toàn cầu [S2][S3]. Trong thực hành sàng lọc ban đầu, các mô hình học máy truyền thống và mạng nơ-ron sâu (Deep Learning) thường hoạt động như một "hộp đen" (black-box): chỉ xuất ra xác suất dự đoán mà thiếu căn cứ y khoa đối chiếu, dễ mất độ tin cậy khi dữ liệu đầu vào thiếu hoặc mang đặc trưng bất thường, và không có cơ chế tự phát hiện mâu thuẫn với các hướng dẫn lâm sàng chuẩn hóa.

### 1.2. Giải pháp theo kiến trúc Project v2
Dự án `diabetes_mas_final` triển khai kiến trúc **Hệ Đa Tác Tử (Multi-Agent System — 7 Agents)** giao tiếp chuẩn hóa qua gói tin `AgentMessage` (`schemas.py`, phiên bản `2.0`), giải quyết đồng thời 4 yêu cầu cốt lõi của một hệ hỗ trợ quyết định lâm sàng an toàn:
1. **Kiểm soát chặt chất lượng dữ liệu đầu vào & chống rò rỉ dữ liệu** (`PatientDataAgent` + `features.py`).
2. **Dự đoán định lượng có hiệu chỉnh xác suất & giải thích đóng góp đặc trưng** (`PredictionDLAgent` sử dụng `MLPClassifier` có `early_stopping=True`, hiệu chỉnh Isotonic, tối ưu ngưỡng OOF CV và auto cold-start safety).
3. **Đối chiếu minh bạch với luật lâm sàng & Hybrid RAG có trích dẫn nguồn chuẩn** (`RuleBasedAgent` + `KGRAGAgent` kết hợp Neo4j Cypher/NetworkX với mở rộng từ đồng nghĩa song ngữ Việt–Anh trên tài liệu `kb/medical_docs/*.txt` thuộc 3 nguồn `[S1]` Bộ Y tế Việt Nam, `[S2]` ADA Standards of Care, `[S3]` WHO).
4. **Cơ chế an toàn lâm sàng chủ động (`needs_human_review`) & tách biệt hoàn toàn tác tử RL nhắc lịch** (`ExplanationAgent`, `MonitoringAgent` an toàn đa luồng, `RLSimulationAgent`, `CoordinatorAgent`).

### 1.3. Nguyên tắc an toàn y khoa và phạm vi hệ thống
- Hệ thống đóng vai trò **hỗ trợ sàng lọc nguy cơ và cung cấp thông tin tham khảo**, tuyệt đối **không thay thế chẩn đoán của bác sĩ**.
- Hệ thống **tuyệt đối không tự ý kê đơn thuốc**.
- Mọi trường hợp có mâu thuẫn giữa mô hình học máy và ngưỡng lâm sàng (cả âm tính giả lẫn dương tính giả) đều kích hoạt cờ cảnh báo đỏ `needs_human_review = True` để bác sĩ trực tiếp xem xét và chỉ định xét nghiệm khẳng định (Glucose lúc đói FPG, nghiệm pháp OGTT 2 giờ, HbA1c).

---

## CHƯƠNG 2. DỮ LIỆU THỰC NGHIỆM & KỸ THUẬT ĐẶC TRƯNG

### 2.1. Tổng quan bộ dữ liệu thực tế (`data/diabetes_dataset.csv`)
Bộ dữ liệu sử dụng là tập dữ liệu **Pima Indians Diabetes** lưu tại `data/diabetes_dataset.csv`, gồm **768 mẫu** và **9 cột** (8 đặc trưng đầu vào + 1 biến mục tiêu nhị phân `Outcome`):
- Phân bố nhãn mục tiêu `Outcome`:
  - `Outcome = 0` (Không mắc đái tháo đường): **500 mẫu** (`65.10%`).
  - `Outcome = 1` (Mắc đái tháo đường): **268 mẫu** (`34.90%`).
- Không có giá trị `NULL`/`NaN` tường minh trong CSV gốc, tuy nhiên nhiều chỉ số lâm sàng không thể bằng `0` ở người sống lại được mã hóa bằng giá trị `0`.

### 2.2. Ánh xạ 8 đặc trưng thực tế và xử lý ngoại lai sinh học (`features.py`)
Module `features.py` ánh xạ chính xác 8 cột đầu vào thực tế vào `FEATURE_SPECS` / `FEATURE_COLUMNS` và định nghĩa khoảng giá trị sinh học hợp lệ `BIOLOGICAL_RANGES`:

| STT | Tên đặc trưng | Kiểu (`CSV`) | Đơn vị | Khoảng sinh học hợp lệ | Giá trị `0` có hợp lệ? | Số giá trị `0`/ngoại lai chuyển `NaN` |
| :-: | :--- | :--- | :--- | :---: | :---: | ---: |
| 1 | `Pregnancies` | `int64` | lần | `[0, 20]` | Có (`111` mẫu = 0) | `0` |
| 2 | `Glucose` | `int64` | mg/dL | `[20, 600]` | Không (`0` $\rightarrow$ `NaN`) | `5` |
| 3 | `BloodPressure` | `int64` | mmHg | `[20, 250]` | Không (`0` $\rightarrow$ `NaN`) | `35` |
| 4 | `SkinThickness` | `int64` | mm | `[1, 120]` | Không (`0` $\rightarrow$ `NaN`) | `227` |
| 5 | `Insulin` | `int64` | mu U/mL | `[1, 1500]` | Không (`0` $\rightarrow$ `NaN`) | `374` |
| 6 | `BMI` | `float64` | kg/m² | `[10, 100]` | Không (`0` $\rightarrow$ `NaN`) | `11` |
| 7 | `DiabetesPedigreeFunction` | `float64` | điểm | `[0, 5]` | Có (`0` mẫu = 0) | `0` |
| 8 | `Age` | `int64` | tuổi | `[1, 120]` | Không | `0` |

### 2.3. Cơ chế chống rò rỉ dữ liệu & kiểm định nhập liệu (`validate_patient_data`)
- **Chống rò rỉ dữ liệu (Data Leakage Prevention):** Hàm `extract_features_and_target()` trong `features.py` loại bỏ triệt để mọi cột thuộc tập `LEAKAGE_COLUMNS` (`Outcome`, `outcome`, `target`, `label`, `diabetes_stage`, `diabetes_risk_score`, `diagnosed_diabetes`, `risk_score`) trước khi trích xuất ma trận đặc trưng `X`.
- **Kiểm định đầu vào (`validate_patient_data(data: dict)`):**
  - Chặn `bool` (tránh lỗi `isinstance(True, int)` trong Python), chuỗi không parse được sang số, `NaN`, `Inf`/`-Inf`.
  - Bắt buộc giá trị nguyên cho `Pregnancies` và `Age`.
  - Kiểm tra đầy đủ 8 trường bắt buộc (khi `allow_missing=False`) và kiểm tra nằm trong khoảng `BIOLOGICAL_RANGES`, trả về danh sách lỗi chi tiết nếu vi phạm (ví dụ `BMI = 500`).

---

## CHƯƠNG 3. KIẾN TRÚC TỔNG THỂ HỆ ĐA TÁC TỬ & GIAO THỨC AGENTMESSAGE

### 3.1. Sơ đồ luồng xử lý của Hệ 7 Tác tử

```mermaid
flowchart TD
    User["Dữ liệu bệnh nhân (8 đặc trưng) + Mức tuân thủ + Câu hỏi"] --> Coord["CoordinatorAgent (Agent 7)"]
    Coord --> A1["1. PatientDataAgent (AgentMessage)"]
    A1 -- "validation_error" --> MonErr["MonitoringAgent (Lock) -> logs/audit.jsonl + HTTP 400"]
    A1 -- "ok" --> A2["2. PredictionDLAgent (MLP Calibrated + Feature Contributions)"]
    A2 --> A3["3. RuleBasedAgent (Luật ADA/WHO + Check mâu thuẫn)"]
    A3 --> A4["4. KGRAGAgent (Neo4j Cypher/NetworkX + Bilingual TF-IDF Docs)"]
    A4 --> A5["5. ExplanationAgent (Báo cáo tiếng Việt + [S1][S2][S3])"]
    A3 -. "Ngữ cảnh rủi ro tách biệt" .-> RL["RLSimulationAgent (Q-Learning 9 states x 5 actions)"]
    A5 --> Mon["6. MonitoringAgent (Sync Trace ms + Thread-Safe logs/audit.jsonl)"]
    RL --> Mon
    Mon --> Out["Kết quả 5 khối + Raw AgentMessages cho Flask API / Web UI"]
```

### 3.2. Chuẩn hóa giao thức `AgentMessage` (`schemas.py`)
Tất cả 7 tác tử giao tiếp qua lớp dữ liệu `AgentMessage` gồm đúng **6 trường** bắt buộc (`PROTOCOL_VERSION = "2.0"`):
- `request_id` (`str`): Mã định danh duy nhất cho phiên đánh giá (UUID).
- `agent` (`str`): Tên tác tử phát hành thông điệp.
- `status` (`str`): Trạng thái thực thi (`"ok"`, `"warning"`, `"validation_error"`).
- `payload` (`dict`): Dữ liệu đầu ra có cấu trúc, thuần JSON-serializable.
- `evidence` (`list[dict]`): Danh sách bằng chứng, quy tắc hoặc trích dẫn đính kèm.
- `version` (`str`): Phiên bản giao thức (`"2.0"`).

### 3.3. Nhiệm vụ của 7 Agents trong `agents.py`
1. **`PatientDataAgent`**: Gọi `validate_patient_data()` để xác thực miền sinh học 8 đặc trưng và phát hành `AgentMessage`.
2. **`PredictionDLAgent`**: Nạp `models/mlp_calibrated.joblib` (có **cold-start safety**: tự gọi `train_and_save_model()` nếu chưa có file `.joblib`), suy luận xác suất hiệu chỉnh, áp dụng ngưỡng tối ưu CV (`0.33`), phân tầng nguy cơ (`LOW` < 0.35, `MODERATE` 0.35–0.65, `HIGH` > 0.65) và tính mức độ đóng góp từng chỉ số so với trung vị tập train (`feature_contributions`).
3. **`RuleBasedAgent`**: Áp dụng bộ luật lâm sàng trên 8 đặc trưng, xuất `kb_ids` và kiểm tra mâu thuẫn DL–Rule để bật cờ `needs_human_review`.
4. **`KGRAGAgent`**: Thực hiện Hybrid RAG kết hợp truy vấn đường đi đồ thị (Neo4j Cypher hoặc `LocalGraphStore` NetworkX) và mở rộng từ đồng nghĩa song ngữ Việt–Anh (`_expand_bilingual_query`) trước khi chấm điểm TF-IDF Cosine trên các node KG và tài liệu `kb/medical_docs/*.txt`.
5. **`ExplanationAgent`**: Tổng hợp đóng góp đặc trưng DL, luật lâm sàng, đường đi đồ thị và trích đoạn tài liệu thành báo cáo tiếng Việt có trích dẫn `[S1]`, `[S2]`, `[S3]`, hiển thị cảnh báo đỏ khi có xung đột và khẳng định không tự kê đơn thuốc.
6. **`MonitoringAgent`**: Sử dụng `threading.Lock()` ở mức class đảm bảo ghi nối an toàn đa luồng (`record_audit`) xuống `logs/audit.jsonl`, đồng bộ `trace` và `total_duration_ms` giữa log file và phản hồi API.
7. **`CoordinatorAgent`**: Điều phối tuần tự quy trình và gắn khuyến nghị từ `RLSimulationAgent` vào khối `rl_simulation` tách biệt.

---

## CHƯƠNG 4. MÔ HÌNH HỌC SÂU HIỆU CHỈNH XÁC SUẤT & ĐỐI CHIẾU THỰC NGHIỆM

### 4.1. Kiến trúc Pipeline, Early Stopping và Threshold Tuning (`train_model.py`)
Dữ liệu sau khi chuyển các giá trị `0`/ngoại lai bất hợp lý thành `NaN` được chia theo tỷ lệ **80/20 phân tầng (stratified)** với `random_state = 42`:
- **Tập huấn luyện (`train`)**: **614 mẫu** (tỷ lệ dương tính: `34.85%`).
- **Tập kiểm thử (`test`)**: **154 mẫu** (`Outcome=1`: **54 mẫu** [`35.06%`], `Outcome=0`: **100 mẫu** [`64.94%`]).

Mô hình chính được đóng gói thành `sklearn.pipeline.Pipeline` (trên `scikit-learn 1.9.0`) và lưu tại `models/mlp_calibrated.joblib`:
1. `SimpleImputer(strategy='median')`: Điền khuyết `NaN` bằng trung vị tập train (tránh rò rỉ dữ liệu test).
2. `StandardScaler()`: Chuẩn hóa z-score cho mạng nơ-ron và hồi quy.
3. `CalibratedClassifierCV(MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=1000, early_stopping=True, n_iter_no_change=15, validation_fraction=0.15, random_state=42), method='isotonic', cv=3)`: Bật `early_stopping=True` và tăng `max_iter=1000` giúp mạng hội tụ ổn định, **loại bỏ hoàn toàn `ConvergenceWarning`** và chống overfitting.

**Tối ưu ngưỡng phân loại (`tune_classification_threshold`):** Quét dải ngưỡng từ `0.10` đến `0.90` (bước `0.01`) qua **5-fold Out-Of-Fold CV** trên tập train (không chạm tập test), chọn ngưỡng tối ưu hóa `(F1, Recall)`:
- **Ngưỡng tối ưu tìm được (`optimal_threshold`)**: **`0.33`** (`Validation F1 = 0.686508`, `Validation Recall = 0.808411`, `Validation Precision = 0.596552`, vượt trội so với ngưỡng mặc định `0.50` vốn chỉ đạt `F1 = 0.610256`, `Recall = 0.556075`).
- Metadata đầy đủ (`optimal_threshold`, `test_metrics`, `trained_at_utc`, `sklearn_version`, `feature_medians`, `permutation_importance`) được lưu tại `models/model_meta.json`.

### 4.2. Độ quan trọng đặc trưng (Permutation Importance — `models/model_meta.json`)
Đánh giá độ sụt giảm `ROC-AUC` trên tập test độc lập (`n = 154`, `n_repeats = 30`, `random_state = 42`):

| Hạng | Đặc trưng | Importance Mean (`ROC-AUC`) | Std | Trung vị tập train (`median`) |
| :-: | :--- | ---: | ---: | ---: |
| 1 | `Glucose` | `+0.118262` | `0.025994` | `117.0` |
| 2 | `BMI` | `+0.036494` | `0.015188` | `32.4` |
| 3 | `Age` | `+0.026549` | `0.007119` | `29.0` |
| 4 | `DiabetesPedigreeFunction` | `+0.024985` | `0.010154` | `0.3825` |
| 5 | `Pregnancies` | `+0.019633` | `0.008902` | `3.0` |
| 6 | `Insulin` | `+0.011040` | `0.008669` | `125.0` |
| 7 | `SkinThickness` | `+0.010389` | `0.006380` | `29.0` |
| 8 | `BloodPressure` | `+0.001395` | `0.004193` | `72.0` |

### 4.3. Kết quả đối chiếu 3 mô hình trên cùng tập Test (`models/model_comparison.json`)
Script `evaluate_models.py` đánh giá 3 mô hình trên **154 mẫu test** với ngưỡng tối ưu OOF CV của từng mô hình:

| Mô hình | Ngưỡng tối ưu | ROC-AUC | F1-score | Recall | Precision | Brier Score |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **MLP Calibrated** | **`0.33`** | `0.816111` | **`0.691176`** | **`0.870370`** | `0.573171` | `0.169394` |
| **RandomForestClassifier** | `0.44` | **`0.818056`** | `0.642857` | `0.666667` | **`0.620690`** | **`0.163164`** |
| **LogisticRegression** | `0.41` | `0.812963` | `0.592593` | `0.592593` | `0.592593` | `0.175420` |

**Nhận xét thực nghiệm:**
- Nhờ `early_stopping=True` và tối ưu ngưỡng OOF CV (`0.33`), **`MLP Calibrated`** đạt **F1-score cao nhất (`0.6912`)** và **Recall cao nhất (`87.04%`)** (so với `0.5905` F1 và `57.41%` Recall nếu giữ ngưỡng mặc định `0.50`), rất phù hợp cho bài toán sàng lọc y khoa ưu tiên hạn chế bỏ sót ca bệnh.
- `RandomForestClassifier` đạt `ROC-AUC` (`0.8181`) và `Brier Score` (`0.1632`) nhỉnh hơn nhẹ trên dữ liệu bảng cỡ nhỏ, trong khi `MLP Calibrated` giữ hiệu chỉnh xác suất tốt (`Brier Score = 0.1694`, tốt hơn `LogisticRegression` `0.1754`).

### 4.4. Thực nghiệm Ablation Study & Biểu đồ Hiệu chuẩn / Ngưỡng Quyết định (`evaluate_ablation.py`)
Nhằm chứng minh đóng góp định lượng của từng thành phần trong kiến trúc đa tác tử, script `evaluate_ablation.py` thực hiện 3 thực nghiệm Ablation Study (lưu tại `models/ablation_results.json`) và xuất 2 biểu đồ độ phân giải 300 DPI (`docs/figures/calibration_reliability.png`, `docs/figures/precision_recall_threshold.png`):

1. **Ablation 1 — Tác động của Hiệu chuẩn Isotonic & Tối ưu Ngưỡng (Test `n = 154`, `54` dương tính, `100` âm tính):**

| Cấu hình mô hình | Ngưỡng ($\tau$) | ROC-AUC | F1-score | Recall | Precision | Brier Score | FN (Bỏ sót) | FP |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. MLP Raw (Uncalibrated)** | `0.50` | `0.8193` | `0.5962` | `57.41%` | `62.00%` | `0.1661` | `23` | `19` |
| **B. MLP Calibrated (Isotonic)** | `0.50` | `0.8161` | `0.5905` | `57.41%` | `60.78%` | `0.1694` | `23` | `20` |
| **C. MLP Calibrated (Isotonic + Tuned)** | **`0.33`** | `0.8161` | **`0.6912`** | **`87.04%`** | `57.32%` | `0.1694` | **`7`** | `35` |

*Kết luận Ablation 1:* Tối ưu ngưỡng quyết định từ `0.50` xuống `0.33` tăng **F1-score thêm `+0.1007`** (`0.5905` $\rightarrow$ `0.6912`), tăng **Recall thêm `+29.63%`** (`57.41%` $\rightarrow$ `87.04%`) và **giảm 16 ca bỏ sót bệnh nhân (FN giảm 69.6%, từ `23` xuống còn `7` ca)**.

2. **Ablation 2 — Tác động của Cơ chế Kiểm soát Mâu thuẫn `DL + RuleBasedAgent` (Test `n = 154`):**
   - Tại ngưỡng tối ưu **`0.33`**: `DL Only` đạt `Recall = 87.04%` (`FN = 7`). `RuleBasedAgent` gắn cờ `needs_human_review = True` cho `27` ca biên/mâu thuẫn (trong đó có `1` ca `Glucose >= 140 mg/dL` bị DL đánh giá âm tính), bắt lại thêm `1` ca FN $\rightarrow$ **`Effective Recall = 88.89%`** (`FN` giảm tiếp từ `7` xuống `6`).
   - Tại ngưỡng tối ưu **`0.33`** (gồm Vùng bất định `[0.28, 0.38]`): `DL Only` đạt `Recall = 87.04%` (`FN = 7`), cơ chế mâu thuẫn & vùng bất định gắn cờ `35` ca và bắt lại **`2` ca FN** $\rightarrow$ **`Effective Recall = 90.74%`** (`+3.70%` Recall).
   - Tại ngưỡng mặc định **`0.50`**: `DL Only` đạt `Recall = 57.41%` (`FN = 23`), cơ chế mâu thuẫn bắt lại **`8` ca FN** $\rightarrow$ **`Effective Recall = 72.22%`** (`+14.81%` Recall).

3. **Ablation 3 — Tác động của Mở rộng Thuật ngữ Song ngữ Việt–Anh trong `KGRAGAgent` (`kb/synonyms_vi_en.json`, 10 câu hỏi lâm sàng tiếng Việt):**

| Chế độ `_expand_bilingual_query` | Avg Top-3 Doc Cosine | Avg EN Doc Cosine (`S2`/`S3`) | Số lượt truy xuất tài liệu EN (`S2`/`S3`) | Số câu hỏi truy xuất được EN |
| :--- | ---: | ---: | :---: | :---: |
| **Tắt (OFF)** | `0.1795` | `0.0091` | `1 / 30` | `1 / 10` |
| **Bật (ON)** | `0.1701` | **`0.1696`** (`+0.1605`, $\times 18.6$) | **`20 / 30`** (`+19`) | **`10 / 10`** (`+9`) |

4. **Ablation 4 — So sánh TF-IDF thuần vs Hybrid BM25 + RRF trên 10 câu hỏi triệu chứng đời thường tiếng Việt (v3.5):**

| Cấu hình Retrieval | Avg TF-IDF | Avg BM25 | Avg RRF ($k=60$) | Số lượt truy xuất tài liệu EN (`S2`/`S3`) | Số câu hỏi truy xuất được EN |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **TF-IDF thuần** | `0.1337` | `6.2144` | — | `1 / 30` | `1 / 10` |
| **Hybrid BM25 + TF-IDF + RRF** | **`0.1469`** | **`17.6871`** | **`0.032222`** | **`24 / 30`** (`+23`) | **`10 / 10`** (`+9`) |

*Kết luận Ablation 3 & 4:* Kết hợp từ điển y khoa + triệu chứng đời thường `kb/synonyms_vi_en.json` với **Okapi BM25 (`k1=1.5, b=0.75`) + TF-IDF Cosine + Reciprocal Rank Fusion (`k=60`)** nâng độ phủ truy xuất tài liệu chuẩn quốc tế tiếng Anh (`S2_ada_care.txt`, `S3_who_guidelines.txt`) lên **`10/10` câu hỏi (`24/30` đoạn trích)** ngay cả khi người dùng mô tả bằng triệu chứng đời thường (*"khát nước đi tiểu nhiều"*, *"tê bì chân tay"*, *"mờ mắt"*).

![Reliability Diagram](docs/figures/calibration_reliability.png)
![Precision-Recall-F1 vs Threshold](docs/figures/precision_recall_threshold.png)

---

## CHƯƠNG 5. ĐỒ THỊ TRI THỨC Y KHOA & CƠ CHẾ HYBRID RAG

### 5.1. Cấu trúc Đồ thị Tri thức (`kb/kb_data.py`)
Knowledge Graph y khoa được xây dựng với **49 thực thể (nodes)** và **55 quan hệ có hướng (relations)** bao phủ toàn diện 8 đặc trưng đầu vào và các biến chứng liên quan:
- **Phân bố 49 thực thể theo 6 nhóm (`label`):** `Condition` (`8`), `Biomarker` (`10`), `RiskFactor` (`8`), `Complication` (`8`), `Intervention` (`10`), `Guideline` (`5`).
- **Phân bố 49 thực thể theo 3 nguồn trích dẫn chuẩn (`source_id`):** `[S1]` Bộ Y tế VN (`16`), `[S2]` ADA Standards of Care (`22`), `[S3]` WHO (`11`).
- **Phân bố 55 quan hệ có hướng theo 5 loại:** `INCREASES_RISK_OF` (`14`), `MANAGED_BY` (`12`), `INDICATES` (`10`), `CAUSES` (`10`), `RECOMMENDED_FOR` (`9`).

### 5.2. Xuất Cypher, Tối ưu Neo4j & Circuit Breaker Fallback (`kb/load_kb.py`)
- `kb/build_cypher.py` xuất toàn bộ 49 nodes và 55 relations ra `kb/DB_diabet.cypher` dưới nhãn `:KBEntity:<Category>` với ràng buộc duy nhất `kb_entity_id`.
- `kb/load_kb.py` nạp dữ liệu lên Neo4j Desktop (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`).
- **Tối ưu truy vấn Neo4j (giảm 50% số truy vấn mỗi request):**
  1. Cache toàn bộ 49 nodes trong `self._cached_all_nodes` và lọc `seed_nodes` trực tiếp trong RAM thay vì gửi query `WHERE n.id IN $ids`.
  2. Xây dựng các chuỗi đường đi 1-hop (`NodeA -[REL]-> NodeB`) trực tiếp bằng Python từ kết quả `rel_records` thay vì chạy query `path_records_1hop` riêng.
  3. Chỉ giữ lại đúng **2 truy vấn Cypher trên mỗi request** (`rel_records` 1-hop và `path_records_2hop` 2-hop).
- **Circuit Breaker & `LocalGraphStore` (`NetworkX`):** Khi Neo4j ngắt kết nối hoặc timeout (`1.5s`), `KnowledgeGraphClient` tự động chuyển sang `LocalGraphStore` (`storage_mode = "local_fallback"`) và kích hoạt cửa sổ cooldown `30.0s` để các request kế tiếp đạt độ trễ mili-giây thay vì chờ TCP timeout lặp lại.

### 5.3. Truy xuất lai Hybrid RAG & Mở rộng từ đồng nghĩa song ngữ (`KGRAGAgent`)
Ví dụ 2 truy vấn Cypher chuẩn trên nhãn `:KBEntity` được `KnowledgeGraphClient` sử dụng cho mỗi phiên đánh giá:

```cypher
// Truy vấn 1: Lấy lân cận 1 bước và dựng đường đi 1-hop trong Python
MATCH (s:KBEntity)-[r]->(m:KBEntity)
WHERE s.id IN $ids OR m.id IN $ids
RETURN s {.id, .label, .name, .description, .source_id, .citation} AS start_node,
       type(r) AS rel_type, r.description AS rel_desc,
       m {.id, .label, .name, .description, .source_id, .citation} AS end_node;

// Truy vấn 2: Mở rộng đường đi suy luận 2 bước
MATCH (a:KBEntity)-[r1]->(b:KBEntity)-[r2]->(c:KBEntity)
WHERE a.id IN $ids AND a.id <> c.id
RETURN a.id AS aid, a.name AS aname, a.source_id AS asrc, type(r1) AS r1type,
       b.id AS bid, b.name AS bname, b.source_id AS bsrc, type(r2) AS r2type,
       c.id AS cid, c.name AS cname, c.source_id AS csrc
LIMIT 15;
```

Quy trình Hybrid RAG của `KGRAGAgent` kết hợp **Đồ thị Tri thức 2 lớp**:
1. **Lớp 1 — Đồ thị tri thức chuẩn (`:KBEntity`):** `49` nút thực thể và `55` quan hệ chuẩn (`S1`/`S2`/`S3`), sinh đường đi suy luận 1–2 bước (`NodeA -[REL1]-> NodeB -[REL2]-> NodeC`) và xếp hạng nút gốc (`+1.0`), lân cận 1 bước (`+0.5`), TF-IDF Cosine (`+0.25`).
2. **Lớp 2 — Bằng chứng Dịch tễ Cohort (`:CohortGroup`):** `12` phân tầng dịch tễ tính tự động từ `768` bệnh án thực tế trong `data/diabetes_dataset.csv` nối tới `:KBEntity` qua `20` quan hệ `-[:SUPPORTS_EVIDENCE]->` (tổng `75` quan hệ trên Neo4j AuraDB `83377747` và đồng bộ 100% trong `LocalGraphStore`), trả về `cohort_insights` (`sample_count`, `positive_count`, `prevalence_pct`) khớp hồ sơ bệnh nhân.
3. **Hybrid BM25 + TF-IDF + RRF & Từ điển song ngữ (`kb/synonyms_vi_en.json` — v3.5):** Mở rộng cả thuật ngữ lâm sàng lẫn triệu chứng đời thường tiếng Việt sang tiếng Anh, chạy song song **Okapi BM25 (`k1=1.5, b=0.75`)** thuần Python và **TF-IDF Cosine**, sau đó hợp nhất xếp hạng bằng **Reciprocal Rank Fusion (`RRF`, $k = 60$)** trên các node KG và 3 tệp tài liệu (`S1_byt_vn.txt`, `S2_ada_care.txt`, `S3_who_guidelines.txt`).

---

## CHƯƠNG 6. BỘ LUẬT LÂM SÀNG, PHÁT HIỆN MÂU THUẪN & GIẢI THÍCH AN TOÀN

### 6.1. Bộ luật lâm sàng ADA/WHO trên 8 đặc trưng (`RuleBasedAgent`)
- **`Glucose`**: $\ge 160$ mg/dL (`HIGH`), $126$–$159$ mg/dL (`HIGH`), $100$–$125$ mg/dL (`MODERATE`), $< 70$ mg/dL (`MODERATE`), $70$–$99$ mg/dL (`LOW`).
- **`BMI`**: $\ge 30$ kg/m² (`HIGH`), $25$–$29.9$ kg/m² (`MODERATE`).
- **`BloodPressure`**: $\ge 90$ mmHg (`HIGH`), $80$–$89$ mmHg (`MODERATE`).
- **`Insulin`**: $\ge 150$ mu U/mL (`MODERATE` — kháng insulin), $< 30$ mu U/mL khi `Glucose >= 126` (`HIGH` — suy giảm tế bào beta).
- **`SkinThickness`**: $\ge 35$ mm (`MODERATE`).
- **`DiabetesPedigreeFunction`**: $\ge 0.8$ (`MODERATE`), $0.5$–$0.79$ (`LOW`).
- **`Pregnancies`**: $\ge 4$ lần (`MODERATE` — nguy cơ GDM/hậu sản).
- **`Age`**: $\ge 45$ tuổi (`MODERATE`).

### 6.2. Cơ chế phát hiện mâu thuẫn DL–Rule, Vùng bất định & Phản thực XAI (v3.2)
Cờ `needs_human_review = True` được kích hoạt kèm lý do chi tiết (`conflict_reasons`) khi:
1. `Glucose >= 140` mg/dL (hoặc `>= 126` mg/dL) nhưng xác suất DL `< 0.35` (`LOW`).
2. `Glucose < 100` mg/dL và `BMI < 25` kg/m² nhưng xác suất DL `> 0.65` (`HIGH` — mâu thuẫn dương tính giả).
3. Phân tầng giữa `rule_risk_tier` và DL `risk_tier` chênh lệch 2 bậc (`LOW` vs `HIGH`).
4. **Vùng bất định cận ngưỡng (`Uncertainty Band`, v3.2):** Khi xác suất hiệu chuẩn rơi vào khoảng `[0.28, 0.38]` (`0.33 ± 0.05`), hệ thống đặt `borderline_uncertainty = True`, bật `needs_human_review = True` và yêu cầu bác sĩ thẩm định bổ sung `HbA1c`/`OGTT`.

Song song đó, `PredictionDLAgent.compute_minimal_counterfactual()` tính toán **Gợi ý Phản thực tối thiểu (Minimal Counterfactual XAI)** bằng 1 lượt truy vấn vectorized `predict_proba` trên các yếu tố có thể can thiệp (`Glucose >= 85 mg/dL`, `BMI >= 20 kg/m²`, `BloodPressure >= 65 mmHg` — tuyệt đối bảo toàn `Age`, `Pregnancies`, `DiabetesPedigreeFunction`), đề xuất cả mục tiêu đơn biến lẫn lộ trình phối hợp `Glucose + BMI` để kéo xác suất về `< 0.33`.

### 6.3. Cổng từ chối suy đoán (`AbstentionGuardrail` — `intent_guardrail.py`) & Giải thích có trích dẫn (`ExplanationAgent`)
- **`AbstentionGuardrail` (`POST /api/ask`):** Phân loại câu hỏi tự do thành 3 ý định:
  1. `NAMED_PERSON_NO_METRICS` (ví dụ: *"Thầy Quế có mắc bệnh tiểu đường hay không?"* không kèm chỉ số sinh hóa) $\rightarrow$ **chặn tuyệt đối `PredictionDLAgent`**, trả về `status = "INSUFFICIENT_INFO"`, chỉ gọi `KGRAGAgent` để liệt kê tiêu chuẩn xét nghiệm cần bổ sung (`Glucose`, `HbA1c`, `BMI`, `BloodPressure`, `Age`) kèm `[S1]`/`[S2]`.
  2. `INLINE_METRICS_QUERY` ($\ge 2$ chỉ số nêu trực tiếp trong câu) $\rightarrow$ bóc tách chỉ số, ghi chú các trường điền trung vị chuẩn và chạy qua pipeline đa tác tử.
  3. `GENERAL_MEDICAL_QA` $\rightarrow$ định tuyến trực tiếp qua `KGRAGAgent` bám nguồn `[S1]`–`[S3]`.
- **`ExplanationAgent` (Chế độ kép `Template` ↔ `LLM + CitationCritic`, v3.5):**
  - Chế độ mặc định **`template`**: Tổng hợp xác định (< 2 ms, 0% ảo giác) đóng góp chỉ số DL, khuyến nghị phản thực tối thiểu, luật lâm sàng, bằng chứng Cohort 768 ca, đường đi đồ thị và trích đoạn RAG với `[S1]`–`[S3]`.
  - Chế độ **`llm_critic`**: Gửi prompt **Dual-Grounding** qua Gemini REST API (`urllib.request`, `timeout=8s`) và hậu kiểm bằng **`CitationCritic`** với 3 luật cứng: (1) *Grounding check* (mọi `[S*]` phải thuộc nguồn truy xuất hợp lệ, cấm bịa `[S4]`/`[S9]`), (2) *Anti-prescribing check* (cấm kê đơn/liều thuốc cụ thể), (3) *Human-review consistency check*. Nếu thiếu `GEMINI_API_KEY`, lỗi mạng/timeout hoặc vi phạm `CitationCritic` $\rightarrow$ tự động **fallback tức thì về `Template Mode`** (`actual_mode = "template_fallback"`).

---

## CHƯƠNG 7. TÁC TỬ HỌC TĂNG CƯỜNG MÔ PHỎNG 27 TRẠNG THÁI & QUỸ ĐẠO 6 THÁNG

### 7.1. Không gian 27 trạng thái, 5 hành động & Quỹ đạo 6 tháng (`rl_agent.py`)
`RLSimulationAgent` hoạt động **tách biệt hoàn toàn khỏi luồng chẩn đoán**, mở rộng lên **27 trạng thái** (`RiskTier` $\times$ `Adherence` $\times$ `ClinicalBurden`: `YOUNG_SIMPLE`, `MIDDLE_RISK`, `SENIOR_COMPLEX` suy ra từ `Age >= 45`, `BloodPressure >= 90`, `BMI >= 30`) và **5 hành động** nhắc tái khám / giáo dục sức khỏe, huấn luyện Tabular Q-Learning ($\alpha = 0.15$, $\gamma = 0.9$, $\epsilon: 1.0 \rightarrow 0.05$, **`5,000` episodes** $\times$ `10` bước, `seed = 42`). Đồng thời `simulate_6_month_trajectory()` mô phỏng quỹ đạo xác suất nguy cơ từ **Tháng 0 $\rightarrow$ Tháng 6** cho cả 3 kịch bản (`GOOD`, `AVERAGE`, `POOR`) kèm lịch nhắc theo tháng và mức giảm rủi ro dự kiến.

### 7.2. Kết quả huấn luyện thực tế (`models/q_table.json` — 27 trạng thái, 5,000 episodes)
- **Phần thưởng trung bình mỗi episode (`Mean Episode Reward`)**: **`80.2673`** sau 5,000 episodes (`state_space_size = 27`).

| Trạng thái (`Risk\|Adherence\|MIDDLE_RISK`) | Hành động tối ưu (`learned_policy`) | Q-value tối ưu |
| :--- | :--- | ---: |
| `LOW\|GOOD\|MIDDLE_RISK` | `ROUTINE_EDUCATION_3M` | `94.79` |
| `LOW\|AVERAGE\|MIDDLE_RISK` | `LIFESTYLE_COACHING_1M` | `89.81` |
| `LOW\|POOR\|MIDDLE_RISK` | `WEEKLY_ADHERENCE_NUDGE` | `89.73` |
| `MODERATE\|GOOD\|MIDDLE_RISK` | `LIFESTYLE_COACHING_1M` | `95.05` |
| `MODERATE\|AVERAGE\|MIDDLE_RISK` | `BIWEEKLY_CHECKIN_GLUCOSE` | `95.16` |
| `MODERATE\|POOR\|MIDDLE_RISK` | `WEEKLY_ADHERENCE_NUDGE` | `95.77` |
| `HIGH\|GOOD\|MIDDLE_RISK` | `PRIORITY_SPECIALIST_REMINDER` | `96.97` |
| `HIGH\|AVERAGE\|MIDDLE_RISK` | `PRIORITY_SPECIALIST_REMINDER` | `97.39` |
| `HIGH\|POOR\|MIDDLE_RISK` | `PRIORITY_SPECIALIST_REMINDER` | `101.07` |

---

## CHƯƠNG 8. TRIỂN KHAI HỆ THỐNG, BENCHMARK 50 BỆNH ÁN & KIỂM THỬ TỰ ĐỘNG

### 8.1. Ứng dụng Web Flask (`app.py`, `templates/index.html`)
- Backend Flask cung cấp đầy đủ các route v3.6:
  - `GET /`, `GET /health`, `GET /api/metrics`, `GET /api/audit` (dùng `collections.deque(maxlen=limit)` đọc `logs/audit.jsonl` và tự động fallback sang `:AuditLog` bền vững trên Neo4j AuraDB kèm trường `audit_source`).
  - `POST /api/assess`: Đánh giá 1 bệnh nhân, hỗ trợ `force_fallback` (mô phỏng sự cố Neo4j) và `explanation_mode` (`template` ↔ `llm_critic` Dual-Endpoint Vertex AI Express / AI Studio + `CitationCritic`).
  - `POST /api/ask`: Hỏi đáp lâm sàng tự do có **`AbstentionGuardrail`**.
  - `POST /api/batch_assess` & `GET /api/batch_sample_csv`: **Sàng lọc hàng loạt theo lô CSV (Batch Clinical Triage)** tối đa 50 bệnh nhân/lượt, tách riêng dòng lỗi dữ liệu (`INVALID`) và tự động xếp hạng ưu tiên khám (`needs_human_review` → `HIGH` → `MODERATE` → `LOW` → xác suất giảm dần).
  - `POST /api/kb/upload`, `GET /api/kb/docs`, `DELETE /api/kb/custom`: **Nạp phác đồ PDF/TXT động (`Dynamic RAG Ingestion`)** sử dụng `pypdf` gọn nhẹ, cắt đoạn `500` ký tự (`overlap=100`), gán mã `[U1]`–`[U5]`, tái lập chỉ mục BM25 + TF-IDF trong RAM mà không ảnh hưởng kho tri thức chuẩn `S1`–`S3`.
- Giao diện hỗ trợ **Dark/Light mode**, **3 Quick Demo Presets**, công tắc **`Simulate Neo4j Outage`**, bộ chọn **`Template Mode` ↔ `LLM + CitationCritic`**, thẻ **Minimal Counterfactual XAI**, **Interactive Subgraph Viewer (`vis-network`)** + **Cohort 2 lớp**, **Biểu đồ Quỹ đạo 6 tháng RL**, khung **Hỏi đáp & Demo `AbstentionGuardrail`**, khối **Batch Clinical Triage CSV** (tải mẫu 12 ca, chạy lô, xuất CSV), khối **Dynamic PDF/TXT RAG Ingestion**, bảng **Ablation Study 1–4 + biểu đồ `Chart.js`**, **Raw Agent Messages (JSON)** và **`🖨️ Xuất Phiếu Sàng lọc (PDF)`**.

### 8.2. Kết quả Benchmark 50 bệnh án trên Neo4j AuraDB Live vs Local Fallback (`models/mas_benchmark.json`)
Kết quả benchmark toàn hệ thống 7 Agents (bản **v3.5**, tích hợp Hybrid BM25+TF-IDF+RRF, 27-State RL + Quỹ đạo 6 tháng, Counterfactual XAI, Uncertainty Band, CitationCritic, 2-Layer Cohort KG và ghi `:AuditLog` bền vững trên **Neo4j AuraDB Cloud `83377747`**) trên **50 mẫu bệnh án hợp lệ phân tầng** từ `data/diabetes_dataset.csv` (`python evaluate_mas.py`):

- **Tỷ lệ hoàn tất:** **`50/50 (100.0%)`** (`17` mẫu dương tính, `33` mẫu âm tính) ở cả hai chế độ.
- **Chế độ KG chính (Live):** `neo4j_auradb_live` (`{'neo4j': 50}`).
- **Tỷ lệ kích hoạt `needs_human_review`:** **`6/50 (12.0%)`** (gồm mâu thuẫn DL–Rule và Vùng bất định `[0.28, 0.38]`).
- **Độ phủ trích dẫn nguồn chuẩn (`[S1]`–`[S3]`):** **`50/50 (100.0%)`** (`S1`: `48`, `S2`: `50`, `S3`: `47`).
- **Chỉ số DL trên 50 mẫu benchmark (ngưỡng `0.33`):** `ROC-AUC = 0.871658`, `F1 = 0.731707`, `Recall = 0.882353`.

**So sánh hiệu năng độ trễ Neo4j AuraDB Live vs Local Graph Fallback (NetworkX) — v3.5:**

| Chỉ số / Tác tử | Neo4j AuraDB Live (`ms`) | Local Graph Fallback (`ms`) |
| :--- | ---: | ---: |
| **Độ trễ tổng — Trung bình (`Avg`)** | **`225.608 ms`** | **`42.804 ms`** |
| **Độ trễ tổng — Trung vị (`Median`)** | **`195.120 ms`** | **`39.885 ms`** |
| **Độ trễ tổng — `P95`** | **`260.982 ms`** | **`50.587 ms`** |
| `PatientDataAgent` (TB) | `0.090 ms` | `0.078 ms` |
| `PredictionDLAgent` (TB, gồm Counterfactual) | `35.724 ms` | `27.943 ms` |
| `RuleBasedAgent` (TB) | `0.058 ms` | `0.049 ms` |
| **`KGRAGAgent` (TB, 2-Layer KG + BM25/RRF)** | **`187.384 ms`** | **`12.493 ms`** |
| `ExplanationAgent` (TB, Template + Critic) | `1.742 ms` | `1.672 ms` |
| `RLSimulationAgent` (TB, 27-state + 6m Rollout) | `0.420 ms` | `0.401 ms` |
| `MonitoringAgent` (TB) | `0.021 ms` | `0.020 ms` |

### 8.3. Kết quả kiểm thử tự động (`python -m pytest -v`)
Toàn bộ **26/26 test cases** đều đạt trạng thái **PASSED** (`26 passed in 22.52s`):
- **`tests/test_features.py` (4/4 PASSED)**
- **`tests/test_mas.py` (22/22 PASSED):** Bao gồm toàn bộ 18 test cases bản v3.5 và 4 test cases mới của v3.6:
  - `test_gemini_dual_endpoint_selection_and_mock_success`: Kiểm tra định tuyến Dual-Endpoint (`AQ.` → `aiplatform.googleapis.com`, `AIza...` → `generativelanguage.googleapis.com`) và `actual_mode == "llm_critic"` khi vượt qua `CitationCritic`.
  - `test_batch_assess_csv_triage_priority_and_invalid_row`: Kiểm tra `POST /api/batch_assess` + `GET /api/batch_sample_csv` xếp hạng ưu tiên `needs_human_review` / `HIGH` lên đầu và đánh dấu an toàn dòng sai miền `BMI=500` là `INVALID`.
  - `test_dynamic_rag_upload_and_reset_flow`: Kiểm tra nạp tệp `.txt` lên `POST /api/kb/upload` (gán `U1`), truy xuất thành công đoạn `U1` qua `POST /api/ask`, và dọn sạch bằng `DELETE /api/kb/custom`.
  - `test_citation_critic_allows_uploaded_source_and_blocks_fake_u_source`: Kiểm tra `CitationCritic` cho qua `[U1]` hợp lệ và chặn nguồn giả `[U9]`.

---

## CHƯƠNG 9. KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN

### 9.1. Kết luận
Dự án `diabetes_mas_final` đã hoàn thiện lên phiên bản **v3.6**: `MLP Calibrated` (`optimal_threshold = 0.33`, `ROC-AUC = 0.816111`, `F1 = 0.691176`, `Recall = 0.870370`, **Minimal Counterfactual XAI**, **Uncertainty Band `[0.28, 0.38]`** nâng `Effective Recall = 90.74%`), **4 thực nghiệm Ablation Study** (Hybrid BM25 + TF-IDF + RRF + `kb/synonyms_vi_en.json` nâng truy xuất tài liệu EN trên triệu chứng đời thường từ `1/30` lên **`24/30` — 10/10 câu hỏi**), **Đồ thị Tri thức 2 lớp** (`49 :KBEntity` + `12 :CohortGroup` + `75` quan hệ) trên **Neo4j AuraDB Cloud** (`225.608 ms` TB) có chuyển mạch **Local Graph Fallback** (`42.804 ms` TB), **27-State RL + Quỹ đạo 6 tháng** (`Mean Episode Reward = 80.2673`), **Dual-Endpoint Gemini LLM + CitationCritic** có fallback an toàn, **Batch Clinical Triage CSV** (`<= 50` ca/lượt), **Dynamic PDF/TXT RAG Ingestion (`U1`–`U5`)**, **AbstentionGuardrail (`POST /api/ask`)**, **Persistent `:AuditLog`**, `GET /health` và bộ kiểm thử `pytest` **26/26 PASSED**.

### 9.2. Hạn chế hiện tại
1. **Quy mô và độ thiếu dữ liệu của tập Pima (768 mẫu):** Cột `Insulin` có `374/768` mẫu bằng `0` (`48.7%`) và `SkinThickness` có `227/768` mẫu bằng `0` (`29.6%`), đồng thời thiếu `HbA1c` và đường huyết đói chuẩn hóa.
2. **Độ trễ probe ban đầu khi Neo4j Desktop tắt:** Lượt gọi đầu tiên trước khi kích hoạt Circuit Breaker vẫn chịu một lần timeout TCP (~`1.5s`–`3.0s`) khi phân giải `localhost` (IPv6/IPv4) trước khi chuyển sang `LocalGraphStore`.
3. **Môi trường RL mô phỏng:** Q-table (`models/q_table.json`) được huấn luyện trên hàm thưởng mô phỏng hành vi tuân thủ, chưa hiệu chỉnh trên dữ liệu theo dõi dọc thực tế của bệnh nhân.

### 9.3. Hướng phát triển tiếp theo
- Thử nghiệm kết hợp mô hình ensemble (`MLP Calibrated` + `RandomForestClassifier`) và hiệu chỉnh ngưỡng đa lớp cho tiền đái tháo đường.
- Mở rộng bộ dữ liệu nội địa bổ sung `HbA1c`, `LDL-C`, `eGFR` và kết nối mô hình ngôn ngữ lớn cục bộ có kiểm soát trích dẫn (`[S1]`–`[S3]`) theo chuẩn FHIR/HL7.
