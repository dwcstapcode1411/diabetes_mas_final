# BÁO CÁO KỸ THUẬT DỰ ÁN (PROJECT V2)

**Đề tài:** Xây dựng Hệ Đa Tác Tử Hỗ trợ Sàng lọc Nguy cơ Bệnh Đái tháo đường kết hợp Deep Learning Hiệu chỉnh Xác suất, Luật Lâm sàng, Knowledge Graph RAG và Học tăng cường Mô phỏng (`diabetes_mas_final`)

---

## CHƯƠNG 1. GIỚI THIỆU & ĐẶT VẤN ĐỀ

### 1.1. Bối cảnh và động lực nghiên cứu
Đái tháo đường (Diabetes Mellitus) là một trong những bệnh mạn tính không lây nhiễm có tốc độ gia tăng nhanh và gây gánh nặng lớn lên hệ thống y tế toàn cầu [S2][S3]. Trong thực hành sàng lọc ban đầu, các mô hình học máy truyền thống và mạng nơ-ron sâu (Deep Learning) thường hoạt động như một "hộp đen" (black-box): chỉ xuất ra xác suất dự đoán mà thiếu căn cứ y khoa đối chiếu, dễ mất độ tin cậy khi dữ liệu đầu vào thiếu hoặc mang đặc trưng bất thường, và không có cơ chế tự phát hiện mâu thuẫn với các hướng dẫn lâm sàng chuẩn hóa.

### 1.2. Giải pháp theo kiến trúc Project v2
Dự án `diabetes_mas_final` triển khai kiến trúc **Hệ Đa Tác Tử (Multi-Agent System — 7 Agents)** nhằm giải quyết đồng thời 4 yêu cầu cốt lõi của một hệ hỗ trợ quyết định lâm sàng an toàn:
1. **Kiểm soát chặt chất lượng dữ liệu đầu vào & chống rò rỉ dữ liệu** (`PatientDataAgent` + `features.py`).
2. **Dự đoán định lượng có hiệu chỉnh xác suất** (`PredictionDLAgent` sử dụng `MLPClassifier` hiệu chỉnh Isotonic).
3. **Đối chiếu minh bạch với luật lâm sàng & Knowledge Graph có trích dẫn nguồn chuẩn** (`RuleBasedAgent` + `KGRAGAgent` với 3 nguồn `[S1]` Bộ Y tế Việt Nam, `[S2]` ADA Standards of Care, `[S3]` WHO).
4. **Cơ chế an toàn lâm sàng chủ động (`needs_human_review`) & tách biệt hoàn toàn tác tử RL nhắc lịch** (`ExplanationAgent`, `MonitoringAgent`, `RLSimulationAgent`, `CoordinatorAgent`).

### 1.3. Nguyên tắc an toàn y khoa và phạm vi hệ thống
- Hệ thống đóng vai trò **hỗ trợ sàng lọc nguy cơ và cung cấp thông tin tham khảo**, tuyệt đối **không thay thế chẩn đoán của bác sĩ**.
- Hệ thống **tuyệt đối không tự ý kê đơn thuốc**.
- Mọi trường hợp có mâu thuẫn giữa mô hình học máy và ngưỡng lâm sàng đều kích hoạt cờ cảnh báo đỏ `needs_human_review = True` để bác sĩ trực tiếp xem xét và chỉ định xét nghiệm khẳng định (Glucose lúc đói FPG, nghiệm pháp OGTT 2 giờ, HbA1c).

---

## CHƯƠNG 2. DỮ LIỆU THỰC NGHIỆM & KỸ THUẬT ĐẶC TRƯNG

### 2.1. Tổng quan bộ dữ liệu thực tế (`data/diabetes_dataset.csv`)
Bộ dữ liệu sử dụng là tập dữ liệu **Pima Indians Diabetes** lưu tại `data/diabetes_dataset.csv`, gồm **768 mẫu** và **9 cột** (8 đặc trưng đầu vào + 1 biến mục tiêu nhị phân `Outcome`):
- Phân bố nhãn mục tiêu `Outcome`:
  - `Outcome = 0` (Không mắc đái tháo đường): **500 mẫu** (65.10%).
  - `Outcome = 1` (Mắc đái tháo đường): **268 mẫu** (34.90%).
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

## CHƯƠNG 3. KIẾN TRÚC TỔNG THỂ HỆ ĐA TÁC TỬ (PROJECT V2)

### 3.1. Sơ đồ luồng xử lý của Hệ 7 Tác tử

```mermaid
flowchart TD
    User["Dữ liệu bệnh nhân (8 đặc trưng) + Mức tuân thủ + Câu hỏi"] --> Coord["CoordinatorAgent (Agent 7)"]
    Coord --> A1["1. PatientDataAgent (validate_patient_data)"]
    A1 -- "Không hợp lệ" --> MonErr["MonitoringAgent -> logs/audit.jsonl + HTTP 400"]
    A1 -- "Hợp lệ" --> A2["2. PredictionDLAgent (MLP Calibrated)"]
    A2 --> A3["3. RuleBasedAgent (Luật ADA/WHO + Check mâu thuẫn)"]
    A3 --> A4["4. KGRAGAgent (Neo4j Cypher / NetworkX + TF-IDF Cosine)"]
    A4 --> A5["5. ExplanationAgent (Báo cáo tiếng Việt + [S1][S2][S3])"]
    A3 -. "Ngữ cảnh rủi ro tách biệt" .-> RL["RLSimulationAgent (Q-Learning 9 states x 5 actions)"]
    A5 --> Mon["6. MonitoringAgent (Trace ms + logs/audit.jsonl)"]
    RL --> Mon
    Mon --> Out["Kết quả 5 khối cho Flask API / Web UI"]
```

### 3.2. Nhiệm vụ của 7 Agents trong `agents.py`
1. **`PatientDataAgent`**: Gọi `validate_patient_data()` và `prepare_patient_dataframe()` để xác thực miền sinh học và tạo `DataFrame` chuẩn thứ tự cột.
2. **`PredictionDLAgent`**: Nạp `models/mlp_calibrated.joblib`, suy luận xác suất hiệu chỉnh và gán tầng nguy cơ (`LOW` < 0.35, `MODERATE` 0.35–0.65, `HIGH` > 0.65).
3. **`RuleBasedAgent`**: Áp dụng bộ luật lâm sàng trên 8 đặc trưng, xuất `kb_ids` để truy xuất đồ thị tri thức và kiểm tra xung đột giữa DL và luật để bật cờ `needs_human_review`.
4. **`KGRAGAgent`**: Kết hợp truy vấn đồ thị Neo4j Desktop (seed + lân cận 1 bước) với tìm kiếm tương đồng TF-IDF/Cosine; tự động dự phòng sang `LocalGraphStore` (NetworkX) khi mất kết nối Neo4j.
5. **`ExplanationAgent`**: Tổng hợp đầu ra DL, Rule và bằng chứng KG thành giải thích tiếng Việt có trích dẫn `[S1]`, `[S2]`, `[S3]`, hiển thị cảnh báo đỏ khi có xung đột và khẳng định không tự kê đơn thuốc.
6. **`MonitoringAgent`**: Đo thời gian thực thi từng tác tử (`duration_ms`) vào `trace` và ghi toàn bộ lịch sử phiên khám vào `logs/audit.jsonl`.
7. **`CoordinatorAgent`**: Điều phối tuần tự quy trình và gắn khuyến nghị từ `RLSimulationAgent` vào khối `rl_simulation` tách biệt.

---

## CHƯƠNG 4. MÔ HÌNH HỌC SÂU HIỆU CHỈNH XÁC SUẤT & ĐỐI CHIẾU THỰC NGHIỆM

### 4.1. Kiến trúc Pipeline và Huấn luyện (`train_model.py`)
Dữ liệu sau khi chuyển các giá trị `0`/ngoại lai bất hợp lý thành `NaN` được chia theo tỷ lệ **80/20 phân tầng (stratified)** với `random_state = 42`:
- **Tập huấn luyện (`train`)**: **614 mẫu** (tỷ lệ dương tính: **34.85%**).
- **Tập kiểm thử (`test`)**: **154 mẫu** (`Outcome=1`: **54 mẫu** [35.06%], `Outcome=0`: **100 mẫu** [64.94%]).

Mô hình chính được đóng gói thành một `sklearn.pipeline.Pipeline` duy nhất và lưu tại `models/mlp_calibrated.joblib`:
1. `SimpleImputer(strategy='median')`: Điền khuyết giá trị `NaN` bằng trung vị tính trên tập train (tránh rò rỉ dữ liệu test).
2. `StandardScaler()`: Chuẩn hóa z-score về trung bình 0, phương sai 1 cho mạng nơ-ron và hồi quy.
3. `CalibratedClassifierCV(MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=300, random_state=42), method='isotonic', cv=3)`: Hiệu chỉnh xác suất bằng hồi quy đơn điệu Isotonic qua kiểm định chéo 3-fold.

*(Ghi chú thực nghiệm: khi huấn luyện ở giới hạn `max_iter=300` theo cấu hình chuẩn, `MLPClassifier` ghi nhận `ConvergenceWarning` tại 3 fold CV do mạng 3 tầng ẩn `(64, 32, 16)` chưa hội tụ hoàn toàn trong 300 vòng lặp.)*

### 4.2. Kết quả đối chiếu 3 mô hình trên cùng tập Test (`models/model_comparison.json`)
Script `evaluate_models.py` đánh giá trực tiếp `MLP Calibrated` (nạp từ `models/mlp_calibrated.joblib`), `RandomForestClassifier` và `LogisticRegression` (cùng dùng `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`) trên **154 mẫu test**:

| Mô hình | ROC-AUC | F1-score | Recall | Precision | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **MLP Calibrated** | **0.804537** | **0.609524** | **0.592593** | **0.627451** | **0.170534** |
| **RandomForestClassifier** | 0.818056 | 0.653465 | 0.611111 | 0.702128 | 0.163164 |
| **LogisticRegression** | 0.812963 | 0.545455 | 0.500000 | 0.600000 | 0.175420 |

**Nhận xét thực nghiệm:**
- Trên bộ dữ liệu 768 mẫu (614 mẫu train), `MLP Calibrated` đạt **ROC-AUC = 0.8045**, **F1-score = 0.6095**, **Recall = 0.5926** (cao hơn đáng kể so với `LogisticRegression` với Recall = 0.5000, F1 = 0.5455) và **Brier Score = 0.1705** (hiệu chỉnh xác suất tốt hơn `LogisticRegression` với 0.1754).
- `RandomForestClassifier` đạt điểm số tổng thể nhỉnh hơn trên dữ liệu dạng bảng kích thước nhỏ này (`ROC-AUC = 0.8181`, `F1 = 0.6535`, `Brier Score = 0.1632`). Điều này cho thấy việc giữ `RuleBasedAgent` song hành với `MLP Calibrated` để bắt các ca bất thường đơn biến (như đường huyết cao đơn độc) là hết sức cần thiết.

---

## CHƯƠNG 5. ĐỒ THỊ TRI THỨC Y KHOA & CƠ CHẾ RAG HYBRID

### 5.1. Cấu trúc Đồ thị Tri thức (`kb/kb_data.py`)
Knowledge Graph y khoa được xây dựng với **49 thực thể (nodes)** và **55 quan hệ có hướng (relations)** bao phủ toàn diện 8 đặc trưng đầu vào và các biến chứng liên quan:

- **Phân bố 49 thực thể theo 6 nhóm (`label`):**
  - `Condition`: **8** nodes (ĐTĐ típ 2, Tiền đái tháo đường, ĐTĐ thai kỳ, Hội chứng chuyển hóa, Kháng insulin, Tăng huyết áp, Béo phì, Hạ đường huyết).
  - `Biomarker`: **10** nodes (Glucose bình thường/IFG/ĐTĐ/nặng, Huyết áp tâm trương tăng/cận ngưỡng, Insulin tăng/giảm, SkinThickness tăng, BMI tăng).
  - `RiskFactor`: **8** nodes (Thừa cân, Béo phì, DPF di truyền cao/trung bình, Mang thai nhiều lần, Tuổi $\ge$ 45, Mỡ dưới da/ít vận động, Nguy cơ GDM).
  - `Complication`: **8** nodes (Tim mạch CVD, Thận ĐTĐ, Võng mạc ĐTĐ, Thần kinh ngoại biên, Bàn chân ĐTĐ, Vi mạch toàn thân, DKA/HHS, Tiền sản giật).
  - `Intervention`: **10** nodes (Dinh dưỡng MNT, Vận động $\ge$ 150 phút/tuần, Giảm 5–7% cân nặng, Theo dõi đường huyết/HbA1c, Kiểm soát huyết áp/giảm muối, Tầm soát biến chứng, Khám chuyên khoa, Giáo dục DSMES, Đánh giá thuốc bởi bác sĩ, Sàng lọc thai kỳ).
  - `Guideline`: **5** nodes (QĐ 5481/QĐ-BYT, ADA Chẩn đoán, ADA Lối sống, WHO PEN, ADA/WHO Tim mạch–Huyết áp).
- **Phân bố 49 thực thể theo 3 nguồn trích dẫn chuẩn (`source_id`):**
  - `[S1]` Hướng dẫn Bộ Y tế Việt Nam (QĐ 5481/QĐ-BYT): **16** nodes.
  - `[S2]` Tiêu chuẩn ADA Standards of Care: **22** nodes.
  - `[S3]` Khuyến cáo WHO: **11** nodes.
- **Phân bố 55 quan hệ có hướng theo 5 loại:**
  - `INCREASES_RISK_OF`: **14** quan hệ.
  - `MANAGED_BY`: **12** quan hệ.
  - `INDICATES`: **10** quan hệ.
  - `CAUSES`: **10** quan hệ.
  - `RECOMMENDED_FOR`: **9** quan hệ.

### 5.2. Xuất Cypher, Nạp Neo4j Desktop & Dự phòng `LocalGraphStore`
- `kb/build_cypher.py` tạo file `kb/DB_diabet.cypher` chứa ràng buộc duy nhất `kb_entity_id` trên `:KBEntity` và 49 lệnh `MERGE` node + 55 lệnh `MERGE` quan hệ.
- `kb/load_kb.py` kết nối tới Neo4j Desktop theo cấu hình `config.py` (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`), nạp đủ **49 nodes** và **55 relations** lên cơ sở dữ liệu đồ thị.
- Lớp `LocalGraphStore` sử dụng `networkx.DiGraph` nạp sẵn 49 nodes & 55 relations trong RAM. Lớp `KnowledgeGraphClient` tự động chuyển về `storage_mode = "local_fallback"` nếu Neo4j Desktop chưa bật hoặc mất kết nối, bảo đảm dịch vụ không bị gián đoạn.

### 5.3. Truy xuất lai Hybrid RAG (`KGRAGAgent`)
1. **Truy xuất đồ thị (Graph Traversal):** Từ danh sách `kb_ids` do `RuleBasedAgent` sinh ra, truy vấn các nút gốc (`graph_seed`) và mở rộng lân cận **1 bước** (`graph_1hop`) theo cả chiều ra và chiều vào để lấy thêm biến chứng, can thiệp và hướng dẫn liên quan.
2. **Truy xuất ngữ nghĩa (TF-IDF + Cosine Similarity):** Vector hóa văn bản mô tả toàn bộ 49 nodes bằng `TfidfVectorizer(ngram_range=(1, 2))` và tính độ tương đồng cosine với truy vấn kết hợp từ câu hỏi người dùng + thông điệp các luật kích hoạt.
3. **Hợp nhất & Xếp hạng:** Kết hợp điểm thưởng cấu trúc đồ thị (`+1.0` cho seed, `+0.5` cho lân cận 1 bước, `+0.25` cho top TF-IDF) với `cosine_similarity`, giữ tối đa `top_k = 8` bằng chứng kèm đầy đủ `source_id` (`S1`/`S2`/`S3`) và `citation`.

---

## CHƯƠNG 6. BỘ LUẬT LÂM SÀNG, PHÁT HIỆN MÂU THUẪN & GIẢI THÍCH AN TOÀN

### 6.1. Bộ luật lâm sàng ADA/WHO trên 8 đặc trưng (`RuleBasedAgent`)
- **`Glucose`**: $\ge 160$ mg/dL (`HIGH` — tăng đường huyết nặng), $126$–$159$ mg/dL (`HIGH` — ngưỡng đái tháo đường), $100$–$125$ mg/dL (`MODERATE` — tiền đái tháo đường IFG), $< 70$ mg/dL (`MODERATE` — hạ đường huyết), $70$–$99$ mg/dL (`LOW` — bình thường).
- **`BMI`**: $\ge 30$ kg/m² (`HIGH` — béo phì), $25$–$29.9$ kg/m² (`MODERATE` — thừa cân).
- **`BloodPressure`**: $\ge 90$ mmHg (`HIGH` — tăng huyết áp tâm trương), $80$–$89$ mmHg (`MODERATE` — cận ngưỡng).
- **`Insulin`**: $\ge 150$ mu U/mL (`MODERATE` — gợi ý kháng insulin), $< 30$ mu U/mL khi `Glucose >= 126` (`HIGH` — gợi ý suy giảm tiết insulin).
- **`SkinThickness`**: $\ge 35$ mm (`MODERATE` — tích tụ mỡ dưới da cao).
- **`DiabetesPedigreeFunction`**: $\ge 0.8$ (`MODERATE` — nguy cơ di truyền cao), $0.5$–$0.79$ (`LOW` — tiền sử gia đình trung bình).
- **`Pregnancies`**: $\ge 4$ lần (`MODERATE` — yếu tố nguy cơ đái tháo đường thai kỳ/hậu sản).
- **`Age`**: $\ge 45$ tuổi (`MODERATE` — nhóm tuổi khuyến cáo tầm soát định kỳ).

### 6.2. Cơ chế phát hiện mâu thuẫn DL–Rule (`needs_human_review`)
Cờ `needs_human_review = True` được bật kèm lý do chi tiết (`conflict_reasons`) trong các tình huống:
1. `Glucose >= 140` mg/dL (hoặc `>= 126` mg/dL) nhưng xác suất DL `< 0.35` (`LOW`).
2. `Glucose < 100` mg/dL và `BMI < 25` kg/m² nhưng xác suất DL `> 0.65` (`HIGH`).
3. Phân tầng giữa `rule_risk_tier` và DL `risk_tier` chênh lệch 2 bậc (`LOW` vs `HIGH`).

### 6.3. Tổng hợp giải thích có trích dẫn (`ExplanationAgent`)
Mọi báo cáo tiếng Việt đều gồm:
- Tóm tắt đối chiếu DL & Luật lâm sàng.
- **Khối cảnh báo đỏ** (`human_review_alert`) nếu `needs_human_review = True`.
- Luận điểm phân tích chỉ số, bằng chứng KG và định hướng theo dõi lối sống kèm trích dẫn `[S1]`, `[S2]`, `[S3]`.
- Giải đáp trực tiếp câu hỏi tùy chọn của người dùng (nếu có).
- Khẳng định **hệ thống tuyệt đối không tự ý kê đơn thuốc**.

---

## CHƯƠNG 7. TÁC TỬ HỌC TĂNG CƯỜNG MÔ PHỎNG TÁCH BIỆT

### 7.1. Không gian trạng thái, hành động & huấn luyện (`rl_agent.py`)
`RLSimulationAgent` hoạt động **tách biệt hoàn toàn khỏi luồng chẩn đoán**, chỉ hỗ trợ gợi ý nhắc lịch tái khám và giáo dục sức khỏe:
- **9 trạng thái (`STATES`)**: Tổ hợp 3 mức nguy cơ (`LOW`, `MODERATE`, `HIGH`) $\times$ 3 mức độ tuân thủ (`GOOD`, `AVERAGE`, `POOR`).
- **5 hành động (`ACTIONS`)**:
  1. `ROUTINE_EDUCATION_3M`: Nhắc tái khám định kỳ 3–6 tháng + giáo dục phòng ngừa.
  2. `LIFESTYLE_COACHING_1M`: Nhắc tái khám sau 1 tháng + dinh dưỡng & vận động 150 phút/tuần.
  3. `BIWEEKLY_CHECKIN_GLUCOSE`: Nhắc tự theo dõi đường huyết & huyết áp 2 tuần/lần.
  4. `WEEKLY_ADHERENCE_NUDGE`: Nhắc tuân thủ hàng tuần + giáo dục tự quản lý DSMES.
  5. `PRIORITY_SPECIALIST_REMINDER`: Nhắc ưu tiên đặt lịch khám chuyên khoa Nội tiết trong 7 ngày.
- **Siêu tham số huấn luyện:** Tabular Q-Learning với $\alpha = 0.15$, $\gamma = 0.9$, $\epsilon$ giảm dần từ $1.0$ xuống $0.05$, `2.000` episodes (`10` bước/episode), `seed = 42`.

### 7.2. Kết quả huấn luyện thực tế (`models/q_table.json`)
- **Phần thưởng trung bình mỗi episode (`Mean Episode Reward`)**: **`78.7756`** sau 2.000 episodes.
- **Chính sách tối ưu học được cho 9 trạng thái:**

| Trạng thái (`Risk\|Adherence`) | Hành động tối ưu (`learned_policy`) | Q-value tối ưu |
| :--- | :--- | ---: |
| `LOW\|GOOD` | `ROUTINE_EDUCATION_3M` | `94.6382` |
| `LOW\|AVERAGE` | `LIFESTYLE_COACHING_1M` | `90.1805` |
| `LOW\|POOR` | `WEEKLY_ADHERENCE_NUDGE` | `89.7870` |
| `MODERATE\|GOOD` | `LIFESTYLE_COACHING_1M` | `94.7137` |
| `MODERATE\|AVERAGE` | `BIWEEKLY_CHECKIN_GLUCOSE` | `94.9096` |
| `MODERATE\|POOR` | `WEEKLY_ADHERENCE_NUDGE` | `95.6785` |
| `HIGH\|GOOD` | `PRIORITY_SPECIALIST_REMINDER` | `96.4642` |
| `HIGH\|AVERAGE` | `PRIORITY_SPECIALIST_REMINDER` | `97.6275` |
| `HIGH\|POOR` | `PRIORITY_SPECIALIST_REMINDER` | `100.9448` |

---

## CHƯƠNG 8. TRIỂN KHAI HỆ THỐNG, GIÁM SÁT & KIỂM THỬ TỰ ĐỘNG

### 8.1. Ứng dụng Web Flask & Giao diện 5 khối (`app.py`, `templates/index.html`)
- Backend Flask cung cấp 3 route: `GET /`, `POST /api/assess` (trả HTTP `200` khi hợp lệ hoặc HTTP `400` khi lỗi validation), và `GET /api/audit` (đọc nhật ký `logs/audit.jsonl`).
- Giao diện hỗ trợ **Dark/Light mode**, **3 nút điền ca mẫu nhanh** và hiển thị tách bạch 5 khối: (1) Dự đoán DL, (2) Luật lâm sàng & cảnh báo `needs_human_review`, (3) Bằng chứng KG kèm `Neo4j Desktop` / `Local Fallback`, (4) Giải thích tiếng Việt có `[S1]`/`[S2]`/`[S3]`, (5) Khuyến nghị RL mô phỏng tách biệt + bảng `trace` độ trễ từng agent (ms).

### 8.2. Kết quả chạy thực nghiệm 3 ca mẫu qua `CoordinatorAgent` (Neo4j đang bật)

| Kịch bản kiểm tra | Xác suất DL | Tầng DL | Tầng Rule | `needs_human_review` | `storage_mode` | Hành động RL | Tổng độ trễ |
| :--- | ---: | :---: | :---: | :---: | :---: | :--- | ---: |
| **Ca nguy cơ thấp** (`Glucose=88, BMI=21.5, Age=24, GOOD`) | `3.91%` | `LOW` | `LOW` | `False` | `neo4j` | `ROUTINE_EDUCATION_3M` | `2460.79 ms` |
| **Ca nguy cơ cao** (`Glucose=192, BMI=37.8, Age=50, POOR`) | `73.21%` | `HIGH` | `HIGH` | `False` | `neo4j` | `PRIORITY_SPECIALIST_REMINDER` | `2156.63 ms` |
| **Ca mâu thuẫn** (`Glucose=165, BMI=18.5, Age=21, AVERAGE`) | `12.47%` | `LOW` | `HIGH` | **`True`** | `neo4j` | `PRIORITY_SPECIALIST_REMINDER` | `2113.80 ms` |

*(Trong cả 3 lượt chạy, `RuleBasedAgent`, `ExplanationAgent`, `RLSimulationAgent` và `MonitoringAgent` đều xử lý dưới `0.2 ms`; phần lớn độ trễ ~2.1 giây nằm ở bước `KGRAGAgent` khởi tạo kết nối và truy vấn Cypher tới Neo4j Desktop cục bộ.)*

### 8.3. Kết quả kiểm thử tự động (`python -m pytest -v`)
Toàn bộ **8/8 test cases** trong `tests/` đều đạt trạng thái **PASSED** (`8 passed in 12.82s`):
- **`tests/test_features.py` (4/4 PASSED):**
  1. `test_dataset_schema_and_no_leakage`: Xác nhận schema `(768, 9)` và loại bỏ triệt để cột nhãn/rò rỉ (`Outcome`, `diabetes_stage`, `diabetes_risk_score`).
  2. `test_sanitize_biological_outliers_converts_invalid_zeros_to_nan`: Xác nhận giữ nguyên `Pregnancies=0` và chuyển `0` bất hợp lý thành `NaN`.
  3. `test_validate_patient_data_valid_and_invalid_cases`: Kiểm tra trường hợp hợp lệ và chặn lỗi kiểu/khoảng sinh học.
  4. `test_trained_artifacts_exist_and_predict`: Xác nhận tồn tại `models/mlp_calibrated.joblib`, `models/model_comparison.json` và suy luận xác suất hợp lệ.
- **`tests/test_mas.py` (4/4 PASSED):**
  1. `test_1_invalid_biological_range_or_missing_field_blocked`: Chặn `BMI = 500` hoặc thiếu trường bắt buộc (`CoordinatorAgent` và `POST /api/assess` trả HTTP `400`).
  2. `test_2_dl_rule_conflict_triggers_human_review`: Ca mâu thuẫn (`Glucose = 165`, các chỉ số khác thấp $\rightarrow$ DL `< 35%`) kích hoạt `needs_human_review = True` và cảnh báo đỏ.
  3. `test_3_kg_retrieval_always_returns_valid_sources`: Kiểm chứng cả chế độ `neo4j` và chế độ ép `local_fallback` đều trả về bằng chứng có `source_id` thuộc `{'S1', 'S2', 'S3'}`.
  4. `test_4_coordinator_end_to_end_and_audit_log`: Chạy end-to-end thành công qua 7 agents, sinh giải thích có trích dẫn & miễn trừ kê đơn, ghi thêm 1 dòng JSON hợp lệ vào `logs/audit.jsonl` và xác minh qua `GET /api/audit`.

---

## CHƯƠNG 9. KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN

### 9.1. Kết luận
Dự án `diabetes_mas_final` đã hiện thực hóa trọn vẹn kiến trúc **Project v2** trên bộ dữ liệu thực tế `data/diabetes_dataset.csv` (8 đặc trưng Pima Indians Diabetes), kết hợp thành công mô hình `MLP Calibrated` (`ROC-AUC = 0.8045`, `Brier Score = 0.1705`), hệ luật ADA/WHO có cơ chế phát hiện mâu thuẫn `needs_human_review`, Knowledge Graph **49 nodes / 55 relations** chạy trên Neo4j Desktop có fallback `NetworkX`, tác tử Q-Learning mô phỏng tách biệt (`Mean Episode Reward = 78.7756`), giao diện web Flask và bộ kiểm thử `pytest` **8/8 PASSED**.

### 9.2. Hạn chế hiện tại
1. **Quy mô và độ thiếu dữ liệu của tập Pima (768 mẫu):** Cột `Insulin` có 374/768 mẫu bằng `0` (48.7%) và `SkinThickness` có 227/768 mẫu bằng `0` (29.6%), đồng thời thiếu các xét nghiệm lâm sàng quan trọng hiện nay như `HbA1c` hay đường huyết đói chuẩn hóa.
2. **Hội tụ MLP & Độ cạnh tranh với cây quyết định:** `MLPClassifier(64, 32, 16)` đạt `ConvergenceWarning` tại `max_iter=300` và có `ROC-AUC` (`0.8045`) thấp hơn nhẹ so với `RandomForestClassifier` (`0.8181`) trên dữ liệu bảng cỡ nhỏ.
3. **Độ trễ kết nối Neo4j theo từng phiên:** `KnowledgeGraphClient` mở/đóng driver theo từng truy vấn khiến `KGRAGAgent` mất khoảng `2.1 giây` mỗi phiên trên Windows cục bộ.
4. **Môi trường RL mô phỏng:** Q-table (`models/q_table.json`) được huấn luyện trên hàm thưởng mô phỏng hành vi tuân thủ chứ chưa hiệu chỉnh bằng dữ liệu theo dõi dọc thực tế của bệnh nhân.

### 9.3. Hướng phát triển tiếp theo
- Tái sử dụng `GraphDatabase.driver` dạng connection pool (singleton) và cache ma trận TF-IDF để giảm độ trễ `KGRAGAgent` từ ~2.1 giây xuống dưới 50 ms.
- Tăng `max_iter` hoặc bổ sung `early_stopping=True` cho `MLPClassifier`, đồng thời thử nghiệm kết hợp mô hình ensemble (`MLP Calibrated` + `RandomForest`) để nâng cao `ROC-AUC` và `Recall`.
- Mở rộng bộ dữ liệu nội địa có thêm `HbA1c`, `LDL-C`, `eGFR` và mở rộng Knowledge Graph trên Neo4j kết hợp mô hình ngôn ngữ cục bộ/LLM có kiểm soát trích dẫn.
