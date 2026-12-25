# CẨM NANG TRẢ LỜI VẤN ĐÁP 51 CÂU HỎI — HỌC PHẦN PHÁT TRIỂN CÁC HỆ THỐNG THÔNG MINH

> **Dự án bảo vệ:** `diabetes_mas_final` (v3.6 — Hệ Đa Tác Tử Thông Minh Hỗ Trợ Sàng Lọc Đái Tháo Đường Típ 2)
> **Bộ câu hỏi chuẩn:** Ngân hàng 51 câu hỏi vấn đáp *Intelligent System Development* (PTIT)
> **Nguyên tắc học thuật:** Mọi con số, công thức, tên hàm, dòng code và truy vấn Cypher trong tài liệu này được đối chiếu 100% với mã nguồn thực tế và các tệp kết quả `models/*.json`.

---

## MỤC LỤC NHANH

- [0. Phân tách trung thực: Đã triển khai vs Đề xuất tương lai](#0-phân-tách-trung-thực-đã-triển-khai-vs-đề-xuất-tương-lai)
- [Phần 1: Machine Learning & Deep Learning (Q1–Q10 — 15%)](#phần-1-machine-learning--deep-learning-q1q10--15)
- [Phần 2: CNN, RNN & LSTM (Q11–Q18 — 10%)](#phần-2-cnn-rnn--lstm-q11q18--10)
- [Phần 3: Knowledge Graphs, Neo4j & RAG (Q19–Q28 — 15%)](#phần-3-knowledge-graphs-neo4j--rag-q19q28--15)
- [Phần 4: Intelligent Agents & Multi-Agent Systems (Q29–Q38 — 15%)](#phần-4-intelligent-agents--multi-agent-systems-q29q38--15)
- [Phần 5: Ứng dụng Thực tế & Đồ án Diabetes MAS (Q39–Q51 — 45%)](#phần-5-ứng-dụng-thực-tế--đồ-án-diabetes-mas-q39q51--45)

---

## 0. Phân tách trung thực: Đã triển khai vs Đề xuất tương lai

| Nhóm hạng mục | ✅ Đã triển khai & Kiểm chứng được ngay trong `diabetes_mas_final` (v3.6) | 🔮 Đề xuất mở rộng tương lai (KHÔNG nhận vơ là đã làm) |
| :--- | :--- | :--- |
| **Mô hình ML/DL** | `SimpleImputer(median)` → `StandardScaler` → `CalibratedClassifierCV(MLP(64,32,16), method='isotonic', cv=3)` với `early_stopping=True`, ngưỡng tối ưu `0.33` (Test `n=154`: `AUC=0.8161`, `F1=0.6912`, `Recall=0.8704`, `Brier=0.1694`); đối chiếu RF & LR; **Minimal Counterfactual XAI** vectorized | Huấn luyện đa trung tâm trên dữ liệu bệnh viện Việt Nam có thêm `HbA1c`, `LDL-C`, `eGFR`; mô hình ensemble Stacking; giải thích SHAP đầy đủ trên server > 2 GB RAM |
| **Knowledge Graph** | **Đồ thị 2 lớp trên Neo4j AuraDB Cloud (`83377747`)**: `49 :KBEntity` (6 nhóm, 3 nguồn `S1`/`S2`/`S3`) + `12 :CohortGroup` dịch tễ từ 768 bệnh án Pima + `75` quan hệ (`55` tri thức + `20` `SUPPORTS_EVIDENCE`); tối ưu còn **2 Cypher/request**; Circuit Breaker fallback sang `LocalGraphStore` (`NetworkX`) | Chuẩn hóa mã bệnh ICD-10 / SNOMED-CT, kết nối hồ sơ bệnh án điện tử chuẩn HL7 FHIR, cập nhật đồ thị thời gian thực theo từng bệnh viện |
| **Hybrid RAG** | **Okapi BM25 (`k1=1.5, b=0.75`) + TF-IDF Cosine + RRF (`k=60`)** + từ điển song ngữ `kb/synonyms_vi_en.json` trên 3 phác đồ gốc (`S1_byt_vn.txt`, `S2_ada_care.txt`, `S3_who_guidelines.txt`) + **Nạp PDF/TXT động** (`POST /api/kb/upload`, mã `[U1]`–`[U5]`) | Dense neural embeddings (`BGE-M3` / `MedCPT`) + Vector Database chuyên dụng (Qdrant/Weaviate) + Cross-Encoder Reranker |
| **An toàn & LLM** | Luật lâm sàng ADA/WHO + kiểm soát mâu thuẫn 2 chiều + **Uncertainty Band `[0.28, 0.38]`** (`needs_human_review=True`); **`AbstentionGuardrail`** (`POST /api/ask`); **`CitationCritic`** (3 luật cứng); **Dual-Endpoint Gemini REST** (`Vertex AI Express` / `AI Studio`) tự động fallback `template_fallback` khi thiếu key/API chưa bật | Bật Vertex AI API chính thức trên GCP có billing hoặc triển khai LLM y khoa cục bộ (MedGemma/Qwen-Med) với audit log ký số |
| **RL & Giao diện** | **RL 27 trạng thái × 5 hành động** (`5,000` episodes, `Mean Reward = 80.2673`) + **Quỹ đạo 6 tháng** tách biệt hoàn toàn khỏi chẩn đoán; Flask Dashboard (Interactive `vis-network`, `Chart.js`, **Batch CSV Triage** ≤ 50 ca, in PDF A4, Persistent `:AuditLog`, `GET /health`); **`26/26 pytest PASSED`** | Offline RL hiệu chỉnh trên dữ liệu theo dõi dọc thực tế của bệnh nhân (thay cho hàm thưởng mô phỏng); xác thực người dùng OAuth2/RBAC cho bác sĩ & bệnh nhân |

---

## Phần 1: Machine Learning & Deep Learning (Q1–Q10 — 15%)

### Question 1. Khái niệm Machine Learning; phân biệt Supervised, Unsupervised, Reinforcement Learning
- **Trả lời miệng (~1.5 phút):**
  - **Machine Learning (Học máy)** là nhánh của AI cho phép hệ thống tự học quy luật từ dữ liệu kinh nghiệm $E$ cho tác vụ $T$ sao cho độ đo hiệu năng $P$ cải thiện theo $E$, thay vì lập trình cứng từng luật `if-else`.
  - **So sánh 3 hướng học:**
    | Loại hình | Dữ liệu đầu vào | Mục tiêu | Ví dụ thực tế |
    | :--- | :--- | :--- | :--- |
    | **Supervised Learning** | Có nhãn $(x_i, y_i)$ | Học ánh xạ $f: X \to Y$ giảm sai số dự đoán | Dự đoán nguy cơ đái tháo đường từ 8 chỉ số sinh hóa (`Outcome` $\in \{0,1\}$) |
    | **Unsupervised Learning** | Không có nhãn $\{x_i\}$ | Khám phá cấu trúc ẩn, gom cụm, giảm chiều | Phân nhóm bệnh nhân theo kiểu hình chuyển hóa (K-Means, PCA) |
    | **Reinforcement Learning** | Tương tác $(s_t, a_t, r_t, s_{t+1})$ | Học chính sách $\pi^*(a \mid s)$ tối đa hóa phần thưởng chiết khấu dài hạn | Học lịch nhắc tái khám & giáo dục sức khỏe tối ưu theo nguy cơ và tuân thủ |
- **Minh chứng trong dự án:**
  - *Supervised Learning:* `train_model.py` (`L33-L227`) huấn luyện `MLP Calibrated` trên `data/diabetes_dataset.csv` (`768` mẫu có nhãn `Outcome`).
  - *Reinforcement Learning:* `rl_agent.py` (`L192-L312`) huấn luyện Tabular Q-Learning 27 trạng thái × 5 hành động (tách biệt hoàn toàn khỏi chẩn đoán).

---

### Question 2. Quy trình phát triển mô hình Machine Learning đầy đủ (End-to-End Workflow)
- **Trả lời miệng (~2 phút):**
  1. **Thu thập & Kiểm tra dữ liệu (`Data Collection & Inspection`):** Kiểm tra kích thước, kiểu dữ liệu, tỷ lệ mất cân bằng lớp và phát hiện cột gây rò rỉ dữ liệu (*Data Leakage*).
  2. **Tiền xử lý (`Preprocessing`):** Xử lý giá trị thiếu/ngoại lai bất hợp lý, điền khuyết (*imputation*) và chuẩn hóa thang đo (*scaling*).
  3. **Kỹ thuật đặc trưng (`Feature Engineering`):** Chọn đúng tập đặc trưng sinh học hợp lệ, loại bỏ cột nhãn/điểm rủi ro tổng hợp.
  4. **Chia tập & Huấn luyện (`Split & Training`):** Chia phân tầng `Stratified Train/Test` trước khi `fit` bộ tiền xử lý để chống rò rỉ thống kê từ tập test.
  5. **Thẩm định (`Validation`):** Dùng Cross-Validation (`5-fold OOF CV`) để chọn siêu tham số và tối ưu ngưỡng quyết định.
  6. **Kiểm thử độc lập (`Testing`):** Đánh giá một lần cuối trên tập test độc lập bằng nhiều độ đo (`ROC-AUC`, `F1`, `Recall`, `Precision`, `Brier Score`).
- **Minh chứng trong dự án:**
  - `features.py` (`L170-L217`): Loại bỏ cột rò rỉ (`Outcome`, `diabetes_stage`, `diabetes_risk_score`), chuyển giá trị `0` bất hợp lý thành `NaN` (`Glucose`: 5, `BloodPressure`: 35, `SkinThickness`: 227, `Insulin`: 374, `BMI`: 11; **giữ nguyên `Pregnancies=0`**).
  - `train_model.py` (`L33-L104`): Gói `SimpleImputer(strategy="median")` → `StandardScaler()` → `CalibratedClassifierCV(MLP)` trong cùng `sklearn.pipeline.Pipeline` và chỉ `fit` trên `X_train` (`614` mẫu, `stratify=y`, `random_state=42`).

---

### Question 3. Phân biệt Classification và Regression (qua Diabetes, Stock, House Price)
- **Trả lời miệng (~1.5 phút):**
  - **Classification (Phân loại):** Đầu ra $y$ là nhãn rời rạc (nhị phân $\{0,1\}$ hoặc đa lớp); mô hình thường xuất xác suất $P(y=1|x) \in [0,1]$ qua Sigmoid/Softmax.
  - **Regression (Hồi quy):** Đầu ra $y \in \mathbb{R}$ là số thực liên tục; lớp ra tuyến tính không bị chặn.
  - **Liên hệ 3 bài toán:**
    - **Diabetes Prediction (`diabetes_mas_final`):** *Binary Classification* (`Outcome` $\in \{0,1\}$), đầu ra là xác suất hiệu chuẩn $p \in [0,1]$ + phân tầng `LOW/MODERATE/HIGH`.
    - **House Price Prediction:** *Tabular Regression*, đầu ra là giá nhà liên tục (USD/VND) từ diện tích, vị trí, số phòng.
    - **Stock Price Prediction:** *Time-Series Regression*, đầu ra là giá đóng cửa/lợi suất ngày $t+1$ từ chuỗi lịch sử $(x_{t-k}, \dots, x_t)$.
- **Minh chứng trong dự án:** `train_model.py` (`L33-L56`) & `agents.py` (`PredictionDLAgent.run`, `L418-L459`).

---

### Question 4. Kiến trúc mạng nơ-ron nhân tạo (ANN): Input, Hidden, Output, Weights, Biases
- **Trả lời miệng (~1.5 phút):**
  - Một **Multi-Layer Perceptron (ANN)** gồm:
    - **Input Layer:** Nhận vector đặc trưng $\mathbf{x} \in \mathbb{R}^d$ (trong dự án: $d = 8$ chỉ số sinh học đã chuẩn hóa z-score).
    - **Hidden Layers:** Biến đổi phi tuyến qua từng tầng $l$: $\mathbf{z}^{(l)} = \mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}$, $\mathbf{a}^{(l)} = \sigma(\mathbf{z}^{(l)})$ (với ReLU $\max(0, z)$).
    - **Output Layer:** Ánh xạ biểu diễn ẩn về xác suất lớp qua hàm Sigmoid $\hat{y} = \frac{1}{1 + e^{-z}}$.
    - **Weights ($\mathbf{W}$):** Quyết định độ mạnh và chiều ảnh hưởng của mỗi đặc trưng/nơ-ron.
    - **Biases ($\mathbf{b}$):** Dịch chuyển siêu phẳng quyết định để mô hình không bị ép đi qua gốc tọa độ.
- **Minh chứng trong dự án:** `train_model.py` (`L37-L44`) cấu hình `MLPClassifier(hidden_layer_sizes=(64, 32, 16))` — kiến trúc hình phễu nén dần $8 \to 64 \to 32 \to 16 \to 1$.

---

### Question 5. Lan truyền thuận (Forward Propagation) và Lan truyền ngược (Backpropagation)
- **Trả lời miệng (~1.5 phút):**
  - **Forward Propagation:** Đưa $\mathbf{x}$ đi từ input qua các tầng ẩn tới output để tính dự đoán $\hat{y}$ và giá trị hàm mất mát $\mathcal{L}(y, \hat{y})$.
  - **Backpropagation:** Áp dụng **quy tắc chuỗi (Chain Rule)** tính đạo hàm riêng của $\mathcal{L}$ theo từng trọng số đi ngược từ output về input:
    $$\delta^{(L)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(L)}}, \quad \delta^{(l)} = \big((\mathbf{W}^{(l+1)})^\top \delta^{(l+1)}\big) \odot \sigma'(\mathbf{z}^{(l)})$$
    $$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \delta^{(l)}(\mathbf{a}^{(l-1)})^\top, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \delta^{(l)}$$
  - **Cập nhật tham số:** $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$ (trong `MLPClassifier`, bộ tối ưu mặc định `Adam` kết hợp moment bậc 1 và bậc 2 để cập nhật tốc độ học thích nghi).
- **Minh chứng trong dự án:** `train_model.py` (`L37-L56`).

---

### Question 6. Hàm mất mát (Loss Function): MSE, Binary Cross-Entropy (BCE), Categorical Cross-Entropy (CCE)
- **Trả lời miệng (~1.5 phút):**
  - Hàm mất mát đo độ lệch giữa dự đoán $\hat{y}$ và nhãn thật $y$, tạo tín hiệu gradient để huấn luyện mô hình:
    1. **MSE (Mean Squared Error):** $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2$ — dùng cho **Regression** (giá nhà, giá cổ phiếu) vì phạt mạnh sai số lớn; lưu ý trong phân loại xác suất, Brier Score chính là MSE trên xác suất.
    2. **Binary Cross-Entropy (Log Loss):** $\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum_{i=1}^N \big[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\big]$ — dùng cho **Binary Classification** (sàng lọc đái tháo đường `Outcome` $\in \{0,1\}$), phạt rất nặng ca dự đoán tự tin nhưng sai.
    3. **Categorical Cross-Entropy:** $\mathcal{L}_{\text{CCE}} = -\frac{1}{N}\sum_{i=1}^N \sum_{c=1}^C y_{i,c}\log(\hat{y}_{i,c})$ — dùng cho **Multi-class Classification** (ví dụ phân loại 10 chữ số, 3 giai đoạn bệnh).
- **Minh chứng trong dự án:** `MLPClassifier` tối ưu `BCE (log_loss)` trên `Outcome`, còn đánh giá độ hiệu chuẩn xác suất dùng **Brier Score** (`models/model_comparison.json`: `MLP Calibrated = 0.169394`).

---

### Question 7. Gradient Descent (Batch, SGD, Mini-Batch) và vai trò Learning Rate
- **Trả lời miệng (~1.5 phút):**
  - **Gradient Descent** cập nhật tham số ngược hướng gradient để tiến về cực tiểu hàm mất mát: $\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)$.
  - **3 biến thể:**
    - *Batch GD:* Tính gradient trên toàn bộ $N$ mẫu mỗi bước → hướng đi mượt, ổn định nhưng tốn RAM/chậm khi dữ liệu lớn.
    - *Stochastic GD (SGD):* Cập nhật từng 1 mẫu → rất nhanh, dễ thoát cực tiểu địa phương nhưng dao động mạnh.
    - *Mini-Batch GD:* Cập nhật theo lô nhỏ ($B = 32, 64, 200$) → cân bằng tốt nhất giữa tốc độ vector hóa và độ ổn định (mặc định trong `MLPClassifier`).
  - **Vai trò Learning Rate ($\eta$):** $\eta$ quá nhỏ → hội tụ chậm/kẹt; $\eta$ quá lớn → dao động vượt đáy (overshoot) hoặc phân kỳ (NaN).
- **Minh chứng trong dự án:** `train_model.py` (`L37-L44`) dùng `MLPClassifier` với tối ưu `Adam` + `max_iter=1000` (loại bỏ hoàn toàn `ConvergenceWarning`).

---

### Question 8. Overfitting & Underfitting; Train/Val/Test; Regularization, Dropout, Early Stopping
- **Trả lời miệng (~2 phút):**
  - **Underfitting (High Bias):** Mô hình quá đơn giản, lỗi cao trên cả train và test.
  - **Overfitting (High Variance):** Mô hình học thuộc nhiễu tập train (train rất tốt nhưng test kém).
  - **Phân tách Train / Validation / Test:**
    - `Train`: học trọng số; `Validation`: chọn siêu tham số, dừng sớm, tối ưu ngưỡng; `Test`: giữ hoàn toàn độc lập để báo cáo năng lực tổng quát hóa.
  - **Kỹ thuật chống Overfitting:**
    - *L2 Regularization ($\alpha \|\mathbf{W}\|_2^2$):* Phạt trọng số lớn (`alpha=0.0001` mặc định trong `MLPClassifier`).
    - *Dropout:* Tắt ngẫu nhiên một tỷ lệ nơ-ron khi train (thường dùng trong mạng sâu PyTorch/Keras).
    - *Early Stopping:* Theo dõi loss/score trên tập validation nội bộ và dừng huấn luyện khi không cải thiện sau `n_iter_no_change` epoch.
- **Minh chứng trong dự án:**
  - `train_model.py` (`L37-L44`): Bật `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=15`, `max_iter=1000`.
  - `train_model.py` (`L59-L104`): Tối ưu ngưỡng quyết định bằng **5-fold Out-of-Fold CV chỉ trên tập train (`614` mẫu)**, tuyệt đối không chạm `X_test` (`154` mẫu).

---

### Question 9. Đánh giá mô hình phân loại (Confusion Matrix, Precision, Recall, F1) & Vì sao Accuracy gây hiểu lầm trên Pima
- **Trả lời miệng (~2 phút):**
  - Từ **Confusion Matrix** $(TP, FP, TN, FN)$:
    $$\text{Accuracy} = \frac{TP+TN}{N}, \quad \text{Precision} = \frac{TP}{TP+FP}, \quad \text{Recall} = \frac{TP}{TP+FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
  - **Vì sao Accuracy gây hiểu lầm trên Pima Diabetes?** Tập Pima mất cân bằng lớp (`~65%` âm tính, `~35%` dương tính; trên test `n=154` có `100` âm, `54` dương). Một mô hình "ngây thơ" đoán tất cả là `0` vẫn đạt Accuracy `64.9%` nhưng bỏ sót **100% bệnh nhân (`Recall = 0%`)**. Trong sàng lọc y khoa, chi phí của **False Negative (bỏ sót ca bệnh)** nghiêm trọng hơn nhiều so với False Positive (gọi đi xét nghiệm khẳng định `HbA1c/OGTT`).
- **Minh chứng thực nghiệm (`models/ablation_results.json` — Ablation 1, Test `n=154`):**
  | Cấu hình | ROC-AUC | F1-score | Recall | Precision | Brier | FN (Bỏ sót) | FP |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | A. MLP Raw (`t=0.50`) | `0.8193` | `0.5962` | `57.41%` | `62.00%` | `0.1661` | `23` | `19` |
  | B. MLP Calibrated (`t=0.50`) | `0.8161` | `0.5905` | `57.41%` | `60.78%` | `0.1694` | `23` | `20` |
  | **C. MLP Calibrated (`t=0.33`)** | `0.8161` | **`0.6912`** | **`87.04%`** | `57.32%` | `0.1694` | **`7`** (`-69.6%`) | `35` |

---

### Question 10. So sánh Classification vs Regression thực tế & Thách thức triển khai DL lên Web API
- **Trả lời miệng (~2 phút):**
  - Classification ra quyết định nhãn/phân tầng kèm ngưỡng ưu tiên Recall hay Precision; Regression dự báo đại lượng liên tục cần theo dõi độ lệch đơn vị (`MAE/RMSE`).
  - **6 thách thức khi Deploy mô hình DL thành Web API thực tế (và cách dự án giải quyết):**
    1. *Training–Serving Skew:* Giải quyết bằng đóng gói `Imputer + Scaler + Calibrated MLP` chung một `Pipeline` (`models/mlp_calibrated.joblib`).
    2. *Dữ liệu nhập lỗi/ngoại lai:* Giải quyết bằng `PatientDataAgent` (`features.py: validate_patient_data`, trả HTTP `400` khi `BMI=500` hoặc thiếu trường).
    3. *Cold-start / Thiếu file model:* Giải quyết trong `PredictionDLAgent.model` (`agents.py: L111-L123`) tự huấn luyện lại nếu thiếu `.joblib`.
    4. *Giới hạn RAM & Độ trễ (512 MB trên Render Free):* Không cài `torch`/`transformers`, dùng `scikit-learn` + `gunicorn` (`Dockerfile`, `render.yaml`) + vectorized batch inference.
    5. *Đứt kết nối DB bên ngoài & Container ngủ đông:* Giải quyết bằng Circuit Breaker fallback `NetworkX`, `Persistent :AuditLog` trên AuraDB và endpoint `GET /health` (`app.py: L239-L260`).
    6. *An toàn luồng & Nhật ký kiểm toán:* Dùng `threading.Lock()` trong `MonitoringAgent` (`agents.py: L1792-L1805`) và đọc log bằng `deque(maxlen=limit)` (`app.py: L199-L237`).

---

## Phần 2: CNN, RNN & LSTM (Q11–Q18 — 10%)

### Question 11. Kiến trúc Mạng Nơ-ron Tích chập (CNN)
- **Trả lời miệng (~1.5 phút):**
  - **CNN** chuyên xử lý dữ liệu có cấu trúc lưới không gian (ảnh 2D, tín hiệu 1D) nhờ tính chia sẻ trọng số (*parameter sharing*) và liên kết cục bộ (*local connectivity*).
  - **Các thành phần chính:**
    - *Convolutional Layer & Filters (Kernels):* Quét các bộ lọc nhỏ (ví dụ $3\times 3$) trên ảnh để phát hiện cạnh, góc, kết cấu.
    - *Feature Maps:* Đầu ra 2D sau khi áp mỗi bộ lọc, thể hiện vị trí xuất hiện của đặc trưng.
    - *Activation Function (ReLU):* Đưa tính phi tuyến $\max(0, x)$ giúp học biên quyết định phức tạp.
    - *Pooling Layer (Max/Avg Pooling):* Giảm kích thước không gian, giảm tham số và tạo tính bất biến dịch chuyển cục bộ.
    - *Fully Connected + Softmax:* Tổng hợp đặc trưng cấp cao để phân loại ảnh.
- **Liên hệ bảo vệ đồ án:** Dữ liệu Pima Diabetes là **dữ liệu bảng 8 đặc trưng độc lập** không có tương quan lân cận không gian giữa cột `Glucose` và `BMI`, nên dùng **MLP Calibrated** thay vì CNN.

---

### Question 12. Phép tích chập (Convolution): Kernel Size, Stride, Padding, Number of Filters
- **Trả lời miệng (~1.5 phút):**
  - Phép tích chập tính tổng tích phần tử giữa kernel $K$ kích thước $F \times F$ và vùng ảnh cục bộ tại mỗi vị trí trượt.
  - Công thức kích thước đầu ra:
    $$O = \left\lfloor \frac{W - F + 2P}{S} \right\rfloor + 1$$
    - **Kernel Size ($F$):** Kích thước vùng tiếp nhận cục bộ ($3\times 3$ phổ biến vì gọn tham số và chồng nhiều tầng vẫn có vùng tiếp nhận lớn).
    - **Stride ($S$):** Bước nhảy khi trượt bộ lọc ($S=2$ giảm kích thước một nửa).
    - **Padding ($P$):** Thêm viền số 0 (`same` giữ nguyên kích thước, `valid` không thêm viền) giúp không mất thông tin biên ảnh.
    - **Number of Filters ($C_{\text{out}}$):** Số lượng feature maps đầu ra, mỗi filter học một mẫu đặc trưng khác nhau.
- **Liên hệ bảo vệ đồ án:** Với 8 cột dữ liệu bảng Pima không có trật tự không gian (đổi thứ tự cột không đổi bản chất bệnh nhân), tích chập cục bộ là không phù hợp; MLP kết nối đầy đủ học tương tác giữa mọi cặp đặc trưng (ví dụ `Glucose × BMI × Age`).

---

### Question 13. Vì sao CNN hiệu quả cho phân loại ảnh? Phân cấp đặc trưng (Feature Hierarchy)
- **Trả lời miệng (~1.5 phút):**
  - **2 lý do hiệu quả:** (1) Giảm mạnh số tham số so với MLP (một ảnh $224\times 224\times 3$ nối thẳng vào MLP 1000 nút tốn >150 triệu trọng số ngay tầng đầu), (2) Bảo toàn cấu trúc 2D và bất biến dịch chuyển.
  - **Phân cấp đặc trưng (Feature Hierarchy):**
    - *Tầng nông:* Học đặc trưng cấp thấp (cạnh ngang/dọc, độ tương phản, mảng màu).
    - *Tầng giữa:* Ghép cạnh thành hình khối, góc, kết cấu, bộ phận nhỏ.
    - *Tầng sâu:* Nhận diện cấu trúc ngữ nghĩa toàn cục (khuôn mặt, tổn thương đáy mắt võng mạc...).
- **Liên hệ bảo vệ đồ án:** Nếu mở rộng đồ án trong tương lai sang **sàng lọc ảnh đáy mắt (Diabetic Retinopathy)**, CNN (ResNet/EfficientNet) sẽ là lựa chọn chuẩn xác; còn với bảng 8 chỉ số sinh hóa hiện tại, MLP là lựa chọn hợp lý và hiệu quả hơn.

---

### Question 14. Quy trình xây dựng ứng dụng phân loại ảnh dùng CNN
- **Trả lời miệng (~1.5 phút):**
  1. **Tiền xử lý ảnh:** Resize đồng nhất (vd $224\times 224$), chuẩn hóa pixel $[0,1]$ hoặc theo mean/std ImageNet, **Data Augmentation** (lật ngang, xoay nhẹ, đổi sáng) chống overfitting.
  2. **Huấn luyện & Transfer Learning:** Tận dụng backbone đã tiền huấn luyện (ResNet/MobileNet), đóng băng tầng đầu và fine-tune tầng cuối bằng CCE Loss.
  3. **Validation:** Theo dõi Val Accuracy/Macro-F1, lưu checkpoint tốt nhất (`ModelCheckpoint`, `EarlyStopping`).
  4. **Inference & Deployment:** Xuất ONNX/SavedModel, phục vụ qua REST API nhận ảnh multipart, tiền xử lý đúng hệt lúc train và trả nhãn + confidence.
- **Liên hệ bảo vệ đồ án:** Tư duy chuẩn hóa Pipeline tiền xử lý nhất quán giữa train và serve trong CNN hoàn toàn tương đồng với cách `diabetes_mas_final` đóng gói `SimpleImputer + StandardScaler + Calibrated MLP` trong `models/mlp_calibrated.joblib`.

---

### Question 15. Mạng Nơ-ron Hồi quy (RNN): Hidden State và lan truyền thông tin theo chuỗi
- **Trả lời miệng (~1.5 phút):**
  - **RNN** được thiết kế cho dữ liệu tuần tự $(x_1, x_2, \dots, x_T)$ (văn bản, chuỗi thời gian giá cổ phiếu, đường huyết CGM liên tục).
  - Tại mỗi bước thời gian $t$, RNN duy trì **trạng thái ẩn (Hidden State)** $h_t$ đóng vai trò bộ nhớ ngắn hạn tổng hợp quá khứ:
    $$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h), \quad \hat{y}_t = W_{hy} h_t + b_y$$
  - Cùng một bộ trọng số $(W_{xh}, W_{hh}, W_{hy})$ được chia sẻ qua mọi bước thời gian và huấn luyện bằng **Backpropagation Through Time (BPTT)**.
- **Liên hệ bảo vệ đồ án:** Dữ liệu Pima chỉ là ảnh chụp cắt ngang tại **1 thời điểm duy nhất** (cross-sectional, $T=1$) nên không cần RNN; khi mô phỏng diễn tiến **6 tháng** (`rl_agent.py`), hệ thống dùng chuyển trạng thái Markov trong RL thay cho RNN vì không có tập chuỗi thời gian y khoa thật.

---

### Question 16. Vấn đề Vanishing Gradient & Exploding Gradient trong RNN
- **Trả lời miệng (~1.5 phút):**
  - Khi lan truyền ngược qua $T$ bước thời gian (BPTT), gradient chứa tích liên tiếp của ma trận trọng số $W_{hh}$ và đạo hàm $\tanh'$:
    $$\frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^T \text{diag}\big(1 - h_t^2\big) W_{hh}^\top$$
  - **Vanishing Gradient:** Do $0 \le 1 - h_t^2 \le 1$, nếu giá trị riêng lớn nhất của $W_{hh} < 1$, tích giảm theo hàm mũ về $0$ → mạng **quên ngữ cảnh xa** (không học được long-term dependencies).
  - **Exploding Gradient:** Nếu giá trị riêng $> 1$, tích bùng nổ theo hàm mũ → trọng số `NaN`/phân kỳ (khắc phục bằng *Gradient Clipping*).
  - **Giải pháp căn cơ cho Vanishing Gradient:** Sử dụng kiến trúc có cổng nhớ **LSTM** hoặc **GRU**.

---

### Question 17. Kiến trúc LSTM (Forget, Input, Output Gate, Cell State, Hidden State)
- **Trả lời miệng (~2 phút):**
  - **LSTM (Long Short-Term Memory)** bổ sung **Cell State ($c_t$)** — "đường cao tốc tuyến tính" giúp gradient chảy ngược qua nhiều bước thời gian mà ít bị suy hao — điều khiển bởi 3 cổng Sigmoid $\sigma(\cdot) \in [0,1]$:
    1. **Forget Gate ($f_t$):** Quyết định quên hay giữ bao nhiêu thông tin từ quá khứ $c_{t-1}$: $f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$.
    2. **Input Gate ($i_t$) & Ứng viên ($\tilde{c}_t$):** Quyết định thông tin mới nào được ghi vào ô nhớ: $i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$, $\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$.
    3. **Cập nhật Cell State:** $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ (phép cộng giúp chống triệt tiêu gradient).
    4. **Output Gate ($o_t$) & Hidden State ($h_t$):** Chọn lọc thông tin xuất ra bước $t$: $o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$, $h_t = o_t \odot \tanh(c_t)$.

---

### Question 18. So sánh CNN vs RNN vs LSTM & Vì sao RNN/LSTM hợp cho dự đoán giá chứng khoán
- **Trả lời miệng (~2 phút):**
  | Tiêu chí | CNN | RNN chuẩn | LSTM | MLP (dùng trong Diabetes MAS) |
  | :--- | :--- | :--- | :--- | :--- |
  | **Cấu trúc dữ liệu** | Lưới 2D/1D (Ảnh) | Chuỗi ngắn | Chuỗi dài (Time-Series, Text) | Dữ liệu bảng độc lập (Tabular) |
  | **Cơ chế đặc trưng** | Tích chập cục bộ + Pooling | Hidden state $h_t$ | Cell state $c_t$ + 3 cổng | Kết nối đầy đủ mọi đặc trưng |
  | **Ưu điểm** | Rất nhanh, bất biến vị trí | Ít tham số hơn LSTM | Học phụ thuộc dài hạn, chống vanishing | Gọn nhẹ, dễ hiệu chuẩn xác suất & XAI |
  | **Hạn chế** | Không có bộ nhớ chuỗi dài | Dễ triệt tiêu gradient | Nặng hơn, khó song song theo bước $t$ | Không nắm cấu trúc không gian/thời gian |
  - **Vì sao LSTM hợp cho giá chứng khoán?** Giá cổ phiếu là chuỗi thời gian có tính phụ thuộc nhiều phiên (xu hướng tuần/tháng, chu kỳ báo cáo tài chính); cổng nhớ $c_t$ của LSTM lưu giữ xu hướng dài hạn đồng thời lọc nhiễu ngắn hạn.
  - **Liên hệ bảo vệ đồ án:** Ngược lại, trong `diabetes_mas_final`, đầu vào là 8 chỉ số bảng cắt ngang không có trục thời gian → **MLP Calibrated** tối ưu hơn cả về độ chính xác (`AUC = 0.8161`, `Recall = 87.04%`), độ hiệu chuẩn (`Brier = 0.1694`) lẫn tốc độ suy luận (`~28–35 ms` kể cả Counterfactual XAI).

---

## Phần 3: Knowledge Graphs, Neo4j & RAG (Q19–Q28 — 15%)

### Question 19. Knowledge Graph là gì? Entities, Relationships, Properties, Attributes (Ví dụ Đái tháo đường)
- **Trả lời miệng (~1.5 phút):**
  - **Knowledge Graph (Đồ thị Tri thức)** là cấu trúc biểu diễn tri thức dưới dạng mạng lưới có hướng gồm các **Thực thể (Entities/Nodes)** kết nối bằng các **Quan hệ có ngữ nghĩa (Relationships/Edges)**, kèm **Thuộc tính (Properties/Attributes)** dạng `key: value`.
  - **Ví dụ thực tế từ `kb/kb_data.py`:**
    - *Entity:* `(:KBEntity:Biomarker {id: "BIO_GLUCOSE_DIABETIC", name: "Glucose huyết tương >= 126 mg/dL", source_id: "S2", citation: "ADA Standards of Care - Section 2"})`
    - *Relationship:* `-[:INDICATES {description: "Ngưỡng đường huyết lúc đói gợi ý chẩn đoán đái tháo đường"}]->`
    - *Target Entity:* `(:KBEntity:Condition {id: "COND_T2D", name: "Đái tháo đường típ 2", source_id: "S1"})`
- **Minh chứng trong dự án:** `kb/kb_data.py` (`49` thực thể thuộc 6 nhóm `Condition`, `Biomarker`, `RiskFactor`, `Complication`, `Intervention`, `Guideline`; `55` quan hệ có hướng).

---

### Question 20. Biểu diễn Bộ ba Subject–Predicate–Object (5 bộ ba thật từ dự án)
- **Trả lời miệng (~1.5 phút):**
  - Mỗi phát biểu tri thức được biểu diễn chuẩn dưới dạng bộ ba `(Subject, Predicate, Object)` giúp máy vừa lưu trữ cấu trúc vừa suy luận đa bước.
  - **5 bộ ba thật đang chạy trong `kb/kb_data.py` & `kb/load_kb.py`:**
    1. `(BIO_GLUCOSE_DIABETIC [Glucose >= 126 mg/dL])` —`[INDICATES]`→ `(COND_T2D [Đái tháo đường típ 2])` `[S2]`
    2. `(RF_OBESE_BMI [BMI >= 30 kg/m²])` —`[INCREASES_RISK_OF]`→ `(COND_INSULIN_RESISTANCE [Kháng Insulin])` `[S3]`
    3. `(COND_T2D [Đái tháo đường típ 2])` —`[CAUSES]`→ `(COMP_NEPHROPATHY [Bệnh thận đái tháo đường])` `[S1]`
    4. `(COND_T2D [Đái tháo đường típ 2])` —`[MANAGED_BY]`→ `(INT_WEIGHT_MANAGEMENT [Kiểm soát cân nặng giảm 5–7%])` `[S2]`
    5. `(COHORT_COMBO_GLU_BMI [Nhóm Pima Glucose>=126 & BMI>=30])` —`[SUPPORTS_EVIDENCE]`→ `(COND_T2D [Đái tháo đường típ 2])` *(Lớp 2 dịch tễ từ 768 ca thật)*.

---

### Question 21. Neo4j và Mô hình Property Graph
- **Trả lời miệng (~1.5 phút):**
  - **Neo4j** là hệ quản trị cơ sở dữ liệu đồ thị gốc (*native graph database*) sử dụng **Labeled Property Graph Model**:
    - **Nodes:** Có thể mang nhiều nhãn (`:KBEntity:Biomarker`, `:CohortGroup`, `:AuditLog`) và lưu cặp thuộc tính `key-value`.
    - **Relationships:** Luôn có hướng, có loại (`INDICATES`, `CAUSES`, `SUPPORTS_EVIDENCE`...) và có thể mang thuộc tính mô tả.
    - **Index-Free Adjacency:** Mỗi nút lưu trực tiếp con trỏ vật lý tới các nút lân cận → duyệt 1-hop/2-hop có độ phức tạp $O(\text{bậc nút})$, không phụ thuộc tổng kích thước bảng như `JOIN` trong SQL.
- **Minh chứng trong dự án:** Triển khai thực tế trên **Neo4j AuraDB Cloud** (`neo4j+s://83377747.databases.neo4j.io`, database `83377747`), có ràng buộc `UNIQUE` trên `KBEntity.id`, `CohortGroup.id`, `AuditLog.request_id` (`kb/load_kb.py: L790-L905`).

---

### Question 22. Ngôn ngữ truy vấn Cypher cơ bản (CREATE/MERGE/MATCH)
- **Trả lời miệng (~1.5 phút):**
  - Cypher sử dụng cú pháp đồ họa trực quan ASCII: nút trong `( )`, quan hệ trong `-[ ]->`.
  - **Ví dụ tạo & truy vấn `Patient` – `Disease` (theo đề thi):**
    ```cypher
    MERGE (p:Patient {patient_id: "BN_001", glucose: 158, bmi: 34.5, age: 48})
    MERGE (d:Disease {id: "COND_T2D", name: "Đái tháo đường típ 2"})
    MERGE (p)-[:HAS_HIGH_RISK_OF {probability: 0.812}]->(d)
    RETURN p, d;

    MATCH (p:Patient)-[r:HAS_HIGH_RISK_OF]->(d:Disease)
    WHERE p.patient_id = "BN_001"
    RETURN p.patient_id, p.glucose, r.probability, d.name;
    ```
  - **Minh chứng lệnh Cypher thật trong `kb/load_kb.py` (`L817-L878`):** Dùng `MERGE (n:KBEntity {id: $id}) SET n += ...` để nạp idempotent (chạy lại nhiều lần không sinh nút trùng) và `MATCH (c:CohortGroup)-[r:SUPPORTS_EVIDENCE]->(k:KBEntity)` cho đồ thị 2 lớp.

---

### Question 23. Thiết kế Knowledge Graph cho bài toán Đái tháo đường
- **Trả lời miệng (~1.5 phút):**
  - Trong `diabetes_mas_final`, đồ thị được thiết kế theo **Kiến trúc 2 lớp**:
    - **Lớp 1 — Tri thức lâm sàng chuẩn (`49 :KBEntity`, `55` quan hệ trong `kb/kb_data.py`):**
      - 6 nhóm thực thể: `Biomarker` (10), `Condition` (8), `RiskFactor` (8), `Complication` (8), `Intervention` (10), `Guideline` (5).
      - 5 loại quan hệ: `INDICATES` (10), `INCREASES_RISK_OF` (14), `CAUSES` (10), `MANAGED_BY` (12), `RECOMMENDED_FOR` (9).
      - Mọi nút bắt buộc mang `source_id` (`S1` Bộ Y tế VN: 16 nút, `S2` ADA: 22 nút, `S3` WHO: 11 nút) và `citation`.
    - **Lớp 2 — Bằng chứng Dịch tễ Cohort (`12 :CohortGroup`, `20` quan hệ `SUPPORTS_EVIDENCE` trong `kb/load_kb.py: L36-L178`):** Tính thống kê thực tế (`sample_count`, `positive_count`, `prevalence_pct`) từ 768 bệnh án Pima theo phân tầng Glucose, BMI, Age và tổ hợp nguy cơ cao.

---

### Question 24. Neo4j hỗ trợ Truy xuất Tri thức & Suy luận đa bước (Multi-Hop Traversal)
- **Trả lời miệng (~1.5 phút):**
  - Nhờ liên kết có hướng, Neo4j cho phép duyệt chuỗi nhân quả nhiều bước để giải thích *tại sao* một chỉ số bất thường lại dẫn tới biến chứng và cần can thiệp cụ thể — điều tìm kiếm từ khóa đơn thuần không làm được.
  - **Ví dụ truy vấn 2-hop thật đang chạy trong `kb/load_kb.py` (`L557-L566`):**
    ```cypher
    MATCH (a:KBEntity)-[r1]->(b:KBEntity)-[r2]->(c:KBEntity)
    WHERE a.id IN $ids AND a.id <> c.id
    RETURN a.id AS aid, a.name AS aname, a.source_id AS asrc, type(r1) AS r1type,
           b.id AS bid, b.name AS bname, b.source_id AS bsrc, type(r2) AS r2type,
           c.id AS cid, c.name AS cname, c.source_id AS csrc
    LIMIT 15;
    ```
  - **Kết quả đường đi sinh ra:** `Glucose >= 126 mg/dL -[INDICATES]-> Đái tháo đường típ 2 -[CAUSES]-> Bệnh thận đái tháo đường [S2][S1]`.
  - **Tối ưu hiệu năng đã làm:** Lọc `seed_nodes` trong RAM (`_cached_all_nodes`) và dựng đường đi 1-hop bằng Python từ kết quả 1-hop → **giảm 50% số truy vấn Cypher** (từ 4 xuống còn đúng **2 truy vấn/request**).

---

### Question 25. Retrieval-Augmented Generation (RAG) là gì và vì sao kết hợp Retrieval với LLM?
- **Trả lời miệng (~1.5 phút):**
  - **RAG** là kiến trúc tách rời **tri thức miền** (lưu ngoài trong kho văn bản/đồ thị) khỏi **năng lực ngôn ngữ/tổng hợp** (Template hoặc LLM). Trước khi sinh câu trả lời, hệ thống truy xuất các bằng chứng liên quan nhất và ép câu trả lời phải bám sát vào ngữ cảnh truy xuất được (*grounding*).
  - **4 lý do kết hợp Retrieval với LLM/Generator:** (1) Giảm mạnh **ảo giác (hallucination)**, (2) Cập nhật phác đồ mới mà không phải huấn luyện lại mô hình (như tính năng `POST /api/kb/upload` nạp PDF/TXT động), (3) Bắt buộc **trích dẫn nguồn kiểm chứng được** (`[S1]`–`[S3]`, `[U1]`), (4) Bảo mật tri thức nội bộ.

---

### Question 26. Kiến trúc hoàn chỉnh của một hệ thống RAG
- **Trả lời miệng (~1.5 phút):**
  1. **Document Ingestion:** Đọc tài liệu nguồn (`kb/medical_docs/*.txt` và file `.pdf`/`.txt` tải lên qua `pypdf`).
  2. **Text Chunking:** Chia đoạn theo đoạn văn (`\n\n`) cho tài liệu gốc, hoặc `chunk_size=500` ký tự, `overlap=100` ký tự cho tài liệu động (`KGRAGAgent._chunk_text`, `agents.py: L975-L1004`).
  3. **Indexing / Representation:** Trong hệ thống nhẹ (< 512 MB RAM), lập chỉ mục song song **TF-IDF n-gram (1,2)** và **Okapi BM25 (`k1=1.5, b=0.75`)**; ở kiến trúc dense đầy đủ sẽ mã hóa bằng Embedding Model vào Vector DB.
  4. **Retrieval & Fusion:** Mở rộng truy vấn song ngữ Việt–Anh (`kb/synonyms_vi_en.json`), truy xuất song song BM25 + TF-IDF + Graph 2 lớp và hợp nhất bằng **Reciprocal Rank Fusion (RRF, $k=60$)**.
  5. **Grounded Generation & Verification:** Tổng hợp câu trả lời (`Template Mode` hoặc `Gemini Dual-Endpoint`) và hậu kiểm bằng **`CitationCritic`** (`agents.py: L1359-L1441`).

---

### Question 27. So sánh Keyword Retrieval vs Vector Similarity Search vs Knowledge Graph Retrieval
- **Trả lời miệng (~2 phút):**
  | Phương pháp | Nguyên lý | Ưu điểm | Hạn chế | Cách dự án khắc phục |
  | :--- | :--- | :--- | :--- | :--- |
  | **Keyword (BM25)** | Khớp từ vựng chính xác có trọng số IDF và chuẩn hóa độ dài đoạn | Chính xác cao với mã bệnh, ngưỡng số (`126 mg/dL`, `SGLT2i`), rất nhẹ RAM | Bỏ sót từ đồng nghĩa / khác ngôn ngữ (Việt–Anh) | Kết hợp `kb/synonyms_vi_en.json` mở rộng lâm sàng & triệu chứng đời thường |
  | **Vector / TF-IDF Cosine** | Tính góc cosine giữa biểu diễn vector truy vấn và tài liệu | Xếp hạng tốt độ tương đồng tổng thể | TF-IDF yếu với ngữ nghĩa ẩn; dense embedding nặng RAM (> 500 MB) | Hợp nhất **BM25 + TF-IDF bằng RRF ($k=60$)** giữ RAM < 512 MB |
  | **Knowledge Graph (Cypher)** | Duyệt cấu trúc thực thể – quan hệ nhiều bước | Suy luận nhân quả minh bạch (`Biomarker → Condition → Complication`), có thống kê Cohort | Tốn công xây dựng ontology, không phủ hết văn bản dài | Dùng **Hybrid KG-RAG** kết hợp cả 3 nguồn! |
- **Minh chứng thực nghiệm (`models/ablation_results.json` — Ablation 3 & 4):**
  - *Ablation 3 (10 câu lâm sàng):* Bật song ngữ tăng EN Doc Cosine từ `0.0091` → **`0.1696`** ($\times 18.6$), EN hits `1/30` → **`20/30` (10/10 câu)**.
  - *Ablation 4 (10 câu triệu chứng đời thường như "khát nước tiểu nhiều tê bì chân tay mờ mắt"):* TF-IDF thuần chỉ trúng `1/30` đoạn EN (`1/10` câu), còn **Hybrid BM25+TF-IDF+RRF** trúng **`24/30` đoạn EN (`10/10` câu)** (`Avg BM25: 6.2144 → 17.6871`).

---

### Question 28. Tích hợp Neo4j Knowledge Graph và RAG trong Trợ lý Đái tháo đường
- **Trả lời miệng (~1.5 phút):**
  - Trong `KGRAGAgent.run()` (`agents.py: L1202-L1356`), hệ thống kết hợp **3 kênh song song**:
    1. **Structured Graph Retrieval:** Từ danh sách `kb_ids` do `RuleBasedAgent` kích hoạt, chạy 2 truy vấn Cypher trên Neo4j AuraDB (hoặc `LocalGraphStore` fallback) để lấy nút gốc, lân cận 1-hop và đường đi suy luận 2-hop.
    2. **Cohort Epidemiology Layer:** Truy vấn các nút `:CohortGroup` khớp chỉ số bệnh nhân để đưa tỷ lệ mắc thực tế từ 768 bệnh án Pima (`cohort_insights`).
    3. **Hybrid Text RAG:** Mở rộng song ngữ truy vấn → chấm điểm **BM25 + TF-IDF + RRF** trên `S1_byt_vn.txt`, `S2_ada_care.txt`, `S3_who_guidelines.txt` (và tài liệu phiên `[U1]`–`[U5]`).
  - Cuối cùng `ExplanationAgent` + `CitationCritic` chỉ được phép tổng hợp từ tập nguồn đã truy xuất, đạt **100% độ phủ trích dẫn (50/50 ca)** trong `models/mas_benchmark.json`.

---

## Phần 4: Intelligent Agents & Multi-Agent Systems (Q29–Q38 — 15%)

### Question 29. Intelligent Agent là gì? Environment, Perception, State, Action, Goal, Decision-making
- **Trả lời miệng (~1.5 phút):**
  - **Intelligent Agent (Tác tử Thông minh)** là thực thể phần mềm nhận thức môi trường qua cảm biến (*Perception*), duy trì trạng thái nội tại (*State*), ra quyết định (*Decision-making*) hướng mục tiêu (*Goal*) và thực thi hành động (*Action*) tác động lại môi trường.
  - **Ánh xạ trực tiếp trong `diabetes_mas_final`:**
    - *Environment:* Hồ sơ 8 chỉ số sinh hóa bệnh nhân, câu hỏi lâm sàng, kho tri thức Neo4j AuraDB và trạng thái kết nối mạng.
    - *Perception:* `PatientDataAgent` nhận JSON/CSV đầu vào, `AbstentionGuardrail` đọc câu hỏi tự do.
    - *State:* Hồ sơ chuẩn hóa `cleaned_data`, cờ `needs_human_review`, trạng thái RL 27 chiều `(RiskTier | Adherence | ClinicalBurden)`.
    - *Goal:* Sàng lọc chính xác (Recall cao), phát hiện mâu thuẫn an toàn, trích dẫn chuẩn `[S1]`–`[S3]` và tuyệt đối không ảo giác/kê đơn.
    - *Action:* Trả báo cáo có trích dẫn, bật cảnh báo đỏ yêu cầu bác sĩ duyệt, từ chối suy đoán (`INSUFFICIENT_INFO`), hoặc chuyển mạch `local_fallback`.

---

### Question 30. Kiến trúc tổng quát của một Intelligent Agent
- **Trả lời miệng (~1.5 phút):**
  - Mỗi tác tử gồm 5 khối chức năng:
    1. **Input / Perception Interface:** Tiếp nhận `AgentMessage` hoặc dữ liệu thô (`patient_msg`, `dl_msg`).
    2. **Internal Processing:** Tiền xử lý, chuẩn hóa, suy luận hoặc truy xuất.
    3. **Knowledge / Model Base:** Mô hình DL (`mlp_calibrated.joblib`), bộ luật ADA/WHO, đồ thị 2 lớp Neo4j/NetworkX, Q-table 27 trạng thái.
    4. **Decision Mechanism:** Phân tầng nguy cơ, kiểm tra mâu thuẫn & vùng bất định, chọn hành động `argmax Q(s, a)`, kiểm duyệt `CitationCritic`.
    5. **Output Interface:** Đóng gói kết quả thành `AgentMessage` chuẩn 6 trường gửi lại `CoordinatorAgent`.
- **Minh chứng trong dự án:** `schemas.py` (`L21-L62`) & `agents.py` (`PatientDataAgent` → `MonitoringAgent`).

---

### Question 31. Phân biệt Single-Agent System và Multi-Agent System (MAS)
- **Trả lời miệng (~1.5 phút):**
  - **Single-Agent:** Một khối xử lý duy nhất gánh toàn bộ nhiệm vụ (nhập liệu, dự đoán, tra cứu, giải thích). Dễ dính lỗi dây chuyền, khó kiểm thử độc lập và khó kiểm soát mâu thuẫn.
  - **Multi-Agent System (MAS):** Gồm nhiều tác tử chuyên biệt phối hợp qua giao thức chung.
  - **Khi nào MAS vượt trội hơn Single-Agent?** Khi bài toán đòi hỏi **nhiều mô thức tri thức khác nhau** và **kiểm chứng chéo (cross-verification)**: trong dự án, `PredictionDLAgent` (học sâu thống kê) được đối chiếu chéo bởi `RuleBasedAgent` (luật lâm sàng ADA/WHO) để bắt các ca âm tính giả hoặc bất định, còn `KGRAGAgent` cung cấp căn cứ minh bạch và `RLSimulationAgent` tách biệt hoàn toàn nhánh mô phỏng hành vi.

---

### Question 32. Kiến trúc của một Multi-Agent System (Roles, Communication, Coordination, Cooperation, Task Allocation)
- **Trả lời miệng (~1.5 phút):**
  - **Agent Roles (Vai trò):** 7 tác tử chuyên biệt + `RLSimulationAgent` + `AbstentionGuardrail` + `CitationCritic`.
  - **Communication (Giao tiếp):** Thông điệp chuẩn hóa `AgentMessage(request_id, agent, status, payload, evidence, version)` (`schemas.py: L21-L62`).
  - **Coordination (Điều phối):** `CoordinatorAgent` (`agents.py: L1827-L2631`) điều phối thứ tự, đo độ trễ từng bước (`_timed_call`), xử lý dừng sớm khi validation fail hoặc guardrail chặn.
  - **Cooperation (Hợp tác):** Đầu ra `kb_ids` của `RuleBasedAgent` làm hạt giống truy vấn cho `KGRAGAgent`; kết quả cả 4 tác tử trước hợp nhất vào `ExplanationAgent`.
  - **Task Allocation (Phân bổ tác vụ):** Định tuyến động theo ý định trong `CoordinatorAgent.ask_question()` (`NAMED_PERSON_NO_METRICS` chỉ gọi `AbstentionGuardrail` + `KGRAGAgent`, chặn `PredictionDLAgent`).

---

### Question 33. So sánh kiến trúc Centralized, Decentralized và Hierarchical MAS
- **Trả lời miệng (~1.5 phút):**
  | Kiến trúc | Cơ chế điều phối | Ưu điểm | Nhược điểm |
  | :--- | :--- | :--- | :--- |
  | **Centralized (Tập trung)** | Một bộ điều phối trung tâm giao việc & tổng hợp kết quả | Dễ kiểm soát thứ tự, dễ kiểm toán (`trace`), đảm bảo an toàn y khoa | Bộ điều phối là điểm nghẽn nếu mở rộng hàng nghìn nút |
  | **Decentralized (Phi tập trung)** | Các tác tử tự thương lượng ngang hàng (P2P/Contract Net) | Chịu lỗi tốt, mở rộng linh hoạt | Khó đảm bảo thứ tự & kiểm duyệt nhất quán trong y tế |
  | **Hierarchical (Phân tầng)** | Tác tử cấp trên điều phối các nhóm tác tử chuyên biệt cấp dưới | Cân bằng kiểm soát và mô-đun hóa | Thiết kế tầng giao tiếp phức tạp hơn |
- **Minh chứng trong dự án:** `diabetes_mas_final` dùng kiến trúc **Centralized / Hierarchical nhẹ** với `CoordinatorAgent` ở tầng điều phối trung tâm vì bài toán sàng lọc y khoa yêu cầu **tính xác định (deterministic order)**, dừng tức thì khi lỗi sinh học (`PatientDataAgent`) và ghi `AuditLog` đầy đủ mọi bước.

---

### Question 34. Cơ chế giao tiếp giữa các Agent (Message-Based, Shared Knowledge, Task Delegation)
- **Trả lời miệng (~1.5 phút):**
  1. **Message-Based Communication:** Mọi tác tử trao đổi qua dataclass `AgentMessage` gồm đúng **6 trường** (`request_id`, `agent`, `status`, `payload`, `evidence`, `version="2.0"`) trong `schemas.py` (`L21-L62`), giúp kiểm tra schema tự động và hiển thị trực quan nút **Raw Agent Messages (JSON)** trên Dashboard.
  2. **Shared Knowledge:** Kho tri thức chung 2 lớp trên Neo4j AuraDB (`:KBEntity` + `:CohortGroup`) và `models/model_meta.json` (chứa `feature_medians`, `optimal_threshold=0.33`).
  3. **Task Delegation:** `CoordinatorAgent` ủy quyền theo ngữ cảnh (`assess` cho 1 ca, `assess_batch` cho lô CSV ≤ 50 ca, `ask_question` cho hỏi đáp tự do).

---

### Question 35. Reinforcement Learning là gì? State, Action, Reward, Policy, Environment
- **Trả lời miệng (~1.5 phút):**
  - **Reinforcement Learning (Học tăng cường)** là mô hình học qua tương tác thử–sai với môi trường để tối ưu tổng phần thưởng dài hạn:
    - **State ($s$):** Tình huống hiện tại của hệ thống.
    - **Action ($a$):** Quyết định tác tử thực hiện.
    - **Reward ($r$):** Tín hiệu phản hồi tức thời đánh giá độ tốt của hành động.
    - **Policy ($\pi(s)$):** Quy tắc ánh xạ từ trạng thái sang hành động tối ưu.
    - **Cập nhật Q-Learning:**
      $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)\Big]$$
- **Minh chứng trong dự án (`rl_agent.py: L192-L485`):**
  - **Tách biệt hoàn toàn khỏi luồng chẩn đoán DL/Rule** (chỉ phục vụ nhắc lịch tái khám & giáo dục sức khỏe).
  - Không gian **27 trạng thái** (`RiskTier × Adherence × ClinicalBurden`) × **5 hành động**, huấn luyện `5,000` episodes ($\alpha=0.15, \gamma=0.9, \epsilon: 1.0 \to 0.05$) đạt **`Mean Episode Reward = 80.2673`** (`models/q_table.json`), kèm mô phỏng **quỹ đạo 6 tháng** (`simulate_6_month_trajectory`).

---

### Question 36. Markov Decision Process (MDP)
- **Trả lời miệng (~1.5 phút):**
  - **MDP** được định nghĩa bởi bộ 5 $(S, A, P, R, \gamma)$ thỏa **tính chất Markov** (trạng thái kế tiếp chỉ phụ thuộc trạng thái và hành động hiện tại, không phụ thuộc lịch sử xa hơn):
    - $S$: Không gian trạng thái (`27` trạng thái trong `rl_agent.py`: `LOW/MODERATE/HIGH × GOOD/AVERAGE/POOR × YOUNG_SIMPLE/MIDDLE_RISK/SENIOR_COMPLEX`).
    - $A$: Không gian hành động (`5` hành động nhắc tái khám: `ROUTINE_EDUCATION_3M`, `LIFESTYLE_COACHING_1M`, `BIWEEKLY_CHECKIN_GLUCOSE`, `WEEKLY_ADHERENCE_NUDGE`, `PRIORITY_SPECIALIST_REMINDER`).
    - $P(s'\|s,a)$: Xác suất chuyển trạng thái (mô phỏng xác suất cải thiện tuân thủ `0.55` và giảm nguy cơ theo `ClinicalBurden` trong `_simulate_step`, `rl_agent.py: L242-L271`).
    - $R(s,a)$: Hàm thưởng lâm sàng cân bằng giữa theo dõi kịp thời và tránh làm phiền thông báo.
    - $\gamma = 0.9$: Hệ số chiết khấu ưu tiên giá trị dài hạn; chính sách tối ưu $\pi^*(s) = \arg\max_a Q^*(s,a)$.

---

### Question 37. Phân biệt AI Agent và thành phần phần mềm truyền thống
- **Trả lời miệng (~1.5 phút):**
  | Tiêu chí | Phần mềm truyền thống | AI Agent trong `diabetes_mas_final` |
  | :--- | :--- | :--- |
  | **Luồng xử lý** | Kịch bản cứng `if-else` cố định | Tự chủ định tuyến theo ngữ cảnh (`AbstentionGuardrail`, `Circuit Breaker`, `Dual-Mode Explanation`) |
  | **Hành vi hướng mục tiêu** | Thực thi lệnh đơn lẻ | Tối ưu mục tiêu an toàn lâm sàng (Recall cao, phát hiện mâu thuẫn, chống ảo giác) |
  | **Suy luận & Học** | Không tự thích nghi từ dữ liệu | Suy luận xác suất hiệu chuẩn + phản thực + học chính sách Q-Learning + suy luận đồ thị 2-hop |
  | **Sử dụng công cụ (Tools)** | Gọi hàm nội bộ tĩnh | Gọi mô hình ML, Cypher Neo4j, Hybrid BM25/TF-IDF/RRF, Gemini REST API |
  | **Tương tác liên tác tử** | Gọi thủ tục trực tiếp | Giao tiếp qua `AgentMessage` chuẩn hóa kèm bằng chứng `evidence` và kiểm duyệt chéo |

---

### Question 38. 6 Thách thức chính khi phát triển Multi-Agent System & Cách dự án giải quyết
- **Trả lời miệng (~2 phút):**
  1. **Coordination (Điều phối):** Giải quyết bằng `CoordinatorAgent` tuần tự hóa pipeline, đo `duration_ms` từng tác tử (`trace`) và định tuyến riêng theo ý định.
  2. **Communication (Giao tiếp):** Giải quyết bằng hợp đồng `AgentMessage` 6 trường (`schemas.py`) kiểm chứng trong `pytest`.
  3. **Conflicting Decisions (Quyết định mâu thuẫn):** Giải quyết trực tiếp bằng `RuleBasedAgent` (`agents.py: L680-L725`): phát hiện mâu thuẫn 2 chiều DL–Rule (ví dụ `Glucose >= 140` nhưng DL `< 35%`, hoặc `Glucose < 100, BMI < 25` nhưng DL `> 65%`) + **Uncertainty Band `[0.28, 0.38]`** → bật `needs_human_review = True`.
  4. **Reliability (Độ tin cậy):** Giải quyết bằng **Circuit Breaker** (`kb/load_kb.py`: tự fallback sang `NetworkX` sau timeout, cooldown `30s`), **Template Fallback** trong `ExplanationAgent` khi Gemini API lỗi, và **Persistent `:AuditLog`** trên AuraDB.
  5. **Security (Bảo mật):** Tách bí mật vào `.env` (khóa trong `.gitignore`, kiểm tra bằng `git check-ignore -v .env`), giới hạn kích thước upload (`<= 2 MB`, tối đa `5` tài liệu phiên, `<= 50` ca/lô CSV), cấm kê đơn thuốc bằng `CitationCritic`.
  6. **Performance Evaluation (Đánh giá hiệu năng):** Tự động hóa đầy đủ qua `evaluate_models.py`, `evaluate_ablation.py` (4 Ablation), `evaluate_mas.py` (50 ca Live vs Fallback) và `26/26 pytest`.

---

## Phần 5: Ứng dụng Thực tế & Đồ án Diabetes MAS (Q39–Q51 — 45%)

### Question 39. Trình bày ứng dụng dự đoán Đái tháo đường (Dataset, Features, Target, Architecture, Output)
- **Trả lời miệng (~2 phút):**
  - **Dataset:** Bộ dữ liệu thật **Pima Indians Diabetes** đặt tại `data/diabetes_dataset.csv` gồm **`768` mẫu** (`614` train / `154` test, chia phân tầng 80/20, `random_state=42`; tỷ lệ dương tính `~34.9%`).
  - **8 Đặc trưng đầu vào (`features.py: FEATURE_COLUMNS`):** `Pregnancies` (số lần mang thai), `Glucose` (mg/dL), `BloodPressure` (mmHg), `SkinThickness` (mm), `Insulin` (mu U/mL), `BMI` (kg/m²), `DiabetesPedigreeFunction` (hệ số di truyền), `Age` (tuổi).
  - **Tiền xử lý chống lỗi sinh học (`features.py: sanitize_biological_outliers`, `L195-L217`):** Chuyển giá trị `0` vô lý về mặt sinh học thành `NaN` (`Glucose`: 5, `BloodPressure`: 35, `SkinThickness`: 227, `Insulin`: 374, `BMI`: 11), giữ nguyên `Pregnancies=0`, sau đó điền khuyết trung vị bên trong `Pipeline`.
  - **Biến mục tiêu:** `Outcome` $\in \{0, 1\}$ (loại bỏ triệt để mọi cột gây rò rỉ dữ liệu nếu có).
  - **Kiến trúc DL (`train_model.py: L33-L56`):** `SimpleImputer(median)` → `StandardScaler()` → `CalibratedClassifierCV(MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=1000, early_stopping=True, n_iter_no_change=15, validation_fraction=0.15), method='isotonic', cv=3)`.
  - **Đầu ra:** Xác suất hiệu chuẩn $p \in [0,1]$, phân loại nhị phân theo ngưỡng tối ưu CV **`0.33`**, phân tầng 3 mức (`LOW < 0.35`, `MODERATE 0.35–0.65`, `HIGH > 0.65`), đóng góp biên 8 chỉ số (`feature_contributions`) và **Gợi ý Phản thực tối thiểu (`counterfactual`)**.

---

### Question 40. Quy trình phát triển và triển khai ứng dụng dự đoán Đái tháo đường
- **Trả lời miệng (~1.5 phút):**
  - **Kiến trúc tương tác Web 4 tầng (`app.py`, `templates/index.html`, `Dockerfile`, `render.yaml`):**
    1. **User Interface (`templates/index.html`):** Form nhập 8 chỉ số (có 3 Quick Demo Presets, công tắc `Simulate Neo4j Outage`, chọn `Template`/`LLM+Critic`, Batch CSV Triage, Upload PDF/TXT RAG) gửi yêu cầu bất đồng bộ `fetch()`.
    2. **Backend Web API (`app.py` — Flask + Gunicorn):** Tiếp nhận `POST /api/assess`, `POST /api/ask`, `POST /api/batch_assess`, `POST /api/kb/upload`, `GET /api/audit`, `GET /api/metrics`, `GET /health`; đọc cổng động `PORT` và lắng nghe `0.0.0.0`.
    3. **Orchestration & Prediction Service (`CoordinatorAgent` + `PredictionDLAgent`):** Nạp `models/mlp_calibrated.joblib` và `models/model_meta.json` một lần vào RAM (có cơ chế cold-start tự huấn luyện nếu thiếu file).
    4. **Response JSON & Visualization:** Trả về JSON đầy đủ kết quả DL, Rule, Hybrid KG, Explanation, RL 6 tháng và `trace` độ trễ để trình duyệt dựng thanh xác suất, đồ thị `vis-network` và biểu đồ `Chart.js`.

---

### Question 41. So sánh 3 ứng dụng DL: Diabetes Prediction vs House Price Prediction vs Stock Price Prediction
- **Trả lời miệng (~2 phút):**
  | Tiêu chí | Diabetes Prediction (`diabetes_mas_final`) | House Price Prediction | Stock Price Prediction |
  | :--- | :--- | :--- | :--- |
  | **Loại bài toán** | Binary Classification (Phân loại nhị phân) | Tabular Regression (Hồi quy bảng) | Time-Series Regression (Hồi quy chuỗi thời gian) |
  | **Dữ liệu đầu vào** | 8 chỉ số sinh hóa cắt ngang (`768` mẫu Pima) | Diện tích, vị trí, số phòng, năm xây dựng | Chuỗi cửa sổ trượt giá OHLCV + chỉ báo kỹ thuật $(t-k \dots t)$ |
  | **Mục tiêu dự đoán** | Xác suất mắc ĐTĐ típ 2 (`Outcome` $\in \{0,1\}$) | Giá bán liên tục ($y \in \mathbb{R}^+$) | Giá đóng cửa hoặc lợi suất ngày $t+1$ |
  | **Kiến trúc phù hợp** | **Calibrated MLP** `(64, 32, 16)` + Isotonic | MLP Regression / XGBoost / Random Forest | **LSTM / GRU** (hoặc Temporal CNN / Transformer) |
  | **Hàm mất mát** | Binary Cross-Entropy (Log Loss) | MSE / Huber Loss | MSE / MAE |
  | **Độ đo đánh giá** | **ROC-AUC, Recall, F1, Precision, Brier Score** | **MAE, RMSE, $R^2$, MAPE** | **RMSE, MAE, MAPE, Directional Accuracy** |
  | **Lưu ý chia tập** | `Stratified Split` (80/20) chống lệch lớp | Random/K-Fold Split | **Bắt buộc chia theo thứ tự thời gian** (cấm shuffle tránh lộ tương lai) |

---

### Question 42. Minh họa luồng xử lý 1 ca bệnh mẫu cụ thể từ đầu vào đến đầu ra
- **Trả lời miệng (~2 phút):**
  - **Ca bệnh mẫu (High Risk Preset):** `Pregnancies=3, Glucose=158, BloodPressure=76, SkinThickness=35, Insulin=180, BMI=34.5, DiabetesPedigreeFunction=0.65, Age=48`, `adherence_level="POOR"`.
  - **Trace từng bước thực tế trong hệ thống:**
    1. **UI → `POST /api/assess` (`app.py: L95-L148`):** Chuẩn hóa JSON, gọi `CoordinatorAgent.assess()`.
    2. **`PatientDataAgent` (`~0.09 ms`):** Xác thực 8 trường nằm đúng miền sinh học (`features.py: validate_patient_data`) → `status="ok"`.
    3. **`PredictionDLAgent` (`~28–35 ms`):** Biến đổi qua `Imputer → Scaler → Calibrated MLP` → trả về xác suất **`81.20%`** (`risk_tier="HIGH"`, dương tính sàng lọc vì `>= 0.33`). Tính đóng góp biên (`Glucose=+33.18%`, `Age`, `BMI`) và `compute_minimal_counterfactual()` đề xuất giảm tối thiểu `Glucose` / phối hợp `Glucose+BMI` để kéo xác suất về `< 33%` mà giữ nguyên `Age=48`, `Pregnancies=3`.
    4. **`RuleBasedAgent` (`~0.06 ms`):** Kích hoạt luật `GLUCOSE_DIABETIC` (`>=126`), `BMI_OBESE` (`>=30`), `INSULIN_HIGH` (`>=150`), `SKINFOLD_THICK` (`>=35`), `AGE_45_PLUS` (`>=45`) → `rule_risk_tier="HIGH"`, khớp với DL (`needs_human_review=False`), xuất danh sách `kb_ids`.
    5. **`KGRAGAgent` (`~187 ms` AuraDB Live / `~12 ms` Fallback):** Chạy 2 truy vấn Cypher trên Neo4j AuraDB lấy thực thể & đường đi 2-hop, truy vấn lớp 2 `:CohortGroup` (tỷ lệ mắc thực tế từ 768 ca Pima) và chạy **BM25+TF-IDF+RRF** trên tài liệu `[S1]`–`[S3]`.
    6. **`ExplanationAgent` + `CitationCritic` (`~1.7 ms` Template):** Tổng hợp báo cáo tiếng Việt có trích dẫn `[S1][S2][S3]`, vượt qua cả 3 luật cứng của `CitationCritic`.
    7. **`RLSimulationAgent` (`~0.42 ms`):** Suy ra `ClinicalBurden = SENIOR_COMPLEX` (`Age>=45` & `BMI>=30`), trạng thái `HIGH|POOR|SENIOR_COMPLEX` → khuyến nghị `PRIORITY_SPECIALIST_REMINDER` kèm biểu đồ quỹ đạo 6 tháng.
    8. **`MonitoringAgent` (`~0.02 ms`):** Ghi nối thread-safe vào `logs/audit.jsonl` + ghi nút `:AuditLog` lên Neo4j AuraDB → trả JSON hiển thị lên giao diện.

---

### Question 43. Kiến trúc tổng thể dự án Diabetes MAS & Vì sao chọn MAS thay vì Single-Agent?
- **Trả lời miệng (~2 phút):**
  - **Kiến trúc 6 tầng – 7 Tác tử cốt lõi + Các mô-đun hỗ trợ (`agents.py`, `app.py`):**
    1. *Tầng Giao tiếp & Kiểm soát đầu vào:* Flask Web Dashboard + `PatientDataAgent` + `AbstentionGuardrail` (`intent_guardrail.py`).
    2. *Tầng Suy luận Định lượng XAI:* `PredictionDLAgent` (Calibrated MLP + Feature Contributions + Minimal Counterfactual).
    3. *Tầng An toàn Lâm sàng:* `RuleBasedAgent` (Luật ADA/WHO + Kiểm soát mâu thuẫn 2 chiều + Uncertainty Band `[0.28, 0.38]`).
    4. *Tầng Tri thức & Hybrid RAG:* `KGRAGAgent` (Neo4j AuraDB 2 lớp `49 :KBEntity + 12 :CohortGroup` + NetworkX Fallback + BM25/TF-IDF/RRF + Dynamic PDF/TXT Upload).
    5. *Tầng Giải thích & Hậu kiểm:* `ExplanationAgent` (Dual-Mode `Template` ↔ `Gemini REST`) + `CitationCritic` (3 luật cứng).
    6. *Tầng Mô phỏng & Kiểm toán:* `RLSimulationAgent` (27 trạng thái + Quỹ đạo 6 tháng tách biệt chẩn đoán) + `MonitoringAgent` (`audit.jsonl` + `:AuditLog` AuraDB), tất cả điều phối bởi **`CoordinatorAgent`**.
  - **Vì sao chọn MAS thay vì Single-Agent?**
    - **Kiểm chứng chéo (Neuro-Symbolic Safety):** Luật lâm sàng độc lập bắt lỗi mô hình DL (`Ablation 2`: nâng `Effective Recall` từ `87.04%` → **`90.74%`**).
    - **Tách biệt trách nhiệm & cô lập lỗi:** Lỗi Neo4j tự chuyển sang `NetworkX`, lỗi Gemini API tự chuyển sang `Template Mode`, lỗi RL không bao giờ ảnh hưởng điểm chẩn đoán.
    - **Kiểm thử & nâng cấp từng phần:** Dễ viết unit test riêng lẻ (`26/26 pytest`) và theo dõi độ trễ từng agent theo `ms`.

---

### Question 44. Bảng đặc tả chi tiết từng Agent (Responsibility, Input, Output, Interaction)
- **Trả lời miệng (~2 phút — có thể mở bảng này chiếu trực tiếp):**

| STT | Tác tử / Mô-đun | File & Dòng | Trách nhiệm chính | Input | Output (`AgentMessage`) | Tương tác |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **`PatientDataAgent`** | `agents.py: L49-L92` | Kiểm định 8 chỉ số sinh học, chặn thiếu trường/sai miền | `raw_data` (dict) | `cleaned_data`, `is_valid`, `errors` | Gửi tới DL, Rule, KG; dừng sớm nếu fail |
| 2 | **`PredictionDLAgent`** | `agents.py: L95-L459` | Dự đoán xác suất hiệu chuẩn, phân tầng, đóng góp biên & Minimal Counterfactual | `patient_msg` | `probability`, `risk_tier`, `feature_contributions`, `counterfactual` | Gửi tới Rule, Explanation, RL |
| 3 | **`RuleBasedAgent`** | `agents.py: L462-L740` | Áp luật ADA/WHO, kiểm tra mâu thuẫn DL–Rule & Uncertainty Band `[0.28, 0.38]` | `patient_msg`, `dl_msg` | `rule_risk_tier`, `kb_ids`, `needs_human_review`, `borderline_uncertainty` | Gửi `kb_ids` cho KG; gửi cờ duyệt cho Explanation |
| 4 | **`KGRAGAgent`** | `agents.py: L818-L1356` | Hybrid RAG 2 lớp (`49 :KBEntity + 12 :CohortGroup`) + BM25/TF-IDF/RRF + Dynamic Upload | `rule_msg`, `patient_msg`, `question` | `evidences`, `graph_paths`, `doc_passages`, `cohort_insights`, `storage_mode` | Gửi bằng chứng & nguồn `[S1]`–`[S3]`/`[U*]` cho Explanation |
| 5 | **`ExplanationAgent` (+ `CitationCritic`)** | `agents.py: L1359-L1785` | Tổng hợp giải thích tiếng Việt chế độ kép (`Template` ↔ `Gemini`) & hậu kiểm 3 luật cứng | 4 messages trước + `explanation_mode` | `full_text`, `citations_used`, `actual_mode`, `critic_report` | Trả về Coordinator & giao diện |
| 6 | **`MonitoringAgent`** | `agents.py: L1788-L1824` | Ghi nhật ký kiểm toán thread-safe (`logs/audit.jsonl`) + đồng bộ `:AuditLog` AuraDB | `audit_record`, `trace` | `logged`, `audit_log_path`, `total_duration_ms` | Cung cấp dữ liệu cho `GET /api/audit` |
| 7 | **`CoordinatorAgent`** | `agents.py: L1827-L2631` | Điều phối tuần tự (`assess`, `ask_question`, `assess_batch`), đo `trace` | Request từ Flask | JSON tổng hợp + `raw_agent_messages` | Giao tiếp trực tiếp với `app.py` |
| + | **`RLSimulationAgent`** | `rl_agent.py: L192-L485` | Q-Learning 27 trạng thái & quỹ đạo 6 tháng (**tách biệt chẩn đoán**) | `sim_risk_tier`, `adherence`, `clinical_burden`, `prob` | `recommended_action`, `q_values`, `trajectory_6m` | Gắn vào khối `rl_simulation` tách biệt |
| + | **`AbstentionGuardrail`** | `intent_guardrail.py: L157-L194` | Phân loại 3 ý định hỏi đáp, chặn DL khi thiếu chỉ số cá nhân | `question` (text) | `intent`, `extracted_metrics`, hoặc `INSUFFICIENT_INFO` | Bảo vệ luồng `POST /api/ask` |

---

### Question 45. Cách tích hợp mô hình Deep Learning vào Hệ Đa Tác Tử
- **Trả lời miệng (~1.5 phút):**
  - Mô hình DL (`models/mlp_calibrated.joblib`) được bọc độc lập bên trong **`PredictionDLAgent`** (`agents.py: L95-L459`), chỉ duy nhất tác tử này gọi `predict_proba()`.
  - **Cơ chế nạp an toàn (`cold-start safety`, `L111-L123`):** Lazy-load vào RAM ngay lượt gọi đầu; nếu tệp `.joblib` chưa tồn tại, tự động gọi `train_and_save_model()` để huấn luyện lại thay vì crash `FileNotFoundError`.
  - **Mở rộng XAI tại chỗ:** Ngay trong `PredictionDLAgent.run()`, mô hình chạy 2 lượt `predict_proba()` dạng batch vectorized (< 30 ms tổng cộng) để tính: (1) mức độ đóng góp biên từng đặc trưng so với trung vị tập train, và (2) **Minimal Counterfactual** chỉ điều chỉnh `Glucose`, `BMI`, `BloodPressure` (giữ nguyên `Age`, `Pregnancies`, `DPF`).
  - **Giao tiếp sang các tác tử khác:** Toàn bộ kết quả được đóng gói thành `AgentMessage(agent="PredictionDLAgent", payload={...})` truyền sang `RuleBasedAgent` (để kiểm tra mâu thuẫn & vùng bất định), `ExplanationAgent` và `RLSimulationAgent`.

---

### Question 46. Cách sử dụng Knowledge Graph & Neo4j trong dự án (Entities, Relations, Cypher thật)
- **Trả lời miệng (~2 phút):**
  - Dự án vận hành **Đồ thị Tri thức 2 lớp** trực tiếp trên **Neo4j AuraDB Cloud** (`neo4j+s://83377747.databases.neo4j.io`, DB `83377747`) và bản sao dự phòng `LocalGraphStore` (`NetworkX`) trong `kb/load_kb.py`:
    - **Lớp 1:** `49` nút `:KBEntity` (6 nhóm `Condition`, `Biomarker`, `RiskFactor`, `Complication`, `Intervention`, `Guideline`) + `55` quan hệ (`INDICATES`, `INCREASES_RISK_OF`, `CAUSES`, `MANAGED_BY`, `RECOMMENDED_FOR`), mọi nút có `source_id` (`S1`/`S2`/`S3`) và `citation`.
    - **Lớp 2:** `12` nút `:CohortGroup` thống kê dịch tễ thật từ 768 bệnh án Pima + `20` quan hệ `-[:SUPPORTS_EVIDENCE]->` nối tới `:KBEntity` (tổng **`75` quan hệ**).
    - **Lớp kiểm toán:** Nút `:AuditLog` lưu tóm tắt phiên khám bền vững trên Cloud.
  - **2 truy vấn Cypher thật đang chạy trong `kb/load_kb.py` (`L527-L566`):**
    ```cypher
    // Query 1: Lấy lân cận 1-hop quanh seed_ids (dựng path 1-hop trong Python)
    MATCH (s:KBEntity)-[r]->(m:KBEntity)
    WHERE s.id IN $ids OR m.id IN $ids
    RETURN s {.id, .label, .name, .description, .source_id, .citation} AS start_node,
           type(r) AS rel_type, r.description AS rel_desc,
           m {.id, .label, .name, .description, .source_id, .citation} AS end_node;

    // Query 2: Mở rộng đường đi suy luận 2-hop
    MATCH (a:KBEntity)-[r1]->(b:KBEntity)-[r2]->(c:KBEntity)
    WHERE a.id IN $ids AND a.id <> c.id
    RETURN a.id AS aid, a.name AS aname, a.source_id AS asrc, type(r1) AS r1type,
           b.id AS bid, b.name AS bname, b.source_id AS bsrc, type(r2) AS r2type,
           c.id AS cid, c.name AS cname, c.source_id AS csrc
    LIMIT 15;
    ```

---

### Question 47. Tích hợp RAG & Các lớp chống Ảo giác (Anti-Hallucination)
- **Trả lời miệng (~2 phút):**
  - **Cơ chế Hybrid RAG (`KGRAGAgent`, `agents.py: L818-L1356`):**
    - Kết hợp Đồ thị Neo4j 2 lớp + 3 tệp hướng dẫn gốc (`kb/medical_docs/S1_byt_vn.txt`, `S2_ada_care.txt`, `S3_who_guidelines.txt`) + tài liệu phiên PDF/TXT động (`[U1]`–`[U5]`).
    - Mở rộng truy vấn song ngữ Việt–Anh qua `kb/synonyms_vi_en.json` (lâm sàng + triệu chứng đời thường), chấm điểm song song **Okapi BM25 (`k1=1.5, b=0.75`)** và **TF-IDF Cosine**, hợp nhất bằng **RRF ($k=60$)**.
  - **4 lớp phòng thủ chống ảo giác & an toàn lâm sàng:**
    1. **`AbstentionGuardrail` (`intent_guardrail.py`):** Chặn tuyệt đối suy đoán khi người dùng hỏi về một cá nhân cụ thể không có chỉ số sinh hóa (ví dụ *"Bệnh nhân Nguyễn Văn An có mắc tiểu đường không?"* → trả `INSUFFICIENT_INFO`, không gọi `PredictionDLAgent`).
    2. **Dual-Grounding Generation:** Chế độ mặc định `Template Mode` đạt **0% ảo giác** (`< 2 ms`); chế độ `llm_critic` chỉ truyền dữ kiện đã kiểm chứng và danh sách mã nguồn cho phép vào prompt.
    3. **`CitationCritic` (`agents.py: L1359-L1441`):** Hậu kiểm 3 luật cứng — cấm bịa nguồn ngoài `allowed_sources` (`[S9]`, `[U9]`), cấm kê đơn/liều thuốc cụ thể (`500mg Metformin mỗi ngày`), bắt buộc nhắc bác sĩ duyệt khi `needs_human_review=True`.
    4. **Safe Fallback:** Nếu LLM thiếu key, lỗi mạng hoặc bị `CitationCritic` bác bỏ → tự chuyển tức thì sang `template_fallback`.

---

### Question 48. Luồng thực thi hoàn chỉnh (Execution Flow) khi người dùng đặt câu hỏi về Đái tháo đường
- **Trả lời miệng (~2 phút):**
  Hệ thống hỗ trợ **2 luồng thực thi rõ ràng** tùy vào cách người dùng tương tác:
  - **Luồng A — Nhập đầy đủ 8 chỉ số + câu hỏi tùy chọn (`POST /api/assess` → `CoordinatorAgent.assess`, `agents.py: L1855-L2158`):**
    1. `PatientDataAgent` kiểm tra 8 chỉ số sinh học (nếu sai → dừng sớm trả HTTP `400` + ghi audit).
    2. `PredictionDLAgent` dự đoán xác suất hiệu chuẩn + đóng góp biên + Minimal Counterfactual.
    3. `RuleBasedAgent` áp luật ADA/WHO, kiểm tra mâu thuẫn DL–Rule & Uncertainty Band `[0.28, 0.38]`, xuất `kb_ids`.
    4. `KGRAGAgent` truy vấn Neo4j 2 lớp (hoặc NetworkX fallback) + Hybrid BM25/TF-IDF/RRF trên `kb/medical_docs/` + tài liệu tải lên `[U*]`.
    5. `ExplanationAgent` tổng hợp giải thích tiếng Việt (`Template` hoặc `Gemini Dual-Endpoint`) và hậu kiểm `CitationCritic`.
    6. `RLSimulationAgent` tra Q-table 27 trạng thái + mô phỏng quỹ đạo 6 tháng (tách biệt chẩn đoán).
    7. `MonitoringAgent` ghi `logs/audit.jsonl` + `:AuditLog` AuraDB → trả JSON + `trace` + `raw_agent_messages`.
  - **Luồng B — Hỏi đáp tự do bằng ngôn ngữ tự nhiên (`POST /api/ask` → `CoordinatorAgent.ask_question`, `agents.py: L2160-L2478`):**
    - `AbstentionGuardrail` phân loại thành 3 nhánh:
      1. `NAMED_PERSON_NO_METRICS` → **chặn `PredictionDLAgent`**, trả `INSUFFICIENT_INFO`, gọi `KGRAGAgent` liệt kê tiêu chuẩn xét nghiệm `[S1]/[S2]`.
      2. `INLINE_METRICS_QUERY` ($\ge 2$ chỉ số trong câu) → bóc tách chỉ số, điền trung vị chuẩn (ghi cảnh báo rõ), rồi chạy trọn **Luồng A**.
      3. `GENERAL_MEDICAL_QA` → gọi thẳng `KGRAGAgent` (Graph + BM25/TF-IDF/RRF + `synonyms_vi_en.json`) trả lời bám nguồn `[S1]`–`[S3]`/`[U*]`.

---

### Question 49. Kịch bản Demo trực tiếp trên Laptop / Cloud
- **Trả lời miệng (~1.5 phút — thực hành theo `docs/DEFENSE_DEMO_SCRIPT.md`):**
  - Chọn kịch bản 3 ca kinh điển trên giao diện Flask (`http://127.0.0.1:5000` hoặc Render Cloud):
    1. **Ca Nguy cơ Cao (`Glucose=158, BMI=34.5, Age=48`):** Chứng minh xác suất hiệu chuẩn `81.20%`, Minimal Counterfactual XAI, đồ thị `vis-network` tương tác, thống kê Cohort 768 ca, quỹ đạo RL 6 tháng và `Raw Agent Messages (JSON)`.
    2. **Ca Mâu thuẫn DL–Rule (`Glucose=165`, chỉ số khác rất thấp):** Chứng minh DL đoán thấp (`< 35%`) nhưng `RuleBasedAgent` lập tức bật banner đỏ **`needs_human_review = True`** chống âm tính giả.
    3. **Chuyển mạch sự cố + Guardrail + Batch CSV:** Bật `Simulate Neo4j Outage` (chuyển sang `Local Graph Fallback` không mất bằng chứng), hỏi câu thiếu chỉ số cá nhân (*"Bệnh nhân Nguyễn Văn An có mắc tiểu đường không?"* → `INSUFFICIENT_INFO`), và chạy lô mẫu 12 ca CSV (`Batch Clinical Triage`).

---

### Question 50. Phương pháp & Kết quả Đánh giá Toàn diện Hệ thống MAS
- **Trả lời miệng (~2 phút — số liệu 100% từ `models/*.json`):**
  1. **Đánh giá Mô hình ML/DL (`models/model_comparison.json`, Test `n=154`):**
     - `MLP Calibrated` (`t=0.33`): `ROC-AUC = 0.8161`, **`F1 = 0.6912`**, **`Recall = 87.04%`**, `Precision = 57.32%`, `Brier = 0.1694` (vượt `RandomForest` `F1=0.6429, Recall=66.67%` và `LogisticRegression` `F1=0.5926, Recall=59.26%`).
  2. **Đánh giá Định lượng từng Thành phần — 4 Thực nghiệm Ablation (`models/ablation_results.json`):**
     - *Ablation 1 (Hiệu chuẩn & Ngưỡng):* Giảm FN từ `23` xuống **`7` ca (`-69.6%`)**.
     - *Ablation 2 (`DL + Rule + Uncertainty Band`):* Nâng `Effective Recall` từ `87.04%` → **`90.74%`** (`t=0.33`) và `57.41%` → **`72.22%`** (`t=0.50`).
     - *Ablation 3 (Từ điển song ngữ lâm sàng):* Tăng EN Doc Cosine gấp **18.6 lần** (`0.0091 → 0.1696`), EN hits `1/30 → 20/30` (**10/10 câu**).
     - *Ablation 4 (Hybrid BM25+TF-IDF+RRF trên 10 câu triệu chứng đời thường):* Tăng EN hits từ `1/30` (`1/10` câu) lên **`24/30` (`10/10` câu)**, `Avg BM25: 6.2144 → 17.6871`.
  3. **Benchmark End-to-End 50 bệnh án (`models/mas_benchmark.json`):**
     - Thành công: **`50/50 (100%)`** | Độ phủ trích dẫn `[S1]`–`[S3]`: **`50/50 (100%)`** | `needs_human_review`: **`6/50 (12.0%)`**.
     - **Neo4j AuraDB Live:** `Avg = 225.608 ms` | `Median = 195.120 ms` | `P95 = 260.982 ms` (`KGRAGAgent = 187.384 ms`, `PredictionDLAgent = 35.724 ms`, `ExplanationAgent = 1.742 ms`, `RLSimulationAgent = 0.420 ms`).
     - **Local Graph Fallback (`NetworkX`):** `Avg = 42.804 ms` | `Median = 39.885 ms` | `P95 = 50.587 ms`.
  4. **RL & Kiểm thử tự động:** `rl_agent.py` đạt `Mean Episode Reward = 80.2673` (`27` trạng thái, `5,000` episodes); bộ kiểm thử `pytest` đạt **`26/26 PASSED` (`22.52s`)**.

---

### Question 51. Hạn chế, Rủi ro Y khoa & Lộ trình Cải tiến Tương lai
- **Trả lời miệng (~2 phút):**
  - **4 Hạn chế & Rủi ro cần nêu thẳng thắn:**
    1. *Thiên lệch & quy mô dữ liệu Pima (`768` mẫu):* Toàn bộ mẫu là phụ nữ gốc Pima (Mỹ), tỷ lệ thiếu giá trị `0` ở `Insulin` (`48.7%`) và `SkinThickness` (`29.6%`) rất cao, và thiếu các xét nghiệm tiêu chuẩn vàng như **`HbA1c`**, `LDL-C`, `eGFR`.
    2. *Giới hạn trách nhiệm y khoa:* Mô hình sàng lọc có tỷ lệ dương tính giả ở ngưỡng `0.33` (`Precision = 57.32%`) và vẫn còn `5/54` ca âm tính giả sau bước gắn cờ — **tuyệt đối không thay thế chẩn đoán của bác sĩ và không tự ý kê đơn thuốc**.
    3. *Môi trường RL mô phỏng & tài liệu động trong RAM:* Q-table 27 trạng thái học trên hàm thưởng mô phỏng hành vi (chưa phải dữ liệu lâm sàng theo dõi dọc); tài liệu tải lên `[U1]`–`[U5]` lưu trong RAM phiên sẽ mất khi container khởi động lại.
    4. *Hạn chế hạ tầng miễn phí & LLM API:* Render Free có giới hạn 512 MB RAM (nên chưa dùng dense neural embeddings nặng); chế độ Gemini Live cần bật Vertex AI API / AI Studio billing hợp lệ trên Google Cloud (khi chưa bật sẽ tự fallback an toàn sang Template Mode).
  - **Lộ trình nâng cấp phiên bản tiếp theo (Future Work):**
    - *Dữ liệu & Mô hình:* Hợp tác dữ liệu bệnh viện trong nước bổ sung `HbA1c`, `eGFR`, `LDL-C`, mở rộng phân loại đa lớp (Bình thường / Tiền ĐTĐ / ĐTĐ típ 2).
    - *Tri thức & Retrieval:* Tích hợp dense embedding y khoa (`BGE-M3` / `MedCPT`) + Vector DB + chuẩn mã hóa `ICD-10` / `HL7 FHIR`.
    - *Bảo mật & Triển khai:* Xác thực người dùng OAuth2/RBAC (phân quyền Bác sĩ – Bệnh nhân), mã hóa dữ liệu y tế khi truyền/lưu, kiểm soát truy cập theo chuẩn HIPAA/Nghị định 13/2023/NĐ-CP bảo vệ dữ liệu cá nhân.
