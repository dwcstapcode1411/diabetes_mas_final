# Diabetes MAS v3.6 — Hệ Đa Tác Tử Thông Minh Hỗ Trợ Sàng Lọc Đái Tháo Đường Type 2

> **English Summary:** *Diabetes MAS v3.6* (`diabetes_mas_final`) is an explainable, safety-critical **7-Agent Multi-Agent System** for Type 2 Diabetes screening, Minimal Counterfactual XAI, Batch Clinical Triage CSV, Dynamic PDF/TXT RAG Ingestion, 4-part Ablation verification, and 6-month adherence simulation built on the real **Pima Indians Diabetes** dataset (`768` samples, `8` biological features). It combines an **Isotonic-Calibrated MLP** (`early_stopping=True`, optimal OOF CV threshold `0.33`), an **ADA/WHO/Vietnam MoH Rule Engine** with **DL–Rule conflict flagging & Uncertainty Band `[0.28, 0.38]`**, a **2-Layer Hybrid Knowledge Graph + Dynamic BM25/TF-IDF/RRF RAG** (`49 :KBEntity` + `12 :CohortGroup` + `75` relations on `Neo4j AuraDB Cloud` + `kb/synonyms_vi_en.json` + session `.pdf`/`.txt` upload `[U1]`–`[U5]` + `NetworkX` fallback), a **27-State Tabular Q-Learning agent with 6-month rollout** (`5,000` episodes), **Dual-Endpoint Gemini LLM (`Vertex AI Express` / `AI Studio`) + `CitationCritic`**, **Batch Clinical Triage (`POST /api/batch_assess`)**, **`AbstentionGuardrail` (`POST /api/ask`)**, **Persistent `:AuditLog` + `GET /health`**, and a Flask Web Dashboard backed by `pytest` (**26/26 PASSED**).

---

## 1. Tổng quan đề tài

Các mô hình học máy "hộp đen" đơn lẻ thường chỉ trả về một con số xác suất dự đoán mà thiếu căn cứ y khoa đối chiếu, không phát hiện được mâu thuẫn với ngưỡng lâm sàng chuẩn và dễ gây rủi ro âm tính giả. Dự án `diabetes_mas_final` triển khai kiến trúc **Hệ Đa Tác Tử Lai (Hybrid 7-Agent MAS — Project v2)** nhằm khắc phục triệt để các hạn chế đó:

- **Chống rò rỉ dữ liệu & Kiểm định sinh học (`features.py`):** Ánh xạ chính xác **8 đặc trưng thực tế** (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`), loại bỏ triệt để nhãn/cột rò rỉ (`Outcome`, `diabetes_stage`, `diabetes_risk_score`, ...) và chuyển giá trị `0` bất hợp lý thành `NaN` để điền khuyết trung vị trong `Pipeline`.
- **Học sâu hiệu chỉnh xác suất & Counterfactual XAI (`train_model.py`, `PredictionDLAgent`):** Sử dụng `MLPClassifier(64, 32, 16)` có `early_stopping=True`, hiệu chỉnh xác suất `Isotonic` (`cv=3`), tối ưu ngưỡng quyết định theo 5-fold OOF CV (`optimal_threshold = 0.33`), tính đóng góp biên từng chỉ số và **Gợi ý Phản thực tối thiểu (Minimal Counterfactual)** trên các biến khả thi (`Glucose`, `BMI`, `BloodPressure` — bảo toàn `Age`, `Pregnancies`, `DPF`).
- **An toàn lâm sàng & Chống suy đoán (`RuleBasedAgent`, `intent_guardrail.py`, `ExplanationAgent`):** Tự động bật cờ **`needs_human_review = True`** khi DL mâu thuẫn luật ADA/WHO hoặc xác suất rơi vào **Vùng bất định cận ngưỡng (`0.28–0.38`)**; bổ sung **`AbstentionGuardrail` (`POST /api/ask`)** chặn tuyệt đối suy đoán khi người dùng hỏi về cá nhân cụ thể mà không có chỉ số sinh hóa (`INSUFFICIENT_INFO`); mọi giải thích đều trích dẫn **`[S1]`**, **`[S2]`**, **`[S3]`** và **tuyệt đối không tự ý kê đơn thuốc**.
- **Đồ thị Tri thức 2 lớp & Persistent Audit (`kb/`, `KGRAGAgent`, `app.py`):** Gồm `49 :KBEntity` + `12 :CohortGroup` dịch tễ từ 768 bệnh án Pima (`75` quan hệ) trên Neo4j AuraDB Cloud kết hợp mở rộng song ngữ Việt–Anh trên `kb/medical_docs/*.txt`, chuyển mạch **Circuit Breaker** sang `LocalGraphStore` (`NetworkX`), ghi **`:AuditLog` bền vững** khi container Render khởi động lại và cung cấp `GET /health`.

---

## 2. Kiến trúc 7 Tác tử (MAS Architecture)

Toàn bộ các tác tử giao tiếp qua cấu trúc thông điệp chuẩn [`AgentMessage`](schemas.py) gồm đúng 6 trường: `(request_id, agent, status, payload, evidence, version)`.

```mermaid
flowchart LR
    U["Bệnh nhân / Bác sĩ\n(8 chỉ số + Tuân thủ + Câu hỏi)"] --> C["CoordinatorAgent\n(Điều phối v2.0)"]
    C --> A1["1. PatientDataAgent\n(Validate sinh học)"]
    A1 --> A2["2. PredictionDLAgent\n(Calibrated MLP + XAI)"]
    A2 --> A3["3. RuleBasedAgent\n(ADA/WHO + Conflict Flag)"]
    A3 --> A4["4. KGRAGAgent\n(Neo4j/NetworkX + Bilingual RAG)"]
    A4 --> A5["5. ExplanationAgent\n(Giải thích [S1][S2][S3])"]
    A3 -. "Tách biệt chẩn đoán" .-> RL["RLSimulationAgent\n(Q-Learning 9x5)"]
    A5 --> M["6. MonitoringAgent\n(Lock + logs/audit.jsonl)"]
    RL --> M
    M --> UI["Flask Web Dashboard\n(http://127.0.0.1:5000)"]
```

---

## 3. Cấu trúc thư mục dự án

```text
diabetes_mas_final/
├── data/
│   └── diabetes_dataset.csv           # Dữ liệu Pima Indians Diabetes (768 mẫu, 9 cột)
├── kb/
│   ├── __init__.py
│   ├── kb_data.py                     # 49 thực thể (6 nhóm) & 55 quan hệ (5 loại), trích dẫn S1/S2/S3
│   ├── build_cypher.py                # Xuất script Cypher -> kb/DB_diabet.cypher
│   ├── DB_diabet.cypher               # Script khởi tạo cơ sở dữ liệu Neo4j
│   ├── load_kb.py                     # Neo4j 2-layer loader (49 KBEntity + 12 CohortGroup) + Circuit Breaker + LocalGraphStore
│   ├── synonyms_vi_en.json            # Từ điển song ngữ Việt–Anh (lâm sàng + triệu chứng đời thường)
│   └── medical_docs/                  # Tài liệu tóm tắt hướng dẫn y khoa cho Hybrid BM25 + TF-IDF + RRF RAG
│       ├── S1_byt_vn.txt              # [S1] Bộ Y tế Việt Nam (QĐ 5481/QĐ-BYT)
│       ├── S2_ada_care.txt            # [S2] ADA Standards of Care in Diabetes
│       └── S3_who_guidelines.txt      # [S3] WHO PEN / HEARTS / SHAKE
├── docs/
│   └── figures/
│       ├── calibration_reliability.png    # Biểu đồ Reliability Diagram (300 DPI)
│       └── precision_recall_threshold.png # Biểu đồ Precision-Recall-F1 theo ngưỡng τ (300 DPI)
├── models/
│   ├── mlp_calibrated.joblib          # Mô hình MLP Calibrated đã huấn luyện
│   ├── model_comparison.json          # Bảng đối chiếu 3 mô hình trên tập Test (n=154)
│   ├── model_meta.json                # Ngưỡng tối ưu (0.33), test_metrics, medians & Permutation Importance
│   ├── ablation_results.json          # Kết quả 3 thực nghiệm Ablation Study + Calibration/Threshold curves
│   ├── mas_benchmark.json             # Benchmark 50 ca bệnh (Neo4j AuraDB Live vs Local Fallback)
│   └── q_table.json                   # Q-table huấn luyện 2,000 episodes
├── templates/
│   └── index.html                     # Giao diện Web Flask (vis-network, Chart.js, Outage Switch, In PDF A4)
├── tests/
│   ├── test_features.py               # 4 tests: schema, chống rò rỉ dữ liệu & validation sinh học
│   └── test_mas.py                    # 22 tests: AgentMessage, xung đột, uncertainty, counterfactual, cohort, guardrail, BM25+RRF, 27-state RL, Dual-Endpoint Gemini, Batch CSV, Dynamic RAG, health
├── logs/                              # Chứa logs/audit.jsonl ghi nhận an toàn đa luồng
├── Dockerfile & render.yaml           # Cấu hình triển khai Cloud (Render / Hugging Face Spaces)
├── intent_guardrail.py                # Cổng phân loại ý định & chống suy đoán (AbstentionGuardrail)
├── evaluate_ablation.py               # Thực nghiệm Ablation Study & xuất biểu đồ 300 DPI
├── .env.example                       # Mẫu biến môi trường cục bộ
├── .gitignore
├── config.py                          # Quản lý cấu hình & đọc .env
├── schemas.py                         # Định nghĩa AgentMessage (6 trường chuẩn hóa)
├── features.py                        # Ánh xạ 8 đặc trưng, lọc ngoại lai 0 -> NaN & validate_patient_data
├── train_model.py                     # Huấn luyện MLP Calibrated (early_stopping=True + threshold tuning)
├── evaluate_models.py                 # Đối chiếu MLP Calibrated vs RandomForest vs LogisticRegression
├── rl_agent.py                        # Tác tử RL mô phỏng (Tabular Q-Learning 9 states x 5 actions)
├── agents.py                          # Cài đặt hệ 7 Agents, Counterfactual XAI & CoordinatorAgent
├── evaluate_mas.py                    # Benchmark toàn hệ thống trên 50 ca bệnh thực tế
├── app.py                             # Flask API (/, /health, /api/assess, /api/ask, /api/batch_assess, /api/batch_sample_csv, /api/kb/upload, /api/kb/docs, /api/kb/custom, /api/audit, /api/metrics)
├── requirements.txt
├── README.md
└── REPORT_V2.md                       # Báo cáo kỹ thuật đầy đủ 9 chương
```

---

## 4. Hướng dẫn cài đặt & Khởi chạy (3 bước)

### Bước 1: Cài đặt thư viện phụ thuộc (Python >= 3.10)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình `.env` cho Neo4j Desktop
Sao chép `.env.example` thành `.env` và cấu hình thông số DBMS Neo4j Desktop cục bộ:
```bash
# Windows PowerShell: Copy-Item .env.example .env
# Linux / macOS:      cp .env.example .env
```
```env
DATA_PATH=data/diabetes_dataset.csv
MODEL_PATH=models/mlp_calibrated.joblib
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=12345678
```
> *Lưu ý:* Nếu chưa bật Neo4j Desktop, hệ thống vẫn hoạt động bình thường nhờ **Circuit Breaker** tự động chuyển sang **`LocalGraphStore` (`NetworkX`)** trong RAM mà không làm gián đoạn ứng dụng.

### Bước 3: Huấn luyện, Đánh giá & Khởi động Web Dashboard
```bash
# 1. Huấn luyện MLP Calibrated & sinh models/model_meta.json
python train_model.py

# 2. Đối chiếu 3 mô hình trên tập Test -> models/model_comparison.json
python evaluate_models.py

# 3. (Tuỳ chọn nếu đang bật Neo4j Desktop) Nạp 49 nodes & 55 relations lên Neo4j
python kb/build_cypher.py
python kb/load_kb.py

# 4. Chạy Ablation Study, huấn luyện Q-table & Benchmark 50 ca (AuraDB Live vs Fallback)
python evaluate_ablation.py
python rl_agent.py
python evaluate_mas.py

# 5. Kiểm thử toàn bộ hệ thống (26/26 PASSED)
python -m pytest -v

# 6. Khởi động Web Dashboard tại http://127.0.0.1:5000
python app.py
```

---

## 5. Tóm tắt Kết quả Thực nghiệm (Đồng bộ với `REPORT_V2.md`)

### A. Đối chiếu 3 mô hình trên tập Test độc lập (`n = 154`, stratified 80/20, `models/model_comparison.json`)

| Mô hình | Ngưỡng tối ưu (CV) | ROC-AUC | F1-score | Recall | Precision | Brier Score |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **MLP Calibrated** (`early_stopping=True`) | **`0.33`** | `0.816111` | **`0.691176`** | **`0.870370`** | `0.573171` | `0.169394` |
| **RandomForestClassifier** | `0.44` | **`0.818056`** | `0.642857` | `0.666667` | **`0.620690`** | **`0.163164`** |
| **LogisticRegression** | `0.41` | `0.812963` | `0.592593` | `0.592593` | `0.592593` | `0.175420` |

- **Top 3 đặc trưng quan trọng nhất (Permutation Importance, `ROC-AUC`):** `Glucose` (`+0.118262`), `BMI` (`+0.036494`), `Age` (`+0.026549`).

### B. Kết quả Ablation Study 1–4 (`models/ablation_results.json`)

- **Ablation 1 (Hiệu chuẩn & Ngưỡng trên Test `n=154`):** Chuyển từ `MLP Calibrated (t=0.50)` sang `MLP Calibrated (t=0.33)` tăng **F1** từ `0.5905` $\rightarrow$ **`0.6912`**, tăng **Recall** từ `57.41%` $\rightarrow$ **`87.04%`**, **giảm FN từ `23` xuống `7` ca (-69.6%)**.
- **Ablation 2 (`DL + RuleBasedAgent` gồm Uncertainty Band `[0.28, 0.38]`):** Bắt lại thêm ca FN nhờ cờ `needs_human_review = True`, nâng **Effective Recall** từ `87.04%` $\rightarrow$ **`90.74%`** tại ngưỡng `0.33` (và từ `57.41%` $\rightarrow$ **`72.22%`** tại ngưỡng `0.50`).
- **Ablation 3 (Mở rộng Song ngữ `kb/synonyms_vi_en.json` trên 10 câu hỏi lâm sàng):** Tăng Cosine trung bình trên tài liệu ADA/WHO tiếng Anh (`S2`, `S3`) gấp **18.6 lần** (`0.0091` $\rightarrow$ **`0.1696`**), nâng độ phủ truy xuất EN lên **`10/10`** câu hỏi (`1/30` $\rightarrow$ **`20/30`** passages).
- **Ablation 4 (TF-IDF thuần vs Hybrid BM25 + TF-IDF + RRF trên 10 câu hỏi triệu chứng đời thường tiếng Việt):** Nâng `Avg BM25` từ `6.2144` $\rightarrow$ **`17.6871`** (`Avg RRF = 0.032222`), tăng số đoạn tài liệu EN `S2`/`S3` truy xuất được từ **`1/30` (1/10 câu)** lên **`24/30` (10/10 câu)**.

### C. Benchmark Hệ thống 7 Agents trên 50 ca bệnh thực tế (`models/mas_benchmark.json` — v3.5)

| Chỉ số đánh giá (50 mẫu phân tầng từ `diabetes_dataset.csv`) | Neo4j AuraDB Live (`83377747`) | Local Graph Fallback (`NetworkX`) |
| :--- | :---: | :---: |
| Tỷ lệ hoàn tất end-to-end | **`50/50 (100.0%)`** | **`50/50 (100.0%)`** |
| Độ phủ trích dẫn nguồn chuẩn `[S1]`–`[S3]` | **`50/50 (100.0%)`** | **`50/50 (100.0%)`** |
| Tỷ lệ kích hoạt cảnh báo `needs_human_review` (gồm Uncertainty Band) | **`6/50 (12.0%)`** | **`6/50 (12.0%)`** |
| Độ trễ tổng (Avg / Median / P95) | **`225.608 / 195.120 / 260.982 ms`** | **`42.804 / 39.885 / 50.587 ms`** |
| Độ trễ TB `KGRAGAgent` (2-Layer KG + BM25/RRF) | **`187.384 ms`** | **`12.493 ms`** |
| RL 27 Trạng thái + Quỹ đạo 6 tháng (`rl_agent.py`, 5,000 episodes) | `Mean Episode Reward = 80.2673` | `Mean Episode Reward = 80.2673` |
| Kiểm thử tự động (`python -m pytest -v`) | **`26/26 test cases PASSED`** | **`26/26 test cases PASSED`** |

---

## 6. Lưu ý an toàn y khoa

Hệ thống phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc nguy cơ ban đầu. Kết quả từ hệ thống **không thay thế chẩn đoán của bác sĩ** và **tuyệt đối không tự ý kê đơn thuốc**.
