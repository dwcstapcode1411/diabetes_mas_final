# Diabetes MAS v2 — Hệ Đa Tác Tử Thông Minh Hỗ Trợ Sàng Lọc Đái Tháo Đường Type 2

> **English Summary:** *Diabetes MAS v2* (`diabetes_mas_final`) is an explainable, safety-critical **7-Agent Multi-Agent System** for Type 2 Diabetes screening, XAI attribution, and simulated adherence intervention built on the real **Pima Indians Diabetes** dataset (`768` samples, `8` biological features). It combines an **Isotonic-Calibrated MLP** (`early_stopping=True`, optimal OOF CV threshold `0.33`), an **ADA/WHO/Vietnam MoH Rule Engine** with automatic **DL–Rule conflict flagging (`needs_human_review`)**, a **Hybrid Knowledge Graph RAG** (`Neo4j Desktop` + automatic `NetworkX` Circuit Breaker fallback + bilingual Vietnamese–English TF-IDF retrieval over `S1`/`S2`/`S3` guidelines), a decoupled **Tabular Q-Learning simulation agent**, standardized **`AgentMessage` (v2.0)** communication, and a Flask Web Dashboard backed by `pytest` (**11/11 PASSED**).

---

## 1. Tổng quan đề tài

Các mô hình học máy "hộp đen" đơn lẻ thường chỉ trả về một con số xác suất dự đoán mà thiếu căn cứ y khoa đối chiếu, không phát hiện được mâu thuẫn với ngưỡng lâm sàng chuẩn và dễ gây rủi ro âm tính giả. Dự án `diabetes_mas_final` triển khai kiến trúc **Hệ Đa Tác Tử Lai (Hybrid 7-Agent MAS — Project v2)** nhằm khắc phục triệt để các hạn chế đó:

- **Chống rò rỉ dữ liệu & Kiểm định sinh học (`features.py`):** Ánh xạ chính xác **8 đặc trưng thực tế** (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`), loại bỏ triệt để nhãn/cột rò rỉ (`Outcome`, `diabetes_stage`, `diabetes_risk_score`, ...) và chuyển giá trị `0` bất hợp lý thành `NaN` để điền khuyết trung vị trong `Pipeline`.
- **Học sâu hiệu chỉnh xác suất & XAI (`train_model.py`, `PredictionDLAgent`):** Sử dụng `MLPClassifier(64, 32, 16)` có `early_stopping=True`, hiệu chỉnh xác suất `Isotonic` (`cv=3`), tối ưu ngưỡng quyết định theo 5-fold OOF CV (`optimal_threshold = 0.33`) và giải thích mức đóng góp từng chỉ số so với trung vị chuẩn.
- **An toàn lâm sàng (`RuleBasedAgent`, `ExplanationAgent`):** Tự động bật cờ **`needs_human_review = True`** khi kết quả DL và luật lâm sàng ADA/WHO mâu thuẫn nhau; mọi giải thích tiếng Việt đều gắn mã trích dẫn **`[S1]`**, **`[S2]`**, **`[S3]`** và **tuyệt đối không tự ý kê đơn thuốc**.
- **Hybrid RAG & Circuit Breaker (`kb/`, `KGRAGAgent`):** Tối ưu còn **2 truy vấn Cypher/request** trên Neo4j Desktop (`49` nodes, `55` relations) kết hợp mở rộng từ đồng nghĩa song ngữ Việt–Anh trên tài liệu `kb/medical_docs/*.txt`; tự động chuyển sang `LocalGraphStore` (`NetworkX`) với cooldown `30s` khi Neo4j ngắt kết nối.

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
│   ├── load_kb.py                     # Neo4j loader (2 Cypher/req) + Circuit Breaker + LocalGraphStore
│   └── medical_docs/                  # Tài liệu tóm tắt hướng dẫn y khoa cho Hybrid RAG
│       ├── S1_byt_vn.txt              # [S1] Bộ Y tế Việt Nam (QĐ 5481/QĐ-BYT)
│       ├── S2_ada_care.txt            # [S2] ADA Standards of Care in Diabetes
│       └── S3_who_guidelines.txt      # [S3] WHO PEN / HEARTS / SHAKE
├── models/
│   ├── model_comparison.json          # Bảng đối chiếu 3 mô hình trên tập Test (n=154)
│   ├── model_meta.json                # Ngưỡng tối ưu (0.33), test_metrics, medians & Permutation Importance
│   ├── mas_benchmark.json             # Benchmark 50 ca bệnh qua 7 Agents
│   └── q_table.json                   # Q-table huấn luyện 2,000 episodes
├── templates/
│   └── index.html                     # Giao diện Web Flask (3 presets, XAI, Graph Paths, RL, Raw JSON)
├── tests/
│   ├── test_features.py               # 4 tests: schema, chống rò rỉ dữ liệu & validation sinh học
│   └── test_mas.py                    # 7 tests: AgentMessage, xung đột âm/dương giả, fallback & API
├── logs/                              # Chứa logs/audit.jsonl ghi nhận an toàn đa luồng
├── .env.example                       # Mẫu biến môi trường cục bộ
├── .gitignore
├── config.py                          # Quản lý cấu hình & đọc .env
├── schemas.py                         # Định nghĩa AgentMessage (6 trường chuẩn hóa)
├── features.py                        # Ánh xạ 8 đặc trưng, lọc ngoại lai 0 -> NaN & validate_patient_data
├── train_model.py                     # Huấn luyện MLP Calibrated (early_stopping=True + threshold tuning)
├── evaluate_models.py                 # Đối chiếu MLP Calibrated vs RandomForest vs LogisticRegression
├── rl_agent.py                        # Tác tử RL mô phỏng (Tabular Q-Learning 9 states x 5 actions)
├── agents.py                          # Cài đặt hệ 7 Agents & CoordinatorAgent
├── evaluate_mas.py                    # Benchmark toàn hệ thống trên 50 ca bệnh thực tế
├── app.py                             # Flask API (GET /, POST /api/assess, GET /api/audit, GET /api/metrics)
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

# 4. Huấn luyện Q-table mô phỏng (2,000 episodes) & Chạy benchmark 50 ca bệnh
python rl_agent.py
python evaluate_mas.py

# 5. Kiểm thử toàn bộ hệ thống (11/11 PASSED)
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

### B. Benchmark Hệ thống 7 Agents trên 50 ca bệnh thực tế (`models/mas_benchmark.json`)

| Chỉ số đánh giá (50 mẫu phân tầng từ `diabetes_dataset.csv`) | Kết quả thực nghiệm |
| :--- | :--- |
| Tỷ lệ hoàn tất end-to-end | **`50/50 (100.0%)`** (`17` dương tính, `33` âm tính) |
| Độ phủ trích dẫn nguồn chuẩn `[S1]`–`[S3]` | **`50/50 (100.0%)`** (`S1: 49`, `S2: 50`, `S3: 47`) |
| Tỷ lệ kích hoạt cảnh báo `needs_human_review` | **`4/50 (8.0%)`** |
| Độ trễ tổng (`local_fallback` với Circuit Breaker) | **Avg: `88.964 ms` • Median: `23.826 ms` • P95: `28.634 ms`** |
| Độ trễ tổng (`neo4j` live với driver pooling) | **Avg: `122.133 ms` • Median: `50.178 ms` • P95: `139.754 ms`** |
| Độ trễ trung bình từng Agent (`local_fallback`) | `PatientData`: `0.061 ms` • `PredictionDL`: `21.447 ms` • `RuleBased`: `0.044 ms` • `KGRAG`: `67.137 ms` • `Explanation`: `0.126 ms` • `RLSimulation`: `0.024 ms` • `Monitoring`: `0.016 ms` |
| RL Mô phỏng (`rl_agent.py`, 2,000 episodes) | `Mean Episode Reward = 78.7756` |
| Kiểm thử tự động (`python -m pytest -v`) | **`11/11 test cases PASSED`** |

---

## 6. Lưu ý an toàn y khoa

Hệ thống phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc nguy cơ ban đầu. Kết quả từ hệ thống **không thay thế chẩn đoán của bác sĩ** và **tuyệt đối không tự ý kê đơn thuốc**.
