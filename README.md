# Diabetes MAS v2 — Hệ Đa Tác Tử Hỗ Trợ Sàng Lọc Nguy Cơ Đái Tháo Đường

> **English Summary:** *Diabetes MAS v2* (`diabetes_mas_final`) is an explainable, safety-first **7-Agent Hybrid Multi-Agent System** for Type 2 Diabetes risk screening built on real clinical data (`data/diabetes_dataset.csv`, Pima Indians Diabetes, 768 records, 8 input features). It integrates an **Isotonic-Calibrated MLP** with early stopping and OOF threshold tuning, an **ADA/WHO/Vietnam MoH Rule Engine** with automatic **DL–Rule conflict detection (`needs_human_review`)**, a **Hybrid Knowledge Graph RAG** over **Neo4j Desktop** (49 entities, 55 directed relations, automatic `NetworkX` fallback) combined with TF-IDF/Cosine retrieval over guideline summaries (`S1`, `S2`, `S3`), a decoupled **Tabular Q-Learning simulation agent** for follow-up adherence recommendations, standardized **`AgentMessage` (v2.0)** inter-agent communication, and a Flask web dashboard with audit logging (`logs/audit.jsonl`).

---

## 1. Kiến trúc Hệ Đa Tác Tử (7 Agents — Project v2)

Hệ thống phối hợp tuần tự **7 tác tử chuyên biệt** giao tiếp thống nhất qua schema [`AgentMessage`](schemas.py) gồm đúng 6 trường (`request_id`, `agent`, `status`, `payload`, `evidence`, `version`):

| STT | Tác tử | Vai trò chính |
| :-: | :--- | :--- |
| 1 | **`PatientDataAgent`** | Kiểm định kiểu dữ liệu, chặn thiếu trường và kiểm tra khoảng sinh học hợp lệ cho 8 đặc trưng (`features.py`). |
| 2 | **`PredictionDLAgent`** | Nạp `models/mlp_calibrated.joblib`, dự đoán xác suất hiệu chỉnh, phân tầng nguy cơ (`LOW < 0.35`, `MODERATE 0.35–0.65`, `HIGH > 0.65`) và tính mức đóng góp từng chỉ số so với trung vị chuẩn. |
| 3 | **`RuleBasedAgent`** | Đối chiếu bộ luật lâm sàng ADA/WHO/Bộ Y tế VN trên 8 chỉ số; tự động bật cờ **`needs_human_review = True`** kèm lý do khi có mâu thuẫn giữa DL và luật (ví dụ `Glucose >= 140 mg/dL` nhưng xác suất DL `< 35%`). |
| 4 | **`KGRAGAgent`** | Hybrid RAG: truy vấn đường đi suy luận trên đồ thị Neo4j / `NetworkX` (`NodeA -[REL]-> NodeB`) kết hợp TF-IDF/Cosine trên mô tả node và 3 tài liệu hướng dẫn trong `kb/medical_docs/` (`S1`, `S2`, `S3`). |
| 5 | **`ExplanationAgent`** | Tổng hợp giải thích tiếng Việt có trích dẫn bắt buộc `[S1]`, `[S2]`, `[S3]`, hiển thị cảnh báo đỏ nếu có xung đột và **tuyệt đối không tự ý kê đơn thuốc**. |
| 6 | **`MonitoringAgent`** | Đo độ trễ thực thi từng tác tử (`ms`) vào `trace` và ghi nhật ký phiên đánh giá ra `logs/audit.jsonl`. |
| 7 | **`CoordinatorAgent`** | Điều phối toàn bộ luồng dữ liệu và tích hợp khối **`RLSimulationAgent`** (Tabular Q-Learning 9 trạng thái $\times$ 5 hành động) tách biệt hoàn toàn khỏi luồng chẩn đoán. |

---

## 2. Cấu trúc thư mục dự án

```text
diabetes_mas_final/
├── data/
│   └── diabetes_dataset.csv           # Dữ liệu Pima Indians Diabetes (768 mẫu, 8 đặc trưng + Outcome)
├── kb/
│   ├── __init__.py
│   ├── kb_data.py                     # 49 thực thể (6 nhóm) & 55 quan hệ (5 loại), trích dẫn S1/S2/S3
│   ├── build_cypher.py                # Xuất script Cypher -> kb/DB_diabet.cypher
│   ├── DB_diabet.cypher               # Script khởi tạo đồ thị Neo4j
│   ├── load_kb.py                     # Nạp KG lên Neo4j & LocalGraphStore (NetworkX) dự phòng
│   └── medical_docs/                  # Tài liệu hướng dẫn tóm tắt phục vụ Document RAG
│       ├── S1_byt_vn.txt              # [S1] Bộ Y tế Việt Nam (QĐ 5481/QĐ-BYT)
│       ├── S2_ada_care.txt            # [S2] ADA Standards of Care in Diabetes
│       └── S3_who_guidelines.txt      # [S3] WHO Classification, PEN & HEARTS/SHAKE
├── models/
│   ├── model_comparison.json          # Kết quả đối chiếu 3 mô hình trên tập test (n=154)
│   ├── model_meta.json                # Ngưỡng tối ưu CV (0.33), trung vị chuẩn & Permutation Importance
│   ├── mas_benchmark.json             # Kết quả benchmark 50 bệnh án thực tế qua 7 Agents
│   └── q_table.json                   # Q-table huấn luyện 2.000 episodes (Tabular Q-Learning)
├── templates/
│   └── index.html                     # Giao diện Web Flask (Dark/Light, 3 ca mẫu, Graph Paths, Raw JSON)
├── tests/
│   ├── test_features.py               # Kiểm thử schema, chống rò rỉ dữ liệu & validation sinh học
│   └── test_mas.py                    # Kiểm thử AgentMessage, xung đột DL-Rule, Hybrid RAG & API
├── logs/                              # Chứa logs/audit.jsonl sinh ra khi chạy (đã ignore trong Git)
├── .env.example                       # Mẫu cấu hình biến môi trường cục bộ
├── .gitignore
├── config.py                          # Quản lý cấu hình & đọc .env
├── schemas.py                         # Định nghĩa AgentMessage chuẩn hóa 6 trường
├── features.py                        # Ánh xạ 8 đặc trưng, lọc ngoại lai 0 -> NaN & validate_patient_data
├── train_model.py                     # Huấn luyện MLP Calibrated (early_stopping=True + threshold tuning)
├── evaluate_models.py                 # Đối chiếu MLP Calibrated vs RandomForest vs LogisticRegression
├── evaluate_mas.py                    # Benchmark toàn hệ thống trên 50 mẫu bệnh án thực tế
├── rl_agent.py                        # Tác tử RL mô phỏng (9 states x 5 actions)
├── agents.py                          # Cài đặt hệ 7 Agents & CoordinatorAgent
├── app.py                             # Flask backend (GET /, POST /api/assess, GET /api/audit, GET /api/metrics)
├── requirements.txt
├── README.md
└── REPORT_V2.md                       # Báo cáo kỹ thuật đầy đủ 9 chương
```

---

## 3. Hướng dẫn cài đặt & khởi chạy

### Bước 1: Chuẩn bị môi trường Python
Yêu cầu **Python >= 3.10** (đã kiểm thử thành công trên Python 3.14.7):

```bash
# Tạo và kích hoạt môi trường ảo (khuyến nghị)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

### Bước 2: Cấu hình Neo4j Desktop (`.env`)
Sao chép `.env.example` thành `.env` và điền thông tin kết nối Neo4j Desktop của bạn (nếu chưa bật Neo4j, hệ thống sẽ tự động chuyển về `LocalGraphStore` dùng `NetworkX` mà không bị lỗi):

```bash
# Windows PowerShell
Copy-Item .env.example .env
# Linux / macOS: cp .env.example .env
```

```env
DATA_PATH=data/diabetes_dataset.csv
MODEL_PATH=models/mlp_calibrated.joblib
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=12345678
```

### Bước 3: Huấn luyện, nạp tri thức, chạy benchmark & kiểm thử

```bash
# 1. Kiểm tra schema dữ liệu thật & kiểm định đặc trưng
python features.py

# 2. Huấn luyện MLP Calibrated (early_stopping=True + OOF threshold tuning + Permutation Importance)
python train_model.py

# 3. Đối chiếu 3 mô hình trên tập test (n=154) -> models/model_comparison.json
python evaluate_models.py

# 4. Xuất Cypher và nạp 49 nodes, 55 relations lên Neo4j Desktop
python kb/build_cypher.py
python kb/load_kb.py

# 5. Huấn luyện tác tử RL mô phỏng (2.000 episodes) -> models/q_table.json
python rl_agent.py

# 6. Chạy benchmark hệ đa tác tử trên 50 bệnh án thực tế -> models/mas_benchmark.json
python evaluate_mas.py

# 7. Chạy toàn bộ bộ kiểm thử tự động (8/8 test cases)
python -m pytest -v
```

### Bước 4: Khởi động ứng dụng Web

```bash
python app.py
```

Truy cập giao diện tại **`http://127.0.0.1:5000`**. Giao diện hỗ trợ:
- Chuyển đổi **Dark / Light mode**, **3 nút điền ca mẫu nhanh** (*Ca nguy cơ thấp*, *Ca nguy cơ cao*, *Ca mâu thuẫn DL-Rule*).
- Hiển thị **đóng góp từng chỉ số**, **cảnh báo đỏ `needs_human_review`**, **Graph Reasoning Paths** (`NodeA -[REL]-> NodeB`), trích đoạn tài liệu `kb/medical_docs/`, **Raw Agent Messages (JSON)**, khuyến nghị **RL mô phỏng tách biệt**, bảng `trace` độ trễ từng agent và bảng **Hiệu năng Hệ thống & So sánh Mô hình**.

---

## 4. Tóm tắt kết quả thực nghiệm

### A. Đối chiếu 3 mô hình trên tập Test (`n = 154`, stratified 80/20, `models/model_comparison.json`)

Mô hình chính `MLP Calibrated` dùng `SimpleImputer(median)` $\rightarrow$ `StandardScaler()` $\rightarrow$ `CalibratedClassifierCV(MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=1000, early_stopping=True), method='isotonic', cv=3)` (không còn `ConvergenceWarning`), ngưỡng phân loại tối ưu theo 5-fold OOF CV trên tập train:

| Mô hình | Ngưỡng tối ưu | ROC-AUC | F1-score | Recall | Precision | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Calibrated** | **0.33** | 0.8161 | **0.6912** | **0.8704** | 0.5732 | 0.1694 |
| **RandomForestClassifier** | 0.44 | **0.8181** | 0.6429 | 0.6667 | **0.6207** | **0.1632** |
| **LogisticRegression** | 0.41 | 0.8130 | 0.5926 | 0.5926 | 0.5926 | 0.1754 |

- **Top 3 đặc trưng quan trọng nhất (Permutation Importance, `ROC-AUC`):** `Glucose` (`+0.1183`), `BMI` (`+0.0365`), `Age` (`+0.0265`).

### B. Benchmark Hệ thống 7 Agents trên 50 bệnh án thực tế (`models/mas_benchmark.json`)

| Chỉ số đánh giá (50 mẫu phân tầng từ `diabetes_dataset.csv`) | Kết quả đo được |
| :--- | :--- |
| Tỷ lệ hoàn tất end-to-end | **50/50 (100.0%)** |
| Chế độ Knowledge Graph hoạt động | **`neo4j`: 50/50** (tự động dự phòng `NetworkX` nếu mất kết nối) |
| Độ trễ tổng (trung bình / trung vị / P95) | **122.133 ms / 50.178 ms / 139.754 ms** |
| Tỷ lệ kích hoạt cảnh báo `needs_human_review` | **4/50 (8.0%)** |
| Độ phủ trích dẫn nguồn chuẩn `[S1]`–`[S3]` | **50/50 (100.0%)** (`S1`: 50, `S2`: 50, `S3`: 47) |
| Độ trễ trung bình từng Agent (`ms`) | `PatientData`: 0.050 • `PredictionDL`: 16.520 • `RuleBased`: 0.035 • `KGRAG`: 103.980 • `Explanation`: 0.101 • `RLSimulation`: 0.020 • `Monitoring`: 1.313 |
| Học tăng cường mô phỏng (`rl_agent.py`) | **2.000 episodes**, 9 trạng thái $\times$ 5 hành động, `Mean Episode Reward = 78.7756` |
| Kiểm thử tự động (`python -m pytest -v`) | **8/8 test cases PASSED** (`tests/test_features.py` + `tests/test_mas.py`) |

---

## 5. Lưu ý an toàn y khoa

Hệ thống được thiết kế cho mục đích nghiên cứu học thuật và hỗ trợ sàng lọc nguy cơ ban đầu. Kết quả từ hệ thống **không thay thế chẩn đoán của bác sĩ** và **tuyệt đối không tự ý kê đơn thuốc**.
