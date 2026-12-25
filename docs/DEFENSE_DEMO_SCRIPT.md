# KỊCH BẢN DEMO LIVE & BẢNG TRA CỨU NHANH TẠI BÀN THI (5–7 PHÚT)

> **Dự án:** `diabetes_mas_final` (v3.6) — Hệ Đa Tác Tử Thông Minh Hỗ Trợ Sàng Lọc Đái Tháo Đường Típ 2
> **Phục vụ trực tiếp câu hỏi:** Q42 (Trace 1 ca mẫu), Q46 (Neo4j & Cypher thật), Q48 (Execution Flow), Q49 (Live Demo trên laptop/Cloud), Q50 (Kết quả đánh giá).

---

## 1. Checklist Khởi động Trước Giờ Thi (2 phút)

### A. Chạy Local trên Laptop (ưu tiên số 1 — phản hồi nhanh, không lo nghẽn mạng phòng thi)
```powershell
cd <path-to>\diabetes_mas_final
python app.py
```
- Mở trình duyệt tại: `http://127.0.0.1:5000`
- Kiểm tra sức khỏe nhanh ở tab mới: `http://127.0.0.1:5000/health`
  - Kỳ vọng trả HTTP `200`: `{"status": "ok", "model_ready": true, "neo4j_status": "connected" | "fallback", "kb_entities_count": 49, ...}`

### B. Kiểm tra Cloud (Render Web Service — nếu có Wi-Fi)
- Gọi `GET https://<ten-service-render>.onrender.com/health` trước khi vào bàn thi 2 phút để đánh thức container Render Free (tránh độ trễ cold-start ~20–30s).

### C. Mở sẵn Neo4j AuraDB Browser (để demo Q46 khi thầy hỏi)
- Đăng nhập Neo4j Console → mở **Query** trên instance **`83377747`** (`diabetes_mas_final`, URI `neo4j+s://83377747.databases.neo4j.io`, DB `83377747`).
- Dán sẵn 3 câu Cypher ở **Bước 6** bên dưới.

### D. Phương án Dự phòng Offline 100% (Mất Wi-Fi / AuraDB ngủ)
- Không cần sửa code hay tắt app: hệ thống có **Circuit Breaker** tự động chuyển sang **`LocalGraphStore` (`NetworkX`)** trong RAM (`storage_mode = "local_fallback"`), hoặc bật sẵn công tắc **`Simulate Neo4j Outage (Demo Fallback)`** trên giao diện — toàn bộ `49 :KBEntity`, `12 :CohortGroup`, đường đi 1–2 hop và `[S1]`–`[S3]` vẫn hoạt động đầy đủ ở tốc độ **`~40 ms/ca`**.

---

## 2. Kịch bản Demo 6 Bước trên Web Dashboard (5–7 phút)

### Bước 1: Ca Nguy cơ Cao — Trình diễn XAI, Counterfactual, KG 2 lớp & RL 6 tháng (~1.5 phút)
- **Thao tác:** Bấm Preset **`1. Ca nguy cơ cao (High Risk)`** (`Pregnancies=3, Glucose=158, BloodPressure=76, SkinThickness=35, Insulin=180, BMI=34.5, DPF=0.65, Age=48`, `adherence_level=POOR`) → bấm **`Chạy Đánh giá Đa Tác Tử (7 Agents)`**.
- **Lời thoại chốt điểm:**
  - *Khối 1 (DL + Counterfactual XAI):* *"Thưa thầy, MLP hiệu chuẩn Isotonic dự đoán xác suất **81.20%** (nguy cơ `HIGH`, vượt ngưỡng tối ưu CV `0.33`). Bảng đóng góp biên chỉ rõ `Glucose = 158` đẩy xác suất tăng mạnh nhất (`+33.18%`). Ngay bên dưới, **Minimal Counterfactual XAI** tính nhanh bằng 1 lượt batch `predict_proba` mục tiêu giảm tối thiểu `Glucose` / phối hợp `Glucose + BMI` để kéo xác suất về `< 33%`, tuyệt đối không thay đổi biến bất biến như `Age` hay `Pregnancies`."*
  - *Khối 3 (Interactive Subgraph + Cohort 2 lớp):* *"Huy hiệu xanh xác nhận đang đọc trực tiếp từ **Neo4j AuraDB Live** (`2` truy vấn Cypher/request). Em bấm vào 1 nút trên đồ thị `vis-network` sẽ hiện ngay nguồn trích dẫn `[S1]/[S2]/[S3]`. Bên dưới là **Lớp 2 Dịch tễ Cohort** tính từ 768 bệnh án Pima thật cho thấy tỷ lệ mắc thực tế ở phân nhóm của bệnh nhân."*
  - *Khối 5A (RL 27 trạng thái & Quỹ đạo 6 tháng):* *"Tác tử RL tách biệt hoàn toàn khỏi luồng chẩn đoán, đọc trạng thái `HIGH|POOR|SENIOR_COMPLEX` và vẽ biểu đồ mô phỏng quỹ đạo 6 tháng so sánh 3 kịch bản tuân thủ `GOOD` (xanh) vs `AVERAGE` (cam) vs `POOR` (đỏ)."*

---

### Bước 2: Ca Mâu thuẫn DL–Rule — Trình diễn An toàn Lâm sàng & `needs_human_review` (~1 phút)
- **Thao tác:** Bấm Preset **`2. Ca mâu thuẫn (Conflict / Review)`** (`Glucose=165`, nhưng `BMI=18.5, Age=21, Insulin=25, DPF=0.08`) → bấm **`Chạy Đánh giá Đa Tác Tử (7 Agents)`**.
- **Lời thoại chốt điểm:**
  - *"Ở ca này, vì các chỉ số khác rất thấp nên mô hình học sâu dự đoán xác suất thấp (`< 35%`, tầng `LOW`). Tuy nhiên theo tiêu chuẩn ADA/Bộ Y tế, `Glucose = 165 mg/dL >= 126 mg/dL` là ngưỡng đái tháo đường rõ rệt. `RuleBasedAgent` lập tức phát hiện mâu thuẫn hai chiều và bật **banner đỏ `needs_human_review = true`** yêu cầu bác sĩ thẩm định trực tiếp, đồng thời chúng em còn bổ sung **Vùng bất định `[0.28, 0.38]`** để gắn cờ các ca cận ngưỡng. Thực nghiệm Ablation 2 chứng minh cơ chế này nâng Effective Recall từ `87.04%` lên **`90.74%`**."*

---

### Bước 3: Mô phỏng Sự cố Kết nối — Failure Awareness & Circuit Breaker (~45 giây)
- **Thao tác:** Tích bật công tắc **`Simulate Neo4j Outage (Demo Fallback)`** (huy hiệu chuyển sang `Outage ON`) → bấm lại **`Chạy Đánh giá Đa Tác Tử (7 Agents)`** → sau đó tắt công tắc đi.
- **Lời thoại chốt điểm:**
  - *"Khi mất kết nối Neo4j AuraDB, hệ thống lập tức chuyển mạch sang **`Local Graph Fallback (NetworkX)`** trong RAM, không hề crash, vẫn trả đủ đường đi đồ thị 2-hop, thống kê Cohort và 100% trích dẫn `[S1]`–`[S3]`, độ trễ tổng giảm xuống chỉ còn ~`30–40 ms`."*

---

### Bước 4: Hỏi đáp Tự do — Demo `AbstentionGuardrail` & Hybrid BM25 + RRF (~1 phút)
- **Thao tác (tại khối `🛡️ Hỏi đáp Lâm sàng & Demo AbstentionGuardrail`):**
  1. Bấm nút **`🛡️ Test Thiếu dữ liệu ('Bệnh nhân Nguyễn Văn An có mắc tiểu đường không?')`**.
  2. Gõ hoặc thử câu hỏi triệu chứng đời thường: **`khát nước đi tiểu nhiều tê bì chân tay mờ mắt là dấu hiệu gì?`** → bấm **`Gửi câu hỏi`**.
- **Lời thoại chốt điểm:**
  - *Với câu hỏi cá nhân thiếu dữ liệu:* *"Hệ thống kích hoạt **`AbstentionGuardrail`**, trả trạng thái vàng **`INSUFFICIENT_INFO`**, **chặn tuyệt đối không gọi `PredictionDLAgent`** (thể hiện rõ trong dòng `Trace`), chỉ gọi `KGRAGAgent` liệt kê 5 chỉ số xét nghiệm tối thiểu cần cung cấp kèm `[S1]/[S2]`."*
  - *Với câu triệu chứng đời thường:* *"Từ điển `kb/synonyms_vi_en.json` mở rộng triệu chứng đời thường tiếng Việt sang thuật ngữ y khoa tiếng Anh, sau đó hợp nhất **Okapi BM25 + TF-IDF Cosine bằng RRF (`k=60`)**, giúp truy xuất chuẩn xác cả tài liệu tiếng Anh `S2_ada_care.txt` và `S3_who_guidelines.txt` (Ablation 4 tăng từ `1/30` lên **`24/30`** đoạn)."*

---

### Bước 5: Chế độ Giải thích Kép, Raw Agent Messages, Batch CSV Triage & Dynamic RAG (~1.5 phút)
- **Thao tác:**
  1. Ở form trên, chuyển **`Chế độ Giải thích`** sang **`LLM + Citation Critic Mode`** và chạy thử 1 ca → chỉ vào huy hiệu **`CitationCritic: PASSED / FALLBACK`** (giải thích cơ chế Dual-Endpoint + 3 luật cứng hậu kiểm + tự động fallback an toàn về Template Mode khi chưa bật billing API).
  2. Bấm nút **`Raw Agent Messages (JSON)`** trên thanh tiêu đề → chỉ 6 trường chuẩn hóa `(request_id, agent, status, payload, evidence, version)` của `schemas.py`.
  3. Kéo xuống khối **`🏥 Sàng lọc Hàng loạt theo Lô CSV`**: bấm **`📥 Tải CSV mẫu (12 ca)`**, chọn file vừa tải → bấm **`⚡ Chạy Sàng lọc Lô`** → chỉ bảng **Clinical Triage Queue** tự đưa ca `BN_002_CONFLICT` (`needs_human_review=True`) và các ca `HIGH` lên đầu, tách dòng lỗi `BN_012_INVALID_BMI` (`BMI=500`) xuống cuối an toàn.
  4. Kéo xuống khối **`📚 Nạp Tài liệu Phác đồ Bổ sung`**: chỉ các huy hiệu `[S1]`, `[S2]`, `[S3]` (có thể thử nạp 1 tệp `.txt`/`.pdf` để hệ thống cấp mã `[U1]` và reset lại bằng nút **`🗑️ Reset Tài liệu Tùy chỉnh`**).
  5. *(Tùy chọn nếu còn thời gian):* Kéo qua khối **Hiệu năng Hệ thống** để chỉ 2 biểu đồ tương tác `Chart.js` (**Reliability Diagram** và **Precision–Recall–F1 theo ngưỡng `τ = 0.33`**) và nút **`🖨️ Xuất Phiếu Sàng lọc (PDF)`**.

---

### Bước 6: 3 Câu lệnh Cypher Copy-Paste vào Neo4j AuraDB Browser (Chứng minh Q46)

```cypher
// 1. Thống kê tổng quan 49 nút :KBEntity theo nhóm & nguồn chuẩn S1/S2/S3
MATCH (n:KBEntity)
RETURN n.label AS Nhom, n.source_id AS Nguon, count(n) AS SoLuong
ORDER BY Nhom, Nguon;
```

```cypher
// 2. Chứng minh Đồ thị Tri thức 2 lớp: 12 nhóm dịch tễ :CohortGroup (768 ca Pima) nối vào :KBEntity
MATCH (c:CohortGroup)-[r:SUPPORTS_EVIDENCE]->(k:KBEntity)
RETURN c.id, c.name, c.sample_count, c.positive_count, c.prevalence_pct, k.name
ORDER BY c.prevalence_pct DESC
LIMIT 12;
```

```cypher
// 3. Chứng minh suy luận đa bước 1-2 hop từ đường huyết cao tới biến chứng & can thiệp
MATCH p = (a:KBEntity {id: "BIO_GLUCOSE_DIABETIC"})-[r*1..2]->(b:KBEntity)
RETURN p
LIMIT 20;
```

---

## 3. Bảng "Thầy hỏi gì — Mở file nào" (Quick Code Navigator)

| Câu hỏi | Chủ đề giám khảo hỏi | Mở tệp trong VS Code | Vị trí dòng chính xác |
| :--- | :--- | :--- | :--- |
| **Q2, Q39** | 8 đặc trưng Pima, chống Data Leakage, lọc ngoại lai `0 → NaN`, kiểm định sinh học | `features.py` | `FEATURE_COLUMNS`, `extract_features_and_target` (`L170-L192`), `sanitize_biological_outliers` (`L195-L217`), `validate_patient_data` (`L233-L320`) |
| **Q4–Q8, Q39** | Pipeline `Imputer → Scaler → Isotonic Calibrated MLP`, `early_stopping`, quét ngưỡng `0.10–0.90` | `train_model.py` | `build_mlp_calibrated_pipeline` (`L33-L56`), `tune_classification_threshold` (`L59-L104`), `train_and_save_model` (`L107-L227`) |
| **Q9, Q50** | Đối chiếu MLP vs RF vs LogisticRegression & 4 thực nghiệm Ablation Study | `evaluate_models.py`, `evaluate_ablation.py`, `models/model_comparison.json`, `models/ablation_results.json` | `evaluate_all_models` (`evaluate_models.py: L52-L175`), `_run_ablation_1..4` (`evaluate_ablation.py: L97-L495`) |
| **Q10, Q40** | Triển khai Flask API, cổng động `PORT`, `/health`, Persistent Audit, Batch CSV, Upload PDF | `app.py`, `Dockerfile`, `render.yaml` | `create_app` (`app.py: L30-L434`: `/api/assess`, `/api/ask`, `/api/audit`, `/health`, `/api/batch_assess`, `/api/kb/upload`) |
| **Q19–Q24, Q46** | 49 nút `:KBEntity`, 55 quan hệ, 12 `:CohortGroup`, 2 truy vấn Cypher, Circuit Breaker Fallback | `kb/kb_data.py`, `kb/load_kb.py` | `NODES` / `RELATIONS` (`kb/kb_data.py`), `build_cohort_stats` (`kb/load_kb.py: L36-L178`), `query_subgraph` (`L446-L617`), `load_kb_to_neo4j` (`L790-L905`) |
| **Q25–Q28, Q47** | Hybrid RAG (BM25 + TF-IDF + RRF), từ điển song ngữ, nạp PDF động `U1–U5`, `CitationCritic` | `agents.py`, `kb/synonyms_vi_en.json` | `_OkapiBM25` (`L746-L792`), `_reciprocal_rank_fusion` (`L795-L815`), `KGRAGAgent` (`L818-L1356`), `CitationCritic` (`L1359-L1441`) |
| **Q32–Q34, Q43–Q44** | Kiến trúc 7 Agents, `AgentMessage` 6 trường, điều phối tuần tự & `trace` | `schemas.py`, `agents.py` | `AgentMessage` (`schemas.py: L21-L62`), `CoordinatorAgent` (`agents.py: L1827-L2631`) |
| **Q35–Q36** | RL 27 trạng thái × 5 hành động (`5,000` episodes), MDP & Quỹ đạo 6 tháng tách biệt chẩn đoán | `rl_agent.py`, `models/q_table.json` | `infer_clinical_burden` (`L156-L172`), `RLSimulationAgent.train` (`L273-L312`), `simulate_6_month_trajectory` (`L390-L485`) |
| **Q38, Q45** | Cold-start safety, đóng góp biên, Minimal Counterfactual, Mâu thuẫn DL–Rule & Uncertainty Band | `agents.py` | `PredictionDLAgent` (`L95-L459`, Counterfactual `L211-L416`), `RuleBasedAgent` (`L462-L740`) |
| **Q47, Q48** | Cổng chống suy đoán `AbstentionGuardrail` (`INSUFFICIENT_INFO`) & phân loại 3 ý định | `intent_guardrail.py`, `agents.py` | `classify_question_intent` (`intent_guardrail.py: L157-L194`), `CoordinatorAgent.ask_question` (`agents.py: L2160-L2478`) |
| **Q49, Q50** | Benchmark 50 bệnh án Live vs Fallback & 26 test cases tự động | `evaluate_mas.py`, `models/mas_benchmark.json`, `tests/test_mas.py`, `tests/test_features.py` | `run_mas_benchmark` (`evaluate_mas.py: L194-L235`), 22 tests (`tests/test_mas.py`) + 4 tests (`tests/test_features.py`) |
