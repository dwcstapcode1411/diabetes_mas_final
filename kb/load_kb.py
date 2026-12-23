"""Nạp Knowledge Graph lên Neo4j Desktop và cung cấp LocalGraphStore (NetworkX) dự phòng."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx
from neo4j import GraphDatabase

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from features import (
    extract_features_and_target,
    load_raw_dataset,
    sanitize_biological_outliers,
)
from kb.kb_data import (
    NODES,
    RELATIONS,
    SOURCES,
    VALID_NODE_LABELS,
    VALID_RELATION_TYPES,
    validate_kb_integrity,
)

_COHORT_CACHE: dict[str, list[dict[str, Any]]] = {}


def build_cohort_stats(csv_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Tính thống kê dịch tễ Cohort từ 768 bệnh án thật data/diabetes_dataset.csv."""
    resolved = str(config.resolve_path(csv_path or config.DATA_PATH))
    if resolved in _COHORT_CACHE:
        return [dict(item) for item in _COHORT_CACHE[resolved]]

    raw_df = load_raw_dataset(resolved)
    X_raw, y = extract_features_and_target(raw_df)
    X_clean, _ = sanitize_biological_outliers(X_raw)
    total_dataset = int(len(X_clean))

    g = X_clean["Glucose"]
    b = X_clean["BMI"]
    a = X_clean["Age"]
    bp = X_clean["BloodPressure"]

    strata_defs: list[tuple[str, str, str, str, Any, list[str]]] = [
        (
            "COHORT_COMBO_GLU126_BMI30",
            "Tổ hợp Glucose >= 126 mg/dL & BMI >= 30 kg/m²",
            "HighRiskCombo",
            "Glucose >= 126 và BMI >= 30",
            (g >= 126) & (b >= 30),
            ["COND_T2D", "COND_OBESITY"],
        ),
        (
            "COHORT_COMBO_GLU126_AGE45",
            "Tổ hợp Glucose >= 126 mg/dL & Tuổi >= 45",
            "HighRiskCombo",
            "Glucose >= 126 và Age >= 45",
            (g >= 126) & (a >= 45),
            ["COND_T2D", "RF_AGE_45_PLUS"],
        ),
        (
            "COHORT_COMBO_BMI30_BP90",
            "Tổ hợp BMI >= 30 kg/m² & Huyết áp tâm trương >= 90 mmHg",
            "HighRiskCombo",
            "BMI >= 30 và BloodPressure >= 90",
            (b >= 30) & (bp >= 90),
            ["COND_METABOLIC_SYNDROME", "COND_HYPERTENSION"],
        ),
        (
            "COHORT_GLU_LT100",
            "Phân tầng Glucose < 100 mg/dL (Bình thường)",
            "GlucoseStratum",
            "Glucose < 100",
            g < 100,
            ["BIO_GLUCOSE_NORMAL"],
        ),
        (
            "COHORT_GLU_100_125",
            "Phân tầng Glucose 100–125 mg/dL (Tiền đái tháo đường)",
            "GlucoseStratum",
            "100 <= Glucose < 126",
            (g >= 100) & (g < 126),
            ["BIO_GLUCOSE_IFG", "COND_PREDIABETES"],
        ),
        (
            "COHORT_GLU_GE126",
            "Phân tầng Glucose >= 126 mg/dL (Ngưỡng đái tháo đường)",
            "GlucoseStratum",
            "Glucose >= 126",
            g >= 126,
            ["BIO_GLUCOSE_DIABETIC", "COND_T2D"],
        ),
        (
            "COHORT_BMI_LT25",
            "Phân tầng BMI < 25 kg/m² (Cân nặng bình thường)",
            "BMIStratum",
            "BMI < 25",
            b < 25,
            ["INT_WEIGHT_MANAGEMENT"],
        ),
        (
            "COHORT_BMI_25_29",
            "Phân tầng BMI 25.0–29.9 kg/m² (Thừa cân)",
            "BMIStratum",
            "25 <= BMI < 30",
            (b >= 25) & (b < 30),
            ["RF_OVERWEIGHT", "BIO_BMI_HIGH"],
        ),
        (
            "COHORT_BMI_GE30",
            "Phân tầng BMI >= 30 kg/m² (Béo phì)",
            "BMIStratum",
            "BMI >= 30",
            b >= 30,
            ["RF_OBESE_BMI", "COND_OBESITY"],
        ),
        (
            "COHORT_AGE_LT30",
            "Phân tầng Tuổi < 30",
            "AgeStratum",
            "Age < 30",
            a < 30,
            ["GL_ADA_DIAGNOSIS"],
        ),
        (
            "COHORT_AGE_30_44",
            "Phân tầng Tuổi 30–44",
            "AgeStratum",
            "30 <= Age <= 44",
            (a >= 30) & (a <= 44),
            ["GL_MOH_VN_SCREENING"],
        ),
        (
            "COHORT_AGE_GE45",
            "Phân tầng Tuổi >= 45",
            "AgeStratum",
            "Age >= 45",
            a >= 45,
            ["RF_AGE_45_PLUS", "GL_ADA_DIAGNOSIS"],
        ),
    ]

    cohorts: list[dict[str, Any]] = []
    for cid, name, category, rule_desc, mask, targets in strata_defs:
        sample_count = int(mask.sum())
        positive_count = int(y.loc[mask].sum()) if sample_count > 0 else 0
        prevalence_pct = round((positive_count / sample_count) * 100.0, 1) if sample_count > 0 else 0.0
        summary_vi = (
            f"Trong tập {total_dataset} bệnh án Pima, nhóm {name} "
            f"có tỷ lệ mắc đái tháo đường thực tế là {prevalence_pct:.1f}% "
            f"({positive_count}/{sample_count} ca)."
        )
        cohorts.append(
            {
                "id": cid,
                "name": name,
                "category": category,
                "rule_desc": rule_desc,
                "dataset_total": total_dataset,
                "sample_count": sample_count,
                "positive_count": positive_count,
                "prevalence_pct": prevalence_pct,
                "target_kb_ids": targets,
                "summary_vi": summary_vi,
                "source_id": "S2",
            }
        )

    _COHORT_CACHE[resolved] = cohorts
    return [dict(item) for item in cohorts]


def match_patient_cohort_ids(patient_data: dict[str, Any]) -> list[str]:
    """Xác định các phân nhóm dịch tễ :CohortGroup khớp với hồ sơ bệnh nhân."""
    matched: list[str] = []
    glu = float(patient_data["Glucose"]) if patient_data.get("Glucose") is not None else None
    bmi = float(patient_data["BMI"]) if patient_data.get("BMI") is not None else None
    age = float(patient_data["Age"]) if patient_data.get("Age") is not None else None
    bp = float(patient_data["BloodPressure"]) if patient_data.get("BloodPressure") is not None else None

    # Ưu tiên tổ hợp nguy cơ cao trước
    if glu is not None and bmi is not None and glu >= 126 and bmi >= 30:
        matched.append("COHORT_COMBO_GLU126_BMI30")
    if glu is not None and age is not None and glu >= 126 and age >= 45:
        matched.append("COHORT_COMBO_GLU126_AGE45")
    if bmi is not None and bp is not None and bmi >= 30 and bp >= 90:
        matched.append("COHORT_COMBO_BMI30_BP90")

    if glu is not None:
        if glu >= 126:
            matched.append("COHORT_GLU_GE126")
        elif glu >= 100:
            matched.append("COHORT_GLU_100_125")
        else:
            matched.append("COHORT_GLU_LT100")

    if bmi is not None:
        if bmi >= 30:
            matched.append("COHORT_BMI_GE30")
        elif bmi >= 25:
            matched.append("COHORT_BMI_25_29")
        else:
            matched.append("COHORT_BMI_LT25")

    if age is not None:
        if age >= 45:
            matched.append("COHORT_AGE_GE45")
        elif age >= 30:
            matched.append("COHORT_AGE_30_44")
        else:
            matched.append("COHORT_AGE_LT30")

    return matched


class LocalGraphStore:
    """Bộ nhớ đồ thị cục bộ dùng networkx.DiGraph dự phòng khi Neo4j ngắt kết nối."""

    def __init__(self) -> None:
        validate_kb_integrity()
        self.graph: nx.DiGraph = nx.DiGraph()
        self.cohort_groups: dict[str, dict[str, Any]] = {}
        self._load_in_memory()

    def _load_in_memory(self) -> None:
        for node in NODES:
            self.graph.add_node(
                node["id"],
                id=node["id"],
                label=node["label"],
                name=node["name"],
                description=node["description"],
                source_id=node["source_id"],
                citation=node["citation"],
            )
        for rel in RELATIONS:
            self.graph.add_edge(
                rel["start"],
                rel["end"],
                type=rel["type"],
                description=rel["description"],
            )
        for cohort in build_cohort_stats():
            self.cohort_groups[cohort["id"]] = cohort

    def get_cohorts_by_ids(self, cohort_ids: list[str]) -> list[dict[str, Any]]:
        return [
            dict(self.cohort_groups[cid])
            for cid in cohort_ids
            if cid in self.cohort_groups
        ]

    def stats(self) -> dict[str, int]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "relations": self.graph.number_of_edges(),
        }

    def get_all_nodes(self) -> list[dict[str, Any]]:
        return [dict(data) for _, data in self.graph.nodes(data=True)]

    def get_nodes_by_ids(self, node_ids: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for nid in node_ids:
            if nid in self.graph:
                results.append(dict(self.graph.nodes[nid]))
        return results

    def get_1hop_neighborhood(
        self, seed_ids: list[str]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Truy xuất các node lân cận 1 bước (cả chiều ra và vào) và danh sách quan hệ."""
        neighbor_nodes: dict[str, dict[str, Any]] = {}
        relations_found: list[dict[str, str]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        for sid in seed_ids:
            if sid not in self.graph:
                continue
            for _, target_id, edge_data in self.graph.out_edges(sid, data=True):
                neighbor_nodes[target_id] = dict(self.graph.nodes[target_id])
                key = (sid, edge_data["type"], target_id)
                if key not in seen_edges:
                    seen_edges.add(key)
                    relations_found.append(
                        {
                            "start_id": sid,
                            "start_name": self.graph.nodes[sid]["name"],
                            "type": edge_data["type"],
                            "end_id": target_id,
                            "end_name": self.graph.nodes[target_id]["name"],
                            "description": edge_data.get("description", ""),
                        }
                    )
            for source_id, _, edge_data in self.graph.in_edges(sid, data=True):
                neighbor_nodes[source_id] = dict(self.graph.nodes[source_id])
                key = (source_id, edge_data["type"], sid)
                if key not in seen_edges:
                    seen_edges.add(key)
                    relations_found.append(
                        {
                            "start_id": source_id,
                            "start_name": self.graph.nodes[source_id]["name"],
                            "type": edge_data["type"],
                            "end_id": sid,
                            "end_name": self.graph.nodes[sid]["name"],
                            "description": edge_data.get("description", ""),
                        }
                    )

        return list(neighbor_nodes.values()), relations_found

    def get_reasoning_paths(
        self, seed_ids: list[str], max_paths: int = 10
    ) -> list[dict[str, Any]]:
        """Trích xuất chuỗi đường đi suy luận trên đồ thị (1 bước và 2 bước)."""
        paths: list[dict[str, Any]] = []
        seen_strings: set[str] = set()

        for sid in seed_ids:
            if sid not in self.graph:
                continue
            s_node = self.graph.nodes[sid]
            for _, mid, e1 in self.graph.out_edges(sid, data=True):
                m_node = self.graph.nodes[mid]
                p1 = f"{s_node['name']} -[{e1['type']}]-> {m_node['name']}"
                if p1 not in seen_strings:
                    seen_strings.add(p1)
                    paths.append(
                        {
                            "hops": 1,
                            "path_str": p1,
                            "node_ids": [sid, mid],
                            "source_ids": sorted(
                                {s_node["source_id"], m_node["source_id"]}
                            ),
                        }
                    )

                for _, eid, e2 in self.graph.out_edges(mid, data=True):
                    if eid == sid:
                        continue
                    e_node = self.graph.nodes[eid]
                    p2 = (
                        f"{s_node['name']} -[{e1['type']}]-> "
                        f"{m_node['name']} -[{e2['type']}]-> {e_node['name']}"
                    )
                    if p2 not in seen_strings:
                        seen_strings.add(p2)
                        paths.append(
                            {
                                "hops": 2,
                                "path_str": p2,
                                "node_ids": [sid, mid, eid],
                                "source_ids": sorted(
                                    {
                                        s_node["source_id"],
                                        m_node["source_id"],
                                        e_node["source_id"],
                                    }
                                ),
                            }
                        )

        paths.sort(key=lambda item: (-item["hops"], item["path_str"]))
        return paths[:max_paths]


class KnowledgeGraphClient:
    """Giao diện truy vấn KG thống nhất: ưu tiên Neo4j (tái sử dụng driver + circuit breaker)."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        connection_timeout: float = 1.5,
        fallback_cooldown_seconds: float = 30.0,
    ) -> None:
        env_uri = os.getenv("NEO4J_URI")
        if uri is not None:
            self.uri = uri
        elif env_uri is not None:
            self.uri = env_uri
        elif os.getenv("RENDER") or os.getenv("SPACE_ID"):
            # Trên môi trường Cloud chưa cấu hình NEO4J_URI -> dùng thẳng local_fallback
            self.uri = ""
        else:
            self.uri = config.NEO4J_URI

        self.user = (
            user
            if user is not None
            else (os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or config.NEO4J_USER)
        )
        self.password = (
            password if password is not None else os.getenv("NEO4J_PASSWORD", config.NEO4J_PASSWORD)
        )
        self.database = (
            database if database is not None else os.getenv("NEO4J_DATABASE", config.NEO4J_DATABASE)
        )
        self.connection_timeout = connection_timeout
        self.fallback_cooldown_seconds = fallback_cooldown_seconds
        self._local_store: LocalGraphStore | None = None
        self._driver: Any = None
        self._cached_all_nodes: list[dict[str, Any]] | None = None
        self._cached_cohorts: dict[str, dict[str, Any]] | None = None
        self._neo4j_unavailable_until: float = 0.0
        self._last_fallback_reason: str | None = None

    @property
    def local_store(self) -> LocalGraphStore:
        if self._local_store is None:
            self._local_store = LocalGraphStore()
        return self._local_store

    def _get_driver(self) -> Any:
        if self._driver is None:
            timeout = 5.0 if "databases.neo4j.io" in str(self.uri) or str(self.uri).startswith("neo4j+s://") else self.connection_timeout
            driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                connection_timeout=timeout,
            )
            driver.verify_connectivity()
            self._driver = driver
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None

    def query_subgraph(
        self, seed_ids: list[str], force_fallback: bool = False
    ) -> dict[str, Any]:
        """Lấy seed nodes, lân cận 1 bước, đường đi suy luận 1-2 bước từ Neo4j hoặc Local."""
        clean_seeds = list(dict.fromkeys(seed_ids))
        if force_fallback:
            seed_nodes = self.local_store.get_nodes_by_ids(clean_seeds)
            neighbor_nodes, relations = self.local_store.get_1hop_neighborhood(clean_seeds)
            graph_paths = self.local_store.get_reasoning_paths(clean_seeds, max_paths=10)
            return {
                "storage_mode": "local_fallback",
                "fallback_reason": "Simulated Neo4j outage (demo mode)",
                "seed_nodes": seed_nodes,
                "neighbor_nodes": neighbor_nodes,
                "relations": relations,
                "graph_paths": graph_paths,
                "all_nodes": self.local_store.get_all_nodes(),
            }

        now = time.monotonic()
        uri_disabled = not str(self.uri or "").strip() or str(self.uri).strip().lower() in {
            "none",
            "disabled",
            "local",
        }
        if uri_disabled or now < self._neo4j_unavailable_until:
            seed_nodes = self.local_store.get_nodes_by_ids(clean_seeds)
            neighbor_nodes, relations = self.local_store.get_1hop_neighborhood(clean_seeds)
            graph_paths = self.local_store.get_reasoning_paths(clean_seeds, max_paths=10)
            return {
                "storage_mode": "local_fallback",
                "fallback_reason": (
                    "NEO4J_URI not configured on Cloud"
                    if uri_disabled
                    else (self._last_fallback_reason or "Neo4j fallback cooldown active")
                ),
                "seed_nodes": seed_nodes,
                "neighbor_nodes": neighbor_nodes,
                "relations": relations,
                "graph_paths": graph_paths,
                "all_nodes": self.local_store.get_all_nodes(),
            }

        try:
            driver = self._get_driver()
            session_kwargs = {"database": self.database} if self.database else {}
            with driver.session(**session_kwargs) as session:
                if self._cached_all_nodes is None:
                    cached_nodes = [
                        dict(rec["node"])
                        for rec in session.run(
                            "MATCH (n:KBEntity) "
                            "RETURN n {.id, .label, .name, .description, .source_id, .citation} AS node"
                        )
                    ]
                    if not cached_nodes:
                        raise RuntimeError("Neo4j chưa có dữ liệu KBEntity.")
                    self._cached_all_nodes = cached_nodes
                all_nodes = self._cached_all_nodes

                # 1. Lọc seed_nodes trực tiếp từ RAM thay vì gửi thêm truy vấn Cypher
                node_by_id = {n["id"]: n for n in all_nodes}
                seed_nodes = [
                    node_by_id[sid] for sid in clean_seeds if sid in node_by_id
                ]

                # 2. Chỉ gửi tối đa 2 truy vấn Cypher trên mỗi request (1-hop rel_records + 2-hop paths)
                if clean_seeds:
                    rel_records = list(
                        session.run(
                            "MATCH (s:KBEntity)-[r]->(m:KBEntity) "
                            "WHERE s.id IN $ids OR m.id IN $ids "
                            "RETURN s {.id, .label, .name, .description, .source_id, .citation} AS start_node, "
                            "type(r) AS rel_type, r.description AS rel_desc, "
                            "m {.id, .label, .name, .description, .source_id, .citation} AS end_node",
                            ids=clean_seeds,
                        )
                    )
                    path_records_2hop = list(
                        session.run(
                            "MATCH (a:KBEntity)-[r1]->(b:KBEntity)-[r2]->(c:KBEntity) "
                            "WHERE a.id IN $ids AND a.id <> c.id "
                            "RETURN a.id AS aid, a.name AS aname, a.source_id AS asrc, "
                            "type(r1) AS r1type, "
                            "b.id AS bid, b.name AS bname, b.source_id AS bsrc, "
                            "type(r2) AS r2type, "
                            "c.id AS cid, c.name AS cname, c.source_id AS csrc "
                            "LIMIT 15",
                            ids=clean_seeds,
                        )
                    )
                else:
                    rel_records = []
                    path_records_2hop = []

                neighbor_map: dict[str, dict[str, Any]] = {}
                relations: list[dict[str, str]] = []
                graph_paths: list[dict[str, Any]] = []
                seen_paths: set[str] = set()
                seed_set = set(clean_seeds)

                # 3. Xây dựng 2-hop paths và 1-hop paths từ rel_records trực tiếp bằng Python
                for rec in path_records_2hop:
                    p_str = (
                        f"{rec['aname']} -[{rec['r1type']}]-> "
                        f"{rec['bname']} -[{rec['r2type']}]-> {rec['cname']}"
                    )
                    if p_str not in seen_paths:
                        seen_paths.add(p_str)
                        graph_paths.append(
                            {
                                "hops": 2,
                                "path_str": p_str,
                                "node_ids": [rec["aid"], rec["bid"], rec["cid"]],
                                "source_ids": sorted({rec["asrc"], rec["bsrc"], rec["csrc"]}),
                            }
                        )

                for rec in rel_records:
                    s_node = dict(rec["start_node"])
                    e_node = dict(rec["end_node"])
                    if s_node["id"] not in seed_set:
                        neighbor_map[s_node["id"]] = s_node
                    if e_node["id"] not in seed_set:
                        neighbor_map[e_node["id"]] = e_node
                    relations.append(
                        {
                            "start_id": s_node["id"],
                            "start_name": s_node["name"],
                            "type": rec["rel_type"],
                            "end_id": e_node["id"],
                            "end_name": e_node["name"],
                            "description": rec["rel_desc"] or "",
                        }
                    )
                    if s_node["id"] in seed_set:
                        p_str = f"{s_node['name']} -[{rec['rel_type']}]-> {e_node['name']}"
                        if p_str not in seen_paths:
                            seen_paths.add(p_str)
                            graph_paths.append(
                                {
                                    "hops": 1,
                                    "path_str": p_str,
                                    "node_ids": [s_node["id"], e_node["id"]],
                                    "source_ids": sorted({s_node["source_id"], e_node["source_id"]}),
                                }
                            )

                return {
                    "storage_mode": "neo4j",
                    "seed_nodes": seed_nodes,
                    "neighbor_nodes": list(neighbor_map.values()),
                    "relations": relations,
                    "graph_paths": graph_paths[:10],
                    "all_nodes": all_nodes,
                }
        except Exception as exc:
            self.close()
            self._neo4j_unavailable_until = time.monotonic() + self.fallback_cooldown_seconds
            self._last_fallback_reason = str(exc)
            seed_nodes = self.local_store.get_nodes_by_ids(clean_seeds)
            neighbor_nodes, relations = self.local_store.get_1hop_neighborhood(clean_seeds)
            graph_paths = self.local_store.get_reasoning_paths(clean_seeds, max_paths=10)
            return {
                "storage_mode": "local_fallback",
                "fallback_reason": str(exc),
                "seed_nodes": seed_nodes,
                "neighbor_nodes": neighbor_nodes,
                "relations": relations,
                "graph_paths": graph_paths,
                "all_nodes": self.local_store.get_all_nodes(),
            }

    def query_cohort_insights(
        self, patient_data: dict[str, Any], force_fallback: bool = False
    ) -> list[dict[str, Any]]:
        """Truy xuất lớp bằng chứng dịch tễ :CohortGroup khớp với hồ sơ bệnh nhân."""
        cohort_ids = match_patient_cohort_ids(patient_data)
        if not cohort_ids:
            return []

        uri_disabled = not str(self.uri or "").strip() or str(self.uri).strip().lower() in {
            "none",
            "disabled",
            "local",
        }
        if force_fallback or uri_disabled or time.monotonic() < self._neo4j_unavailable_until:
            return self.local_store.get_cohorts_by_ids(cohort_ids)

        try:
            if self._cached_cohorts is None:
                driver = self._get_driver()
                session_kwargs = {"database": self.database} if self.database else {}
                with driver.session(**session_kwargs) as session:
                    recs = list(
                        session.run(
                            "MATCH (c:CohortGroup) "
                            "OPTIONAL MATCH (c)-[:SUPPORTS_EVIDENCE]->(e:KBEntity) "
                            "RETURN c {.id, .name, .category, .rule_desc, .dataset_total, "
                            ".sample_count, .positive_count, .prevalence_pct, .summary_vi, .source_id} AS cohort, "
                            "collect(e.id) AS target_kb_ids"
                        )
                    )
                if recs:
                    cached: dict[str, dict[str, Any]] = {}
                    for r in recs:
                        c_obj = dict(r["cohort"])
                        c_obj["target_kb_ids"] = [tid for tid in r["target_kb_ids"] if tid]
                        cached[c_obj["id"]] = c_obj
                    self._cached_cohorts = cached

            if self._cached_cohorts:
                matched = [
                    dict(self._cached_cohorts[cid])
                    for cid in cohort_ids
                    if cid in self._cached_cohorts
                ]
                if matched:
                    return matched
        except Exception:
            pass

        return self.local_store.get_cohorts_by_ids(cohort_ids)

    def write_audit_log(
        self, audit_summary: dict[str, Any], force_fallback: bool = False
    ) -> bool:
        """Ghi nút tóm tắt (:AuditLog) bền vững lên Neo4j AuraDB (an toàn try/except)."""
        uri_disabled = not str(self.uri or "").strip() or str(self.uri).strip().lower() in {
            "none",
            "disabled",
            "local",
        }
        if force_fallback or uri_disabled or time.monotonic() < self._neo4j_unavailable_until:
            return False
        try:
            driver = self._get_driver()
            session_kwargs = {"database": self.database} if self.database else {}
            with driver.session(**session_kwargs) as session:
                session.run(
                    "MERGE (a:AuditLog {request_id: $request_id}) "
                    "SET a.timestamp_utc = $timestamp_utc, "
                    "a.status = $status, "
                    "a.risk_tier = $risk_tier, "
                    "a.rule_risk_tier = $rule_risk_tier, "
                    "a.calibrated_probability = $calibrated_probability, "
                    "a.needs_human_review = $needs_human_review, "
                    "a.storage_mode = $storage_mode, "
                    "a.total_duration_ms = $total_duration_ms",
                    request_id=str(audit_summary.get("request_id", "")),
                    timestamp_utc=str(audit_summary.get("timestamp_utc", "")),
                    status=str(audit_summary.get("status", "ok")),
                    risk_tier=str(audit_summary.get("risk_tier", "N/A")),
                    rule_risk_tier=str(audit_summary.get("rule_risk_tier", "N/A")),
                    calibrated_probability=float(audit_summary.get("calibrated_probability", 0.0)),
                    needs_human_review=bool(audit_summary.get("needs_human_review", False)),
                    storage_mode=str(audit_summary.get("storage_mode", "neo4j")),
                    total_duration_ms=float(audit_summary.get("total_duration_ms", 0.0)),
                )
            return True
        except Exception:
            return False

    def read_audit_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Đọc các bản ghi :AuditLog mới nhất từ Neo4j AuraDB khi tệp cục bộ rỗng."""
        uri_disabled = not str(self.uri or "").strip() or str(self.uri).strip().lower() in {
            "none",
            "disabled",
            "local",
        }
        if uri_disabled or time.monotonic() < self._neo4j_unavailable_until:
            return []
        try:
            driver = self._get_driver()
            session_kwargs = {"database": self.database} if self.database else {}
            with driver.session(**session_kwargs) as session:
                rows = list(
                    session.run(
                        "MATCH (a:AuditLog) "
                        "RETURN a {.request_id, .timestamp_utc, .status, .risk_tier, "
                        ".rule_risk_tier, .calibrated_probability, .needs_human_review, "
                        ".storage_mode, .total_duration_ms} AS rec "
                        "ORDER BY a.timestamp_utc DESC LIMIT $limit",
                        limit=int(limit),
                    )
                )
            results: list[dict[str, Any]] = []
            for row in rows:
                r = dict(row["rec"])
                prob = float(r.get("calibrated_probability") or 0.0)
                results.append(
                    {
                        "session_id": r.get("request_id", ""),
                        "timestamp_utc": r.get("timestamp_utc", ""),
                        "status": r.get("status", "ok"),
                        "dl_prediction": {
                            "probability": prob,
                            "probability_percent": round(prob * 100.0, 2),
                            "risk_tier": r.get("risk_tier", "N/A"),
                        },
                        "rule_analysis": {
                            "rule_risk_tier": r.get("rule_risk_tier", "N/A"),
                            "needs_human_review": bool(r.get("needs_human_review", False)),
                        },
                        "kg_evidence": {
                            "storage_mode": r.get("storage_mode", "neo4j"),
                        },
                        "total_duration_ms": float(r.get("total_duration_ms") or 0.0),
                    }
                )
            return results
        except Exception:
            return []

    def check_health(self) -> dict[str, Any]:
        """Kiểm tra nhanh trạng thái kết nối Neo4j và số lượng thực thể :KBEntity cho /health."""
        uri_disabled = not str(self.uri or "").strip() or str(self.uri).strip().lower() in {
            "none",
            "disabled",
            "local",
        }
        if uri_disabled or time.monotonic() < self._neo4j_unavailable_until:
            return {
                "neo4j_status": "fallback",
                "kb_entities_count": self.local_store.stats()["nodes"],
            }
        try:
            driver = self._get_driver()
            session_kwargs = {"database": self.database} if self.database else {}
            with driver.session(**session_kwargs) as session:
                rec = session.run("MATCH (n:KBEntity) RETURN count(n) AS c").single()
            return {
                "neo4j_status": "connected",
                "kb_entities_count": int(rec["c"]) if rec else len(NODES),
            }
        except Exception:
            self.close()
            self._neo4j_unavailable_until = time.monotonic() + self.fallback_cooldown_seconds
            return {
                "neo4j_status": "fallback",
                "kb_entities_count": self.local_store.stats()["nodes"],
            }


def load_kb_to_neo4j(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    clear_existing: bool = True,
) -> dict[str, Any]:
    """Nạp 49 nút :KBEntity, 55 quan hệ chuẩn và lớp dịch tễ :CohortGroup lên Neo4j."""
    validate_kb_integrity()
    cohort_rows = build_cohort_stats()
    target_uri = uri or os.getenv("NEO4J_URI") or config.NEO4J_URI
    target_user = user or os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or config.NEO4J_USER
    target_password = password or os.getenv("NEO4J_PASSWORD") or config.NEO4J_PASSWORD
    target_database = database or os.getenv("NEO4J_DATABASE") or config.NEO4J_DATABASE

    driver = GraphDatabase.driver(
        target_uri,
        auth=(target_user, target_password),
        connection_timeout=10.0,
    )
    try:
        driver.verify_connectivity()
        session_kwargs = {"database": target_database} if target_database else {}
        with driver.session(**session_kwargs) as session:
            session.run(
                "CREATE CONSTRAINT kb_entity_id IF NOT EXISTS "
                "FOR (n:KBEntity) REQUIRE n.id IS UNIQUE"
            )
            session.run(
                "CREATE CONSTRAINT cohort_group_id IF NOT EXISTS "
                "FOR (c:CohortGroup) REQUIRE c.id IS UNIQUE"
            )
            session.run(
                "CREATE CONSTRAINT audit_log_request_id IF NOT EXISTS "
                "FOR (a:AuditLog) REQUIRE a.request_id IS UNIQUE"
            )
            if clear_existing:
                session.run("MATCH (n:KBEntity) DETACH DELETE n")
                session.run("MATCH (c:CohortGroup) DETACH DELETE c")

            for node in NODES:
                label = node["label"]
                if label not in VALID_NODE_LABELS:
                    raise ValueError(f"Nhãn node không hợp lệ: {label}")
                cypher = (
                    f"MERGE (n:KBEntity:{label} {{id: $id}}) "
                    "SET n.name = $name, "
                    "n.label = $label, "
                    "n.description = $description, "
                    "n.source_id = $source_id, "
                    "n.citation = $citation"
                )
                session.run(cypher, **node)

            for rel in RELATIONS:
                rel_type = rel["type"]
                if rel_type not in VALID_RELATION_TYPES:
                    raise ValueError(f"Loại quan hệ không hợp lệ: {rel_type}")
                cypher = (
                    "MATCH (a:KBEntity {id: $start}), (b:KBEntity {id: $end}) "
                    f"MERGE (a)-[r:{rel_type}]->(b) "
                    "SET r.description = $description"
                )
                session.run(cypher, **rel)

            for cohort in cohort_rows:
                session.run(
                    "MERGE (c:CohortGroup {id: $id}) "
                    "SET c.name = $name, "
                    "c.category = $category, "
                    "c.rule_desc = $rule_desc, "
                    "c.dataset_total = $dataset_total, "
                    "c.sample_count = $sample_count, "
                    "c.positive_count = $positive_count, "
                    "c.prevalence_pct = $prevalence_pct, "
                    "c.summary_vi = $summary_vi, "
                    "c.source_id = $source_id",
                    **cohort,
                )
                for target_id in cohort["target_kb_ids"]:
                    session.run(
                        "MATCH (c:CohortGroup {id: $cid}), (e:KBEntity {id: $eid}) "
                        "MERGE (c)-[r:SUPPORTS_EVIDENCE]->(e) "
                        "SET r.prevalence_pct = $prevalence_pct, r.sample_count = $sample_count",
                        cid=cohort["id"],
                        eid=target_id,
                        prevalence_pct=cohort["prevalence_pct"],
                        sample_count=cohort["sample_count"],
                    )

            kb_node_count = session.run(
                "MATCH (n:KBEntity) RETURN count(n) AS c"
            ).single()["c"]
            cohort_node_count = session.run(
                "MATCH (c:CohortGroup) RETURN count(c) AS c"
            ).single()["c"]
            kb_rel_count = session.run(
                "MATCH (:KBEntity)-[r]->(:KBEntity) RETURN count(r) AS c"
            ).single()["c"]
            cohort_rel_count = session.run(
                "MATCH (:CohortGroup)-[r:SUPPORTS_EVIDENCE]->(:KBEntity) RETURN count(r) AS c"
            ).single()["c"]

        return {
            "status": "loaded_neo4j",
            "uri": target_uri,
            "database": target_database,
            "nodes_loaded": int(kb_node_count),
            "cohort_nodes_loaded": int(cohort_node_count),
            "relations_loaded": int(kb_rel_count),
            "cohort_relations_loaded": int(cohort_rel_count),
            "total_relations_loaded": int(kb_rel_count + cohort_rel_count),
            "sources": list(SOURCES.keys()),
        }
    finally:
        driver.close()


def main() -> None:
    try:
        result = load_kb_to_neo4j()
        print("=== NẠP KNOWLEDGE GRAPH 2 LỚP LÊN NEO4J THÀNH CÔNG ===")
        print(f"URI                     : {result['uri']}")
        print(f"Database                : {result['database']}")
        print(f"Nút :KBEntity (Tri thức): {result['nodes_loaded']}")
        print(f"Nút :CohortGroup (Pima) : {result['cohort_nodes_loaded']}")
        print(
            f"Quan hệ                 : {result['total_relations_loaded']} "
            f"({result['relations_loaded']} tri thức chuẩn + "
            f"{result['cohort_relations_loaded']} SUPPORTS_EVIDENCE)"
        )
        print(f"Sources                 : {result['sources']}")
    except Exception as exc:
        local = LocalGraphStore()
        stats = local.stats()
        print(f"Cảnh báo: Không thể kết nối Neo4j ({exc}).")
        print(
            f"Đã kiểm tra bộ nhớ dự phòng LocalGraphStore (NetworkX): "
            f"{stats['nodes']} :KBEntity, {len(local.cohort_groups)} :CohortGroup, "
            f"{stats['relations']} quan hệ sẵn sàng."
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
