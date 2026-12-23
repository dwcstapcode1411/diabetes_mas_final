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
from kb.kb_data import (
    NODES,
    RELATIONS,
    SOURCES,
    VALID_NODE_LABELS,
    VALID_RELATION_TYPES,
    validate_kb_integrity,
)


class LocalGraphStore:
    """Bộ nhớ đồ thị cục bộ dùng networkx.DiGraph dự phòng khi Neo4j ngắt kết nối."""

    def __init__(self) -> None:
        validate_kb_integrity()
        self.graph: nx.DiGraph = nx.DiGraph()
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


def load_kb_to_neo4j(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    clear_existing: bool = True,
) -> dict[str, Any]:
    """Nạp toàn bộ 49 nodes và 55 relations lên Neo4j Desktop hoặc AuraDB Cloud."""
    validate_kb_integrity()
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
            if clear_existing:
                session.run("MATCH (n:KBEntity) DETACH DELETE n")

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

            node_count = session.run(
                "MATCH (n:KBEntity) RETURN count(n) AS c"
            ).single()["c"]
            rel_count = session.run(
                "MATCH (:KBEntity)-[r]->(:KBEntity) RETURN count(r) AS c"
            ).single()["c"]

        return {
            "status": "loaded_neo4j",
            "uri": target_uri,
            "database": target_database,
            "nodes_loaded": int(node_count),
            "relations_loaded": int(rel_count),
            "sources": list(SOURCES.keys()),
        }
    finally:
        driver.close()


def main() -> None:
    try:
        result = load_kb_to_neo4j()
        print("=== NẠP KNOWLEDGE GRAPH LÊN NEO4J THÀNH CÔNG ===")
        print(f"URI      : {result['uri']}")
        print(f"Database : {result['database']}")
        print(f"Nodes    : {result['nodes_loaded']}")
        print(f"Relations: {result['relations_loaded']}")
        print(f"Sources  : {result['sources']}")
    except Exception as exc:
        local = LocalGraphStore()
        stats = local.stats()
        print(f"Cảnh báo: Không thể kết nối Neo4j ({exc}).")
        print(
            f"Đã kiểm tra bộ nhớ dự phòng LocalGraphStore (NetworkX): "
            f"{stats['nodes']} nodes, {stats['relations']} relations sẵn sàng."
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
