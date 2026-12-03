"""Xuất toàn bộ 49 thực thể và 55 quan hệ Knowledge Graph ra file kb/DB_diabet.cypher."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from kb.kb_data import NODES, RELATIONS, VALID_NODE_LABELS, VALID_RELATION_TYPES, validate_kb_integrity


def _escape_cypher(text: str) -> str:
    """Escape chuỗi an toàn cho câu lệnh Cypher dùng dấu nháy đơn."""
    return text.replace("\\", "\\\\").replace("'", "\\'")


def generate_cypher_script() -> str:
    """Tạo nội dung Cypher idempotent cho toàn bộ Knowledge Graph."""
    validate_kb_integrity()
    lines: list[str] = [
        "// =============================================================================",
        "// Knowledge Graph Y khoa Bệnh Đái Tháo Đường (Project v2)",
        f"// Tổng cộng: {len(NODES)} nodes | {len(RELATIONS)} relations",
        "// Nguồn trích dẫn: [S1] Bộ Y tế VN, [S2] ADA Standards of Care, [S3] WHO",
        "// =============================================================================",
        "",
        "CREATE CONSTRAINT kb_entity_id IF NOT EXISTS",
        "FOR (n:KBEntity) REQUIRE n.id IS UNIQUE;",
        "",
        "// --- 1. TẠO 49 THỰC THỂ (NODES) ---",
    ]

    for node in NODES:
        label = node["label"]
        if label not in VALID_NODE_LABELS:
            raise ValueError(f"Nhãn node không hợp lệ: {label}")
        nid = _escape_cypher(node["id"])
        name = _escape_cypher(node["name"])
        desc = _escape_cypher(node["description"])
        src = _escape_cypher(node["source_id"])
        cit = _escape_cypher(node["citation"])
        lines.append(
            f"MERGE (n:KBEntity:{label} {{id: '{nid}'}}) "
            f"SET n.name = '{name}', "
            f"n.label = '{label}', "
            f"n.description = '{desc}', "
            f"n.source_id = '{src}', "
            f"n.citation = '{cit}';"
        )

    lines.extend(["", "// --- 2. TẠO 55 QUAN HỆ CÓ HƯỚNG (RELATIONS) ---"])
    for rel in RELATIONS:
        rel_type = rel["type"]
        if rel_type not in VALID_RELATION_TYPES:
            raise ValueError(f"Loại quan hệ không hợp lệ: {rel_type}")
        start_id = _escape_cypher(rel["start"])
        end_id = _escape_cypher(rel["end"])
        desc = _escape_cypher(rel["description"])
        lines.append(
            f"MATCH (a:KBEntity {{id: '{start_id}'}}), (b:KBEntity {{id: '{end_id}'}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) "
            f"SET r.description = '{desc}';"
        )

    lines.append("")
    return "\n".join(lines)


def build_cypher_file(output_path: str | Path | None = None) -> Path:
    """Ghi nội dung Cypher ra file kb/DB_diabet.cypher."""
    target_path = Path(output_path) if output_path else (config.KB_DIR / "DB_diabet.cypher")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    cypher_text = generate_cypher_script()
    target_path.write_text(cypher_text, encoding="utf-8")
    return target_path


def main() -> None:
    path = build_cypher_file()
    print(f"Đã xuất file Cypher thành công: {path}")
    print(f"Tổng số thực thể (nodes): {len(NODES)}")
    print(f"Tổng số quan hệ (relations): {len(RELATIONS)}")


if __name__ == "__main__":
    main()
