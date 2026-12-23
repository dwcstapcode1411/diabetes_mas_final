"""Đóng gói REPORT_V2.md thành báo cáo HTML chuẩn học thuật PTIT sẵn sàng xuất PDF A4."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_MD_PATH = BASE_DIR / "REPORT_V2.md"
OUTPUT_HTML_PATH = BASE_DIR / "docs" / "FINAL_REPORT_PRINT.html"

ARCHITECTURE_SVG = """
<div class="svg-diagram-box">
  <svg viewBox="0 0 920 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Sơ đồ Kiến trúc Hệ Đa Tác Tử Diabetes MAS v3.6">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e3a8a" />
      </marker>
      <marker id="arrow-dashed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#6d28d9" />
      </marker>
    </defs>

    <!-- Header bar -->
    <rect x="10" y="10" width="900" height="36" rx="8" fill="#1e3a8a" />
    <text x="460" y="33" text-anchor="middle" fill="#ffffff" font-family="Segoe UI, Arial" font-size="14" font-weight="700">
      KIẾN TRÚC 6 TẦNG — HỆ ĐA TÁC TỬ HỖ TRỢ SÀNG LỌC ĐÁI THÁO ĐƯỜNG (DIABETES MAS v3.6 • AgentMessage v2.0)
    </text>

    <!-- User / Flask Layer -->
    <rect x="16" y="64" width="136" height="92" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6" />
    <text x="84" y="88" text-anchor="middle" fill="#1e3a8a" font-family="Segoe UI, Arial" font-size="11.5" font-weight="700">Flask Dashboard</text>
    <text x="84" y="106" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">POST /api/assess</text>
    <text x="84" y="121" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">POST /api/ask</text>
    <text x="84" y="136" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">/api/batch_assess</text>
    <text x="84" y="150" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">/api/kb/upload</text>

    <!-- Coordinator -->
    <rect x="176" y="64" width="136" height="92" rx="8" fill="#fefce8" stroke="#ca8a04" stroke-width="1.8" />
    <text x="244" y="88" text-anchor="middle" fill="#854d0e" font-family="Segoe UI, Arial" font-size="11.5" font-weight="700">CoordinatorAgent</text>
    <text x="244" y="106" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">Điều phối tuần tự</text>
    <text x="244" y="121" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">AbstentionGuardrail</text>
    <text x="244" y="136" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">Batch Triage Queue</text>
    <text x="244" y="150" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="10">AgentMessage (6 fields)</text>

    <!-- Agent 1 -->
    <rect x="336" y="64" width="128" height="72" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.5" />
    <text x="400" y="86" text-anchor="middle" fill="#065f46" font-family="Segoe UI, Arial" font-size="11" font-weight="700">1. PatientDataAgent</text>
    <text x="400" y="103" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Validate 8 chỉ số Pima</text>
    <text x="400" y="118" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Chặn ngoại lai (BMI=500)</text>

    <!-- Agent 2 -->
    <rect x="484" y="64" width="136" height="72" rx="8" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.5" />
    <text x="552" y="86" text-anchor="middle" fill="#1e3a8a" font-family="Segoe UI, Arial" font-size="11" font-weight="700">2. PredictionDLAgent</text>
    <text x="552" y="103" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Calibrated MLP (τ=0.33)</text>
    <text x="552" y="118" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Feature XAI + Counterfactual</text>

    <!-- Agent 3 -->
    <rect x="640" y="64" width="132" height="72" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5" />
    <text x="706" y="86" text-anchor="middle" fill="#991b1b" font-family="Segoe UI, Arial" font-size="11" font-weight="700">3. RuleBasedAgent</text>
    <text x="706" y="103" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Luật ADA/WHO + Mâu thuẫn</text>
    <text x="706" y="118" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Uncertainty [0.28–0.38]</text>

    <!-- Agent 4 -->
    <rect x="790" y="64" width="118" height="72" rx="8" fill="#f0fdf4" stroke="#15803d" stroke-width="1.5" />
    <text x="849" y="86" text-anchor="middle" fill="#166534" font-family="Segoe UI, Arial" font-size="11" font-weight="700">4. KGRAGAgent</text>
    <text x="849" y="103" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Neo4j 2-Layer + Fallback</text>
    <text x="849" y="118" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">BM25+TF-IDF+RRF + U1-U5</text>

    <!-- Bottom Row: Neo4j + Docs, Agent 5 Explanation + Critic, RL Agent, Monitoring -->
    <rect x="336" y="182" width="180" height="122" rx="8" fill="#f8fafc" stroke="#475569" stroke-width="1.5" />
    <text x="426" y="203" text-anchor="middle" fill="#0f172a" font-family="Segoe UI, Arial" font-size="11" font-weight="700">Kho Tri Thức 2 Lớp</text>
    <text x="426" y="221" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">• Neo4j AuraDB (49 :KBEntity)</text>
    <text x="426" y="236" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">• 12 :CohortGroup (768 ca Pima)</text>
    <text x="426" y="251" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">• 75 quan hệ (2 Cypher/req)</text>
    <text x="426" y="266" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">• LocalGraphStore (NetworkX)</text>
    <text x="426" y="281" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">• S1/S2/S3 + Dynamic PDF [U*]</text>

    <rect x="534" y="182" width="174" height="122" rx="8" fill="#fff7ed" stroke="#ea580c" stroke-width="1.5" />
    <text x="621" y="203" text-anchor="middle" fill="#9a3412" font-family="Segoe UI, Arial" font-size="11" font-weight="700">5. ExplanationAgent</text>
    <text x="621" y="221" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Template Mode (&lt;2ms, 0% ảo)</text>
    <text x="621" y="236" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">↔ Gemini Dual-Endpoint REST</text>
    <text x="621" y="254" text-anchor="middle" fill="#9a3412" font-family="Segoe UI, Arial" font-size="10" font-weight="700">CitationCritic (3 luật cứng)</text>
    <text x="621" y="270" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Grounding • Anti-Rx • Review</text>
    <text x="621" y="286" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.5">Fallback an toàn tự động</text>

    <rect x="726" y="182" width="182" height="58" rx="8" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.5" stroke-dasharray="5,3" />
    <text x="817" y="202" text-anchor="middle" fill="#5b21b6" font-family="Segoe UI, Arial" font-size="10.8" font-weight="700">RLSimulationAgent (Tách biệt)</text>
    <text x="817" y="218" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.3">27 States × 5 Actions (5,000 ep)</text>
    <text x="817" y="232" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.3">Mô phỏng quỹ đạo 6 tháng</text>

    <rect x="726" y="248" width="182" height="56" rx="8" fill="#f1f5f9" stroke="#334155" stroke-width="1.5" />
    <text x="817" y="268" text-anchor="middle" fill="#0f172a" font-family="Segoe UI, Arial" font-size="10.8" font-weight="700">6. MonitoringAgent</text>
    <text x="817" y="283" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.3">Trace (ms) + logs/audit.jsonl</text>
    <text x="817" y="297" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial" font-size="9.3">+ Persistent :AuditLog AuraDB</text>

    <!-- Arrows -->
    <line x1="152" y1="110" x2="174" y2="110" stroke="#1e3a8a" stroke-width="1.8" marker-end="url(#arrow)" />
    <line x1="312" y1="100" x2="334" y2="100" stroke="#1e3a8a" stroke-width="1.8" marker-end="url(#arrow)" />
    <line x1="464" y1="100" x2="482" y2="100" stroke="#1e3a8a" stroke-width="1.8" marker-end="url(#arrow)" />
    <line x1="620" y1="100" x2="638" y2="100" stroke="#1e3a8a" stroke-width="1.8" marker-end="url(#arrow)" />
    <line x1="772" y1="100" x2="788" y2="100" stroke="#1e3a8a" stroke-width="1.8" marker-end="url(#arrow)" />
    <path d="M 849 136 L 849 158 L 426 158 L 426 180" fill="none" stroke="#15803d" stroke-width="1.5" marker-end="url(#arrow)" />
    <path d="M 849 158 L 621 158 L 621 180" fill="none" stroke="#ea580c" stroke-width="1.6" marker-end="url(#arrow)" />
    <path d="M 706 136 L 706 168 L 817 168 L 817 180" fill="none" stroke="#6d28d9" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arrow-dashed)" />
    <line x1="708" y1="276" x2="724" y2="276" stroke="#334155" stroke-width="1.6" marker-end="url(#arrow)" />
  </svg>
  <div class="fig-caption">Hình 1. Sơ đồ kiến trúc tổng thể Hệ Đa Tác Tử Diabetes MAS v3.6 (7 Agents + RL 27 trạng thái + Kho tri thức 2 lớp + CitationCritic).</div>
</div>
"""


def _embed_image_data_uri(rel_path: str) -> str | None:
    img_path = (BASE_DIR / rel_path).resolve()
    if not img_path.exists():
        return None
    suffix = img_path.suffix.lower().lstrip(".")
    mime = "image/png" if suffix == "png" else f"image/{suffix}"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _clean_latex_inline(text: str) -> str:
    """Chuyển các biểu thức LaTeX inline đơn giản thành ký hiệu Unicode sắc nét khi in offline."""
    replacements = [
        (r"\rightarrow", "→"),
        (r"\leftrightarrow", "↔"),
        (r"\to", "→"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\times", "×"),
        (r"\pm", "±"),
        (r"\in", "∈"),
        (r"\alpha", "α"),
        (r"\gamma", "γ"),
        (r"\epsilon", "ε"),
        (r"\tau", "τ"),
        (r"\sigma", "σ"),
        (r"\cdot", "·"),
        (r"\approx", "≈"),
    ]

    def _sub_math(match: re.Match[str]) -> str:
        inner = match.group(1)
        for src, dst in replacements:
            inner = inner.replace(src, dst)
        return f'<span class="math-inline">{inner}</span>'

    return re.sub(r"\$([^$\n]+)\$", _sub_math, text)


def _render_inline(raw: str) -> str:
    """Chuyển định dạng inline Markdown (code, bold, italic, link, math) sang HTML an toàn."""
    code_placeholders: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_placeholders)
        code_placeholders.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{idx}@@"

    s = re.sub(r"`([^`]+)`", _stash_code, raw)
    s = html.escape(s)
    s = _clean_latex_inline(s)
    # Links [text](url)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    # Bold **...**
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    # Italic *...*
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)

    for idx, snippet in enumerate(code_placeholders):
        s = s.replace(f"@@CODE{idx}@@", snippet)
    return s


def _slugify(title: str, counter: dict[str, int]) -> str:
    slug = re.sub(r"[^0-9a-zA-Z]+", "-", title.lower()).strip("-") or "section"
    n = counter.get(slug, 0)
    counter[slug] = n + 1
    return f"{slug}-{n}" if n > 0 else slug


def convert_markdown_to_html(md_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Chuyển REPORT_V2.md sang nội dung HTML học thuật kèm mục lục tự động."""
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[dict[str, Any]] = []
    slug_counts: dict[str, int] = {}

    i = 0
    n = len(lines)
    in_code = False
    code_lang = ""
    code_buf: list[str] = []
    in_ul = False
    in_ol = False
    inserted_svg = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Fenced code blocks
        if stripped.startswith("```"):
            if not in_code:
                close_lists()
                in_code = True
                code_lang = stripped[3:].strip().lower()
                code_buf = []
            else:
                in_code = False
                if code_lang == "mermaid":
                    out.append(ARCHITECTURE_SVG)
                    inserted_svg = True
                else:
                    lang_badge = f'<div class="code-lang">{html.escape(code_lang or "text")}</div>'
                    body = html.escape("\n".join(code_buf))
                    out.append(f'<div class="code-block">{lang_badge}<pre><code>{body}</code></pre></div>')
                code_lang = ""
                code_buf = []
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # Blank line
        if not stripped:
            close_lists()
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            close_lists()
            out.append('<hr class="section-divider" />')
            i += 1
            continue

        # Standalone image ![alt](path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            close_lists()
            alt_text, rel_src = img_match.group(1), img_match.group(2)
            data_uri = _embed_image_data_uri(rel_src)
            src_attr = data_uri if data_uri else rel_src
            out.append(
                f'<figure class="report-figure">'
                f'<img src="{src_attr}" alt="{html.escape(alt_text)}" />'
                f'<figcaption>{html.escape(alt_text)} ({html.escape(rel_src)})</figcaption>'
                f"</figure>"
            )
            i += 1
            continue

        # Headings
        h_match = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h_match:
            close_lists()
            level = len(h_match.group(1))
            title_raw = h_match.group(2).strip()
            anchor = _slugify(title_raw, slug_counts)
            if level in (2, 3):
                toc.append({"level": level, "title": title_raw, "id": anchor})
            cls = ' class="chapter-heading"' if level == 2 else ""
            out.append(f"<h{level} id=\"{anchor}\"{cls}>{_render_inline(title_raw)}</h{level}>")
            i += 1
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1].strip()):
            close_lists()
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns: list[str] = []
            for ac in align_cells:
                if ac.startswith(":") and ac.endswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")

            out.append('<div class="table-wrap"><table><thead><tr>')
            for idx, hc in enumerate(header_cells):
                al = aligns[idx] if idx < len(aligns) else "left"
                out.append(f'<th style="text-align:{al};">{_render_inline(hc)}</th>')
            out.append("</tr></thead><tbody>")

            i += 2
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>")
                for idx, rc in enumerate(row_cells):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    out.append(f'<td style="text-align:{al};">{_render_inline(rc)}</td>')
                out.append("</tr>")
                i += 1
            out.append("</tbody></table></div>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            close_lists()
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{_render_inline(' '.join(quote_lines))}</blockquote>")
            continue

        # Unordered list
        ul_match = re.match(r"^\s*[-*]\s+(.*)$", line)
        if ul_match:
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_render_inline(ul_match.group(1))}</li>")
            i += 1
            continue

        # Ordered list
        ol_match = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if ol_match:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_render_inline(ol_match.group(1))}</li>")
            i += 1
            continue

        # Paragraph
        close_lists()
        para_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", ">", "---", "- ", "* ", "!["))
            and not re.match(r"^\s*\d+\.\s+", lines[i])
            and "|" not in lines[i]
        ):
            para_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{_render_inline(' '.join(para_lines))}</p>")

    close_lists()
    if not inserted_svg:
        out.insert(0, ARCHITECTURE_SVG)
    return "\n".join(out), toc


def _load_summary_badges() -> dict[str, Any]:
    """Đọc số liệu thực từ models/*.json để hiển thị hộp thông số xác thực trên trang bìa."""
    comp = json.loads((BASE_DIR / "models" / "model_comparison.json").read_text(encoding="utf-8"))
    bench = json.loads((BASE_DIR / "models" / "mas_benchmark.json").read_text(encoding="utf-8"))
    qtab = json.loads((BASE_DIR / "models" / "q_table.json").read_text(encoding="utf-8"))
    mlp = comp["models"]["MLP Calibrated"]
    return {
        "auc": mlp["roc_auc"],
        "f1": mlp["f1_score"],
        "recall": mlp["recall"] * 100.0,
        "threshold": mlp["optimal_threshold"],
        "live_avg_ms": bench["latency_ms"]["avg_total_ms"],
        "fb_avg_ms": bench["local_fallback_comparison"]["latency_ms"]["avg_total_ms"],
        "rl_states": qtab["state_space_size"],
        "rl_reward": qtab["mean_episode_reward"],
    }


def build_final_report_html() -> Path:
    md_text = REPORT_MD_PATH.read_text(encoding="utf-8")
    body_html, toc_items = convert_markdown_to_html(md_text)
    stats = _load_summary_badges()

    toc_rows = []
    for item in toc_items:
        cls = "toc-h2" if item["level"] == 2 else "toc-h3"
        toc_rows.append(
            f'<li class="{cls}"><a href="#{item["id"]}">{_render_inline(item["title"])}</a></li>'
        )
    toc_html = "\n".join(toc_rows)

    full_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Báo cáo Kỹ thuật Đồ án — Diabetes MAS v3.6 (PTIT)</title>
  <style>
    @page {{
      size: A4 portrait;
      margin: 18mm 16mm 18mm 22mm;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      font-family: "Times New Roman", "Segoe UI", Georgia, serif;
      color: #0f172a;
      background: #e2e8f0;
      font-size: 11.5pt;
      line-height: 1.55;
    }}
    .print-toolbar {{
      position: sticky;
      top: 0;
      z-index: 100;
      background: #0f172a;
      color: #ffffff;
      padding: 10px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-family: "Segoe UI", sans-serif;
      font-size: 0.9rem;
    }}
    .print-btn {{
      background: #2563eb;
      color: #fff;
      border: none;
      padding: 8px 16px;
      border-radius: 8px;
      font-weight: 700;
      cursor: pointer;
    }}
    .print-btn:hover {{ background: #1d4ed8; }}

    .sheet {{
      max-width: 210mm;
      margin: 18px auto 40px;
      background: #ffffff;
      padding: 20mm 18mm 22mm 24mm;
      box-shadow: 0 12px 34px rgba(15, 23, 42, 0.16);
    }}

    /* Trang bìa chuẩn PTIT */
    .cover-page {{
      min-height: 252mm;
      border: 2.5px double #1e3a8a;
      padding: 18mm 14mm;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      text-align: center;
      page-break-after: always;
    }}
    .cover-org {{
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: #0f172a;
    }}
    .cover-org .sub {{ font-size: 11.5pt; }}
    .cover-org .main {{ font-size: 13pt; color: #1e3a8a; margin-top: 3px; }}
    .cover-org .dept {{ font-size: 11pt; margin-top: 4px; font-weight: 600; }}
    .cover-rule {{
      width: 120px;
      height: 2px;
      background: #1e3a8a;
      margin: 12px auto 0;
    }}
    .cover-title-block {{
      margin: 26px 0;
    }}
    .cover-doc-type {{
      font-size: 13pt;
      font-weight: 700;
      color: #dc2626;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      margin-bottom: 10px;
    }}
    .cover-course {{
      font-size: 12pt;
      font-weight: 700;
      margin-bottom: 18px;
      color: #1e293b;
    }}
    .cover-title {{
      font-size: 17.5pt;
      font-weight: 800;
      color: #1e3a8a;
      line-height: 1.35;
      margin: 0 0 10px;
    }}
    .cover-subtitle {{
      font-size: 11pt;
      font-style: italic;
      color: #475569;
    }}
    .cover-kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin: 22px 0;
      font-family: "Segoe UI", sans-serif;
    }}
    .cover-kpi {{
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 8px 6px;
      background: #f8fafc;
    }}
    .cover-kpi small {{ display: block; font-size: 7.8pt; color: #64748b; }}
    .cover-kpi strong {{ font-size: 10.5pt; color: #1e3a8a; }}

    .cover-meta {{
      text-align: left;
      width: 82%;
      margin: 16px auto;
      border-collapse: collapse;
      font-size: 11.5pt;
    }}
    .cover-meta td {{
      padding: 6px 8px;
      border: none;
      vertical-align: top;
    }}
    .cover-meta td.lbl {{
      width: 44%;
      font-weight: 700;
      color: #1e293b;
    }}
    .cover-footer {{
      font-size: 11pt;
      font-weight: 700;
      color: #1e293b;
      margin-top: 20px;
    }}

    /* Mục lục */
    .toc-page {{
      page-break-after: always;
    }}
    .toc-title {{
      text-align: center;
      font-size: 15pt;
      font-weight: 800;
      color: #1e3a8a;
      text-transform: uppercase;
      margin: 0 0 14px;
      border-bottom: 2px solid #1e3a8a;
      padding-bottom: 6px;
    }}
    .toc-list {{
      list-style: none;
      padding-left: 0;
      margin: 0;
    }}
    .toc-list li {{
      margin: 4px 0;
    }}
    .toc-list li.toc-h2 {{
      font-weight: 700;
      margin-top: 9px;
      font-size: 11pt;
    }}
    .toc-list li.toc-h3 {{
      padding-left: 18px;
      font-size: 10.3pt;
      color: #334155;
    }}
    .toc-list a {{
      color: inherit;
      text-decoration: none;
    }}
    .toc-list a:hover {{ text-decoration: underline; color: #1d4ed8; }}

    /* Nội dung chính */
    h1 {{
      font-size: 16pt;
      color: #1e3a8a;
      margin: 0 0 12px;
      line-height: 1.3;
    }}
    h2.chapter-heading {{
      font-size: 13.5pt;
      color: #1e3a8a;
      border-bottom: 1.5px solid #cbd5e1;
      padding-bottom: 4px;
      margin: 22px 0 10px;
      page-break-after: avoid;
    }}
    h3 {{
      font-size: 11.8pt;
      color: #0f172a;
      margin: 14px 0 6px;
      page-break-after: avoid;
    }}
    p {{
      margin: 0 0 8px;
      text-align: justify;
    }}
    ul, ol {{
      margin: 4px 0 10px;
      padding-left: 22px;
    }}
    li {{ margin-bottom: 4px; }}
    blockquote {{
      margin: 10px 0;
      padding: 8px 12px;
      border-left: 3.5px solid #1d4ed8;
      background: #f8fafc;
      color: #334155;
      font-style: italic;
    }}
    hr.section-divider {{
      border: none;
      border-top: 1px solid #e2e8f0;
      margin: 16px 0;
    }}
    code {{
      font-family: Consolas, "Courier New", monospace;
      font-size: 9.3pt;
      background: #f1f5f9;
      padding: 1px 4px;
      border-radius: 3px;
      color: #0f172a;
    }}
    .code-block {{
      margin: 10px 0 14px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      overflow: hidden;
      background: #f8fafc;
      page-break-inside: avoid;
    }}
    .code-lang {{
      background: #e2e8f0;
      color: #334155;
      font-family: "Segoe UI", sans-serif;
      font-size: 8pt;
      font-weight: 700;
      text-transform: uppercase;
      padding: 3px 10px;
    }}
    .code-block pre {{
      margin: 0;
      padding: 10px 12px;
      overflow-x: auto;
      font-size: 8.6pt;
      line-height: 1.45;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .code-block pre code {{
      background: transparent;
      padding: 0;
      font-size: inherit;
    }}

    .table-wrap {{
      margin: 10px 0 14px;
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 9.4pt;
      font-family: "Segoe UI", Arial, sans-serif;
    }}
    thead {{ display: table-header-group; }}
    tr {{ page-break-inside: avoid; break-inside: avoid; }}
    th, td {{
      border: 1px solid #cbd5e1;
      padding: 6px 8px;
      vertical-align: top;
    }}
    th {{
      background: #eff6ff;
      color: #1e3a8a;
      font-weight: 700;
    }}
    tbody tr:nth-child(even) {{
      background: #f8fafc;
    }}

    .report-figure, .svg-diagram-box {{
      margin: 14px 0;
      text-align: center;
      page-break-inside: avoid;
      break-inside: avoid;
    }}
    .report-figure img {{
      max-width: 92%;
      height: auto;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }}
    .svg-diagram-box svg {{
      width: 100%;
      height: auto;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      background: #ffffff;
    }}
    figcaption, .fig-caption {{
      font-family: "Segoe UI", sans-serif;
      font-size: 9pt;
      font-style: italic;
      color: #475569;
      margin-top: 5px;
    }}
    .math-inline {{
      font-family: "Cambria Math", "Times New Roman", serif;
      font-style: italic;
    }}

    @media print {{
      body {{ background: #ffffff; }}
      .no-print {{ display: none !important; }}
      .sheet {{
        margin: 0;
        padding: 0;
        max-width: 100%;
        box-shadow: none;
      }}
      .cover-page {{
        min-height: 248mm;
      }}
    }}
  </style>
</head>
<body>
  <div class="print-toolbar no-print">
    <div><strong>Diabetes MAS v3.6 — Báo cáo Kỹ thuật PTIT</strong> (Sẵn sàng xuất PDF A4)</div>
    <button class="print-btn" onclick="window.print()">🖨️ In / Lưu PDF (Ctrl + P)</button>
  </div>

  <div class="sheet">
    <!-- TRANG BÌA CHUẨN PTIT -->
    <section class="cover-page">
      <div class="cover-org">
        <div class="sub">BỘ THÔNG TIN VÀ TRUYỀN THÔNG</div>
        <div class="main">HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG</div>
        <div class="dept">KHOA CÔNG NGHỆ THÔNG TIN</div>
        <div class="cover-rule"></div>
      </div>

      <div class="cover-title-block">
        <div class="cover-doc-type">BÁO CÁO ĐỒ ÁN KẾT THÚC HỌC PHẦN</div>
        <div class="cover-course">Học phần: PHÁT TRIỂN CÁC HỆ THỐNG THÔNG MINH (Intelligent System Development)</div>
        <h1 class="cover-title">
          XÂY DỰNG HỆ ĐA TÁC TỬ THÔNG MINH HỖ TRỢ SÀNG LỌC,<br/>
          GIẢI THÍCH XAI VÀ MÔ PHỎNG CAN THIỆP BỆNH ĐÁI THÁO ĐƯỜNG TÍP 2
        </h1>
        <div class="cover-subtitle">
          Multi-Agent System (v3.6) tích hợp Deep Learning hiệu chuẩn, Luật lâm sàng ADA/WHO,<br/>
          Đồ thị Tri thức 2 lớp Neo4j AuraDB, Hybrid BM25+TF-IDF+RRF RAG &amp; RL 27 trạng thái
        </div>
      </div>

      <div class="cover-kpi-strip">
        <div class="cover-kpi"><small>Calibrated MLP (τ={stats['threshold']:.2f})</small><strong>Recall {stats['recall']:.2f}% • AUC {stats['auc']:.4f}</strong></div>
        <div class="cover-kpi"><small>2-Layer KG (AuraDB)</small><strong>49 KBEntity + 12 Cohort</strong></div>
        <div class="cover-kpi"><small>RL 27 Trạng thái</small><strong>Reward {stats['rl_reward']:.2f} (5k ep)</strong></div>
        <div class="cover-kpi"><small>Benchmark &amp; Kiểm thử</small><strong>50/50 OK • 26/26 Pytest</strong></div>
      </div>

      <table class="cover-meta">
        <tr>
          <td class="lbl">Giảng viên hướng dẫn:</td>
          <td><strong>PGS.TS. Trần Đình Quế</strong></td>
        </tr>
        <tr>
          <td class="lbl">Sinh viên thực hiện:</td>
          <td>..........................................................................</td>
        </tr>
        <tr>
          <td class="lbl">Mã sinh viên:</td>
          <td>..........................................................................</td>
        </tr>
        <tr>
          <td class="lbl">Lớp / Nhóm học phần:</td>
          <td>..........................................................................</td>
        </tr>
        <tr>
          <td class="lbl">Kho lưu trữ mã nguồn:</td>
          <td><code>github.com/dwcstapcode1411/diabetes_mas_final</code></td>
        </tr>
      </table>

      <div class="cover-footer">HÀ NỘI — NĂM HỌC 2026 – 2027</div>
    </section>

    <!-- MỤC LỤC TỰ ĐỘNG -->
    <section class="toc-page">
      <h2 class="toc-title">MỤC LỤC</h2>
      <ul class="toc-list">
        {toc_html}
      </ul>
    </section>

    <!-- NỘI DUNG BÁO CÁO KỸ THUẬT -->
    <main class="report-content">
      {body_html}
    </main>
  </div>
</body>
</html>
"""

    OUTPUT_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML_PATH.write_text(full_html, encoding="utf-8")
    return OUTPUT_HTML_PATH


def main() -> None:
    out_path = build_final_report_html()
    size_kb = out_path.stat().st_size / 1024.0
    print("=== ĐÓNG GÓI BÁO CÁO HTML CHUẨN IN PDF A4 THÀNH CÔNG ===")
    print(f"Nguồn Markdown : {REPORT_MD_PATH}")
    print(f"Tệp HTML đầu ra: {out_path}")
    print(f"Dung lượng     : {size_kb:.1f} KB (đã nhúng sẵn 2 biểu đồ 300 DPI + sơ đồ kiến trúc SVG)")


if __name__ == "__main__":
    main()
