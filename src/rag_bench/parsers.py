from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import statistics
from typing import List, Tuple

from rag_bench.chunking import ChildChunk, ParentChunk, structure_aware_parent_child_chunk


def parse_csv_to_markdown(path: Path, rows_per_table: int = 25) -> str:
    """Convert CSV rows into batched Markdown tables, repeating headers per batch."""
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = list(csv.reader(fh))
    if not reader:
        return ""
    header = [cell.strip().replace("|", r"\|") for cell in reader[0]]
    sep = ["---"] * len(header)
    data_rows = reader[1:]
    if not data_rows:
        return f"## {path.stem}\n\n| {' | '.join(header)} |\n| {' | '.join(sep)} |\n"

    sections: List[str] = []
    for batch_idx, start in enumerate(range(0, len(data_rows), rows_per_table), start=1):
        batch = data_rows[start : start + rows_per_table]
        lines = [
            f"## {path.stem} (rows {start + 1}-{start + len(batch)})",
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in batch:
            padded = row + [""] * max(0, len(header) - len(row))
            cleaned = [c.strip().replace("\n", " ").replace("|", r"\|") for c in padded[: len(header)]]
            lines.append("| " + " | ".join(cleaned) + " |")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def parse_json_to_markdown(path: Path, max_items_per_block: int = 20) -> str:
    """Convert JSON documents into heading-scoped fenced Markdown blocks."""
    raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(raw, list):
        sections = []
        for idx, start in enumerate(range(0, len(raw), max_items_per_block), start=1):
            chunk = raw[start : start + max_items_per_block]
            sections.append(
                f"## {path.stem} (items {start + 1}-{start + len(chunk)})\n\n"
                f"```json\n{json.dumps(chunk, indent=2, ensure_ascii=False)}\n```"
            )
        return "\n\n".join(sections)
    if isinstance(raw, dict):
        sections = []
        for key, value in raw.items():
            sections.append(
                f"## {key}\n\n```json\n{json.dumps(value, indent=2, ensure_ascii=False)}\n```"
            )
        return "\n\n".join(sections)
    return f"## {path.stem}\n\n{raw}\n"


def parse_pdf_to_markdown(path: Path) -> str:
    """Extract layout-aware Markdown from PDFs via PyMuPDF (headings + column order + header strip)."""
    try:
        import pymupdf
    except ImportError as exc:
        raise ImportError(
            "PDF parsing requires PyMuPDF. Install with: pip install -e \".[pdf]\""
        ) from exc

    doc = pymupdf.open(str(path))
    try:
        page_lines: List[List[Tuple[str, float]]] = []
        all_sizes: List[float] = []
        edge_counter: Counter[str] = Counter()

        for page in doc:
            midpoint = page.rect.width / 2.0
            blocks = page.get_text("dict").get("blocks", [])
            # Sort left-column blocks first, then right-column blocks, top to bottom
            text_blocks = [b for b in blocks if b.get("type") == 0 and b.get("lines")]
            text_blocks.sort(
                key=lambda b: (0 if b["bbox"][0] < midpoint * 0.85 else 1, round(b["bbox"][1], 1))
            )

            extracted: List[Tuple[str, float]] = []
            for block in text_blocks:
                for line in block["lines"]:
                    spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                    if not spans:
                        continue
                    text = " ".join(s["text"].strip() for s in spans).strip()
                    size = max(float(s.get("size", 11.0)) for s in spans)
                    if text:
                        extracted.append((text, size))
                        all_sizes.append(size)

            if len(doc) >= 3 and extracted:
                edge_counter[extracted[0][0]] += 1
                if len(extracted) > 1:
                    edge_counter[extracted[-1][0]] += 1
            page_lines.append(extracted)

        body_size = statistics.median(all_sizes) if all_sizes else 11.0
        boilerplate = {
            line for line, count in edge_counter.items()
            if len(doc) >= 3 and count >= max(2, int(len(doc) * 0.6))
        }

        md_parts: List[str] = []
        for p_idx, lines in enumerate(page_lines, start=1):
            md_parts.append(f"<!-- page {p_idx} -->")
            for text, size in lines:
                if text in boilerplate:
                    continue
                if size >= body_size * 1.45 and len(text) <= 120:
                    md_parts.append(f"# {text}")
                elif size >= body_size * 1.18 and len(text) <= 120:
                    md_parts.append(f"## {text}")
                else:
                    md_parts.append(text)
        return "\n\n".join(md_parts)
    finally:
        doc.close()


def parse_file_to_markdown(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown", ".txt"):
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".csv":
        return parse_csv_to_markdown(path)
    if suffix == ".json":
        return parse_json_to_markdown(path)
    if suffix == ".pdf":
        return parse_pdf_to_markdown(path)
    raise ValueError(f"Unsupported file format: {suffix}")


def ingest_any_file(
    path: Path,
    *,
    doc_id: str | None = None,
    parent_tokens: int = 750,
    child_tokens: int = 180,
    child_overlap: int = 30,
) -> Tuple[List[ParentChunk], List[ChildChunk]]:
    """Parse any supported document (.md/.txt/.csv/.json/.pdf) into Parent/Child chunks."""
    md = parse_file_to_markdown(path)
    return structure_aware_parent_child_chunk(
        doc_id=doc_id or path.name,
        markdown_text=md,
        parent_tokens=parent_tokens,
        child_tokens=child_tokens,
        child_overlap=child_overlap,
    )