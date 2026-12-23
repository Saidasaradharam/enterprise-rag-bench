from dataclasses import dataclass
import re
from typing import List, Tuple
import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
TABLE_RE = re.compile(r"^\s*\|.*\|\s*$")
MKDOCS_ANCHOR_RE = re.compile(r"\s*\{:?\s*#[^}]+\}\s*$")

@dataclass(frozen=True)
class ParentChunk:
    parent_id: str
    doc_id: str
    section_path: str   # e.g. "Tutorial > Security > OAuth2"
    text: str
    token_count: int


@dataclass(frozen=True)
class ChildChunk:
    child_id: str
    parent_id: str
    doc_id: str
    section_path: str
    text: str
    token_count: int


def _count_tokens(text: str) -> int:
    return len(ENC.encode_ordinary(text))


def fixed_token_chunk(
    text: str,
    chunk_size: int = 180,
    overlap: int = 30,
) -> List[str]:
    """Baseline: split token IDs with a fixed sliding window (step = chunk_size - overlap)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    tokens = ENC.encode_ordinary(text)
    if not tokens:
        return []

    step = chunk_size - overlap
    chunks: List[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        chunks.append(ENC.decode(window))
        if start + chunk_size >= len(tokens):
            break
    return chunks


def _parse_markdown_blocks(markdown_text: str) -> List[Tuple[str, str]]:
    """Parse Markdown into atomic (section_path, block_text) tuples."""
    lines = markdown_text.splitlines()
    blocks: List[Tuple[str, str]] = []
    headings: List[Tuple[int, str]] = []
    i = 0

    def current_path() -> str:
        return " > ".join(title for _, title in headings) if headings else "Root"

    while i < len(lines):
        line = lines[i]

        if not line.strip():
            i += 1
            continue

        # 1. Fenced code block (atomic: ignore # comments inside fences)
        fence_match = FENCE_RE.match(line)
        if fence_match:
            fence_marker = fence_match.group(1)
            code_lines = [line]
            i += 1
            while i < len(lines):
                code_lines.append(lines[i])
                if lines[i].lstrip().startswith(fence_marker):
                    i += 1
                    break
                i += 1
            blocks.append((current_path(), "\n".join(code_lines)))
            continue

        # 2. Markdown heading (updates active section_path stack)
        heading_match = HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            raw_title = heading_match.group(2).strip()
            title = MKDOCS_ANCHOR_RE.sub("", raw_title).strip() or raw_title
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title))
            blocks.append((current_path(), line.strip()))
            i += 1
            continue

        # 3. Markdown table (atomic)
        if TABLE_RE.match(line):
            table_lines = [line]
            i += 1
            while i < len(lines) and TABLE_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append((current_path(), "\n".join(table_lines)))
            continue

        # 4. Paragraph or list block
        para_lines = [line]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not FENCE_RE.match(lines[i])
            and not HEADING_RE.match(lines[i])
            and not TABLE_RE.match(lines[i])
        ):
            para_lines.append(lines[i])
            i += 1
        blocks.append((current_path(), "\n".join(para_lines)))

    return blocks


def structure_aware_parent_child_chunk(
    doc_id: str,
    markdown_text: str,
    parent_tokens: int = 750,
    child_tokens: int = 180,
    child_overlap: int = 30,
) -> Tuple[List[ParentChunk], List[ChildChunk]]:
    """Pack atomic Markdown blocks into ParentChunks and split each into ChildChunks."""
    blocks = _parse_markdown_blocks(markdown_text)
    parents: List[ParentChunk] = []
    children: List[ChildChunk] = []

    buf_texts: List[str] = []
    buf_path = "Root"
    parent_idx = 0

    def emit_parent(section_path: str, text: str) -> None:
        nonlocal parent_idx
        parent_id = f"{doc_id}_p{parent_idx}"
        parent_idx += 1
        parents.append(
            ParentChunk(
                parent_id=parent_id,
                doc_id=doc_id,
                section_path=section_path,
                text=text,
                token_count=_count_tokens(text),
            )
        )
        for c_idx, child_text in enumerate(
            fixed_token_chunk(text, chunk_size=child_tokens, overlap=child_overlap)
        ):
            children.append(
                ChildChunk(
                    child_id=f"{parent_id}_c{c_idx}",
                    parent_id=parent_id,
                    doc_id=doc_id,
                    section_path=section_path,
                    text=child_text,
                    token_count=_count_tokens(child_text),
                )
            )

    def flush() -> None:
        nonlocal buf_texts
        if buf_texts:
            emit_parent(buf_path, "\n\n".join(buf_texts))
            buf_texts = []

    for section_path, block_text in blocks:
        block_toks = _count_tokens(block_text)

        # Oversized single block: flush buffer, then split by token cap
        if block_toks > parent_tokens:
            flush()
            for piece in fixed_token_chunk(block_text, chunk_size=parent_tokens, overlap=0):
                emit_parent(section_path, piece)
            continue

        if not buf_texts:
            buf_path = section_path
            buf_texts.append(block_text)
            continue

        candidate = "\n\n".join(buf_texts + [block_text])
        if _count_tokens(candidate) > parent_tokens:
            flush()
            buf_path = section_path
            buf_texts = [block_text]
        else:
            if buf_path == "Root":
                buf_path = section_path
            buf_texts.append(block_text)

    flush()
    return parents, children

CHUNKING_STRATEGIES = {
    "fixed_180_0": {"type": "fixed", "chunk_size": 180, "overlap": 0},
    "fixed_180_30": {"type": "fixed", "chunk_size": 180, "overlap": 30},
    "fixed_750_0": {"type": "fixed", "chunk_size": 750, "overlap": 0},
    "fixed_750_125": {"type": "fixed", "chunk_size": 750, "overlap": 125},
    "parent_child": {
        "type": "parent_child",
        "parent_tokens": 750,
        "child_tokens": 180,
        "child_overlap": 30,
    },
}

DEFAULT_STRATEGY = "parent_child"


def chunk_document(
    doc_id: str,
    markdown_text: str,
    strategy: str = DEFAULT_STRATEGY,
) -> Tuple[List[ParentChunk], List[ChildChunk]]:
    """Run a registered chunking strategy and return a unified (parents, children) pair."""
    if strategy not in CHUNKING_STRATEGIES:
        valid = ", ".join(CHUNKING_STRATEGIES.keys())
        raise ValueError(f"Unknown strategy '{strategy}'. Valid options: {valid}")

    cfg = CHUNKING_STRATEGIES[strategy]
    if cfg["type"] == "parent_child":
        return structure_aware_parent_child_chunk(
            doc_id=doc_id,
            markdown_text=markdown_text,
            parent_tokens=cfg["parent_tokens"],
            child_tokens=cfg["child_tokens"],
            child_overlap=cfg["child_overlap"],
        )

    raw_chunks = fixed_token_chunk(
        markdown_text,
        chunk_size=cfg["chunk_size"],
        overlap=cfg["overlap"],
    )
    parents: List[ParentChunk] = []
    children: List[ChildChunk] = []
    for idx, text in enumerate(raw_chunks):
        toks = _count_tokens(text)
        parent_id = f"{doc_id}_{strategy}_p{idx}"
        parents.append(
            ParentChunk(
                parent_id=parent_id,
                doc_id=doc_id,
                section_path="Fixed",
                text=text,
                token_count=toks,
            )
        )
        children.append(
            ChildChunk(
                child_id=f"{parent_id}_c0",
                parent_id=parent_id,
                doc_id=doc_id,
                section_path="Fixed",
                text=text,
                token_count=toks,
            )
        )
    return parents, children