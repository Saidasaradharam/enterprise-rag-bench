import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import List, Tuple
import unicodedata

from rag_bench.chunking import (
    CHUNKING_STRATEGIES,
    DEFAULT_STRATEGY,
    ChildChunk,
    ParentChunk,
    chunk_document,
)


@dataclass(frozen=True)
class Document:
    doc_id: str
    source_path: str
    sha256: str
    text: str


def normalize_text(raw: str) -> str:
    """Apply Unicode NFKC normalization and clean trailing line whitespace."""
    normalized = unicodedata.normalize("NFKC", raw)
    cleaned_lines = [line.rstrip() for line in normalized.splitlines()]
    return "\n".join(cleaned_lines).strip()


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_markdown_corpus(root_dir: Path) -> Tuple[List[Document], int]:
    """
    Recursively load .md files under root_dir, normalize text, and drop exact
    SHA-256 duplicates. Returns (unique_documents, duplicates_skipped).
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {root_dir}")

    seen_hashes: set[str] = set()
    documents: List[Document] = []
    duplicates_skipped = 0

    for md_path in sorted(root_dir.rglob("*.md")):
        raw = md_path.read_text(encoding="utf-8", errors="replace")
        text = normalize_text(raw)
        if not text:
            continue

        doc_hash = compute_sha256(text)
        if doc_hash in seen_hashes:
            duplicates_skipped += 1
            continue

        seen_hashes.add(doc_hash)
        rel_id = md_path.relative_to(root_dir).as_posix()
        documents.append(
            Document(
                doc_id=rel_id,
                source_path=str(md_path),
                sha256=doc_hash,
                text=text,
            )
        )

    return documents, duplicates_skipped


def count_broken_code_fences(chunks: List[str]) -> int:
    """Count chunks containing an odd number of triple-backtick fence lines."""
    broken = 0
    for chunk in chunks:
        fence_lines = sum(
            1 for line in chunk.splitlines() if line.lstrip().startswith("```")
        )
        if fence_lines % 2 == 1:
            broken += 1
    return broken

def ingest_corpus(
    root_dir: Path,
    strategy: str = DEFAULT_STRATEGY,
) -> Tuple[List[Document], int, List[ParentChunk], List[ChildChunk]]:
    """Load unique docs and chunk them using a single registered strategy."""
    docs, dupes = load_markdown_corpus(root_dir)
    all_parents: List[ParentChunk] = []
    all_children: List[ChildChunk] = []

    for doc in docs:
        parents, children = chunk_document(doc.doc_id, doc.text, strategy=strategy)
        all_parents.extend(parents)
        all_children.extend(children)

    return docs, dupes, all_parents, all_children


def run_benchmark(root_dir: Path) -> None:
    """Reproduce the 5-strategy broken code fence comparison across the corpus."""
    docs, dupes = load_markdown_corpus(root_dir)
    print(f"Loaded unique docs: {len(docs)} (duplicates skipped: {dupes})\n")

    for name in CHUNKING_STRATEGIES:
        parents: List[ParentChunk] = []
        children: List[ChildChunk] = []
        for doc in docs:
            p, c = chunk_document(doc.doc_id, doc.text, strategy=name)
            parents.extend(p)
            children.extend(c)

        broken = count_broken_code_fences([p.text for p in parents])
        rate = (broken / len(parents)) if parents else 0.0
        print(
            f"{name:<15} | parents: {len(parents):4d} | children: {len(children):4d} "
            f"| broken fences: {broken:3d} ({rate:.2%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and chunk Markdown corpus.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw/fastapi_repo/docs/en/docs"),
    )
    parser.add_argument(
        "--strategy",
        choices=list(CHUNKING_STRATEGIES.keys()),
        default=DEFAULT_STRATEGY,
        help="Chunking strategy to run (default: parent_child).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run all 5 registered strategies and print comparison metrics.",
    )
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark(args.corpus)
        return

    docs, dupes, parents, children = ingest_corpus(args.corpus, strategy=args.strategy)
    broken = count_broken_code_fences([p.text for p in parents])
    rate = (broken / len(parents)) if parents else 0.0
    print(f"Strategy          : {args.strategy}")
    print(f"Loaded unique docs: {len(docs)} (duplicates skipped: {dupes})")
    print(f"Parent chunks     : {len(parents)} (broken fences: {broken}, {rate:.2%})")
    print(f"Child chunks      : {len(children)}")


if __name__ == "__main__":
    main()