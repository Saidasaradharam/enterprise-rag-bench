from pathlib import Path
from rag_bench.ingest import load_markdown_corpus, normalize_text


def test_normalize_text_applies_nfkc_and_trims():
    raw = "FastAPI\u00a0v1   \nLine 2  \n"
    assert normalize_text(raw) == "FastAPI v1\nLine 2"


def test_load_markdown_corpus_deduplicates_exact_content(tmp_path: Path):
    (tmp_path / "a.md").write_text("# Title\n\nSame content.\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Title\n\nSame content.   \n", encoding="utf-8")
    (tmp_path / "c.md").write_text("# Other\n\nUnique content.\n", encoding="utf-8")

    docs, dupes = load_markdown_corpus(tmp_path)
    assert len(docs) == 2
    assert dupes == 1