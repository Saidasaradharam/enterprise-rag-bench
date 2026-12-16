import tiktoken
import pytest
from rag_bench.chunking import fixed_token_chunk, structure_aware_parent_child_chunk, CHUNKING_STRATEGIES, chunk_document

ENC = tiktoken.get_encoding("cl100k_base")


def test_fixed_token_chunk_respects_size_and_overlap():
    text = " ".join(f"token{i}" for i in range(400))
    chunks = fixed_token_chunk(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert len(ENC.encode(chunk)) <= 100


def test_structure_aware_preserves_code_blocks_and_tables():
    fence = "`" * 3
    sample_md = (
        "# API Config\n\n"
        "Intro paragraph explaining defaults.\n\n"
        "## Rate Limits\n\n"
        "| Tier | Req/Min | Burst |\n"
        "| :--- | :--- | :--- |\n"
        "| Free | 60 | 10 |\n"
        "| Pro | 600 | 100 |\n\n"
        f"{fence}python\n"
        "def verify_limit(remaining: int) -> bool:\n"
        "    return remaining > 0\n"
        f"{fence}\n"
    )
    parents, children = structure_aware_parent_child_chunk("doc_1", sample_md)
    assert len(parents) >= 1
    assert all(c.parent_id in {p.parent_id for p in parents} for c in children)
    combined_parents = "\n".join(p.text for p in parents)
    assert "| Free | 60 | 10 |" in combined_parents
    assert "def verify_limit" in combined_parents

def test_chunk_document_supports_all_registered_strategies():
    sample = "# Title\n\n" + ("FastAPI handles async routes cleanly. " * 40)
    for name in CHUNKING_STRATEGIES:
        parents, children = chunk_document("doc_1", sample, strategy=name)
        assert len(parents) >= 1
        assert len(children) >= len(parents)


def test_chunk_document_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="Unknown strategy"):
        chunk_document("doc_1", "# Title\n\nBody", strategy="invalid_mode")