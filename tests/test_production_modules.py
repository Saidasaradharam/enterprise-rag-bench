from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from rag_bench.api import AppState, create_app
from rag_bench.bm25_index import BM25Index
from rag_bench.cache import SemanticCache, make_filter_key
from rag_bench.chunking import ChildChunk
from rag_bench.eval_metrics import ndcg_at_k
from rag_bench.generation import ContextChunk, extract_and_validate_citations, generate_answer
from rag_bench.judge import judge_answer
from rag_bench.numpy_index import NumpyCosineIndex
from rag_bench.parsers import parse_file_to_markdown
from rag_bench.pg_store import _vec_literal


class FakeEmbedder:
    def embed_query(self, query: str) -> np.ndarray:
        q = query.lower()
        if "oauth" in q or "scope" in q:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "mars" in q or "sourdough" in q:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


class FakeScorer:
    def score(self, query: str, documents: list[str]) -> list[float]:
        if "mars" in query.lower() or "sourdough" in query.lower():
            return [-6.5 for _ in documents]
        return [3.2 if "OAuth2PasswordBearer" in d else -0.5 for d in documents]


def _make_state() -> AppState:
    c1 = ChildChunk(
        child_id="auth.md_p0_c0",
        parent_id="auth.md_p0",
        doc_id="advanced/security/oauth2-scopes.md",
        section_path="OAuth2 Scopes",
        text="Use OAuth2PasswordBearer with scopes to enforce fine-grained access.",
        token_count=12,
    )
    c2 = ChildChunk(
        child_id="tut.md_p0_c0",
        parent_id="tut.md_p0",
        doc_id="tutorial/testing.md",
        section_path="Testing",
        text="Test FastAPI routes with TestClient from fastapi.testclient.",
        token_count=10,
    )
    chunks = [c1, c2]
    embs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return AppState(
        embedder=FakeEmbedder(),
        sparse_index=BM25Index(chunks, remove_stopwords=True, preserve_versions=True),
        dense_index=NumpyCosineIndex(chunks, embs),
        parent_text_by_id={c.parent_id: c.text for c in chunks},
        child_text_by_id={c.child_id: f"{c.section_path}\n{c.text}" for c in chunks},
        child_raw_by_id={c.child_id: c.text for c in chunks},
        cache=SemanticCache(redis_url=None, similarity_threshold=0.92, ttl_seconds=60),
        reranker=FakeScorer(),
        default_refusal_threshold=-1.0,
    )


def test_ndcg_at_k_deduplicates_relevant_docs():
    assert ndcg_at_k(["a.md", "b.md"], ["a.md"], k=5) == pytest.approx(1.0)
    assert ndcg_at_k(["a.md", "a.md", "b.md"], ["a.md", "b.md"], k=5) < 1.0
    assert ndcg_at_k(["x.md", "a.md"], ["a.md"], k=5) == pytest.approx(1 / 1.5849625, rel=1e-4)


def test_semantic_cache_exact_semantic_and_filter_isolation():
    cache = SemanticCache(redis_url=None, similarity_threshold=0.9, ttl_seconds=60)
    fk1 = make_filter_key({"doc_type": None})
    fk2 = make_filter_key({"doc_type": "tutorial"})
    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    cache.set("How do I use OAuth2?", v, fk1, {"answer": "ok"})

    assert cache.get("how do i use oauth2?", v, fk1).status == "exact_hit"
    assert cache.get("Explain OAuth2 scopes", np.array([0.98, 0.05, 0.0]), fk1).status == "semantic_hit"
    assert cache.get("How do I use OAuth2?", v, fk2).status == "miss"


def test_citations_and_extractive_generation_and_judge():
    ctx = ContextChunk("a.md_p0_c0", "a.md_p0", "a.md", "Auth", "Use OAuth2PasswordBearer with scopes.", 2.5)
    valid, invalid = extract_and_validate_citations("See [a.md_p0_c0] and [fake.md_p9_c2].", {ctx.chunk_id})
    assert valid == ["a.md_p0_c0"]
    assert invalid == ["fake.md_p9_c2"]

    gen = generate_answer("OAuth2 scopes", [ctx], api_key=None)
    assert gen.mode == "extractive_fallback"
    assert "[a.md_p0_c0]" in gen.answer
    assert not gen.invalid_citations

    jr = judge_answer("OAuth2 scopes", gen.answer, [ctx], api_key=None)
    assert jr.judge_mode == "heuristic_fallback"
    assert jr.citation_precision == 1.0
    assert jr.faithfulness >= 3.0


def test_parsers_csv_and_json(tmp_path: Path):
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("name,score\na,1\nb,2\nc,3\n", encoding="utf-8")
    md_csv = parse_file_to_markdown(csv_file)
    assert "| name | score |" in md_csv and "| a | 1 |" in md_csv

    json_file = tmp_path / "cfg.json"
    json_file.write_text('{"retriever": {"top_k": 5}}', encoding="utf-8")
    md_json = parse_file_to_markdown(json_file)
    assert "## retriever" in md_json and '"top_k": 5' in md_json


def test_vec_literal_validation():
    assert _vec_literal(np.array([0.5, -0.25])) == "[0.500000,-0.250000]"
    with pytest.raises(ValueError):
        _vec_literal(np.array([np.nan, 1.0]))


def test_api_query_cache_and_refusal_gate():
    with TestClient(create_app(_make_state())) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        r1 = client.post("/query", json={"query": "How to use OAuth2 scopes?"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["refused"] is False
        assert b1["cache_status"] == "miss"
        assert "auth.md_p0_c0" in b1["valid_citations"]

        r2 = client.post("/query", json={"query": "how to use oauth2 scopes?"})
        assert r2.json()["cache_status"] == "exact_hit"

        r3 = client.post("/query", json={"query": "OAuth2 scopes guide"})
        assert r3.json()["cache_status"] == "semantic_hit"

        ood = client.post("/query", json={"query": "What is the capital of Mars?"})
        assert ood.status_code == 200
        assert ood.json()["refused"] is True
        assert ood.json()["generation_mode"] == "refused"

        metrics = client.get("/metrics").json()
        assert metrics["requests_total"] == 4
        assert metrics["refusals_total"] == 1
        assert client.post("/cache/invalidate").status_code == 200