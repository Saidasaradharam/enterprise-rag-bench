from pathlib import Path
from typing import Sequence
import numpy as np
import pytest

from rag_bench.bm25_index import BM25Index
from rag_bench.chunking import ChildChunk
from rag_bench.embeddings import load_or_compute_embeddings
from rag_bench.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_bench.numpy_index import NumpyCosineIndex, SearchHit


class _StubEmbedder:
    model_name = "stub-embedder-v1"

    def __init__(self) -> None:
        self.passage_calls = 0

    def embed_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        self.passage_calls += 1
        vecs = []
        for t in texts:
            low = t.lower()
            vecs.append([
                1.0 if "oauth2" in low or "token" in low else 0.1,
                1.0 if "websocket" in low else 0.1,
                1.0 if "dependency" in low or "depends" in low else 0.1,
            ])
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_passages([query])[0]


def _sample_chunks() -> list[ChildChunk]:
    return [
        ChildChunk("p0_c0", "p0", "security.md", "Security > OAuth2", "Use OAuth2PasswordBearer to extract bearer token.", 8),
        ChildChunk("p0_c1", "p0", "security.md", "Security > OAuth2", "Validate JWT token scopes in dependencies.", 7),
        ChildChunk("p1_c0", "p1", "websockets.md", "WebSockets", "Accept WebSocket connections in async endpoints.", 7),
        ChildChunk("p2_c0", "p2", "deps.md", "Dependencies", "Inject shared database sessions with Depends.", 7),
    ]


def test_bm25_matches_exact_identifier_and_drops_zero_scores():
    index = BM25Index(_sample_chunks())
    hits = index.search("OAuth2PasswordBearer", top_k=5)
    assert len(hits) == 1
    assert hits[0].parent_id == "p0"

    assert index.search("nonexistent_symbol_xyz", top_k=5) == []


def test_bm25_search_parents_deduplicates_children():
    index = BM25Index(_sample_chunks())
    hits = index.search_parents("token", top_k_parents=3)
    assert [h.parent_id for h in hits] == ["p0"]


def test_rrf_promotes_document_present_in_both_rankings():
    dense = [
        SearchHit("p1_c0", "p1", "a.md", "A", 0.92),
        SearchHit("p2_c0", "p2", "b.md", "B", 0.88),
    ]
    sparse = [
        SearchHit("p3_c0", "p3", "c.md", "C", 12.4),
        SearchHit("p2_c0", "p2", "b.md", "B", 9.1),
    ]
    fused = reciprocal_rank_fusion(dense, sparse, top_k=3, rrf_k=60)
    assert fused[0].parent_id == "p2"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 2
    assert pytest.approx(fused[0].rrf_score) == (1 / 62) + (1 / 62)


def test_embedding_disk_cache_hits_on_second_call(tmp_path: Path):
    chunks = _sample_chunks()
    embedder = _StubEmbedder()

    emb1, hit1 = load_or_compute_embeddings(chunks, embedder, cache_dir=tmp_path)
    emb2, hit2 = load_or_compute_embeddings(chunks, embedder, cache_dir=tmp_path)

    assert hit1 is False
    assert hit2 is True
    assert embedder.passage_calls == 1
    assert np.allclose(emb1, emb2)


def test_hybrid_retriever_end_to_end():
    chunks = _sample_chunks()
    embedder = _StubEmbedder()
    embeddings = embedder.embed_passages([c.text for c in chunks])

    retriever = HybridRetriever(
        dense_index=NumpyCosineIndex(chunks, embeddings),
        sparse_index=BM25Index(chunks),
        embedder=embedder,
    )
    dense_hits, sparse_hits, fused_hits = retriever.search("OAuth2PasswordBearer token", top_k=2)

    assert dense_hits[0].parent_id == "p0"
    assert sparse_hits[0].parent_id == "p0"
    assert fused_hits[0].parent_id == "p0"
    assert fused_hits[0].dense_rank == 1
    assert fused_hits[0].sparse_rank == 1