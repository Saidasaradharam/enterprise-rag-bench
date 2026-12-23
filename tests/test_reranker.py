import pytest

from rag_bench.hybrid import FusedHit
from rag_bench.reranker import rerank_hits


class StubScorer:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def score(self, query: str, documents: list[str]) -> list[float]:
        return self._scores


def _fused(parent_id: str, doc_id: str, rrf_score: float = 0.03) -> FusedHit:
    return FusedHit(
        parent_id=parent_id,
        chunk_id=f"{parent_id}_c0",
        doc_id=doc_id,
        section_path="Section",
        rrf_score=rrf_score,
        dense_rank=1,
        sparse_rank=1,
        dense_score=0.8,
        sparse_score=5.0,
    )


def test_rerank_hits_reorders_by_cross_encoder_score_and_preserves_rrf_rank():
    cands = [
        _fused("p1", "release-notes.md", 0.032),
        _fused("p2", "tutorial/handling-errors.md", 0.029),
        _fused("p3", "reference/exceptions.md", 0.025),
    ]
    results = rerank_hits(
        query="validation errors 422",
        candidates=cands,
        text_lookup=lambda h: h.doc_id,
        scorer=StubScorer([-1.2, 4.5, 0.8]),
        top_k=2,
    )
    assert [r.doc_id for r in results] == [
        "tutorial/handling-errors.md",
        "reference/exceptions.md",
    ]
    assert [r.rrf_rank for r in results] == [2, 3]


def test_rerank_hits_tie_breaks_by_stage1_rrf_rank():
    cands = [
        _fused("p1", "a.md", 0.032),
        _fused("p2", "b.md", 0.030),
    ]
    results = rerank_hits(
        query="q",
        candidates=cands,
        text_lookup=lambda h: h.doc_id,
        scorer=StubScorer([1.5, 1.5]),
        top_k=2,
    )
    assert [r.doc_id for r in results] == ["a.md", "b.md"]


def test_rerank_hits_rejects_score_count_mismatch():
    cands = [_fused("p1", "a.md"), _fused("p2", "b.md")]
    with pytest.raises(ValueError, match="returned 1 scores"):
        rerank_hits("q", cands, lambda h: h.doc_id, StubScorer([0.5]), top_k=2)


def test_rerank_hits_empty_candidates():
    assert rerank_hits("q", [], lambda h: h.doc_id, StubScorer([]), top_k=5) == []