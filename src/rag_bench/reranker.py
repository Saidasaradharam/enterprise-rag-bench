from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Sequence

from rag_bench.hybrid import FusedHit

DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class CrossEncoderScorer(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> List[float]: ...


class FastEmbedCrossEncoder:
    """Local ONNX cross-encoder wrapper backed by fastembed.TextCrossEncoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        cache_dir: Optional[str] = None,
        threads: Optional[int] = None,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=threads,
        )

    def score(self, query: str, documents: Sequence[str]) -> List[float]:
        if not documents:
            return []
        return [float(s) for s in self._model.rerank(query, list(documents))]


@dataclass(frozen=True)
class RerankedHit:
    parent_id: str
    chunk_id: str
    doc_id: str
    section_path: str
    rerank_score: float
    rrf_rank: int
    rrf_score: float
    dense_rank: Optional[int]
    sparse_rank: Optional[int]


def rerank_hits(
    query: str,
    candidates: Sequence[FusedHit],
    text_lookup: Callable[[FusedHit], str],
    scorer: CrossEncoderScorer,
    top_k: int = 10,
) -> List[RerankedHit]:
    """Re-score Stage-1 Hybrid candidates with a cross-encoder; tie-break by Stage-1 RRF rank."""
    if top_k <= 0 or not candidates:
        return []

    documents = [text_lookup(hit) for hit in candidates]
    scores = scorer.score(query, documents)
    if len(scores) != len(candidates):
        raise ValueError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates."
        )

    scored = [
        (rrf_rank, hit, float(score))
        for rrf_rank, (hit, score) in enumerate(zip(candidates, scores), start=1)
    ]
    scored.sort(key=lambda item: (-item[2], item[0], item[1].parent_id))

    return [
        RerankedHit(
            parent_id=hit.parent_id,
            chunk_id=hit.chunk_id,
            doc_id=hit.doc_id,
            section_path=hit.section_path,
            rerank_score=score,
            rrf_rank=rrf_rank,
            rrf_score=hit.rrf_score,
            dense_rank=hit.dense_rank,
            sparse_rank=hit.sparse_rank,
        )
        for rrf_rank, hit, score in scored[:top_k]
    ]