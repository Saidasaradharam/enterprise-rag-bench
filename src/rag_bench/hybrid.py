from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from rag_bench.bm25_index import BM25Index
from rag_bench.embeddings import Embedder
from rag_bench.numpy_index import NumpyCosineIndex, SearchHit


@dataclass(frozen=True)
class FusedHit:
    parent_id: str
    chunk_id: str
    doc_id: str
    section_path: str
    rrf_score: float
    dense_rank: Optional[int]
    sparse_rank: Optional[int]
    dense_score: Optional[float]
    sparse_score: Optional[float]


def reciprocal_rank_fusion(
    dense_hits: Sequence[SearchHit],
    sparse_hits: Sequence[SearchHit],
    top_k: int = 5,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> List[FusedHit]:
    """Fuse dense and sparse parent-level rankings using weighted Reciprocal Rank Fusion."""
    if top_k <= 0:
        return []
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    accum: Dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        entry = accum.setdefault(
            hit.parent_id,
            {
                "hit": hit,
                "rrf_score": 0.0,
                "dense_rank": None,
                "sparse_rank": None,
                "dense_score": None,
                "sparse_score": None,
            },
        )
        entry["rrf_score"] += dense_weight / (rrf_k + rank)
        entry["dense_rank"] = rank
        entry["dense_score"] = hit.score

    for rank, hit in enumerate(sparse_hits, start=1):
        entry = accum.setdefault(
            hit.parent_id,
            {
                "hit": hit,
                "rrf_score": 0.0,
                "dense_rank": None,
                "sparse_rank": None,
                "dense_score": None,
                "sparse_score": None,
            },
        )
        entry["rrf_score"] += sparse_weight / (rrf_k + rank)
        entry["sparse_rank"] = rank
        entry["sparse_score"] = hit.score

    ranked = sorted(
        accum.values(),
        key=lambda e: (-e["rrf_score"], e["hit"].parent_id),
    )[:top_k]

    return [
        FusedHit(
            parent_id=e["hit"].parent_id,
            chunk_id=e["hit"].chunk_id,
            doc_id=e["hit"].doc_id,
            section_path=e["hit"].section_path,
            rrf_score=float(e["rrf_score"]),
            dense_rank=e["dense_rank"],
            sparse_rank=e["sparse_rank"],
            dense_score=e["dense_score"],
            sparse_score=e["sparse_score"],
        )
        for e in ranked
    ]


class HybridRetriever:
    """Orchestrates Dense (NumPy cosine) + Sparse (BM25) + RRF parent retrieval."""

    def __init__(
        self,
        dense_index: NumpyCosineIndex,
        sparse_index: BM25Index,
        embedder: Embedder,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.dense_index = dense_index
        self.sparse_index = sparse_index
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_parents: int = 20,
        child_pool: int = 50,
    ) -> tuple[List[SearchHit], List[SearchHit], List[FusedHit]]:
        """Run dense, sparse, and RRF retrieval; returns (dense_hits, sparse_hits, fused_hits)."""
        q_vec = self.embedder.embed_query(query)
        dense_hits = self.dense_index.search_parents(
            q_vec,
            top_k_parents=candidate_parents,
            child_pool=child_pool,
        )
        sparse_hits = self.sparse_index.search_parents(
            query,
            top_k_parents=candidate_parents,
            child_pool=child_pool,
        )
        fused_hits = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            top_k=top_k,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
        )
        return dense_hits[:top_k], sparse_hits[:top_k], fused_hits