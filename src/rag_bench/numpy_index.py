from dataclasses import dataclass
from typing import Dict, List, Sequence
import numpy as np

from rag_bench.chunking import ChildChunk


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    parent_id: str
    doc_id: str
    section_path: str
    score: float


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization to unit length (safe for zero vectors)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / max(float(norm), eps)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms


class NumpyCosineIndex:
    """Exact brute-force cosine similarity index in pure NumPy (HNSW ground-truth baseline)."""

    def __init__(self, chunks: Sequence[ChildChunk], embeddings: np.ndarray) -> None:
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"embeddings must be 2D (N, D), got {matrix.shape}")
        if len(chunks) != matrix.shape[0]:
            raise ValueError(
                f"Chunk count ({len(chunks)}) != embedding rows ({matrix.shape[0]})"
            )
        self.chunks: List[ChildChunk] = list(chunks)
        self.matrix: np.ndarray = l2_normalize(matrix)
        self.dim: int = matrix.shape[1]

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchHit]:
        """Return top-k child chunks ranked by cosine similarity."""
        if top_k <= 0 or not self.chunks:
            return []

        q = l2_normalize(np.asarray(query_embedding, dtype=np.float32))
        if q.ndim != 1 or q.shape[0] != self.dim:
            raise ValueError(f"Expected query shape ({self.dim},), got {q.shape}")

        scores = self.matrix @ q
        k = min(top_k, len(self.chunks))

        if k == len(self.chunks):
            top_indices = np.argsort(scores)[::-1]
        else:
            candidate_idx = np.argpartition(scores, -k)[-k:]
            top_indices = candidate_idx[np.argsort(scores[candidate_idx])[::-1]]

        return [
            SearchHit(
                chunk_id=self.chunks[i].child_id,
                parent_id=self.chunks[i].parent_id,
                doc_id=self.chunks[i].doc_id,
                section_path=self.chunks[i].section_path,
                score=float(scores[i]),
            )
            for i in top_indices
        ]

    def search_parents(
        self,
        query_embedding: np.ndarray,
        top_k_parents: int = 5,
        child_pool: int = 25,
    ) -> List[SearchHit]:
        """Search child chunks and collapse to top unique parents (max-score pooling)."""
        child_hits = self.search(
            query_embedding, top_k=max(child_pool, top_k_parents)
        )
        best_by_parent: Dict[str, SearchHit] = {}
        for hit in child_hits:
            if hit.parent_id not in best_by_parent:
                best_by_parent[hit.parent_id] = hit
                if len(best_by_parent) == top_k_parents:
                    break
        return list(best_by_parent.values())