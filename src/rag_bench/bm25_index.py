import re
from typing import Dict, List, Sequence
import numpy as np
from rank_bm25 import BM25Okapi

from rag_bench.chunking import ChildChunk
from rag_bench.numpy_index import SearchHit

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> List[str]:
    """Lowercase code-aware tokenizer preserving identifiers and numeric codes."""
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Sparse lexical index over ChildChunks using BM25Okapi."""

    def __init__(self, chunks: Sequence[ChildChunk]) -> None:
        self.chunks: List[ChildChunk] = list(chunks)
        if not self.chunks:
            self._bm25 = None
            return
        corpus_tokens = [tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus_tokens)
        # Guard against rank_bm25 leaving exact-50% DF terms at IDF == 0.0
        floor = max(self._bm25.epsilon * self._bm25.average_idf, 1e-6)
        for term, val in self._bm25.idf.items():
            if val <= 0.0:
                self._bm25.idf[term] = floor

    def search(self, query: str, top_k: int = 5) -> List[SearchHit]:
        """Return top-k positive-scoring child chunks ranked by BM25."""
        if top_k <= 0 or not self.chunks or self._bm25 is None:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        positive_idx = np.flatnonzero(scores > 0.0)
        if positive_idx.size == 0:
            return []

        k = min(top_k, positive_idx.size)
        pos_scores = scores[positive_idx]
        if k == positive_idx.size:
            order = np.argsort(pos_scores)[::-1]
        else:
            cand = np.argpartition(pos_scores, -k)[-k:]
            order = cand[np.argsort(pos_scores[cand])[::-1]]

        top_indices = positive_idx[order]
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
        query: str,
        top_k_parents: int = 5,
        child_pool: int = 25,
    ) -> List[SearchHit]:
        """Search child chunks and collapse to top unique parents (max-score pooling)."""
        child_hits = self.search(query, top_k=max(child_pool, top_k_parents))
        best_by_parent: Dict[str, SearchHit] = {}
        for hit in child_hits:
            if hit.parent_id not in best_by_parent:
                best_by_parent[hit.parent_id] = hit
                if len(best_by_parent) == top_k_parents:
                    break
        return list(best_by_parent.values())