import re
from typing import Dict, List, Sequence
import numpy as np
from rank_bm25 import BM25Okapi

from rag_bench.chunking import ChildChunk
from rag_bench.numpy_index import SearchHit

LEGACY_TOKEN_RE = re.compile(r"[a-z0-9_]+")
DOTTED_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*")
VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)+)$")

# High-frequency prose words only; keeps code/API terms like get, post, yield, form, return, not, none.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "how", "i", "in", "into", "is", "it", "its", "my", "of",
        "on", "or", "our", "should", "that", "the", "their", "these", "this",
        "those", "to", "use", "using", "was", "we", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
    }
)


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = False,
    preserve_versions: bool = False,
) -> List[str]:
    """Lowercase code-aware tokenizer preserving identifiers, versions, and numeric codes."""
    lowered = text.lower()
    if not preserve_versions:
        tokens = LEGACY_TOKEN_RE.findall(lowered)
    else:
        tokens = []
        for raw in DOTTED_TOKEN_RE.findall(lowered):
            ver_match = VERSION_RE.match(raw)
            if ver_match:
                tokens.append(ver_match.group(1))
            elif "." in raw:
                tokens.append(raw)
                tokens.extend(part for part in raw.split(".") if part)
            else:
                tokens.append(raw)

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def _index_text(chunk: ChildChunk, include_section_path: bool) -> str:
    if (
        include_section_path
        and chunk.section_path
        and chunk.section_path not in ("Root", "Fixed")
    ):
        return f"{chunk.section_path}\n{chunk.text}"
    return chunk.text


class BM25Index:
    """Sparse lexical index over ChildChunks using BM25Okapi."""

    def __init__(
        self,
        chunks: Sequence[ChildChunk],
        *,
        remove_stopwords: bool = False,
        preserve_versions: bool = False,
        include_section_path: bool = False,
    ) -> None:
        self.chunks: List[ChildChunk] = list(chunks)
        self.remove_stopwords = remove_stopwords
        self.preserve_versions = preserve_versions
        self.include_section_path = include_section_path
        if not self.chunks:
            self._bm25 = None
            return
        corpus_tokens = [
            tokenize(
                _index_text(c, self.include_section_path),
                remove_stopwords=self.remove_stopwords,
                preserve_versions=self.preserve_versions,
            )
            for c in self.chunks
        ]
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

        q_tokens = tokenize(
            query,
            remove_stopwords=self.remove_stopwords,
            preserve_versions=self.preserve_versions,
        )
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