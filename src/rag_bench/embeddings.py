import hashlib
from pathlib import Path
from typing import Protocol, Sequence
import numpy as np

from rag_bench.chunking import ChildChunk

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    model_name: str

    def embed_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...

class BGEEmbedder:
    """Local ONNX embedder via FastEmbed for BGE models (no PyTorch required)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        query_prefix: str = BGE_QUERY_PREFIX,
    ) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.query_prefix = query_prefix
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecs = list(self._model.embed(list(texts), batch_size=batch_size))
        return np.vstack(vecs).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec = next(self._model.embed([prefixed]))
        return np.asarray(vec, dtype=np.float32)

def compute_corpus_fingerprint(model_name: str, chunks: Sequence[ChildChunk]) -> str:
    """Deterministic SHA-256 fingerprint of model + ordered child chunks."""
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    hasher.update(b"\x00")
    for chunk in chunks:
        hasher.update(chunk.child_id.encode("utf-8"))
        hasher.update(b"\x1f")
        hasher.update(chunk.text.encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()[:16]


def load_or_compute_embeddings(
    chunks: Sequence[ChildChunk],
    embedder: Embedder,
    cache_dir: Path = Path("data/cache"),
    batch_size: int = 64,
) -> tuple[np.ndarray, bool]:
    """
    Load cached embeddings from disk if fingerprint matches; otherwise embed and cache.
    Returns (embeddings_matrix, cache_hit).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = compute_corpus_fingerprint(embedder.model_name, chunks)
    cache_path = cache_dir / f"emb_{fingerprint}.npy"

    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(chunks):
            return np.asarray(cached, dtype=np.float32), True

    embeddings = embedder.embed_passages(
        [c.text for c in chunks],
        batch_size=batch_size,
    )
    np.save(cache_path, embeddings)
    return embeddings, False