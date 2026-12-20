import argparse
from pathlib import Path
import time

from rag_bench.bm25_index import BM25Index
from rag_bench.chunking import CHUNKING_STRATEGIES, DEFAULT_STRATEGY
from rag_bench.embeddings import BGEEmbedder, DEFAULT_MODEL_NAME, load_or_compute_embeddings
from rag_bench.hybrid import HybridRetriever
from rag_bench.ingest import ingest_corpus
from rag_bench.numpy_index import NumpyCosineIndex


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Dense, BM25, and Hybrid RRF retrieval on the Markdown corpus."
    )
    parser.add_argument("query", type=str, help="Natural language or symbol query.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw/fastapi_repo/docs/en/docs"),
    )
    parser.add_argument(
        "--strategy",
        choices=list(CHUNKING_STRATEGIES.keys()),
        default=DEFAULT_STRATEGY,
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    docs, dupes, parents, children = ingest_corpus(args.corpus, strategy=args.strategy)
    t_ingest = (time.perf_counter() - t0) * 1000

    embedder = BGEEmbedder(model_name=args.model)
    t1 = time.perf_counter()
    embeddings, cache_hit = load_or_compute_embeddings(children, embedder)
    t_embed = (time.perf_counter() - t1) * 1000

    dense_idx = NumpyCosineIndex(children, embeddings)
    sparse_idx = BM25Index(children)
    retriever = HybridRetriever(dense_idx, sparse_idx, embedder)

    t2 = time.perf_counter()
    dense_hits, sparse_hits, fused_hits = retriever.search(args.query, top_k=args.top_k)
    t_query = (time.perf_counter() - t2) * 1000

    cache_label = "CACHE HIT" if cache_hit else "COMPUTED"
    print(f"Corpus: {len(docs)} docs ({dupes} dupes) | {len(parents)} parents | {len(children)} children")
    print(f"Timing: ingest={t_ingest:.1f}ms | embed({cache_label})={t_embed:.1f}ms | query={t_query:.1f}ms")
    print(f"Query : {args.query}\n")

    print("--- DENSE (BGE + NumPy Cosine) ---")
    for i, h in enumerate(dense_hits, 1):
        print(f"  {i}. [{h.score:.4f}] {h.doc_id} | {h.section_path} ({h.parent_id})")

    print("\n--- SPARSE (BM25Okapi) ---")
    for i, h in enumerate(sparse_hits, 1):
        print(f"  {i}. [{h.score:.4f}] {h.doc_id} | {h.section_path} ({h.parent_id})")

    print("\n--- HYBRID (RRF k=60) ---")
    for i, h in enumerate(fused_hits, 1):
        d_r = f"D#{h.dense_rank}" if h.dense_rank else "D--"
        s_r = f"S#{h.sparse_rank}" if h.sparse_rank else "S--"
        print(f"  {i}. [{h.rrf_score:.5f} | {d_r} {s_r}] {h.doc_id} | {h.section_path} ({h.parent_id})")


if __name__ == "__main__":
    main()