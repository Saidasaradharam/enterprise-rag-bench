from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np

from rag_bench.chunking import DEFAULT_STRATEGY
from rag_bench.doc_type import classify_doc_type
from rag_bench.embeddings import BGEEmbedder, DEFAULT_MODEL_NAME, load_or_compute_embeddings
from rag_bench.eval_metrics import load_golden_queries, percentile
from rag_bench.ingest import ingest_corpus
from rag_bench.numpy_index import NumpyCosineIndex
from rag_bench.pg_store import PgVectorStore


def _recall_at_k(retrieved_ids: List[str], exact_ids: List[str]) -> float:
    if not exact_ids:
        return 1.0
    return len(set(retrieved_ids) & set(exact_ids)) / len(exact_ids)


def _run_sweep_case(
    store: PgVectorStore,
    q_vecs: List[np.ndarray],
    exact_sets: List[List[str]],
    *,
    top_k: int,
    ef_search: int,
    doc_type: Optional[str] = None,
    exclude_release_notes: bool = False,
    iterative_scan: Optional[str] = None,
    exact: bool = False,
) -> Dict[str, object]:
    # Warm-up query to avoid cold plan/buffer bias
    store.search_children(
        q_vecs[0],
        top_k=top_k,
        ef_search=ef_search,
        doc_type=doc_type,
        exclude_release_notes=exclude_release_notes,
        iterative_scan=iterative_scan,
        exact=exact,
    )

    recalls: List[float] = []
    latencies: List[float] = []
    short_results = 0

    for vec, gt in zip(q_vecs, exact_sets):
        t0 = time.perf_counter()
        hits = store.search_children(
            vec,
            top_k=top_k,
            ef_search=ef_search,
            doc_type=doc_type,
            exclude_release_notes=exclude_release_notes,
            iterative_scan=iterative_scan,
            exact=exact,
        )
        latencies.append((time.perf_counter() - t0) * 1000)
        if len(hits) < top_k:
            short_results += 1
        recalls.append(_recall_at_k([h.chunk_id for h in hits], gt))

    return {
        "ef_search": ef_search,
        "exact": exact,
        "doc_type": doc_type,
        "exclude_release_notes": exclude_release_notes,
        "iterative_scan": iterative_scan or "default",
        "recall_at_k": round(float(np.mean(recalls)), 4),
        "p50_ms": round(percentile(latencies, 50), 2),
        "p95_ms": round(percentile(latencies, 95), 2),
        "short_results": short_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upsert corpus into pgvector and benchmark HNSW Recall@10 vs exact NumPy."
    )
    parser.add_argument(
        "--dsn",
        type=str,
        default=os.getenv("DATABASE_URL", "postgresql://rag:ragpass@localhost:5432/rag_bench"),
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/fastapi_repo/docs/en/docs"))
    parser.add_argument("--queries", type=Path, default=Path("eval/golden_queries.jsonl"))
    parser.add_argument("--strategy", type=str, default=DEFAULT_STRATEGY)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--ef-values", type=int, nargs="+", default=[10, 40, 100, 200])
    parser.add_argument("--out", type=Path, default=Path("results/milestone4_pgvector_bench.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    docs, dupes, parents, children = ingest_corpus(args.corpus, strategy=args.strategy)
    t_ingest_ms = (time.perf_counter() - t0) * 1000

    embedder = BGEEmbedder(model_name=args.model)
    embeddings, cache_hit = load_or_compute_embeddings(children, embedder)
    dim = int(embeddings.shape[1])

    queries = load_golden_queries(args.queries)
    q_vecs = [np.asarray(embedder.embed_query(q.query), dtype=np.float32).reshape(-1) for q in queries]

    # Ground truth: exact NumPy cosine similarity
    np_full = NumpyCosineIndex(children, embeddings)
    exact_full = [[h.chunk_id for h in np_full.search(v, top_k=args.top_k)] for v in q_vecs]

    tut_idx = [i for i, c in enumerate(children) if classify_doc_type(c.doc_id) == "tutorial"]
    np_tut = NumpyCosineIndex([children[i] for i in tut_idx], embeddings[tut_idx])
    exact_tut = [[h.chunk_id for h in np_tut.search(v, top_k=args.top_k)] for v in q_vecs]

    no_rn_idx = [i for i, c in enumerate(children) if classify_doc_type(c.doc_id) != "release_notes"]
    np_no_rn = NumpyCosineIndex([children[i] for i in no_rn_idx], embeddings[no_rn_idx])
    exact_no_rn = [[h.chunk_id for h in np_no_rn.search(v, top_k=args.top_k)] for v in q_vecs]

    with PgVectorStore(args.dsn, embedding_dim=dim) as store:
        store.init_schema()
        tu0 = time.perf_counter()
        store.upsert_corpus(parents, children, embeddings)
        t_upsert_ms = (time.perf_counter() - tu0) * 1000
        counts = store.counts()
        has_iter = store.supports_iterative_scan()
        print(
            f"pgvector {store.pgvector_version_str()} (iterative_scan={has_iter}) | "
            f"docs={counts['docs']} parents={counts['parents']} children={counts['children']} | "
            f"ingest={t_ingest_ms:.0f}ms upsert={t_upsert_ms:.0f}ms embed_cache={cache_hit}"
        )

        hnsw_sweep = [
            _run_sweep_case(store, q_vecs, exact_full, top_k=args.top_k, ef_search=ef)
            for ef in args.ef_values
        ]
        exact_pg = _run_sweep_case(
            store, q_vecs, exact_full, top_k=args.top_k, ef_search=40, exact=True
        )

        filtered_sweep = [
            _run_sweep_case(
                store, q_vecs, exact_tut, top_k=args.top_k, ef_search=40,
                doc_type="tutorial", iterative_scan="off",
            ),
            _run_sweep_case(
                store, q_vecs, exact_no_rn, top_k=args.top_k, ef_search=40,
                exclude_release_notes=True, iterative_scan="off",
            ),
        ]
        if has_iter:
            filtered_sweep.extend([
                _run_sweep_case(
                    store, q_vecs, exact_tut, top_k=args.top_k, ef_search=40,
                    doc_type="tutorial", iterative_scan="relaxed_order",
                ),
                _run_sweep_case(
                    store, q_vecs, exact_no_rn, top_k=args.top_k, ef_search=40,
                    exclude_release_notes=True, iterative_scan="relaxed_order",
                ),
            ])

        print("\nHNSW Unfiltered Sweep (vs Exact NumPy Top-10)")
        print(f"{'Mode':<18} {'ef':>5} {'Rec@10':>8} {'p50 ms':>8} {'p95 ms':>8} {'Short':>6}")
        print("-" * 58)
        for row in hnsw_sweep:
            print(
                f"{'hnsw':<18} {row['ef_search']:>5} "
                f"{row['recall_at_k'] * 100:>7.1f}% {row['p50_ms']:>8.2f} "
                f"{row['p95_ms']:>8.2f} {row['short_results']:>6}"
            )
        print(
            f"{'pg_exact_seq':<18} {'-':>5} "
            f"{exact_pg['recall_at_k'] * 100:>7.1f}% {exact_pg['p50_ms']:>8.2f} "
            f"{exact_pg['p95_ms']:>8.2f} {exact_pg['short_results']:>6}"
        )

        print("\nFiltered HNSW (ef_search=40)")
        print(f"{'Filter':<24} {'iter_scan':<15} {'Rec@10':>8} {'p50 ms':>8} {'Short':>6}")
        print("-" * 66)
        for row in filtered_sweep:
            flt = f"doc_type={row['doc_type']}" if row["doc_type"] else "exclude_rn=True"
            print(
                f"{flt:<24} {row['iterative_scan']:<15} "
                f"{row['recall_at_k'] * 100:>7.1f}% {row['p50_ms']:>8.2f} {row['short_results']:>6}"
            )

        payload = {
            "metadata": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "pgvector_version": store.pgvector_version_str(),
                "iterative_scan_supported": has_iter,
                "num_docs": len(docs),
                "num_dupes": dupes,
                "num_parents": len(parents),
                "num_children": len(children),
                "num_queries": len(queries),
                "top_k": args.top_k,
                "upsert_ms": round(t_upsert_ms, 2),
                "embedding_dim": dim,
                "model": args.model,
            },
            "hnsw_sweep": hnsw_sweep,
            "pg_exact": exact_pg,
            "filtered_sweep": filtered_sweep,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved snapshot to {args.out}")


if __name__ == "__main__":
    main()