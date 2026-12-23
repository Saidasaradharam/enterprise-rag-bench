from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from rag_bench.bm25_index import BM25Index
from rag_bench.chunking import CHUNKING_STRATEGIES, DEFAULT_STRATEGY
from rag_bench.doc_type import classify_doc_type
from rag_bench.embeddings import BGEEmbedder, DEFAULT_MODEL_NAME, load_or_compute_embeddings
from rag_bench.eval_metrics import (
    QueryScore,
    aggregate_scores,
    load_golden_queries,
    score_ranking,
)
from rag_bench.hybrid import HybridRetriever
from rag_bench.ingest import ingest_corpus
from rag_bench.numpy_index import NumpyCosineIndex

RETRIEVERS = ("dense", "bm25", "hybrid")


def _git_head(path: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:5.1f}%"


def _print_summary_table(title: str, summary: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"{'Retriever':<10} {'N':>4} {'Hit@1':>8} {'Hit@5':>8} {'MRR@5':>8} {'Rec@10':>8} {'p50 ms':>8} {'p95 ms':>8}")
    print("-" * 70)
    for name in RETRIEVERS:
        m = summary[name]
        print(
            f"{name:<10} {int(m['count']):>4} "
            f"{_fmt_pct(m['hit_at_1']):>8} "
            f"{_fmt_pct(m['hit_at_5']):>8} "
            f"{m['mrr_at_5']:>8.3f} "
            f"{_fmt_pct(m['recall_at_10']):>8} "
            f"{m['p50_ms']:>8.1f} "
            f"{m['p95_ms']:>8.1f}"
        )


def _print_category_table(by_category: dict[str, dict[str, dict[str, float]]]) -> None:
    print("\nBreakdown by Category (MRR@5 | Hit@1)")
    print(f"{'Category':<14} {'N':>3} {'Dense':>16} {'BM25':>16} {'Hybrid':>16}")
    print("-" * 70)
    for category in sorted(by_category):
        cat_metrics = by_category[category]
        n = int(cat_metrics["hybrid"]["count"])
        cols = [
            f"{cat_metrics[r]['mrr_at_5']:.3f} ({_fmt_pct(cat_metrics[r]['hit_at_1']).strip()})"
            for r in RETRIEVERS
        ]
        print(f"{category:<14} {n:>3} {cols[0]:>16} {cols[1]:>16} {cols[2]:>16}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Dense, BM25, and Hybrid RRF retrieval on a golden query set."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("eval/golden_queries.jsonl"),
    )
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
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-parents", type=int, default=20)
    parser.add_argument(
        "--bm25-clean",
        action="store_true",
        help="Enable BM25 stopword removal and atomic version tokenization.",
    )
    parser.add_argument(
        "--bm25-headings",
        action="store_true",
        help="Include cleaned Markdown section_path in BM25 indexing.",
    )
    parser.add_argument(
        "--exclude-release-notes",
        action="store_true",
        help="Pre-filter doc_type == release_notes before building Dense/BM25 indexes.",
    )
    parser.add_argument(
        "--release-notes-weight",
        type=float,
        default=1.0,
        help="Multiplier applied to release_notes RRF scores (e.g. 0.5 for soft down-weighting).",
    )
    parser.add_argument(
        "--max-per-doc",
        type=int,
        default=None,
        help="Cap max Hybrid results returned from any single doc_id (e.g. 1).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write full JSON evaluation snapshot.",
    )
    parser.add_argument(
        "--show-misses",
        action="store_true",
        help="Print diagnostic details for queries where Hybrid did not rank an expected doc #1.",
    )
    args = parser.parse_args()

    if args.top_k < 10:
        parser.error("--top-k must be >= 10 to compute Recall@10.")

    queries = load_golden_queries(args.queries)
    if not queries:
        parser.error(f"No queries found in {args.queries}")

    t0 = time.perf_counter()
    docs, dupes, parents, children = ingest_corpus(args.corpus, strategy=args.strategy)
    t_ingest = (time.perf_counter() - t0) * 1000

    embedder = BGEEmbedder(model_name=args.model)
    t1 = time.perf_counter()
    embeddings, cache_hit = load_or_compute_embeddings(children, embedder)
    t_embed = (time.perf_counter() - t1) * 1000

    if args.exclude_release_notes:
        keep_idx = [
            i for i, c in enumerate(children)
            if classify_doc_type(c.doc_id) != "release_notes"
        ]
        index_children = [children[i] for i in keep_idx]
        index_embeddings = embeddings[keep_idx]
    else:
        index_children = children
        index_embeddings = embeddings

    indexed_parent_count = len({c.parent_id for c in index_children})

    doc_weight_fn = None
    if args.release_notes_weight != 1.0:
        rn_w = args.release_notes_weight
        doc_weight_fn = lambda d_id: rn_w if classify_doc_type(d_id) == "release_notes" else 1.0

    dense_idx = NumpyCosineIndex(index_children, index_embeddings)
    sparse_idx = BM25Index(
        index_children,
        remove_stopwords=args.bm25_clean,
        preserve_versions=args.bm25_clean,
        include_section_path=args.bm25_headings,
    )
    retriever = HybridRetriever(
        dense_idx,
        sparse_idx,
        embedder,
        max_per_doc=args.max_per_doc,
        doc_weight_fn=doc_weight_fn,
    )

    # Warm up ONNX runtime session so query #1 does not skew p95 latency
    retriever.search(
        queries[0].query,
        top_k=args.top_k,
        candidate_parents=args.candidate_parents,
    )

    scores_by_retriever: dict[str, list[QueryScore]] = {r: [] for r in RETRIEVERS}
    per_query_records: list[dict] = []
    short_hybrid_count = 0

    for q in queries:
        t_q = time.perf_counter()
        dense_hits, sparse_hits, fused_hits = retriever.search(
            q.query,
            top_k=args.top_k,
            candidate_parents=args.candidate_parents,
        )
        latency_ms = (time.perf_counter() - t_q) * 1000

        if len(fused_hits) < args.top_k:
            short_hybrid_count += 1

        ranked_docs = {
            "dense": [h.doc_id for h in dense_hits],
            "bm25": [h.doc_id for h in sparse_hits],
            "hybrid": [h.doc_id for h in fused_hits],
        }

        q_scores = {
            name: score_ranking(q, ranked_docs[name], latency_ms=latency_ms)
            for name in RETRIEVERS
        }
        for name in RETRIEVERS:
            scores_by_retriever[name].append(q_scores[name])

        per_query_records.append(
            {
                "id": q.id,
                "category": q.category,
                "query": q.query,
                "expected_sources": list(q.expected_sources),
                "latency_ms": round(latency_ms, 2),
                "hybrid_returned_count": len(fused_hits),
                "results": {
                    name: {
                        "first_relevant_rank": q_scores[name].first_relevant_rank,
                        "hit_at_1": q_scores[name].hit_at_1,
                        "hit_at_5": q_scores[name].hit_at_5,
                        "mrr_at_5": round(q_scores[name].mrr_at_5, 4),
                        "recall_at_10": round(q_scores[name].recall_at_10, 4),
                        "top_3": ranked_docs[name][:3],
                    }
                    for name in RETRIEVERS
                },
            }
        )

    summary = {name: aggregate_scores(scores_by_retriever[name]) for name in RETRIEVERS}

    grouped: dict[str, dict[str, list[QueryScore]]] = defaultdict(lambda: {r: [] for r in RETRIEVERS})
    for name in RETRIEVERS:
        for sc in scores_by_retriever[name]:
            grouped[sc.category][name].append(sc)

    by_category = {
        cat: {name: aggregate_scores(grouped[cat][name]) for name in RETRIEVERS}
        for cat in sorted(grouped)
    }

    cache_label = "CACHE HIT" if cache_hit else "COMPUTED"
    print(f"Corpus : {len(docs)} docs ({dupes} dupes) | {len(parents)} parents | {len(children)} children")
    print(f"Indexed: {indexed_parent_count} parents | {len(index_children)} children")
    print(
        f"Config : bm25_clean={args.bm25_clean} | bm25_headings={args.bm25_headings} | "
        f"exclude_rn={args.exclude_release_notes} | rn_weight={args.release_notes_weight} | "
        f"max_per_doc={args.max_per_doc} | cand_parents={args.candidate_parents}"
    )
    print(f"Queries: {len(queries)} ({args.queries}) | Strategy: {args.strategy} | Model: {args.model}")
    print(f"Setup  : ingest={t_ingest:.1f}ms | embed({cache_label})={t_embed:.1f}ms")

    _print_summary_table("Overall Retrieval Metrics", summary)
    _print_category_table(by_category)
    print("\nNote: Latency reflects combined HybridRetriever.search() (embed + Dense + BM25 + RRF).")

    if short_hybrid_count:
        print(
            f"Warning: {short_hybrid_count}/{len(queries)} queries returned fewer than "
            f"{args.top_k} Hybrid hits (try raising --candidate-parents)."
        )

    if args.show_misses:
        misses = [rec for rec in per_query_records if rec["results"]["hybrid"]["hit_at_1"] < 1.0]
        print(f"\nHybrid Hit@1 Misses ({len(misses)}/{len(queries)}):")
        for rec in misses:
            d_rank = rec["results"]["dense"]["first_relevant_rank"]
            s_rank = rec["results"]["bm25"]["first_relevant_rank"]
            h_rank = rec["results"]["hybrid"]["first_relevant_rank"]
            print(f"  [{rec['id']}] ({rec['category']}) {rec['query']}")
            print(f"       expected : {rec['expected_sources']}")
            print(f"       ranks    : Dense=#{d_rank or '-'} | BM25=#{s_rank or '-'} | Hybrid=#{h_rank or '-'}")
            print(f"       hybrid#1-3: {rec['results']['hybrid']['top_3']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "corpus_path": str(args.corpus),
                "corpus_commit": _git_head(args.corpus),
                "repo_commit": _git_head(Path(".")),
                "queries_path": str(args.queries),
                "strategy": args.strategy,
                "model": args.model,
                "top_k": args.top_k,
                "candidate_parents": args.candidate_parents,
                "bm25_clean": args.bm25_clean,
                "bm25_headings": args.bm25_headings,
                "exclude_release_notes": args.exclude_release_notes,
                "release_notes_weight": args.release_notes_weight,
                "max_per_doc": args.max_per_doc,
                "num_docs": len(docs),
                "num_parents": len(parents),
                "num_children": len(children),
                "num_indexed_parents": indexed_parent_count,
                "num_indexed_children": len(index_children),
                "num_queries": len(queries),
            },
            "summary": summary,
            "by_category": by_category,
            "per_query": per_query_records,
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved snapshot to {args.out}")


if __name__ == "__main__":
    main()