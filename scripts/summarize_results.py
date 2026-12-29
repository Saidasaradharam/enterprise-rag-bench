from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    results_dir = Path("results")
    eval_rows = []
    pg_snapshots = []

    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "summary" in data:
            meta = data.get("metadata", {})
            stage = "reranked" if "reranked" in data["summary"] else "hybrid"
            m = data["summary"][stage]
            eval_rows.append(
                (
                    path.stem,
                    int(meta.get("num_queries", m.get("count", 0))),
                    stage,
                    m["hit_at_1"] * 100,
                    m["hit_at_5"] * 100,
                    m["mrr_at_5"],
                    m["recall_at_10"] * 100,
                    m["p50_ms"],
                    m["p95_ms"],
                )
            )
        elif "hnsw_sweep" in data:
            pg_snapshots.append((path.stem, data))

    if eval_rows:
        print("## Retrieval & Reranking Ablation Results\n")
        print("| Snapshot | N | Stage | Hit@1 | Hit@5 | MRR@5 | Rec@10 | p50 ms | p95 ms |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, n, stage, h1, h5, mrr, r10, p50, p95 in eval_rows:
            print(
                f"| `{name}` | {n} | {stage} | {h1:.1f}% | {h5:.1f}% | "
                f"{mrr:.3f} | {r10:.1f}% | {p50:.1f} | {p95:.1f} |"
            )

    for name, data in pg_snapshots:
        meta = data.get("metadata", {})
        print(f"\n## pgvector HNSW Recall Benchmark (`{name}`, v{meta.get('pgvector_version', '?')})\n")
        print("| Mode | ef_search | Filter | iterative_scan | Recall@10 | p50 ms | p95 ms | Short |")
        print("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for row in data.get("hnsw_sweep", []):
            print(
                f"| hnsw | {row['ef_search']} | none | default | "
                f"{row['recall_at_k'] * 100:.1f}% | {row['p50_ms']:.2f} | {row['p95_ms']:.2f} | {row['short_results']} |"
            )
        ex = data.get("pg_exact")
        if ex:
            print(
                f"| pg_exact_seq | - | none | - | "
                f"{ex['recall_at_k'] * 100:.1f}% | {ex['p50_ms']:.2f} | {ex['p95_ms']:.2f} | {ex['short_results']} |"
            )
        for row in data.get("filtered_sweep", []):
            flt = f"doc_type={row['doc_type']}" if row["doc_type"] else "exclude_rn=True"
            print(
                f"| hnsw | {row['ef_search']} | `{flt}` | `{row['iterative_scan']}` | "
                f"{row['recall_at_k'] * 100:.1f}% | {row['p50_ms']:.2f} | {row['p95_ms']:.2f} | {row['short_results']} |"
            )


if __name__ == "__main__":
    main()