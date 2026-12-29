from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class GoldenQuery:
    id: str
    category: str
    query: str
    expected_sources: tuple[str, ...]


@dataclass(frozen=True)
class QueryScore:
    query_id: str
    category: str
    hit_at_1: float
    hit_at_5: float
    mrr_at_5: float
    recall_at_10: float
    first_relevant_rank: int | None
    latency_ms: float


def normalize_source_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def load_golden_queries(path: Path) -> list[GoldenQuery]:
    queries: list[GoldenQuery] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            expected = tuple(normalize_source_path(p) for p in item["expected_sources"])
            if not expected:
                raise ValueError(f"Line {line_no}: expected_sources must not be empty")
            queries.append(
                GoldenQuery(
                    id=str(item["id"]),
                    category=str(item["category"]),
                    query=str(item["query"]),
                    expected_sources=expected,
                )
            )
    return queries


def score_ranking(
    query: GoldenQuery,
    retrieved_sources: Sequence[str],
    latency_ms: float,
) -> QueryScore:
    expected = set(query.expected_sources)
    normalized = [normalize_source_path(src) for src in retrieved_sources]

    first_rank: int | None = None
    for idx, src in enumerate(normalized, start=1):
        if src in expected:
            first_rank = idx
            break

    hit_at_1 = 1.0 if (first_rank is not None and first_rank <= 1) else 0.0
    hit_at_5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
    mrr_at_5 = (1.0 / first_rank) if (first_rank is not None and first_rank <= 5) else 0.0

    matched_top_10 = {src for src in normalized[:10] if src in expected}
    recall_at_10 = len(matched_top_10) / len(expected)

    return QueryScore(
        query_id=query.id,
        category=query.category,
        hit_at_1=hit_at_1,
        hit_at_5=hit_at_5,
        mrr_at_5=mrr_at_5,
        recall_at_10=recall_at_10,
        first_relevant_rank=first_rank,
        latency_ms=latency_ms,
    )


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[rank]


def aggregate_scores(scores: Iterable[QueryScore]) -> dict[str, float]:
    items = list(scores)
    if not items:
        return {
            "count": 0,
            "hit_at_1": 0.0,
            "hit_at_5": 0.0,
            "mrr_at_5": 0.0,
            "recall_at_10": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
        }
    n = len(items)
    latencies = [s.latency_ms for s in items]
    return {
        "count": n,
        "hit_at_1": sum(s.hit_at_1 for s in items) / n,
        "hit_at_5": sum(s.hit_at_5 for s in items) / n,
        "mrr_at_5": sum(s.mrr_at_5 for s in items) / n,
        "recall_at_10": sum(s.recall_at_10 for s in items) / n,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
    }

def ndcg_at_k(
    ranked_docs: Sequence[str],
    expected_sources: Sequence[str],
    k: int = 10,
) -> float:
    """Binary-relevance NDCG@k with per-document deduplication (matches Recall@k)."""
    if k <= 0 or not expected_sources:
        return 0.0
    expected = set(expected_sources)
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if doc_id in expected and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc_id)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0