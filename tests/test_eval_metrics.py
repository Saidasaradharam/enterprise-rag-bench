from rag_bench.eval_metrics import GoldenQuery, aggregate_scores, score_ranking


def test_score_ranking_penalizes_duplicate_noise_before_relevant_doc():
    q = GoldenQuery(
        id="q02",
        category="tutorial",
        query="validation errors 422",
        expected_sources=("tutorial/handling-errors.md",),
    )
    retrieved = [
        "release-notes.md",
        "release-notes.md",
        "release-notes.md",
        r"tutorial\handling-errors.md",
    ]
    score = score_ranking(q, retrieved, latency_ms=14.5)
    assert score.first_relevant_rank == 4
    assert score.hit_at_1 == 0.0
    assert score.hit_at_5 == 1.0
    assert score.mrr_at_5 == 0.25
    assert score.recall_at_10 == 1.0


def test_score_ranking_partial_recall_with_multiple_expected_sources():
    q = GoldenQuery(
        id="q14",
        category="tutorial",
        query="query params",
        expected_sources=("tutorial/query-params-str-validations.md", "tutorial/query-params.md"),
    )
    retrieved = ["tutorial/query-params.md", "tutorial/body.md"]
    score = score_ranking(q, retrieved, latency_ms=10.0)
    assert score.hit_at_1 == 1.0
    assert score.mrr_at_5 == 1.0
    assert score.recall_at_10 == 0.5


def test_score_ranking_miss_returns_zeros():
    q = GoldenQuery(
        id="q01",
        category="exact_api",
        query="oauth2 scopes",
        expected_sources=("advanced/security/oauth2-scopes.md",),
    )
    score = score_ranking(q, ["tutorial/body.md"], latency_ms=8.0)
    assert score.first_relevant_rank is None
    assert score.hit_at_1 == 0.0
    assert score.hit_at_5 == 0.0
    assert score.mrr_at_5 == 0.0
    assert score.recall_at_10 == 0.0


def test_aggregate_scores_computes_means_and_percentiles():
    q = GoldenQuery("q1", "tutorial", "x", ("a.md",))
    scores = [
        score_ranking(q, ["a.md"], 10.0),
        score_ranking(q, ["b.md", "a.md"], 20.0),
    ]
    agg = aggregate_scores(scores)
    assert agg["count"] == 2
    assert agg["hit_at_1"] == 0.5
    assert agg["hit_at_5"] == 1.0
    assert agg["mrr_at_5"] == 0.75
    assert agg["p50_ms"] == 10.0
    assert agg["p95_ms"] == 20.0