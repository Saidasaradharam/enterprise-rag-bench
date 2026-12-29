from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional
import uuid

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
import structlog

from rag_bench.bm25_index import BM25Index
from rag_bench.cache import SemanticCache, make_filter_key
from rag_bench.chunking import DEFAULT_STRATEGY
from rag_bench.doc_type import classify_doc_type
from rag_bench.embeddings import BGEEmbedder, DEFAULT_MODEL_NAME, load_or_compute_embeddings
from rag_bench.eval_metrics import percentile
from rag_bench.generation import ContextChunk, generate_answer
from rag_bench.hybrid import FusedHit, reciprocal_rank_fusion
from rag_bench.ingest import ingest_corpus
from rag_bench.numpy_index import NumpyCosineIndex, SearchHit
from rag_bench.reranker import (
    CrossEncoderScorer,
    DEFAULT_RERANKER_MODEL,
    FastEmbedCrossEncoder,
    rerank_hits,
)

logger = structlog.get_logger("rag_bench.api")


class MetricsTracker:
    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.cache_exact_hits = 0
        self.cache_semantic_hits = 0
        self.refusals_total = 0
        self.errors_total = 0
        self._latencies: Deque[float] = deque(maxlen=window)

    def record(self, latency_ms: float, cache_status: str, refused: bool) -> None:
        with self._lock:
            self.requests_total += 1
            if cache_status == "exact_hit":
                self.cache_exact_hits += 1
            elif cache_status == "semantic_hit":
                self.cache_semantic_hits += 1
            if refused:
                self.refusals_total += 1
            self._latencies.append(latency_ms)

    def record_error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            lats = list(self._latencies)
            total = self.requests_total
            hit_rate = (
                (self.cache_exact_hits + self.cache_semantic_hits) / total
                if total
                else 0.0
            )
            return {
                "requests_total": total,
                "cache_exact_hits": self.cache_exact_hits,
                "cache_semantic_hits": self.cache_semantic_hits,
                "cache_hit_rate": round(hit_rate, 4),
                "refusals_total": self.refusals_total,
                "errors_total": self.errors_total,
                "p50_ms": round(percentile(lats, 50), 2) if lats else 0.0,
                "p95_ms": round(percentile(lats, 95), 2) if lats else 0.0,
            }


@dataclass
class AppState:
    embedder: Any
    sparse_index: BM25Index
    dense_index: Optional[NumpyCosineIndex]
    parent_text_by_id: Dict[str, str]
    child_text_by_id: Dict[str, str]
    child_raw_by_id: Dict[str, str]
    cache: SemanticCache
    reranker: Optional[CrossEncoderScorer] = None
    pg_store: Any = None
    backend: str = "numpy"
    ef_search: int = 40
    iterative_scan: Optional[str] = "relaxed_order"
    rerank_pool: int = 20
    default_refusal_threshold: float = -1.5
    llm_api_key: Optional[str] = None
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_model: str = "gemini-2.5-flash"
    metrics: MetricsTracker = field(default_factory=MetricsTracker)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: Optional[str] = None
    exclude_release_notes: bool = False
    use_rerank: bool = True
    use_cache: bool = True
    refusal_threshold: Optional[float] = None


class CitationOut(BaseModel):
    chunk_id: str
    parent_id: str
    doc_id: str
    section_path: str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    trace_id: str
    query: str
    answer: str
    generation_mode: str
    refused: bool
    refusal_reason: Optional[str]
    top_rerank_score: Optional[float]
    valid_citations: List[str]
    invalid_citations: List[str]
    citations: List[CitationOut]
    cache_status: str
    cache_similarity: Optional[float]
    backend: str
    timings_ms: Dict[str, float]


def _filter_hits(
    hits: List[SearchHit],
    doc_type: Optional[str],
    exclude_release_notes: bool,
    limit: int,
) -> List[SearchHit]:
    out: List[SearchHit] = []
    seen_parents = set()
    for h in hits:
        dt = classify_doc_type(h.doc_id)
        if doc_type and dt != doc_type:
            continue
        if exclude_release_notes and dt == "release_notes":
            continue
        if h.parent_id in seen_parents:
            continue
        seen_parents.add(h.parent_id)
        out.append(h)
        if len(out) >= limit:
            break
    return out


def _format_text(section_path: str, text: str) -> str:
    if section_path and section_path not in ("Root", "Fixed"):
        return f"{section_path}\n{text}"
    return text


def _build_default_state() -> AppState:
    corpus_path = Path(os.getenv("CORPUS_PATH", "data/raw/fastapi_repo/docs/en/docs"))
    backend = os.getenv("RETRIEVAL_BACKEND", "numpy").lower()
    enable_reranker = os.getenv("ENABLE_RERANKER", "true").lower() in ("1", "true", "yes")
    rerank_model = os.getenv("RERANK_MODEL", DEFAULT_RERANKER_MODEL)
    rerank_pool = int(os.getenv("RERANK_POOL", "20"))
    refusal_threshold = float(os.getenv("REFUSAL_THRESHOLD", "-1.5"))
    ef_search = int(os.getenv("HNSW_EF_SEARCH", "40"))
    iter_scan = os.getenv("HNSW_ITERATIVE_SCAN", "relaxed_order") or None
    redis_url = os.getenv("REDIS_URL") or None
    sem_thresh = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92"))
    sem_ttl = int(os.getenv("SEMANTIC_CACHE_TTL_S", "3600"))

    _, _, parents, children = ingest_corpus(corpus_path, strategy=DEFAULT_STRATEGY)
    embedder = BGEEmbedder(model_name=DEFAULT_MODEL_NAME)
    embeddings, _ = load_or_compute_embeddings(children, embedder)

    sparse_index = BM25Index(children, remove_stopwords=True, preserve_versions=True)
    dense_index: Optional[NumpyCosineIndex] = None
    pg_store = None

    if backend == "pgvector":
        from rag_bench.pg_store import PgVectorStore

        dsn = os.getenv("DATABASE_URL", "postgresql://rag:ragpass@localhost:5432/rag_bench")
        try:
            store = PgVectorStore(dsn, embedding_dim=int(embeddings.shape[1]))
            store.init_schema()
            if store.counts()["children"] == 0:
                store.upsert_corpus(parents, children, embeddings)
            pg_store = store
        except Exception as exc:
            logger.warning("pgvector_fallback_to_numpy", error=str(exc))
            backend = "numpy"
            dense_index = NumpyCosineIndex(children, embeddings)
    else:
        backend = "numpy"
        dense_index = NumpyCosineIndex(children, embeddings)

    reranker = FastEmbedCrossEncoder(model_name=rerank_model) if enable_reranker else None
    cache = SemanticCache(
        redis_url=redis_url,
        similarity_threshold=sem_thresh,
        ttl_seconds=sem_ttl,
    )

    return AppState(
        embedder=embedder,
        sparse_index=sparse_index,
        dense_index=dense_index,
        parent_text_by_id={p.parent_id: p.text for p in parents},
        child_text_by_id={c.child_id: _format_text(c.section_path, c.text) for c in children},
        child_raw_by_id={c.child_id: c.text for c in children},
        cache=cache,
        reranker=reranker,
        pg_store=pg_store,
        backend=backend,
        ef_search=ef_search,
        iterative_scan=iter_scan,
        rerank_pool=rerank_pool,
        default_refusal_threshold=refusal_threshold,
        llm_api_key=os.getenv("LLM_API_KEY") or None,
        llm_base_url=os.getenv(
            "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
        ),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
    )


def create_app(injected_state: Optional[AppState] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if injected_state is not None:
            application.state.rag = injected_state
        else:
            application.state.rag = _build_default_state()
        st: AppState = application.state.rag
        logger.info(
            "rag_bench_started",
            backend=st.backend,
            cache_backend=st.cache.backend,
            reranker_enabled=st.reranker is not None,
            num_parents=len(st.parent_text_by_id),
            num_children=len(st.child_text_by_id),
        )
        yield
        if st.pg_store is not None:
            st.pg_store.close()

    application = FastAPI(
        title="Enterprise RAG Bench API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health(request: Request) -> Dict[str, Any]:
        st: Optional[AppState] = getattr(request.app.state, "rag", None)
        if st is None:
            return {"status": "starting"}
        return {
            "status": "ok",
            "backend": st.backend,
            "cache_backend": st.cache.backend,
            "reranker_loaded": st.reranker is not None,
            "num_parents": len(st.parent_text_by_id),
            "num_children": len(st.child_text_by_id),
        }

    @application.get("/ready")
    def ready(request: Request) -> Dict[str, Any]:
        st: Optional[AppState] = getattr(request.app.state, "rag", None)
        if st is None:
            raise HTTPException(status_code=503, detail="Index not initialized")
        return {"status": "ready"}

    @application.get("/metrics")
    def metrics(request: Request) -> Dict[str, Any]:
        st: AppState = request.app.state.rag
        return st.metrics.snapshot()

    @application.post("/cache/invalidate")
    def invalidate_cache(request: Request) -> Dict[str, Any]:
        st: AppState = request.app.state.rag
        cleared = st.cache.clear()
        return {"cleared_keys": cleared, "cache_backend": st.cache.backend}

    @application.post("/query", response_model=QueryResponse)
    def query_endpoint(req: QueryRequest, request: Request, response: Response) -> QueryResponse:
        t_total0 = time.perf_counter()
        trace_id = request.headers.get("X-Trace-ID") or str(uuid.uuid4())
        response.headers["X-Trace-ID"] = trace_id
        st: AppState = request.app.state.rag

        threshold = (
            req.refusal_threshold
            if req.refusal_threshold is not None
            else st.default_refusal_threshold
        )
        do_rerank = req.use_rerank and st.reranker is not None
        filter_key = make_filter_key(
            {
                "doc_type": req.doc_type,
                "exclude_release_notes": req.exclude_release_notes,
                "top_k": req.top_k,
                "use_rerank": do_rerank,
                "refusal_threshold": threshold,
                "backend": st.backend,
            }
        )

        try:
            t_emb0 = time.perf_counter()
            q_vec = st.embedder.embed_query(req.query)
            t_embed_ms = (time.perf_counter() - t_emb0) * 1000

            if req.use_cache:
                lookup = st.cache.get(req.query, q_vec, filter_key)
                if lookup.payload is not None:
                    total_ms = (time.perf_counter() - t_total0) * 1000
                    st.metrics.record(total_ms, lookup.status, lookup.payload["refused"])
                    cached = dict(lookup.payload)
                    cached["trace_id"] = trace_id
                    cached["cache_status"] = lookup.status
                    cached["cache_similarity"] = lookup.similarity
                    cached["timings_ms"] = {
                        "embed_ms": round(t_embed_ms, 2),
                        "total_ms": round(total_ms, 2),
                    }
                    return QueryResponse(**cached)

            t_ret0 = time.perf_counter()
            cand_parents = max(50, st.rerank_pool, req.top_k)
            child_pool = max(200, cand_parents * 4)

            if st.pg_store is not None:
                dense_hits = st.pg_store.search_parents(
                    q_vec,
                    top_k_parents=cand_parents,
                    child_pool=child_pool,
                    ef_search=st.ef_search,
                    doc_type=req.doc_type,
                    exclude_release_notes=req.exclude_release_notes,
                    iterative_scan=st.iterative_scan,
                )
            else:
                raw_dense = st.dense_index.search(q_vec, top_k=child_pool * 2)
                dense_hits = _filter_hits(
                    raw_dense, req.doc_type, req.exclude_release_notes, cand_parents
                )

            raw_sparse = st.sparse_index.search(req.query, top_k=child_pool * 2)
            sparse_hits = _filter_hits(
                raw_sparse, req.doc_type, req.exclude_release_notes, cand_parents
            )

            fused_pool: List[FusedHit] = reciprocal_rank_fusion(
                dense_hits=dense_hits,
                sparse_hits=sparse_hits,
                top_k=max(req.top_k, st.rerank_pool),
                max_per_doc=1,
            )
            t_retrieve_ms = (time.perf_counter() - t_ret0) * 1000

            t_rr0 = time.perf_counter()
            top_rerank_score: Optional[float] = None
            contexts: List[ContextChunk] = []

            if do_rerank and fused_pool:
                reranked = rerank_hits(
                    req.query,
                    fused_pool[: st.rerank_pool],
                    lambda h: st.child_text_by_id[h.chunk_id],
                    st.reranker,
                    top_k=req.top_k,
                )
                top_rerank_score = float(reranked[0].rerank_score) if reranked else None
                for rh in reranked:
                    contexts.append(
                        ContextChunk(
                            chunk_id=rh.chunk_id,
                            parent_id=rh.parent_id,
                            doc_id=rh.doc_id,
                            section_path=rh.section_path,
                            text=st.parent_text_by_id.get(
                                rh.parent_id, st.child_raw_by_id[rh.chunk_id]
                            ),
                            score=float(rh.rerank_score),
                        )
                    )
            else:
                for fh in fused_pool[: req.top_k]:
                    contexts.append(
                        ContextChunk(
                            chunk_id=fh.chunk_id,
                            parent_id=fh.parent_id,
                            doc_id=fh.doc_id,
                            section_path=fh.section_path,
                            text=st.parent_text_by_id.get(
                                fh.parent_id, st.child_raw_by_id[fh.chunk_id]
                            ),
                            score=float(fh.rrf_score),
                        )
                    )
            t_rerank_ms = (time.perf_counter() - t_rr0) * 1000 if do_rerank else 0.0

            refused = False
            refusal_reason: Optional[str] = None
            if not contexts:
                refused = True
                refusal_reason = "No matching documents found for query and filters."
            elif do_rerank and top_rerank_score is not None and top_rerank_score < threshold:
                refused = True
                refusal_reason = (
                    f"Top cross-encoder logit ({top_rerank_score:.3f}) "
                    f"below refusal threshold ({threshold:.3f})."
                )

            t_gen0 = time.perf_counter()
            if refused:
                answer = (
                    "I do not have enough grounded documentation in the indexed corpus "
                    "to answer that reliably."
                )
                gen_mode = "refused"
                valid_cits: List[str] = []
                invalid_cits: List[str] = []
            else:
                gen = generate_answer(
                    req.query,
                    contexts,
                    api_key=st.llm_api_key,
                    base_url=st.llm_base_url,
                    model=st.llm_model,
                )
                answer = gen.answer
                gen_mode = gen.mode
                valid_cits = gen.valid_citations
                invalid_cits = gen.invalid_citations
            t_gen_ms = (time.perf_counter() - t_gen0) * 1000
            t_total_ms = (time.perf_counter() - t_total0) * 1000

            citations_out = [
                CitationOut(
                    chunk_id=c.chunk_id,
                    parent_id=c.parent_id,
                    doc_id=c.doc_id,
                    section_path=c.section_path,
                    score=round(c.score, 4),
                    excerpt=st.child_raw_by_id.get(c.chunk_id, c.text)[:240],
                )
                for c in (contexts if not refused else [])
            ]

            payload = {
                "trace_id": trace_id,
                "query": req.query,
                "answer": answer,
                "generation_mode": gen_mode,
                "refused": refused,
                "refusal_reason": refusal_reason,
                "top_rerank_score": round(top_rerank_score, 4) if top_rerank_score is not None else None,
                "valid_citations": valid_cits,
                "invalid_citations": invalid_cits,
                "citations": [c.model_dump() for c in citations_out],
                "cache_status": "miss",
                "cache_similarity": None,
                "backend": st.backend,
                "timings_ms": {
                    "embed_ms": round(t_embed_ms, 2),
                    "retrieve_ms": round(t_retrieve_ms, 2),
                    "rerank_ms": round(t_rerank_ms, 2),
                    "generate_ms": round(t_gen_ms, 2),
                    "total_ms": round(t_total_ms, 2),
                },
            }

            if req.use_cache:
                st.cache.set(req.query, q_vec, filter_key, payload)

            st.metrics.record(t_total_ms, "miss", refused)
            logger.info(
                "query_served",
                trace_id=trace_id,
                backend=st.backend,
                cache_status="miss",
                refused=refused,
                top_rerank_score=payload["top_rerank_score"],
                total_ms=round(t_total_ms, 2),
            )
            return QueryResponse(**payload)
        except Exception as exc:
            st.metrics.record_error()
            logger.exception("query_failed", trace_id=trace_id, error=str(exc))
            raise HTTPException(status_code=500, detail="Internal retrieval error") from exc

    return application


app = create_app()