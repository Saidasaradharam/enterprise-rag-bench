# enterprise-rag-bench

[![CI](https://github.com/Saidasaradharam/enterprise-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Saidasaradharam/enterprise-rag-bench/actions/workflows/ci.yml)

An empirical benchmarking sandbox for RAG ingestion, retrieval, reranking, and serving pipelines, tested locally on 159 Markdown files from the FastAPI documentation. Every component is measured against simple baselines before adding complexity.

## Requirements & Setup

Tested on **Python 3.12.10** (Windows 11, CPU only).

```bash
# Full stack (matches Docker image; includes psycopg pool + PyMuPDF)
python -m pip install -e ".[full]" pytest

# Or API + offline test dependencies only (matches CI)
python -m pip install -e ".[api]" pytest
```

Clone the FastAPI documentation corpus at the exact commit used for these numbers:

```bash
git clone [https://github.com/fastapi/fastapi](https://github.com/fastapi/fastapi) data/raw/fastapi_repo
git -C data/raw/fastapi_repo checkout 37949d8ed5ff3be17e3ef776e8dd41f991707001
```

## Quickstart

### 1. Run Unit Tests (Offline)

The 30 offline unit tests use stubs and in-memory backends and require no model download, Docker, or API keys:

```bash
python -m pytest -v
```

### 2. Reproduce Milestone 1 (Chunking Benchmark)

```bash
python -m rag_bench.chunk_bench_cli
```

### 3. Reproduce Milestone 2 (Dense vs. BM25 vs. Hybrid RRF)

The first `query_cli` run downloads `BAAI/bge-small-en-v1.5` (ONNX via FastEmbed) and caches the corpus embeddings under `data/cache/`. Subsequent runs load from disk in ~6 ms.

```bash
python -m rag_bench.query_cli "How do I use OAuth2PasswordBearer with scopes?"
python -m rag_bench.query_cli "How do I handle validation errors and return custom HTTP 422 JSON?"
```

*(Defaults to `data/raw/fastapi_repo/docs/en/docs`; pass `--corpus <path>` to test another Markdown directory.)*

### 4. Reproduce Milestones 3 & 6 (Ablations & 50-Query Eval)

```bash
python scripts/expand_eval_queries.py
python -m rag_bench.eval_cli --queries eval/golden_queries_50.jsonl --bm25-clean --max-per-doc 1 --candidate-parents 50 --rerank --rerank-pool 20 --rerank-source child --out results/milestone6_eval50_rerank_minilm_child.json
python scripts/summarize_results.py
```

### 5. Reproduce Milestone 4 (`pgvector` HNSW Benchmark)

```powershell
docker compose up -d postgres redis
$env:DATABASE_URL="postgresql://rag:rag_password@localhost:5433/rag_bench"
$env:REDIS_URL="redis://localhost:6380/0"
$env:RETRIEVAL_BACKEND="pgvector"
$env:REFUSAL_THRESHOLD="-5.0"

python -m rag_bench.pg_bench --dsn $env:DATABASE_URL --queries eval/golden_queries_50.jsonl --out results/milestone4_pgvector_bench.json
```

### 6. Run the FastAPI Service (Milestone 5)

```powershell
uvicorn rag_bench.api:app --host 127.0.0.1 --port 8000
```
*(Uses the $env:... variables from Step 5 in the same terminal; otherwise falls back to NumPy + in-memory cache.)*

Or run the full Compose stack (`api` connects to `postgres:5432` and `redis:6379` on the Docker network):

```bash
docker compose --profile app up --build -d
```

Smoke-test endpoints (PowerShell):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType "application/json" -Body '{"query":"How do I use OAuth2PasswordBearer with scopes?"}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType "application/json" -Body '{"query":"What is the capital of Mars?"}'
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

---

## Experiment Log

### Milestone 6: 50-Query Evaluation, `NDCG@k`, Multi-Format Parsers & Judge

![Reranker N=20 vs N=50 Benchmark](assets/reranker-n20-vs-n50.png)

Expanded the 20-query eval set with 30 verified FastAPI doc queries (`eval/golden_queries_50.jsonl`) plus 8 out-of-domain queries (`eval/ood_queries.jsonl`), and added `ndcg_at_k`, multi-format ingestion (`.md`, `.txt`, `.csv`, `.json`, `.pdf` via PyMuPDF), and `rag_bench.judge` (OpenAI-compatible rubric with deterministic token-overlap fallback; these new modules are covered by offline unit tests rather than a live LLM eval run).

| Stage (`N=50`) | Hit@1 | Hit@5 | MRR@5 | Rec@10 | p50 ms | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (`bge-small-en-v1.5`) | 60.0% | 94.0% | 0.748 | 100.0% | 25.3 | 87.5 |
| BM25 (`bm25_clean`) | 50.0% | 94.0% | 0.668 | 100.0% | 25.3 | 87.5 |
| Hybrid RRF (`max_per_doc=1`) | 64.0% | 96.0% | 0.775 | 100.0% | 25.3 | 87.5 |
| **Reranked (`MiniLM-L-6-v2`, `child`, `pool=20`)** | **66.0%** | **96.0%** | **0.778** | 98.0% | 738.7 | 914.3 |

*(Dense/BM25/Hybrid latency is Stage-1 `search()`; reranked adds the cross-encoder, with rerank-only p50 = `709.6 ms` and p95 = `893.3 ms`. Single-run CPU latency varies with host load—compare ranking metrics within matching `N`.)*

**Breakdown by category (`MRR@5 (Hit@1)`):**

| Category | N | Dense | BM25 | Hybrid | Reranked |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `advanced` | 9 | 0.833 (66.7%) | 0.722 (44.4%) | **0.870 (77.8%)** | 0.787 (66.7%) |
| `changelog` | 3 | 0.278 (0.0%) | 0.333 (0.0%) | 0.583 (33.3%) | **0.833 (66.7%)** |
| `deployment` | 3 | 0.667 (66.7%) | 0.667 (66.7%) | 0.667 (66.7%) | 0.667 (66.7%) |
| `exact_api` | 12 | 0.750 (58.3%) | 0.653 (50.0%) | 0.750 (58.3%) | **0.799 (66.7%)** |
| `tutorial` | 23 | 0.786 (65.2%) | 0.699 (56.5%) | **0.790 (65.2%)** | 0.772 (65.2%) |

**What I learned:**
- **N=20 gains narrowed on N=50:** Cross-encoder lift moved from `+5.0` pts Hit@1 / `+0.050` MRR@5 (`N=20`) to `+2.0` pts Hit@1 / `+0.003` MRR@5 (`N=50`), while `Rec@10` dropped from `100.0%` to `98.0%`.
- **Category trade-offs:** MiniLM boosted `changelog` and `exact_api`, held `deployment` flat, and regressed `advanced` and slightly softened `tutorial`. The single `Rec@10` miss was `q41` (*"How do I handle multiple response schemas like UserIn and UserOut?"*, expected `tutorial/extra-models.md`).

---

### Milestone 5: FastAPI Service, Redis Semantic Cache, Citations & Refusal Gate

Exposed the pipeline via FastAPI (`POST /query`, `GET /health`, `GET /ready`, `GET /metrics`, `POST /cache/invalidate`) with `structlog` JSON logs, `X-Trace-ID` headers, filter-partitioned Redis caching (with in-memory TTL fallback), inline `[chunk_id]` citation validation (OpenAI-compatible LLM or deterministic extractive fallback), and cross-encoder logit refusal gating.

**Empirical refusal calibration (`Xenova/ms-marco-MiniLM-L-6-v2`):**
- **8 OOD queries (`eval/ood_queries.jsonl`):** top-1 logits in `[-11.33, -9.99]`
- **50 in-domain queries:** min `-2.06` (`q41`), second lowest `-0.38` (`q42`), median `6.18` (`q14`), max `8.98` (`q30`)
- **Chosen threshold:** `REFUSAL_THRESHOLD=-5.0` (`4.99` logits above max OOD, `2.94` logits below min in-domain; refuses 8/8 OOD and 0/50 in-domain on this benchmark).

**Live smoke test (`backend=pgvector`, `cache_backend=redis`, `reranker_loaded=True`):**
- **`OAuth2PasswordBearer` query:** `refused=False`, `generation_mode=extractive_fallback`, `top_rerank_score=7.2014`, 2 valid citations (`advanced/security/oauth2-scopes.md_p0_c0`, `tutorial/security/simple-oauth2.md_p0_c2`), 0 invalid citations, `total_ms=767.74` (`embed=36.84`, `retrieve=19.78`, `rerank=708.28`, `generate=0.41`).
- **`What is the capital of Mars?`:** `refused=True`, `generation_mode=refused`, `top_rerank_score=-11.39`, `total_ms=490.45` (`embed=8.51`, `retrieve=26.27`, `rerank=453.81`).
- **Redis cache verification (port `6380`, 5 requests, `errors=0`):** `cache_hit_rate=0.6` (`1` `exact_hit`, `2` `semantic_hit`), `p50_ms=27.91`, `p95_ms=937.91`. Cold `miss` took `937.91 ms` (`rerank=729.81 ms`); a second distinct phrasing (`"How to configure OAuth2PasswordBearer scopes in FastAPI?"`) missed at `778.31 ms`; `exact_hit` took `27.91 ms` (similarity `1.0`, `embed=25.69 ms`, `2.22 ms` post-embed); `semantic_hit` took `12.81 ms` (similarity `0.9984`, `embed=9.87 ms`, `2.94 ms` post-embed) and `11.09 ms` (similarity `0.9983`, `embed=9.24 ms`, `1.85 ms` post-embed).

---

### Milestone 4: `pgvector` HNSW Recall & Filtered `iterative_scan` Benchmark

Benchmarked `pgvector 1.0` HNSW cosine search (`m=16`, `ef_construction=64`, `iterative_scan=True`) against exact NumPy cosine top-10 over `2,904` 384-dim embeddings (`upsert=1,472 ms`, `N=50`):

| Mode | `ef_search` | Filter | `iterative_scan` | Recall@10 | p50 ms | p95 ms | Short |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `hnsw` | 10 | none | default | 97.8% | 1.46 | 2.39 | 0 |
| `hnsw` | 40 | none | default | 99.6% | 1.62 | 1.99 | 0 |
| `hnsw` | 100 | none | default | 99.8% | 1.79 | 2.06 | 0 |
| `hnsw` | 200 | none | default | 100.0% | 7.50 | 8.41 | 0 |
| `pg_exact_seq` | - | none | - | 100.0% | 7.79 | 9.14 | 0 |
| `hnsw` | 40 | `doc_type=tutorial` | `off` | 100.0% | 3.17 | 3.59 | 0 |
| `hnsw` | 40 | `exclude_rn=True` | `off` | 100.0% | 1.96 | 2.49 | 0 |
| `hnsw` | 40 | `doc_type=tutorial` | `relaxed_order` | 100.0% | 3.16 | 4.01 | 0 |
| `hnsw` | 40 | `exclude_rn=True` | `relaxed_order` | 100.0% | 2.02 | 2.65 | 0 |

**What I learned:**
- **HNSW sweet spot at `2,904` vectors:** `ef_search=40` ran ~4.8× faster than `pg_exact_seq` (`1.62 ms` vs. `7.79 ms` p50) at `99.6%` Recall@10, and `ef_search=100` ran ~4.4× faster (`1.79 ms`) at `99.8%` before `ef_search=200` converged toward sequential-scan latency (`7.50 ms`).
- **Broad filters didn't trigger short HNSW results:** `exclude_rn=True` still retains `1,327` of `2,904` child chunks (`45.7%`), so both filtered cases hit `100.0%` Recall@10 with `iterative_scan=off`. Higher-selectivity filters on larger corpora are where `iterative_scan=relaxed_order` typically matters.

---

### Milestone 3: Systematic Ablations & Cross-Encoder Reranking (`N=20`)

Measured single-variable retrieval and reranking changes against the 20-query eval set (`eval/golden_queries.jsonl`):

| Snapshot | Stage | Hit@1 | Hit@5 | MRR@5 | Rec@10 | p50 ms | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_m2` | hybrid | 60.0% | 100.0% | 0.747 | 100.0% | 16.3 | 20.5 |
| `ablation_1a_bm25_clean` | hybrid | 70.0% | 100.0% | 0.793 | 100.0% | 14.8 | 18.5 |
| `ablation_1b_bm25_headings` | hybrid | 65.0% | 100.0% | 0.768 | 100.0% | 14.9 | 16.7 |
| `ablation_2a_exclude_rn` | hybrid | 65.0% | 85.0% | 0.725 | 85.0% | 37.2 | 49.0 |
| `ablation_2b_rn_weight_05` | hybrid | 65.0% | 90.0% | 0.742 | 95.0% | 22.5 | 31.5 |
| `ablation_2c_max_per_doc_1` | hybrid | 70.0% | 100.0% | 0.804 | 100.0% | 35.0 | 60.8 |
| **`ablation_3a_rerank_minilm_child`** | **reranked** | **75.0%** | **100.0%** | **0.854** | **100.0%** | 1259.1 | 1388.4 |
| `ablation_3b_rerank_minilm_parent` | reranked | 75.0% | 95.0% | 0.838 | 100.0% | 2339.5 | 2732.1 |

*(Single-run CPU latency reflects host scheduling variance alongside pool sizing.)*

**What I learned:**
- **BM25 cleanup beat adding cleaned heading text:** `ablation_1a_bm25_clean` lifted Hybrid from `60.0%` Hit@1 / `0.747` MRR@5 to `70.0%` / `0.793`, while `ablation_1b_bm25_headings` dropped back to `65.0%` / `0.768`.
- **Diversity capping beat changelog filtering:** Hard exclusion (`2a`) cut `Rec@10` to `85.0%` and `0.5×` down-weighting (`2b`) cut it to `95.0%`. Capping one hit per doc (`2c`, `max_per_doc=1`) preserved `100.0%` `Rec@10` and lifted MRR@5 to `0.804`.
- **Child reranking beat parent reranking:** Scoring child chunks (`3a`) outperformed 750-token parent chunks (`3b`) on Hit@5 (`100.0%` vs. `95.0%`), MRR@5 (`0.854` vs. `0.838`), and CPU latency (`1,259.1 ms` vs. `2,339.5 ms` p50).

---

### Milestone 2: Dense vs. BM25 vs. Hybrid RRF Retrieval

![Hybrid RAG Retrieval Benchmark](assets/hybrid-rag-retrieval-benchmark.png)

Wired up three retrievers side by side over the same 754 parent / 2,904 child chunks:
- **Dense:** `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX, SHA-256 disk-cached embeddings) + pure NumPy cosine similarity
- **Sparse:** `BM25Okapi` with identifier-preserving tokenization
- **Hybrid:** Reciprocal Rank Fusion (`k=60`) over parent-level rankings (~15 ms per query on CPU once cached; ~6.2 ms cached embedding load)

| Query | Dense #1 | BM25 #1 | Hybrid RRF #1 | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| `OAuth2PasswordBearer` with scopes | `tutorial/security/simple-oauth2.md` | `reference/security/index.md` | `advanced/security/oauth2-scopes.md` (`D#2, S#3`) | **RRF win:** Neither retriever ranked the scopes guide #1; consensus lifted it to #1 and #2. |
| Validation errors + custom HTTP 422 JSON | `tutorial/handling-errors.md` | `release-notes.md` (`v0.27.2`) | `release-notes.md` (`v0.37.0`, `D#2, S#3`) | **RRF regression:** Tutorial dropped from Dense #1 to Hybrid #4 (`D#1, S#12`). |

*(Legend: `D#` = Dense rank, `S#` = BM25 rank. Dense cosine similarity and BM25 scores are on different scales and are not directly comparable.)*

**What I learned:**
- **Hybrid search did not fix a noisy index:** `release-notes.md` alone generated **400 parent chunks (53.1% of the 754-parent index)** and **1,577 child chunks (54.3% of 2,904)**. On Query 2, BM25 placed release notes at #1, #3, and #4, and Dense also ranked `v0.37.0` at #2. Because RRF rewards consensus, the 2019 changelog entry won #1.
- **`rank-bm25` zero-IDF edge case:** Terms appearing in exactly 50% of chunks evaluate to `IDF = ln(1) = 0.0`. `rank-bm25` only floors negative values, silently dropping valid matches on small corpora until `idf <= 0.0` is explicitly floored.
- **BM25 stopword noise:** Without stopword filtering, `deployment/server-workers.md` landed at BM25 #5 on both unrelated queries, presumably from matching common words.
- **Metadata leakage:** Raw MkDocs anchor tags (such as `{ #oauth2-scopes }`) leaked into extracted heading paths; `section_path` stripping is now implemented (body `excerpt` text retains raw anchors to preserve the existing embedding cache).

---

### Milestone 1: Fixed-Token vs. Structure-Aware Parent-Child Chunking

![Markdown Chunking Benchmark](assets/chunking-benchmark.png)

Compared fixed-token splitting (`tiktoken`) against a Markdown structure-aware parent-child chunker on the 159 FastAPI docs. Broken code blocks were measured by counting chunks with an odd number of triple-backtick fences.

| Strategy | Total Chunks | Broken Code Chunks | Broken Rate |
| :--- | :---: | :---: | :---: |
| Fixed (180t, 0 overlap) | 2,351 | 156 | 6.64% |
| Fixed (180t, 30 overlap) | 2,780 | 166 | 5.97% |
| Fixed (750t, 0 overlap) | 639 | 39 | 6.10% |
| Fixed (750t, 125 overlap) | 721 | 42 | 5.83% |
| **Structure-aware parents (750t cap)** | **754** | **8** | **1.06%** |

*(Parents were then split into 2,904 child chunks of 180 tokens mapped back to their parent for retrieval.)*

**What I learned:**
- **Size and overlap did not fix code splits:** Neither 4x larger chunks nor ~17% overlap moved the broken rate off ~6%. Overlap increased the raw count of broken chunks, presumably because more windows create more blind cut points. Respecting Markdown structure cut the rate ~6x.
- **Fence-state tracking matters:** Python `#` comments inside code blocks look like Markdown headings unless the parser tracks whether it is inside a fence.
- **`tiktoken` special tokens:** `tiktoken.encode()` can raise on docs containing literal special-token strings; switched to `encode_ordinary()`.
- **Remaining edge cases:** 8 parents still broke where single code snippets exceeded the 750-token cap or contained nested backticks in MkDocs examples.

---

## Project Structure

```text
enterprise-rag-bench/
├── .github/workflows/ci.yml   # Automated offline pytest workflow
├── assets/                    # Benchmark charts embedded in README
├── eval/                      # Golden query sets (20-Q, 50-Q) + OOD queries
├── results/                   # Reproducible JSON benchmark snapshots
├── scripts/                   # Eval expansion + README table generator
├── src/rag_bench/             # Ingestion, parsers, dense/BM25/RRF, reranker,
│                              # pgvector store/bench, cache, generation, judge, API
├── tests/                     # 30 offline unit tests (stubs/in-memory)
├── docker-compose.yml         # pgvector (5433) + Redis (6380) + optional api profile
├── Dockerfile                 # Multi-stage FastAPI container
├── .env.example               # Runtime environment template
├── pyproject.toml             # Package config, extras, and pytest settings
├── requirements.txt           # Core pinned dependencies (full extras in pyproject.toml)
└── LICENSE                    # MIT License
```

## Next Up

- [x] Build golden query evaluation sets (`eval/golden_queries.jsonl`, `eval/golden_queries_50.jsonl`) with `Hit@1`, `Hit@5`, `MRR@5`, `Recall@10`, and `NDCG@k`
- [x] Tag `doc_type` metadata (`tutorial`, `reference`, `release_notes`) and benchmark pre-filtering vs. `max_per_doc=1`
- [x] Strip MkDocs `{ #... }` anchors from `section_path` and add BM25 stopword cleanup
- [x] Add an ONNX Cross-Encoder reranker over top-20 RRF candidates (`child` vs. `parent`)
- [x] Benchmark `pgvector` HNSW recall against the exact NumPy cosine baseline
- [x] Capture live Redis `exact_hit` / `semantic_hit` latency metrics on port `6380`
- [ ] Test smaller reranker pools/models to cut CPU rerank latency and inspect `q41` (`tutorial/extra-models.md`)
- [ ] Run `rag_bench.judge` with a live LLM endpoint across `eval/golden_queries_50.jsonl`
- [ ] Benchmark high-selectivity filtered HNSW (`iterative_scan=off` vs. `relaxed_order`) on a larger corpus

## License & Data Attribution

- Code in this repository is licensed under the [MIT License](LICENSE).
- Benchmark corpus: [FastAPI documentation](https://github.com/fastapi/fastapi), used under the MIT License (not redistributed in this repository; cloned locally via the setup steps above).