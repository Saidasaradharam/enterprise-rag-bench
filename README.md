# enterprise-rag-bench

An empirical benchmarking sandbox for RAG ingestion and retrieval pipelines, tested locally on 159 Markdown files from the FastAPI documentation. Every component is measured against simple baselines before adding complexity.

## Quickstart

```bash
pip install -r requirements.txt
```

Run the offline test suite (14 unit tests, no model download required):

```powershell
# PowerShell
$env:PYTHONPATH = "src"
python -m pytest tests -v
```

Run side-by-side retrieval (Dense vs. BM25 vs. Hybrid RRF):

```powershell
python -m rag_bench.query_cli "How do I use OAuth2PasswordBearer with scopes?"
python -m rag_bench.query_cli "How do I handle validation errors and return custom HTTP 422 JSON?"
```

*(Expects the FastAPI English docs at `data/raw/fastapi_repo/docs/en/docs`, or pass `--corpus <path>`.)*

---

## Experiment Log

### Milestone 2: Dense vs. BM25 vs. Hybrid RRF Retrieval

Wired up three retrievers side by side over the same 754 parent / 2,904 child chunks:
- **Dense:** `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX, SHA-256 disk-cached embeddings) + pure NumPy cosine similarity
- **Sparse:** `BM25Okapi` with identifier-preserving tokenization
- **Hybrid:** Reciprocal Rank Fusion (`k=60`) over parent-level rankings (~15 ms per query on CPU; ~6.2 ms cached embedding load)

| Query | Dense #1 | BM25 #1 | Hybrid RRF #1 | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| `OAuth2PasswordBearer` with scopes | `tutorial/security/simple-oauth2.md` | `reference/security/index.md` | `advanced/security/oauth2-scopes.md` (`D#2, S#3`) | **RRF win:** Neither retriever ranked the scopes guide #1; consensus lifted it to #1 and #2. |
| Validation errors + custom HTTP 422 JSON | `tutorial/handling-errors.md` | `release-notes.md` (`v0.27.2`) | `release-notes.md` (`v0.37.0`, `D#2, S#3`) | **RRF regression:** Tutorial dropped from Dense #1 to Hybrid #4 (`D#1, S#12`). |

**What I learned:**
- **Hybrid search did not fix a noisy index:** `release-notes.md` alone generated at least 389 parent chunks (over half of the 754-parent index). On Query 2, BM25 placed release notes at #1, #3, and #4, and Dense also ranked `v0.37.0` at #2. Because RRF rewards consensus, the 2019 changelog entry won #1.
- **`rank-bm25` zero-IDF edge case:** Terms appearing in exactly 50% of chunks evaluate to `IDF = ln(1) = 0.0`. `rank-bm25` only floors negative values, silently dropping valid matches on small corpora until `idf <= 0.0` is explicitly floored.
- **BM25 stopword noise:** Without stopword filtering, `deployment/server-workers.md` landed at BM25 #5 on both unrelated queries by matching common words.
- **Metadata leakage:** Raw MkDocs anchor tags (such as `{ #oauth2-scopes }`) leaked into extracted heading paths and need stripping at ingest.

---

### Milestone 1: Fixed-Token vs. Structure-Aware Parent-Child Chunking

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
- **Size and overlap did not fix code splits:** Neither 4x larger chunks nor ~17% overlap moved the broken rate off ~6%. Overlap increased the raw count of broken chunks by adding more blind cut points. Respecting Markdown structure cut the rate ~6x.
- **Fence-state tracking matters:** Python `#` comments inside code blocks look like Markdown headings unless the parser tracks whether it is inside a fence.
- **`tiktoken` special tokens:** `tiktoken.encode()` can raise on docs containing literal special-token strings; switched to `encode_ordinary()`.
- **Remaining edge cases:** 8 parents still broke where single code snippets exceeded the 750-token cap or contained nested backticks in MkDocs examples.

---

## Next Up

- [ ] Tag `doc_type` metadata (`tutorial`, `reference`, `release_notes`) and benchmark pre-filtering
- [ ] Strip MkDocs `{ #... }` anchors at ingest and add BM25 stopword cleanup
- [ ] Add an ONNX Cross-Encoder reranker over top-20 RRF candidates
- [ ] Benchmark `pgvector` HNSW recall against the exact NumPy cosine baseline