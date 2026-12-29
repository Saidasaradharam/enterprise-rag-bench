from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rag_bench.chunking import ChildChunk, ParentChunk
from rag_bench.doc_type import classify_doc_type
from rag_bench.numpy_index import SearchHit

ALLOWED_ITERATIVE_SCAN = frozenset({"off", "relaxed_order", "strict_order"})


def _vec_literal(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector must be non-empty and finite.")
    return "[" + ",".join(f"{float(x):.6f}" for x in arr) + "]"


def _parse_version(version_str: str) -> Tuple[int, int]:
    parts = version_str.split(".")
    major = int(parts[0]) if parts and parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return major, minor


class PgVectorStore:
    """PostgreSQL + pgvector storage and HNSW cosine retriever for parent/child chunks."""

    def __init__(
        self,
        dsn: str,
        embedding_dim: int = 384,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 64,
    ) -> None:
        import psycopg

        self._psycopg = psycopg
        self.dsn = dsn
        self.embedding_dim = int(embedding_dim)
        self.hnsw_m = int(hnsw_m)
        self.hnsw_ef_construction = int(hnsw_ef_construction)
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._pgvector_version: Optional[Tuple[int, int]] = None

    def close(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()

    def __enter__(self) -> "PgVectorStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def init_schema(self) -> None:
        dim = self.embedding_dim
        m = self.hnsw_m
        efc = self.hnsw_ef_construction
        ddl = [
            "CREATE EXTENSION IF NOT EXISTS vector;",
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                doc_type TEXT NOT NULL,
                parent_count INT NOT NULL DEFAULT 0,
                char_count INT NOT NULL DEFAULT 0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS parent_chunks (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                doc_type TEXT NOT NULL,
                section_path TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INT NOT NULL
            );
            """,
            f"""
            CREATE TABLE IF NOT EXISTS child_chunks (
                child_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                section_path TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INT NOT NULL,
                embedding vector({dim}) NOT NULL
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_child_doc_type ON child_chunks (doc_type);",
            "CREATE INDEX IF NOT EXISTS idx_child_parent_id ON child_chunks (parent_id);",
            "CREATE INDEX IF NOT EXISTS idx_child_doc_id ON child_chunks (doc_id);",
            f"""
            CREATE INDEX IF NOT EXISTS idx_child_embedding_hnsw
            ON child_chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = {m}, ef_construction = {efc});
            """,
        ]
        with self._conn.transaction():
            with self._conn.cursor() as cur:
                for stmt in ddl:
                    cur.execute(stmt)
        self._pgvector_version = self._fetch_pgvector_version()

    def _fetch_pgvector_version(self) -> Tuple[int, int]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            row = cur.fetchone()
        return _parse_version(row[0]) if row else (0, 0)

    def supports_iterative_scan(self) -> bool:
        if self._pgvector_version is None:
            self._pgvector_version = self._fetch_pgvector_version()
        return self._pgvector_version >= (0, 8)

    def pgvector_version_str(self) -> str:
        if self._pgvector_version is None:
            self._pgvector_version = self._fetch_pgvector_version()
        return f"{self._pgvector_version[0]}.{self._pgvector_version[1]}"

    def upsert_corpus(
        self,
        parents: Sequence[ParentChunk],
        children: Sequence[ChildChunk],
        embeddings: np.ndarray,
    ) -> None:
        if len(children) != len(embeddings):
            raise ValueError(
                f"Expected {len(children)} embeddings, got {len(embeddings)}."
            )

        doc_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for p in parents:
            doc_stats[p.doc_id][0] += 1
            doc_stats[p.doc_id][1] += len(p.text)

        doc_rows = [
            (doc_id, classify_doc_type(doc_id), counts[0], counts[1])
            for doc_id, counts in doc_stats.items()
        ]
        parent_rows = [
            (
                p.parent_id,
                p.doc_id,
                classify_doc_type(p.doc_id),
                p.section_path,
                p.text,
                int(p.token_count),
            )
            for p in parents
        ]
        child_rows = [
            (
                c.child_id,
                c.parent_id,
                c.doc_id,
                classify_doc_type(c.doc_id),
                c.section_path,
                c.text,
                int(c.token_count),
                _vec_literal(embeddings[idx]),
            )
            for idx, c in enumerate(children)
        ]

        with self._conn.transaction():
            with self._conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO documents (doc_id, doc_type, parent_count, char_count)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        doc_type = EXCLUDED.doc_type,
                        parent_count = EXCLUDED.parent_count,
                        char_count = EXCLUDED.char_count,
                        updated_at = now();
                    """,
                    doc_rows,
                )
                cur.executemany(
                    """
                    INSERT INTO parent_chunks (parent_id, doc_id, doc_type, section_path, text, token_count)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (parent_id) DO UPDATE SET
                        doc_id = EXCLUDED.doc_id,
                        doc_type = EXCLUDED.doc_type,
                        section_path = EXCLUDED.section_path,
                        text = EXCLUDED.text,
                        token_count = EXCLUDED.token_count;
                    """,
                    parent_rows,
                )
                cur.executemany(
                    """
                    INSERT INTO child_chunks (child_id, parent_id, doc_id, doc_type, section_path, text, token_count, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (child_id) DO UPDATE SET
                        parent_id = EXCLUDED.parent_id,
                        doc_id = EXCLUDED.doc_id,
                        doc_type = EXCLUDED.doc_type,
                        section_path = EXCLUDED.section_path,
                        text = EXCLUDED.text,
                        token_count = EXCLUDED.token_count,
                        embedding = EXCLUDED.embedding;
                    """,
                    child_rows,
                )
                cur.execute("ANALYZE child_chunks;")

    def search_children(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        *,
        ef_search: int = 40,
        doc_type: Optional[str] = None,
        exclude_release_notes: bool = False,
        iterative_scan: Optional[str] = None,
        exact: bool = False,
    ) -> List[SearchHit]:
        if top_k <= 0:
            return []
        if iterative_scan is not None and iterative_scan not in ALLOWED_ITERATIVE_SCAN:
            raise ValueError(f"Invalid iterative_scan mode: {iterative_scan}")

        q_lit = _vec_literal(query_vec)
        where_clauses: List[str] = []
        params: List[object] = [q_lit]

        if doc_type:
            where_clauses.append("doc_type = %s")
            params.append(doc_type)
        elif exclude_release_notes:
            where_clauses.append("doc_type <> %s")
            params.append("release_notes")

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        sql = f"""
            SELECT child_id, parent_id, doc_id, section_path,
                   1.0 - (embedding <=> %s::vector) AS score
            FROM child_chunks
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        params.extend([q_lit, int(top_k)])

        with self._conn.transaction():
            with self._conn.cursor() as cur:
                if exact:
                    cur.execute("SET LOCAL enable_indexscan = off;")
                    cur.execute("SET LOCAL enable_bitmapscan = off;")
                else:
                    cur.execute(f"SET LOCAL hnsw.ef_search = {max(1, int(ef_search))};")
                    if iterative_scan is not None and self.supports_iterative_scan():
                        cur.execute(f"SET LOCAL hnsw.iterative_scan = {iterative_scan};")
                cur.execute(sql, params)
                rows = cur.fetchall()

        return [
            SearchHit(
                chunk_id=r[0],
                parent_id=r[1],
                doc_id=r[2],
                section_path=r[3],
                score=float(r[4]),
            )
            for r in rows
        ]

    def search_parents(
        self,
        query_vec: np.ndarray,
        top_k_parents: int = 20,
        child_pool: int = 80,
        *,
        ef_search: int = 40,
        doc_type: Optional[str] = None,
        exclude_release_notes: bool = False,
        iterative_scan: Optional[str] = None,
    ) -> List[SearchHit]:
        child_hits = self.search_children(
            query_vec,
            top_k=max(child_pool, top_k_parents),
            ef_search=ef_search,
            doc_type=doc_type,
            exclude_release_notes=exclude_release_notes,
            iterative_scan=iterative_scan,
        )
        best_by_parent: Dict[str, SearchHit] = {}
        for hit in child_hits:
            if hit.parent_id not in best_by_parent:
                best_by_parent[hit.parent_id] = hit
                if len(best_by_parent) == top_k_parents:
                    break
        return list(best_by_parent.values())

    def counts(self) -> Dict[str, int]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            n_docs = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM parent_chunks;")
            n_parents = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM child_chunks;")
            n_children = int(cur.fetchone()[0])
        return {"docs": n_docs, "parents": n_parents, "children": n_children}