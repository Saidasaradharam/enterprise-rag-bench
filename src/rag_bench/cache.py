from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().strip().split())


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def make_filter_key(params: Dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheLookup:
    status: str  # "miss" | "exact_hit" | "semantic_hit"
    similarity: Optional[float]
    payload: Optional[Dict[str, Any]]


class SemanticCache:
    """Two-tier exact + cosine semantic cache backed by Redis with in-memory fallback."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        *,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
        max_semantic_entries: int = 200,
    ) -> None:
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = int(ttl_seconds)
        self.max_semantic_entries = int(max_semantic_entries)
        self._lock = threading.Lock()
        self._redis = None
        self.backend = "memory"

        # In-memory fallback stores
        self._mem_exact: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._mem_sem: Dict[str, Deque[Tuple[float, list[float], Dict[str, Any]]]] = {}

        if redis_url:
            try:
                import redis

                client = redis.from_url(redis_url, socket_connect_timeout=1.5, socket_timeout=1.5)
                client.ping()
                self._redis = client
                self.backend = "redis"
            except Exception:
                self._redis = None
                self.backend = "memory"

    def _exact_key(self, query: str, filter_key: str) -> str:
        raw = f"{filter_key}|{_normalize_query(query)}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"rag:exact:{digest}"

    def _sem_key(self, filter_key: str) -> str:
        return f"rag:sem:{filter_key}"

    def get(
        self,
        query: str,
        query_vec: np.ndarray,
        filter_key: str,
    ) -> CacheLookup:
        exact_k = self._exact_key(query, filter_key)
        sem_k = self._sem_key(filter_key)
        q_norm = _normalize_vec(query_vec)

        if self._redis is not None:
            try:
                raw_exact = self._redis.get(exact_k)
                if raw_exact is not None:
                    return CacheLookup("exact_hit", 1.0, json.loads(raw_exact))

                items = self._redis.lrange(sem_k, 0, self.max_semantic_entries - 1)
                best_sim = -1.0
                best_payload: Optional[Dict[str, Any]] = None
                for raw_item in items:
                    entry = json.loads(raw_item)
                    cand_vec = np.asarray(entry["vec"], dtype=np.float32)
                    if cand_vec.shape != q_norm.shape:
                        continue
                    sim = float(np.dot(q_norm, cand_vec))
                    if sim > best_sim:
                        best_sim = sim
                        best_payload = entry["payload"]
                if best_payload is not None and best_sim >= self.similarity_threshold:
                    return CacheLookup("semantic_hit", round(best_sim, 4), best_payload)
                return CacheLookup("miss", None, None)
            except Exception:
                pass

        now = time.monotonic()
        with self._lock:
            hit = self._mem_exact.get(exact_k)
            if hit is not None:
                exp, payload = hit
                if exp > now:
                    return CacheLookup("exact_hit", 1.0, payload)
                self._mem_exact.pop(exact_k, None)

            bucket = self._mem_sem.get(sem_k)
            if not bucket:
                return CacheLookup("miss", None, None)

            alive: Deque[Tuple[float, list[float], Dict[str, Any]]] = deque(
                maxlen=self.max_semantic_entries
            )
            best_sim = -1.0
            best_payload = None
            for exp, vec_list, payload in bucket:
                if exp <= now:
                    continue
                alive.append((exp, vec_list, payload))
                cand_vec = np.asarray(vec_list, dtype=np.float32)
                if cand_vec.shape != q_norm.shape:
                    continue
                sim = float(np.dot(q_norm, cand_vec))
                if sim > best_sim:
                    best_sim = sim
                    best_payload = payload
            self._mem_sem[sem_k] = alive

            if best_payload is not None and best_sim >= self.similarity_threshold:
                return CacheLookup("semantic_hit", round(best_sim, 4), best_payload)
            return CacheLookup("miss", None, None)

    def set(
        self,
        query: str,
        query_vec: np.ndarray,
        filter_key: str,
        payload: Dict[str, Any],
    ) -> None:
        exact_k = self._exact_key(query, filter_key)
        sem_k = self._sem_key(filter_key)
        q_norm = _normalize_vec(query_vec).tolist()

        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.setex(exact_k, self.ttl_seconds, json.dumps(payload))
                pipe.lpush(sem_k, json.dumps({"vec": q_norm, "payload": payload}))
                pipe.ltrim(sem_k, 0, self.max_semantic_entries - 1)
                pipe.expire(sem_k, self.ttl_seconds)
                pipe.execute()
                return
            except Exception:
                pass

        exp = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._mem_exact[exact_k] = (exp, payload)
            bucket = self._mem_sem.setdefault(
                sem_k, deque(maxlen=self.max_semantic_entries)
            )
            bucket.appendleft((exp, q_norm, payload))

    def clear(self) -> int:
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(match="rag:*"))
                if keys:
                    self._redis.delete(*keys)
                return len(keys)
            except Exception:
                pass
        with self._lock:
            count = len(self._mem_exact) + len(self._mem_sem)
            self._mem_exact.clear()
            self._mem_sem.clear()
            return count