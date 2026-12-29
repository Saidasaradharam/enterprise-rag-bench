from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Optional, Sequence, Set, Tuple

import httpx

CITATION_RE = re.compile(r"\[([^\[\]\s]+)\]")
WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class ContextChunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    section_path: str
    text: str
    score: float


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    mode: str  # "llm" | "extractive_fallback"
    valid_citations: List[str]
    invalid_citations: List[str]


def extract_and_validate_citations(
    text: str,
    allowed_chunk_ids: Set[str],
) -> Tuple[List[str], List[str]]:
    """Return deduplicated (valid_chunk_ids, hallucinated_chunk_ids) found in answer text."""
    valid: List[str] = []
    invalid: List[str] = []
    seen: Set[str] = set()
    for token in CITATION_RE.findall(text):
        if token in seen:
            continue
        if token in allowed_chunk_ids:
            valid.append(token)
            seen.add(token)
        elif "_p" in token and "_c" in token:
            invalid.append(token)
            seen.add(token)
    return valid, invalid


def _best_snippet(query: str, text: str, max_chars: int = 320) -> str:
    q_terms = set(WORD_RE.findall(query.lower()))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return text.strip()[:max_chars]

    scored = []
    for idx, ln in enumerate(lines):
        overlap = len(q_terms & set(WORD_RE.findall(ln.lower())))
        scored.append((overlap, -idx, ln))
    scored.sort(reverse=True)
    chosen = scored[0][2]
    return chosen[:max_chars] + ("..." if len(chosen) > max_chars else "")


def build_extractive_answer(query: str, contexts: Sequence[ContextChunk]) -> GenerationResult:
    """Zero-LLM deterministic cited answer built from top reranked chunks."""
    if not contexts:
        return GenerationResult(
            answer="No grounded context available to answer this query.",
            mode="extractive_fallback",
            valid_citations=[],
            invalid_citations=[],
        )

    parts = []
    for ctx in contexts[:2]:
        snippet = _best_snippet(query, ctx.text)
        parts.append(f"{snippet} [{ctx.chunk_id}]")
    answer = " ".join(parts)
    allowed = {c.chunk_id for c in contexts}
    valid, invalid = extract_and_validate_citations(answer, allowed)
    return GenerationResult(
        answer=answer,
        mode="extractive_fallback",
        valid_citations=valid,
        invalid_citations=invalid,
    )


def generate_answer(
    query: str,
    contexts: Sequence[ContextChunk],
    *,
    api_key: Optional[str] = None,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
    model: str = "gemini-2.5-flash",
    timeout_s: float = 30.0,
) -> GenerationResult:
    """Generate a grounded answer with inline [chunk_id] citations (LLM or extractive fallback)."""
    if not api_key or not contexts:
        return build_extractive_answer(query, contexts)

    context_block = "\n\n".join(
        f"[{c.chunk_id}] ({c.doc_id} | {c.section_path})\n{c.text[:1400]}"
        for c in contexts[:5]
    )
    system_prompt = (
        "Answer strictly using the provided documentation snippets. "
        "Cite supporting snippets inline using their exact bracketed IDs, e.g. [doc.md_p0_c1]. "
        "Do not invent facts or citation IDs. If the snippets do not answer the question, state that clearly."
    )
    endpoint = base_url.rstrip("/") + "/chat/completions"

    try:
        resp = httpx.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"},
                ],
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return build_extractive_answer(query, contexts)

    allowed = {c.chunk_id for c in contexts}
    valid, invalid = extract_and_validate_citations(answer, allowed)
    return GenerationResult(
        answer=answer,
        mode="llm",
        valid_citations=valid,
        invalid_citations=invalid,
    )