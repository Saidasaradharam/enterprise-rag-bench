from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Optional, Sequence

import httpx

from rag_bench.generation import ContextChunk, extract_and_validate_citations

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOP = frozenset({"the", "a", "an", "and", "or", "to", "of", "in", "is", "are", "for", "with", "on", "it", "as", "by", "this", "that"})


@dataclass(frozen=True)
class JudgeResult:
    judge_mode: str  # "llm" | "heuristic_fallback"
    faithfulness: float  # 1.0 - 5.0
    answer_relevance: float  # 1.0 - 5.0
    citation_precision: float  # 0.0 - 1.0
    rationale: str


def _content_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1}


def _heuristic_judge(
    query: str,
    answer: str,
    contexts: Sequence[ContextChunk],
    cit_precision: float,
) -> JudgeResult:
    ans_toks = _content_tokens(answer)
    ctx_toks = set().union(*(_content_tokens(c.text) for c in contexts)) if contexts else set()
    q_toks = _content_tokens(query)

    grounding = len(ans_toks & ctx_toks) / len(ans_toks) if ans_toks else 0.0
    relevance = len(ans_toks & q_toks) / len(q_toks) if q_toks else 0.0
    faith_score = round(1.0 + 4.0 * grounding, 2)
    rel_score = round(1.0 + 4.0 * relevance, 2)
    return JudgeResult(
        judge_mode="heuristic_fallback",
        faithfulness=faith_score,
        answer_relevance=rel_score,
        citation_precision=round(cit_precision, 4),
        rationale=f"Token overlap grounding={grounding:.2f}, query_overlap={relevance:.2f}.",
    )


def judge_answer(
    query: str,
    answer: str,
    contexts: Sequence[ContextChunk],
    *,
    api_key: Optional[str] = None,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
    model: str = "gemini-2.5-flash",
    timeout_s: float = 30.0,
) -> JudgeResult:
    allowed = {c.chunk_id for c in contexts}
    valid, invalid = extract_and_validate_citations(answer, allowed)
    total_cits = len(valid) + len(invalid)
    cit_precision = len(valid) / total_cits if total_cits > 0 else 0.0

    if not api_key or not contexts:
        return _heuristic_judge(query, answer, contexts, cit_precision)

    ctx_block = "\n\n".join(
        f"[{c.chunk_id}] {c.text[:1000]}" for c in contexts[:5]
    )
    prompt = (
        "Grade the RAG answer strictly as JSON with keys "
        '{"faithfulness": 1-5, "answer_relevance": 1-5, "rationale": "short sentence"}.\n'
        "faithfulness: 5 means every factual claim is directly supported by the context; 1 means unsupported.\n"
        "answer_relevance: 5 means it directly answers the question; 1 means off-topic.\n\n"
        f"Question: {query}\n\nContext:\n{ctx_block}\n\nAnswer: {answer}"
    )

    try:
        resp = httpx.post(
            base_url.rstrip("/") + "/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
        return JudgeResult(
            judge_mode="llm",
            faithfulness=float(parsed["faithfulness"]),
            answer_relevance=float(parsed["answer_relevance"]),
            citation_precision=round(cit_precision, 4),
            rationale=str(parsed.get("rationale", "")),
        )
    except Exception:
        return _heuristic_judge(query, answer, contexts, cit_precision)