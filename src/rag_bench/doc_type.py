from __future__ import annotations


def classify_doc_type(doc_id: str) -> str:
    """Classify a FastAPI corpus document path into a coarse doc_type tag."""
    normalized = doc_id.replace("\\", "/").lstrip("./")
    if normalized == "release-notes.md":
        return "release_notes"
    if "/" not in normalized:
        return "root"
    prefix = normalized.split("/", 1)[0]
    if prefix in {"tutorial", "advanced", "reference", "deployment", "how-to"}:
        return prefix.replace("-", "_")
    return "other"