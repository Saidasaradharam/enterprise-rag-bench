import numpy as np
import pytest

from rag_bench.chunking import ChildChunk
from rag_bench.numpy_index import NumpyCosineIndex, l2_normalize


def _make_child(idx: int, parent_id: str) -> ChildChunk:
    return ChildChunk(
        child_id=f"{parent_id}_c{idx}",
        parent_id=parent_id,
        doc_id="doc_1",
        section_path="Security > OAuth2",
        text=f"chunk {idx}",
        token_count=2,
    )


def test_l2_normalize_handles_unit_length_and_zero_vector():
    vecs = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(vecs)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0)
    assert np.allclose(normed[1], [0.0, 0.0])


def test_search_ranks_by_cosine_similarity_not_magnitude():
    chunks = [_make_child(0, "p0"), _make_child(1, "p1"), _make_child(2, "p2")]
    # p0 is identical in direction (small magnitude); p1 has huge magnitude but orthogonal
    embeddings = np.array(
        [
            [0.1, 0.0],
            [0.0, 100.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )
    index = NumpyCosineIndex(chunks, embeddings)
    hits = index.search(np.array([1.0, 0.0]), top_k=2)

    assert [h.parent_id for h in hits] == ["p0", "p2"]
    assert pytest.approx(hits[0].score, abs=1e-5) == 1.0
    assert pytest.approx(hits[1].score, abs=1e-5) == 0.6


def test_search_parents_deduplicates_children_from_same_parent():
    chunks = [_make_child(0, "p0"), _make_child(1, "p0"), _make_child(2, "p1")]
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.7, 0.7],
        ],
        dtype=np.float32,
    )
    index = NumpyCosineIndex(chunks, embeddings)
    parent_hits = index.search_parents(np.array([1.0, 0.0]), top_k_parents=2)

    assert [h.parent_id for h in parent_hits] == ["p0", "p1"]
    assert parent_hits[0].chunk_id == "p0_c0"