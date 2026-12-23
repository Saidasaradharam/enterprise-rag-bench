from rag_bench.bm25_index import tokenize
from rag_bench.chunking import structure_aware_parent_child_chunk


def test_tokenize_preserves_versions_and_dotted_symbols():
    tokens = tokenize(
        "What changed in v0.37.0 for status.HTTP_422_UNPROCESSABLE_ENTITY?",
        remove_stopwords=True,
        preserve_versions=True,
    )
    assert "0.37.0" in tokens
    assert "0" not in tokens
    assert "37" not in tokens
    assert "status.http_422_unprocessable_entity" in tokens
    assert "http_422_unprocessable_entity" in tokens
    assert "what" not in tokens
    assert "in" not in tokens


def test_chunking_strips_mkdocs_anchors_from_section_path():
    md = "## OAuth2 scopes { #oauth2-scopes }\n\nUse Security scopes here.\n"
    parents, children = structure_aware_parent_child_chunk("security.md", md)
    assert parents[0].section_path == "OAuth2 scopes"
    assert children[0].section_path == "OAuth2 scopes"