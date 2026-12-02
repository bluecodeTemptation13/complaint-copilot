"""Vector and hybrid tests with MADE-UP vectors. They do not measure any model."""
import pytest

from src.core.vectors import VectorError, build_index, fuse, run_search

SETTINGS = {"embedding_model": "fake", "document_prefix": "doc: ",
            "query_prefix": "ask: ", "rrf_k": 60, "ollama_url": "http://unused"}


def chunk(pid, regulation, text):
    return {"paragraph_id": pid, "regulation": regulation, "search_text": text}


CHUNKS = [chunk("a", "Reg E", "apple pie"), chunk("b", "Reg E", "banana bread"),
          chunk("z", "Reg Z", "banana split")]
FAKE = {"doc: apple pie": [1, 0], "doc: banana bread": [0, 1],
        "doc: banana split": [0, 1], "ask: yellow fruit": [0, 1], "ask: apple": [0, 1]}


def fake_embed(texts, settings):
    return [FAKE[t] for t in texts]


def test_prefixes_are_used_and_vector_search_finds_without_shared_words():
    index = build_index(CHUNKS, SETTINGS, fake_embed)
    result = run_search("vector", CHUNKS, "yellow fruit", SETTINGS, "Reg E", 1,
                        index, fake_embed)
    assert result[0]["paragraph_id"] == "b"


def test_regulation_filter_applies_to_every_mode():
    index = build_index(CHUNKS, SETTINGS, fake_embed)
    for mode in ("keyword", "vector", "hybrid"):
        found = run_search(mode, CHUNKS, "apple", SETTINGS, "Reg E", 5, index, fake_embed)
        assert {r["regulation"] for r in found} == {"Reg E"}


def test_stale_index_is_refused():
    index = build_index(CHUNKS, SETTINGS, fake_embed)
    changed = [dict(CHUNKS[0], search_text="changed")] + CHUNKS[1:]
    with pytest.raises(VectorError):
        run_search("vector", changed, "apple", SETTINGS, None, 1, index, fake_embed)


def test_other_model_is_refused():
    index = build_index(CHUNKS, SETTINGS, fake_embed)
    with pytest.raises(VectorError):
        run_search("hybrid", CHUNKS, "apple", {**SETTINGS, "embedding_model": "x"},
                   None, 1, index, fake_embed)


def test_fusion_rewards_paragraph_present_in_both_lists():
    a, b, c = ({"paragraph_id": x} for x in "abc")
    assert fuse([[a, b], [c, b]], 60, 1)[0]["paragraph_id"] == "b"
