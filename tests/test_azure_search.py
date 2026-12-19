"""Tests for the Azure AI Search backend. No network: a fake `http` function stands in."""
import json

import pytest

from src.core import azure_search, retrieve, vectors
from src.core.azure_search import AzureSearchError, doc_key
from src.core.vectors import VectorError, text_hash

SETTINGS = {"mode": "azure_vector", "embedding_model": "emb", "document_prefix": "", "query_prefix": "",
            "search_index": "reg-paragraphs", "rrf_k": 60}
CHUNKS = [
    {"paragraph_id": "1005.11(c)(1)", "regulation": "Reg E", "search_text": "ten day period"},
    {"paragraph_id": "1005.11(c)(2)", "regulation": "Reg E", "search_text": "forty five day period"},
    {"paragraph_id": "1026.13(c)(1)", "regulation": "Reg Z", "search_text": "acknowledge in thirty days"},
]


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("AZURE_SEARCH_ENDPOINT", "https://svc.search.windows.net/")
    monkeypatch.setenv("AZURE_SEARCH_API_KEY", "secret")
    monkeypatch.setattr("src.agents.llm.load_env", lambda *a, **k: None)


def fake_embed(texts, settings):
    return [[0.1, 0.2, 0.3] for _ in texts]


def hit(chunk, score=0.9, text=None):
    return {"paragraph_id": chunk["paragraph_id"], "regulation": chunk["regulation"],
            "text_hash": text_hash(text or chunk["search_text"]), "@search.score": score}


def test_key_is_valid_and_stable():
    key = doc_key("1005.11(c)(1)")
    assert key == doc_key("1005.11(c)(1)") and key != doc_key("1005.11(c)(2)")
    assert all(ch.isalnum() or ch in "_-=" for ch in key)


def test_index_definition_has_vector_field_and_hnsw():
    definition = azure_search.index_definition("x", 1536)
    vector = next(f for f in definition["fields"] if f["name"] == "vector")
    assert vector["dimensions"] == 1536 and vector["vectorSearchProfile"] == "vector-profile"
    assert definition["vectorSearch"]["algorithms"][0]["kind"] == "hnsw"
    assert sum(1 for f in definition["fields"] if f.get("key")) == 1


def test_build_deletes_creates_and_uploads_every_paragraph():
    calls = []

    def http(method, url, key, body=None):
        calls.append((method, url, body))
        if method == "DELETE":
            raise AzureSearchError("Azure AI Search returned 404: not found")
        return {}

    vecs = {c["paragraph_id"]: [0.1, 0.2, 0.3] for c in CHUNKS}
    assert azure_search.build(CHUNKS, vecs, SETTINGS, http=http) == 3
    assert [c[0] for c in calls] == ["DELETE", "PUT", "POST"]
    assert calls[1][1].startswith("https://svc.search.windows.net/indexes/reg-paragraphs?")
    uploaded = calls[2][2]["value"]
    assert {d["paragraph_id"] for d in uploaded} == {c["paragraph_id"] for c in CHUNKS}
    assert all(d["@search.action"] == "upload" and d["vector"] == [0.1, 0.2, 0.3] for d in uploaded)


def test_build_stops_on_a_real_delete_error():
    def http(method, url, key, body=None):
        raise AzureSearchError("Azure AI Search returned 403: forbidden")
    with pytest.raises(AzureSearchError):
        azure_search.build(CHUNKS, {"1005.11(c)(1)": [0.1]}, SETTINGS, http=http)


def test_vector_query_body_filters_by_regulation():
    seen = {}

    def http(method, url, key, body=None):
        seen.update(url=url, key=key, body=body)
        return {"value": [hit(CHUNKS[0], 0.91234567)]}

    found = azure_search.azure_search(CHUNKS, "how long", SETTINGS, "Reg E", 3,
                                      embedder=fake_embed, http=http)
    assert found[0]["paragraph_id"] == "1005.11(c)(1)" and found[0]["score"] == 0.9123
    assert found[0]["search_text"] == "ten day period"            # full chunk comes back from the repo
    assert seen["key"] == "secret" and "docs/search?api-version=" in seen["url"]
    assert seen["body"]["filter"] == "regulation eq 'Reg E'"
    assert seen["body"]["vectorQueries"][0]["vector"] == [0.1, 0.2, 0.3]
    assert "search" not in seen["body"]


def test_hybrid_adds_the_keyword_query():
    seen = {}

    def http(method, url, key, body=None):
        seen.update(body=body)
        return {"value": []}

    azure_search.azure_search(CHUNKS, "forty five days", SETTINGS, None, 3, hybrid=True,
                              embedder=fake_embed, http=http)
    assert seen["body"]["search"] == "forty five days" and "filter" not in seen["body"]


def test_stale_index_is_refused():
    def http(method, url, key, body=None):
        return {"value": [hit(CHUNKS[0], text="older wording")]}

    with pytest.raises(AzureSearchError, match="does not match"):
        azure_search.azure_search(CHUNKS, "q", SETTINGS, None, 3, embedder=fake_embed, http=http)


def test_missing_settings_say_what_to_set(monkeypatch):
    monkeypatch.delenv("AZURE_SEARCH_API_KEY")
    with pytest.raises(AzureSearchError, match="AZURE_SEARCH_API_KEY"):
        azure_search.azure_search(CHUNKS, "q", SETTINGS, None, 3, embedder=fake_embed)


def test_empty_pool_makes_no_call():
    def http(*a, **k):
        raise AssertionError("no call expected")
    assert azure_search.azure_search(CHUNKS, "q", SETTINGS, "Reg X", 3, embedder=fake_embed, http=http) == []


def test_run_search_routes_azure_modes(monkeypatch):
    modes = []
    monkeypatch.setattr(azure_search, "azure_search",
                        lambda chunks, q, s, reg, top, hybrid=False, embedder=None: modes.append(hybrid) or ["x"])
    assert vectors.run_search("azure_vector", CHUNKS, "q", SETTINGS) == ["x"]
    assert vectors.run_search("azure_hybrid", CHUNKS, "q", SETTINGS) == ["x"]
    assert modes == [False, True]


def test_make_search_falls_back_to_keyword_when_the_service_fails(monkeypatch):
    monkeypatch.setattr(retrieve, "load_settings", lambda: SETTINGS)

    def boom(*a, **k):
        raise AzureSearchError("down")

    monkeypatch.setattr(azure_search, "azure_search", boom)
    search = retrieve.make_search(CHUNKS)          # must not try to load a local vector index
    found = search("ten day period", None)
    assert search.last_mode == "keyword" and found
