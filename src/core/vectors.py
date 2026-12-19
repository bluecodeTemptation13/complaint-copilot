"""Meaning-based (vector) search and hybrid search, plus the single entry point `run_search`.

Modes "vector" and "hybrid" run in code over a local index file; embeddings come from Foundry or
from a local Ollama model. Modes "azure_vector" and "azure_hybrid" send the query to Azure AI
Search instead (see src/core/azure_search.py).
"""
from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
from pathlib import Path

from src.core.search import search as keyword_search

from src.core.store import search_config_path


class VectorError(RuntimeError):
    pass


def load_settings() -> dict:
    return json.loads(search_config_path().read_text(encoding="utf-8"))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embed_azure(texts: list[str], settings: dict, client=None) -> list[list[float]]:
    """Embeddings from a deployment in Microsoft Foundry (Azure OpenAI v1 API)."""
    import openai
    from src.core import azure_client
    try:
        client = client or azure_client.make_openai(settings)
    except azure_client.AzureSetupError as error:
        raise VectorError(str(error))
    vectors = []
    try:
        for start in range(0, len(texts), 64):                  # small batches
            batch = texts[start:start + 64]
            response = client.embeddings.create(model=settings["embedding_model"], input=batch)
            vectors += [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
    except openai.NotFoundError:
        raise VectorError(f'Embedding deployment "{settings["embedding_model"]}" not found (404). '
                          "Check the deployment name in Foundry.")
    except openai.RateLimitError:
        raise VectorError("Azure OpenAI rate limit or quota reached (429) for the embedding deployment.")
    except openai.APIError as error:
        raise VectorError(f"Azure OpenAI embeddings failed: {str(error)[:300]}")
    if len(vectors) != len(texts):
        raise VectorError("Azure OpenAI returned the wrong number of vectors")
    return vectors


def embed(texts: list[str], settings: dict) -> list[list[float]]:
    if settings.get("provider") == "azure_openai":
        return embed_azure(texts, settings)
    # truncate=False: fail loudly rather than silently cut a paragraph
    payload = {"model": settings["embedding_model"], "input": texts, "truncate": False}
    request = urllib.request.Request(
        settings["ollama_url"] + "/api/embed", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        # Ollama is on this machine, so never send the request through a proxy
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=300) as response:
            vectors = json.loads(response.read())["embeddings"]
    except urllib.error.HTTPError as error:
        raise VectorError(f"Ollama returned {error.code}: {error.read().decode()[:300]}")
    except urllib.error.URLError as error:
        raise VectorError(f"Cannot reach Ollama. Is the app running? ({error.reason})")
    if len(vectors) != len(texts):
        raise VectorError("Ollama returned the wrong number of vectors")
    return vectors


def build_index(chunks: list[dict], settings: dict, embedder=embed) -> dict:
    texts = [settings["document_prefix"] + c["search_text"] for c in chunks]
    vectors = embedder(texts, settings)
    return {
        "embedding_model": settings["embedding_model"],
        "document_prefix": settings["document_prefix"],
        "items": {c["paragraph_id"]: {"hash": text_hash(c["search_text"]), "vector": v}
                  for c, v in zip(chunks, vectors)},
    }


def check_index(chunks: list[dict], index: dict, settings: dict) -> None:
    """Refuse to search with vectors made from other text or another model."""
    stale = (index["embedding_model"] != settings["embedding_model"]
             or index["document_prefix"] != settings["document_prefix"]
             or set(index["items"]) != {c["paragraph_id"] for c in chunks}
             or any(index["items"][c["paragraph_id"]]["hash"] != text_hash(c["search_text"])
                    for c in chunks))
    if stale:
        raise VectorError("Vector index is out of date. Run: python -m scripts.build_vectors")


def cosine(a: list[float], b: list[float]) -> float:
    size = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def vector_search(chunks, index, query, settings, regulation=None, top=3, embedder=embed):
    check_index(chunks, index, settings)
    pool = [c for c in chunks if regulation in (None, c["regulation"])]
    if not pool:
        return []
    query_vector = embedder([settings["query_prefix"] + query], settings)[0]
    scored = [{**c, "score": round(cosine(query_vector,
                                          index["items"][c["paragraph_id"]]["vector"]), 4)}
              for c in pool]
    return sorted(scored, key=lambda r: -r["score"])[:top]


def fuse(rankings: list[list[dict]], k: int, top: int) -> list[dict]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to a paragraph."""
    scores, found = {}, {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            key = chunk["paragraph_id"]
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
            found[key] = chunk
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [{**found[key], "score": round(scores[key], 5)} for key in order[:top]]


def run_search(mode, chunks, query, settings, regulation=None, top=3,
               index=None, embedder=embed):
    everything = len(chunks)
    if mode == "keyword":
        return keyword_search(chunks, query, regulation, top)
    if mode in ("azure_vector", "azure_hybrid"):
        from src.core.azure_search import azure_search   # service-side search, no local index
        return azure_search(chunks, query, settings, regulation, top,
                            hybrid=(mode == "azure_hybrid"), embedder=embedder)
    by_vector = vector_search(chunks, index, query, settings, regulation, everything, embedder)
    if mode == "vector":
        return by_vector[:top]
    if mode == "hybrid":
        by_keyword = keyword_search(chunks, query, regulation, everything)
        return fuse([by_keyword, by_vector], settings["rrf_k"], top)
    raise ValueError(f"Unknown search mode: {mode}")
