"""Azure AI Search as the knowledge base search.

The 83 regulation paragraphs are stored in an Azure AI Search index, each with its Azure OpenAI
embedding. A query is embedded the same way as before, then sent to the service as a vector query
(or a hybrid query, keyword plus vector, which the service fuses itself).

Only the standard library is used, so there is no extra package to install. If the service cannot
be reached, or the index does not match the paragraphs in the repo, an AzureSearchError is raised.
It is a VectorError, so the existing fallback to local keyword search still applies.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request

from src.core.vectors import VectorError, embed, text_hash

API_VERSION = "2024-07-01"
VECTOR_FIELD = "vector"


class AzureSearchError(VectorError):
    pass


def doc_key(paragraph_id: str) -> str:
    """Index keys may only hold letters, digits, _ - and =, so 1005.11(c)(1) cannot be a key."""
    return "p" + hashlib.sha1(paragraph_id.encode("utf-8")).hexdigest()[:16]


def connection(settings: dict) -> tuple[str, str, str]:
    """Endpoint, key and index name. Reads .env like the rest of the repo."""
    from src.agents.llm import load_env
    load_env()
    endpoint_env = settings.get("search_endpoint_env", "AZURE_SEARCH_ENDPOINT")
    key_env = settings.get("search_api_key_env", "AZURE_SEARCH_API_KEY")
    endpoint, key = os.environ.get(endpoint_env), os.environ.get(key_env)
    if not endpoint or not key:
        raise AzureSearchError(
            f"{endpoint_env} and {key_env} must be set (shell or .env file, never in git). "
            "Endpoint looks like https://<service>.search.windows.net")
    return endpoint.strip().rstrip("/"), key.strip(), settings.get("search_index", "reg-paragraphs")


def request(method: str, url: str, key: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", "api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise AzureSearchError(f"Azure AI Search returned {error.code}: {detail}")
    except urllib.error.URLError as error:
        raise AzureSearchError(f"Cannot reach Azure AI Search ({error.reason})")
    return json.loads(raw) if raw else {}


def index_definition(name: str, dimensions: int) -> dict:
    return {
        "name": name,
        "fields": [
            {"name": "id", "type": "Edm.String", "key": True, "filterable": True},
            {"name": "paragraph_id", "type": "Edm.String", "filterable": True, "retrievable": True},
            {"name": "regulation", "type": "Edm.String", "filterable": True, "retrievable": True},
            {"name": "text_hash", "type": "Edm.String", "retrievable": True},
            {"name": "search_text", "type": "Edm.String", "searchable": True, "analyzer": "en.microsoft"},
            {"name": VECTOR_FIELD, "type": "Collection(Edm.Single)", "searchable": True,
             "dimensions": dimensions, "vectorSearchProfile": "vector-profile"},
        ],
        "vectorSearch": {
            "algorithms": [{"name": "hnsw", "kind": "hnsw",
                            "hnswParameters": {"metric": "cosine"}}],
            "profiles": [{"name": "vector-profile", "algorithm": "hnsw"}],
        },
    }


def build(chunks: list[dict], vectors: dict[str, list[float]], settings: dict, http=request) -> int:
    """Create the index from scratch and upload every paragraph. Returns the document count."""
    endpoint, key, name = connection(settings)
    base = f"{endpoint}/indexes/{name}"
    dimensions = len(next(iter(vectors.values())))
    try:
        http("DELETE", f"{base}?api-version={API_VERSION}", key)
    except AzureSearchError as error:
        if " 404" not in str(error):
            raise
    http("PUT", f"{base}?api-version={API_VERSION}", key, index_definition(name, dimensions))
    documents = [{
        "@search.action": "upload",
        "id": doc_key(c["paragraph_id"]),
        "paragraph_id": c["paragraph_id"],
        "regulation": c["regulation"],
        "text_hash": text_hash(c["search_text"]),
        "search_text": c["search_text"],
        VECTOR_FIELD: vectors[c["paragraph_id"]],
    } for c in chunks]
    for start in range(0, len(documents), 50):
        http("POST", f"{base}/docs/index?api-version={API_VERSION}", key,
             {"value": documents[start:start + 50]})
    return len(documents)


def count(settings: dict, http=request) -> int:
    endpoint, key, name = connection(settings)
    url = f"{endpoint}/indexes/{name}/docs/$count?api-version={API_VERSION}"
    req = urllib.request.Request(url, headers={"api-key": key})
    if http is not request:
        return http("GET", url, key)["count"]
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return int(response.read().decode("utf-8-sig").strip())
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError) as error:
        raise AzureSearchError(f"Could not count documents: {error}")


def query_body(query_text: str, vector: list[float], regulation: str | None, top: int,
               hybrid: bool) -> dict:
    body = {
        "select": "paragraph_id,regulation,text_hash",
        "top": top,
        "vectorQueries": [{"kind": "vector", "vector": vector, "fields": VECTOR_FIELD, "k": top}],
        "vectorFilterMode": "preFilter",
    }
    if hybrid:
        body["search"] = query_text
        body["searchFields"] = "search_text"
    if regulation:
        body["filter"] = f"regulation eq '{regulation}'"
    return body


def azure_search(chunks: list[dict], query: str, settings: dict, regulation: str | None = None,
                 top: int = 3, hybrid: bool = False, embedder=embed, http=request) -> list[dict]:
    if not [c for c in chunks if regulation in (None, c["regulation"])]:
        return []
    endpoint, key, name = connection(settings)
    vector = embedder([settings.get("query_prefix", "") + query], settings)[0]
    url = f"{endpoint}/indexes/{name}/docs/search?api-version={API_VERSION}"
    reply = http("POST", url, key, query_body(query, vector, regulation, top, hybrid))
    by_id = {c["paragraph_id"]: c for c in chunks}
    results = []
    for hit in reply.get("value", []):
        chunk = by_id.get(hit["paragraph_id"])
        if chunk is None or hit.get("text_hash") != text_hash(chunk["search_text"]):
            raise AzureSearchError("The Azure AI Search index does not match the paragraphs in the repo. "
                                   "Run: python -m scripts.build_azure_search")
        results.append({**chunk, "score": round(hit.get("@search.score", 0.0), 4)})
    return results
