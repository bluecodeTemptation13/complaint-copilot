"""The search used by the agents: the mode in config/search.json, with a safe fallback."""
from __future__ import annotations

from src.core.search import search as keyword_search
from src.core.store import load_vectors
from src.core.vectors import VectorError, load_settings, run_search


def make_search(chunks: list[dict], top: int = 5):
    """Return search(query, regulation). Uses vector search; if the embedding service or the index is
    not available it falls back to keyword search and says so in `search.last_mode`."""
    settings = load_settings()
    mode = settings.get("mode", "keyword")
    try:
        index = load_vectors() if mode not in ("keyword", "azure_vector", "azure_hybrid") else None
    except SystemExit:
        mode, index = "keyword", None

    def search(query: str, regulation: str | None):
        used = mode
        try:
            found = run_search(used, chunks, query, settings, regulation, top, index)
        except VectorError:
            used = "keyword"
            found = keyword_search(chunks, query, regulation, top)
        search.last_mode = used
        return found

    search.last_mode = mode
    return search
