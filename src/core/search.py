"""Local keyword search (BM25). A labelled stand-in for Azure AI Search.

No vectors, so it can miss paragraphs that use different words from the question.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("a an and are as at be by can do does for from has have how i if in is it "
           "its long may must my of on or shall that the this to under was what when "
           "which will with within".split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for word in words:
        if word in STOP:
            continue
        # crude stemming: investigate / investigation / investigating
        for suffix in ("ations", "ation", "ating", "ates", "ated", "ate", "ing", "ed", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[: -len(suffix)]
                break
        out.append(word)
    return out


def search(chunks: list[dict], query: str, regulation: str | None = None,
           top: int = 3, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    pool = [c for c in chunks if regulation in (None, c["regulation"])]
    if not pool:
        return []
    docs = [Counter(tokens(c["search_text"])) for c in pool]
    average = sum(sum(d.values()) for d in docs) / len(docs) or 1
    frequency = Counter(term for d in docs for term in d)
    results = []
    for chunk, doc in zip(pool, docs):
        length, score = sum(doc.values()), 0.0
        for term in set(tokens(query)):
            tf = doc.get(term, 0)
            if tf:
                idf = math.log(1 + (len(docs) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
        if score > 0:
            results.append({**chunk, "score": round(score, 3)})
    return sorted(results, key=lambda r: -r["score"])[:top]
