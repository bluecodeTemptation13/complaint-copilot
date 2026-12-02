"""Compare three ways of building the indexed text, on the same questions.

  python -m scripts.compare_indexing

Needs Ollama running. Embeddings are made in memory; no files are changed.
Two development checks decide the winner. The 10 rule questions are only reported.
"""
import json
import sys
from pathlib import Path

from src.core.enrich import VARIANTS, variant_text
from src.core.regulations import lookup_product
from src.core.store import load_chunks
from src.core.vectors import build_index, load_settings, run_search

DEV = Path("config/retrieval_checks.json")
EVAL = Path("config/rule_questions.json")
QUESTIONS = Path("data/processed/chunk_questions.json")


def hits(items, top, chunks, settings, index, mode):
    found, ranks = 0, []
    for item in items:
        regulation = lookup_product(item["product"])["regulation"]
        ranked = run_search(mode, chunks, item["question"], settings, regulation,
                            len(chunks), index)
        ids = [r["paragraph_id"] for r in ranked]
        rank = min((ids.index(e) + 1 for e in item["expected"] if e in ids), default=None)
        ranks.append(rank)
        found += bool(rank and rank <= top)
    return found, ranks


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    settings, chunks = load_settings(), load_chunks()
    by_id = {c["paragraph_id"]: c for c in chunks}
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8")) if QUESTIONS.exists() else {}
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    evaluation = json.loads(EVAL.read_text(encoding="utf-8"))
    print(f"{'variant':<10}{'mode':<9}{'dev top3':<10}{'eval top3':<11}eval ranks")
    for variant in VARIANTS:
        if variant == "questions" and not questions:
            print("questions  skipped: run python -m scripts.build_questions first")
            continue
        variant_chunks = [{**c, "search_text_base": c.get("search_text_base") or c["search_text"],
                           "search_text": variant_text(c, by_id, questions, variant)}
                          for c in chunks]
        index = build_index(variant_chunks, settings)
        for mode in ("keyword", "vector", "hybrid"):
            d, _ = hits(dev["checks"], dev["top"], variant_chunks, settings, index, mode)
            e, ranks = hits(evaluation["questions"], evaluation["top"], variant_chunks,
                            settings, index, mode)
            print(f"{variant:<10}{mode:<9}{d}/{len(dev['checks']):<8}"
                  f"{e}/{len(evaluation['questions']):<9}{ranks}")


if __name__ == "__main__":
    main()
