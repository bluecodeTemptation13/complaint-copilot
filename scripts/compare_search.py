"""Compare keyword, vector and hybrid search on the development checks.

  python -m scripts.compare_search              (all three; needs Ollama)
  python -m scripts.compare_search --keyword-only
"""
import argparse
import json
from pathlib import Path

from src.core.regulations import lookup_product
from src.core.store import load_chunks, load_vectors
from src.core.vectors import VectorError, load_settings, run_search

CHECKS = Path("config/retrieval_checks.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    modes = ["keyword"] if args.keyword_only else ["keyword", "vector", "hybrid"]
    spec, settings, chunks = (json.loads(CHECKS.read_text(encoding="utf-8")),
                              load_settings(), load_chunks())
    index = None if args.keyword_only else load_vectors()
    passed = {mode: 0 for mode in modes}
    for check in spec["checks"]:
        regulation = lookup_product(check["product"])["regulation"]
        print(f"\nQ: {check['question']}  [{regulation}]")
        for mode in modes:
            try:
                ranked = run_search(mode, chunks, check["question"], settings,
                                    regulation, len(chunks), index)
            except VectorError as error:
                raise SystemExit(str(error))
            ids = [r["paragraph_id"] for r in ranked]
            ranks = {e: ids.index(e) + 1 if e in ids else None for e in check["expected"]}
            ok = any(r and r <= spec["top"] for r in ranks.values())
            passed[mode] += ok
            detail = ", ".join(f"{e} rank {r or 'not found'}" for e, r in ranks.items())
            print(f"  {mode:<8}{'PASS' if ok else 'FAIL'}  {detail}")
            print(f"           top {spec['top']}: {', '.join(ids[:spec['top']])}")
    print("\nPassed: " + " | ".join(f"{m} {passed[m]}/{len(spec['checks'])}" for m in modes))


if __name__ == "__main__":
    main()
