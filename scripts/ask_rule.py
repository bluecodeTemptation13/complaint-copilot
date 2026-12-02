"""Find regulation paragraphs for a question.

  python -m scripts.ask_rule "<question>" --product "Checking or savings account" --mode keyword

Modes: vector (default, from config/search.json), keyword, hybrid. This returns paragraphs, not a
written answer. No chat model is used.
"""
import argparse
import sys

from src.core.regulations import lookup_product
from src.core.store import load_chunks, load_vectors
from src.core.vectors import VectorError, load_settings, run_search

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--product")
parser.add_argument("--top", type=int, default=3)
parser.add_argument("--mode", choices=["keyword", "vector", "hybrid"], default=load_settings().get("mode", "keyword"))
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

regulation = None
if args.product:
    match = lookup_product(args.product)
    if not match:
        raise SystemExit("Unknown product. Needs specialist review.")
    regulation = match["regulation"]

index = None if args.mode == "keyword" else load_vectors()
try:
    results = run_search(args.mode, load_chunks(), args.question, load_settings(),
                         regulation, args.top, index)
except VectorError as error:
    raise SystemExit(str(error))
if not results:
    print("No matching paragraph. Needs specialist review.")
for rank, r in enumerate(results, 1):
    print(f"\n{rank}. {r['regulation']} {r['paragraph_id']}  (score {r['score']})")
    print(f"   {r['text']}")
    print(f"   {r['url']}")
