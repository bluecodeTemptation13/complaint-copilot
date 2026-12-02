"""Apply the chosen indexing variant to data/processed/chunks.jsonl.

  python -m scripts.enrich_chunks --variant questions

Afterwards run: python -m scripts.build_vectors
Run python -m scripts.build_kb --offline to go back to the original text.
"""
import argparse
import json

from src.core.enrich import VARIANTS, variant_text
from src.core.store import CHUNKS, load_chunks
from pathlib import Path

QUESTIONS = Path("data/processed/chunk_questions.json")

parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=VARIANTS, required=True)
args = parser.parse_args()
chunks = load_chunks()
by_id = {c["paragraph_id"]: c for c in chunks}
questions = json.loads(QUESTIONS.read_text(encoding="utf-8")) if QUESTIONS.exists() else {}
out = []
for c in chunks:
    base = c.get("search_text_base") or c["search_text"]
    out.append({**c, "search_text_base": base,
                "search_text": variant_text(c, by_id, questions, args.variant),
                "index_variant": args.variant})
CHUNKS.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out), encoding="utf-8")
print(f"Wrote {len(out)} chunks with variant '{args.variant}'. Now run: python -m scripts.build_vectors")
