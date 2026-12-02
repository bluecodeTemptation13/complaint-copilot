"""Read the files written by the build scripts."""
import json
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
VECTORS = Path("data/processed/vectors.json")


def load_chunks() -> list[dict]:
    if not CHUNKS.exists():
        raise SystemExit("No chunks found. Run: python -m scripts.build_kb")
    return [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]


def load_vectors() -> dict:
    if not VECTORS.exists():
        raise SystemExit("No vector index. Run: python -m scripts.build_vectors")
    return json.loads(VECTORS.read_text(encoding="utf-8"))
