"""Read the files written by the build scripts."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = Path("data/processed/chunks.jsonl")
VECTORS = Path("data/processed/vectors.json")      # default index file


def search_config_path() -> Path:
    """config/search.json, or the file named by the SEARCH_CONFIG environment variable."""
    chosen = os.environ.get("SEARCH_CONFIG")
    if not chosen:
        return ROOT / "config" / "search.json"
    path = Path(chosen)
    return path if path.is_absolute() else Path.cwd() / path


def vectors_file() -> Path:
    """The index file for the active search settings ("index_file"), so local and Azure
    embeddings never overwrite each other."""
    name = json.loads(search_config_path().read_text(encoding="utf-8")).get("index_file")
    return Path(name) if name else VECTORS


def load_chunks() -> list[dict]:
    if not CHUNKS.exists():
        raise SystemExit("No chunks found. Run: python -m scripts.build_kb")
    return [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]


def load_vectors() -> dict:
    path = vectors_file()
    if not path.exists():
        raise SystemExit("No vector index. Run: python -m scripts.build_vectors")
    return json.loads(path.read_text(encoding="utf-8"))
