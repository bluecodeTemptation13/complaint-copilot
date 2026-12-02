"""Create local embeddings for every regulation paragraph.

  python -m scripts.build_vectors
"""
import json

from src.core.store import VECTORS, load_chunks
from src.core.vectors import VectorError, build_index, load_settings


def main():
    settings, chunks = load_settings(), load_chunks()
    try:
        index = build_index(chunks, settings)
    except VectorError as error:
        raise SystemExit(str(error))
    VECTORS.write_text(json.dumps(index), encoding="utf-8")
    size = len(next(iter(index["items"].values()))["vector"])
    print(f"Model {settings['embedding_model']}: {len(index['items'])} vectors "
          f"of size {size}. Wrote {VECTORS}")


if __name__ == "__main__":
    main()
