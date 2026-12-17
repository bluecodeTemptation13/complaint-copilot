"""Create embeddings for every regulation paragraph.

  python -m scripts.build_vectors
  SEARCH_CONFIG=config/search.azure.json python -m scripts.build_vectors   # Foundry embeddings
"""
import json

from src.core.store import load_chunks, vectors_file
from src.core.vectors import VectorError, build_index, load_settings


def main():
    settings, chunks = load_settings(), load_chunks()
    try:
        index = build_index(chunks, settings)
    except VectorError as error:
        raise SystemExit(str(error))
    target = vectors_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(index), encoding="utf-8")
    size = len(next(iter(index["items"].values()))["vector"])
    print(f"Model {settings['embedding_model']}: {len(index['items'])} vectors "
          f"of size {size}. Wrote {target}")


if __name__ == "__main__":
    main()
