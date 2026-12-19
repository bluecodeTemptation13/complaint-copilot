"""Create the Azure AI Search index and upload the regulation paragraphs with their embeddings.

  export SEARCH_CONFIG=config/search.azure_ai.json
  python -m scripts.build_azure_search

Needs AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY (an admin key) in the shell or .env, and the
Foundry embedding settings from the same config. The index is deleted and rebuilt each time.
"""
from src.core import azure_search
from src.core.store import load_chunks
from src.core.vectors import VectorError, build_index, load_settings


def main():
    settings, chunks = load_settings(), load_chunks()
    try:
        embedded = build_index(chunks, settings)
        vectors = {pid: item["vector"] for pid, item in embedded["items"].items()}
        added = azure_search.build(chunks, vectors, settings)
        total = azure_search.count(settings)
    except VectorError as error:
        raise SystemExit(str(error))
    _, _, name = azure_search.connection(settings)
    print(f"Index {name}: uploaded {added} paragraphs, service reports {total} documents.")
    if total != len(chunks):
        print("Warning: the document count differs from the number of paragraphs. "
              "The service can take a few seconds to catch up; run the command again to check.")


if __name__ == "__main__":
    main()
