"""Ask the local model for three plain-language questions per regulation paragraph.

  python -m scripts.build_questions

Resumes where it stopped: paragraphs already done are skipped, so you can close the
window and run it again. Writes data/processed/chunk_questions.json.
"""
import json
import sys
from pathlib import Path

from src.agents.llm import load_model_config, make_client
from src.core.enrich import generate_questions
from src.core.store import load_chunks

OUT = Path("data/processed/chunk_questions.json")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    chunks = load_chunks()
    by_id = {c["paragraph_id"]: c for c in chunks}
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    client = make_client(load_model_config())
    for number, chunk in enumerate(chunks, 1):
        pid = chunk["paragraph_id"]
        if done.get(pid, {}).get("hash") == chunk["content_hash"]:
            continue
        try:
            questions = generate_questions(client, chunk, by_id)
        except Exception as error:      # keep going; the paragraph is just not enriched
            print(f"{number}/{len(chunks)} {pid}: skipped ({type(error).__name__})")
            continue
        done[pid] = {"hash": chunk["content_hash"], "questions": questions,
                     "model": client.model}
        OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{number}/{len(chunks)} {pid}: {len(questions)} questions")
    print(f"Done. {len(done)} paragraphs in {OUT}")


if __name__ == "__main__":
    main()
