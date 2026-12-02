from src.agents.llm import FakeClient
from src.core.enrich import generate_questions, head, variant_text

PARENT = {"paragraph_id": "1005.11(c)", "section": "1005.11", "content_hash": "p",
          "text": "Time limits and extent of investigation", "search_text": "x"}
CHILD = {"paragraph_id": "1005.11(c)(1)", "section": "1005.11", "content_hash": "h1",
         "text": "Ten-day period. The bank shall decide within 10 business days.",
         "search_text": "Time limits and extent of investigation Ten-day period. The bank shall decide."}
BY = {c["paragraph_id"]: c for c in (PARENT, CHILD)}


def test_head_takes_the_first_short_sentence():
    assert head("Ten-day period. The bank shall decide.") == "Ten-day period."


def test_variants_build_different_text():
    q = {"1005.11(c)(1)": {"hash": "h1", "questions": ["How long to investigate?"]}}
    assert variant_text(CHILD, BY, q, "current") == CHILD["search_text"]
    own = variant_text(CHILD, BY, q, "own")
    assert own.startswith("Time limits and extent of investigation") and "Ten-day" in own
    assert variant_text(CHILD, BY, q, "questions").endswith("How long to investigate?")


def test_stale_questions_are_ignored():
    q = {"1005.11(c)(1)": {"hash": "old", "questions": ["Old question?"]}}
    assert "Old question" not in variant_text(CHILD, BY, q, "questions")


def test_generate_questions_returns_three_clean_strings():
    client = FakeClient([{"questions": [" How long? ", "Can it extend?", "Who reports?"]}])
    assert generate_questions(client, CHILD, BY) == ["How long?", "Can it extend?", "Who reports?"]
    assert "Time limits" in client.calls[0]["user"]


def test_make_search_falls_back_to_keyword_when_vectors_are_missing(monkeypatch):
    from src.core import retrieve
    monkeypatch.setattr(retrieve, "load_vectors", lambda: (_ for _ in ()).throw(SystemExit("none")))
    chunks = [{"paragraph_id": "1005.11(c)(1)", "regulation": "Reg E", "section": "1005.11",
               "text": "Ten-day period investigate error", "search_text": "Ten-day period investigate error"}]
    search = retrieve.make_search(chunks)
    assert search("investigate error", "Reg E")[0]["paragraph_id"] == "1005.11(c)(1)"
    assert search.last_mode == "keyword"
