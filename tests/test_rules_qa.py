from src.agents.llm import FakeClient
from src.agents.rules_qa import answer_rule_question

CONFIG = {"prompt_versions": {"rules_qa": "rules_qa_v1"}}
HITS = [{"paragraph_id": "1005.11(c)(1)", "regulation": "Reg E", "text": "Ten days."},
        {"paragraph_id": "1005.11(c)(2)", "regulation": "Reg E", "text": "Forty-five days."}]


def ask(answer):
    return answer_rule_question(FakeClient([answer]), "How long?", "Checking or savings account",
                                lambda q, reg: HITS, CONFIG)


def test_good_answer_with_valid_citation_is_answered():
    out = ask({"answerable": True, "answer": "Ten business days.", "cited_paragraph_ids": ["[1005.11(c)(1)]"]})
    assert out["decision"] == "Answered" and out["cited_paragraph_ids"] == ["1005.11(c)(1)"]
    assert "[1005.11(c)(2)] Forty-five days." in out["context"]


def test_citation_outside_the_evidence_is_blocked():
    out = ask({"answerable": True, "answer": "x", "cited_paragraph_ids": ["1005.11(d)(1)"]})
    assert out["decision"] == "Needs specialist review" and "not in evidence" in out["problems"][0]


def test_unanswerable_goes_to_review_and_unknown_product_never_calls_model():
    out = ask({"answerable": False, "answer": "Not covered.", "cited_paragraph_ids": ["1005.11(c)(1)"]})
    assert out["decision"] == "Needs specialist review"
    client = FakeClient([])
    out = answer_rule_question(client, "q", "Mortgage", lambda q, r: HITS, CONFIG)
    assert out["decision"] == "Needs specialist review" and client.calls == []
