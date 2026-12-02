"""Resolution agent: code finds the rule and computes dates, the model only drafts."""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.agents.gate import verify_draft
from src.agents.llm import BadModelOutput, call_with_retry, load_model_config, load_prompt
from src.core.deadline import DeadlineError, calculate_deadlines
from src.core.regulations import lookup_product
from src.core.retrieve import make_search

REVIEW = "Needs specialist review"


def load_cues() -> dict:
    path = Path(__file__).resolve().parents[2] / "config" / "product_cues.json"
    return json.loads(path.read_text(encoding="utf-8"))


def product_supported(narrative: str, regulation: str, cues: dict) -> tuple[bool, str]:
    """The chosen regulation must be backed by words in the complaint itself.

    Triage can pick the wrong product, and the gate cannot see that. This check
    stops a Reg Z draft for a complaint with no card words, or a Reg E draft with
    no deposit or transfer words.
    """
    text = narrative.lower()
    def hits(reg):
        return [w for w in cues.get(reg, []) if re.search(r"\b" + re.escape(w) + r"\b", text)]
    own = hits(regulation)
    if own:
        return True, ""
    other = "Reg Z" if regulation == "Reg E" else "Reg E"
    note = f" (cue words for {other} were found)" if hits(other) else ""
    return False, f"no {regulation} cue words in the complaint text{note}"
RULE_FOR = {"Reg E": "1005.11(c)(1)", "Reg Z": "1026.13(c)(1)"}

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_specialist_review": {"type": "boolean"},
        "reason": {"type": "string"},
        "reply_text": {"type": "string"},
        "cited_paragraph_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["needs_specialist_review", "reason", "reply_text", "cited_paragraph_ids"],
}


def _all_dates(deadline: dict) -> set[str]:
    dates = {m["due_date"] for m in deadline["milestones"]}
    dates.add(str(deadline["start_date"]))   # the notice date is a fact the tool echoes
    return dates


TEMPLATE_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_specialist_review": {"type": "boolean"},
        "reason": {"type": "string"},
        "concern_summary": {"type": "string"},
    },
    "required": ["needs_specialist_review", "reason", "concern_summary"],
}


def load_templates() -> dict:
    path = Path(__file__).resolve().parents[2] / "config" / "reply_templates.json"
    return json.loads(path.read_text(encoding="utf-8"))["sentences"]


def build_reply(summary: str, deadline: dict, templates: dict) -> tuple[str, list[str]]:
    """The model writes the summary. Code writes every sentence about a rule or a date."""
    sentences, cited = [], []
    for m in deadline["milestones"]:
        template = templates.get(m["name"])
        if template:
            sentences.append(template.format(cite=m["citation"], date=m["due_date"]))
            cited.append(m["citation"])
    topic = summary.strip().rstrip(".")
    opening = f"We received your complaint about {topic}."
    return " ".join([opening] + sentences), cited


def evidence_paragraphs(chunks, found, deadline):
    """Search hits plus the paragraphs the deadline tool itself cites (by ID, no search)."""
    by_id = {c["paragraph_id"]: c for c in chunks}
    ids = [r["paragraph_id"] for r in found]
    for m in deadline["milestones"]:
        full = next((i for i in by_id if i.endswith(m["citation"])), None)
        if full and full not in ids:
            ids.append(full)
    return [by_id[i] for i in ids]


def run_resolution(client, case: dict, chunks: list[dict], search_fn=None,
                   config: dict | None = None) -> dict:
    """case keys: narrative, product, notice_date, new_account, pos_debit, outside_state"""
    config = config or load_model_config()
    version = config["prompt_versions"]["resolution"]
    base = {"prompt_version": version, "decision": REVIEW, "reply_text": None,
            "cited_paragraph_ids": [], "problems": [], "deadline": None,
            "evidence_ids": [], "usage": None}

    match = lookup_product(case["product"])
    if not match:
        return {**base, "problems": ["product not covered by Reg E or Reg Z lookup"]}
    regulation = match["regulation"]

    ok, why = product_supported(case["narrative"], regulation, load_cues())
    if not ok:
        return {**base, "problems": [f"product not supported by the text: {why}"]}

    search_fn = search_fn or make_search(chunks, 5)
    found = search_fn(case["narrative"][:1000], regulation)
    try:
        deadline = calculate_deadlines(
            RULE_FOR[regulation], case["notice_date"],
            new_account=bool(case.get("new_account")),
            pos_debit=bool(case.get("pos_debit")),
            outside_state=bool(case.get("outside_state")))
    except DeadlineError as error:
        return {**base, "problems": [f"deadline tool refused: {error}"]}

    evidence = evidence_paragraphs(chunks, found, deadline)
    evidence_ids = {e["paragraph_id"] for e in evidence}
    rules_text = "\n".join(f"[{e['paragraph_id']}] {e['text']}" for e in evidence)
    table = "\n".join(
        f"- {m['name']} ({m['citation']}): due {m['due_date']}; applies: {m['applies']}"
        for m in deadline["milestones"])
    user = (f"Evidence, rule paragraphs:\n{rules_text}\n\nDeadline table (computed by code, "
            f"notice received {deadline['start_date']}):\n{table}\n\n"
            f"<complaint>\n{case['narrative']}\n</complaint>")
    template_mode = config.get("reply_mode") == "template"
    try:
        result = call_with_retry(client, load_prompt(version), user, "write_reply",
                                 TEMPLATE_SCHEMA if template_mode else DRAFT_SCHEMA)
    except BadModelOutput as error:   # fail safe: no draft, a person looks at it
        return {**base, "deadline": deadline, "evidence_ids": sorted(evidence_ids),
                "problems": [f"model output unreadable: {error}"]}
    draft = result["output"]
    base.update(deadline=deadline, evidence_ids=sorted(evidence_ids), usage=result["usage"],
                cited_paragraph_ids=draft.get("cited_paragraph_ids") or [])
    if template_mode and not draft.get("needs_specialist_review"):
        summary = (draft.get("concern_summary") or "").strip()
        if not summary or len(summary.split()) > 20:
            return {**base, "problems": ["concern summary missing or too long"]}
        text, cited = build_reply(summary, deadline, load_templates())
        # the cited ids are the full paragraph ids that match the tool's own citations
        full = [i for i in evidence_ids if any(i.endswith(c) for c in cited)]
        draft = {"reply_text": text, "cited_paragraph_ids": sorted(set(full))}
        base.update(cited_paragraph_ids=draft["cited_paragraph_ids"])

    if draft.get("needs_specialist_review"):
        return {**base, "problems": ["model asked for specialist review: "
                                     + str(draft.get("reason"))]}
    problems = verify_draft(draft, evidence_ids, _all_dates(deadline), regulation)
    if problems:
        return {**base, "problems": problems}
    return {**base, "decision": "Draft ready", "reply_text": draft["reply_text"]}
