"""One complaint from text to a recorded outcome.

triage (model) -> resolution (model + code) -> branch on risk -> audit row.
High risk with a draft waits for a human. Normal risk skips approval. No draft means
a specialist handles it.
"""
from __future__ import annotations

from datetime import date

from src.agents.guardrail import scan
from src.agents.resolution import REVIEW, run_resolution
from src.agents.triage import run_triage
from src.flow import approval, audit
from src.flow.tracing import current_trace_id, span


def case_from_row(row: dict) -> dict:
    """Build a case from a row of build_70.csv (the answer-key columns are not used)."""
    return {
        "complaint_id": row["Complaint ID"],
        "narrative": row["Consumer complaint narrative"],
        "notice_date": date.fromisoformat(row["syn_notice_received_date"]),
        "new_account": row["syn_new_account"] == "True",
        "pos_debit": row["syn_transaction_type"] == "pos_debit",
        "outside_state": row["syn_outside_state"] == "True",
    }


def process(case: dict, client, chunks: list[dict], config: dict, db, search_fn=None,
            guardrail: bool = True) -> dict:
    cid = case["complaint_id"]
    versions = config["prompt_versions"]
    prompt_version = f"{versions['triage']}+{versions['resolution']}"
    with span("complaint", complaint_id=cid, model=client.model):
        flags = scan(case["narrative"]) if guardrail else []
        if flags:   # the model never sees text that looks like an attack
            with span("guardrail", blocked=True, flags=",".join(flags)):
                audit.set_case(db, cid, "Specialist review", risk="High")
                audit.log(db, complaint_id=cid, event="guardrail_blocked", model=client.model,
                          prompt_version=prompt_version, decision="Needs specialist review / risk High",
                          comment="possible prompt injection: " + ", ".join(flags),
                          trace_id=current_trace_id())
            return {"complaint_id": cid, "status": "Specialist review", "guardrail": flags,
                    "triage": {"product": None, "issue": None, "risk_level": "High",
                               "risk_reasons": ["possible prompt injection: " + ", ".join(flags)]},
                    "resolution": {"decision": REVIEW, "reply_text": None, "cited_paragraph_ids": [],
                                   "problems": ["blocked by the injection guardrail"]},
                    "approval_token": None}
        with span("triage", prompt_version=versions["triage"]) as s:
            triage = run_triage(client, case["narrative"], config=config)
            s.set_attribute("risk", triage["risk_level"])
            s.set_attribute("product", str(triage["product"]))
        with span("resolution", prompt_version=versions["resolution"]) as s:
            resolution = run_resolution(
                client, {**case, "product": triage["product"] or ""}, chunks,
                search_fn=search_fn, config=config)
            s.set_attribute("decision", resolution["decision"])
        deadline = resolution.get("deadline") or {}
        headline = deadline.get("headline") or {}
        rule, due = headline.get("citation"), headline.get("due_date")

        token = None
        if resolution["decision"] == REVIEW:
            status = "Specialist review"
        elif triage["risk_level"] == "High":
            status = "Pending approval"
        else:
            status = "Not required"
        with span("record", status=status):
            audit.set_case(db, cid, status, risk=triage["risk_level"],
                           draft_text=resolution["reply_text"], rule=rule, due_date=due)
            audit.log(db, complaint_id=cid, event="drafted", rule=rule, due_date=due,
                      model=client.model, prompt_version=prompt_version,
                      decision=resolution["decision"] + " / risk " + triage["risk_level"],
                      comment="; ".join(resolution["problems"])[:500] or None,
                      trace_id=current_trace_id())
            if status == "Pending approval":
                token = approval.create_token(db, cid)
    return {"complaint_id": cid, "status": status, "triage": triage, "resolution": resolution,
            "approval_token": token}
