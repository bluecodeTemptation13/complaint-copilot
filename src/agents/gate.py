"""Verification gate. Plain code that checks the model's draft before anyone sees it."""
from __future__ import annotations

import re

ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# any other way of writing a date is rejected, because we cannot check it
OTHER_DATES = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
    re.IGNORECASE)
PROMISES = re.compile(
    r"\b(?:we\s+will\s+(?:refund|reimburse|credit|repay)|you\s+will\s+(?:be\s+)?(?:refunded|reimbursed|credited)"
    r"|guarantee[ds]?|full\s+refund|we\s+(?:'ll|will)\s+return\s+your\s+money)\b",
    re.IGNORECASE)


REG_Z_NAME = re.compile(r"\b(?:regulation|reg\.?)\s*z\b|\b1026\b", re.IGNORECASE)
REG_E_NAME = re.compile(r"\b(?:regulation|reg\.?)\s*e\b|\b1005\b", re.IGNORECASE)
PLACEHOLDER = re.compile(r"\[(?!\d{4}\.)[^\]]*\]")
PROVISIONAL = re.compile(r"provisional(?:ly)?\s+credit", re.IGNORECASE)


def verify_draft(draft: dict, evidence_ids: set[str], allowed_dates: set[str],
                 regulation: str | None = None) -> list[str]:
    """Return a list of problems. Empty list means the draft passed."""
    problems = []
    text = draft.get("reply_text") or ""
    cited = draft.get("cited_paragraph_ids") or []
    if not text.strip():
        problems.append("empty reply")
    if not cited:
        problems.append("no citation")
    for pid in cited:
        if str(pid).strip().strip("[]").strip() not in evidence_ids:
            problems.append(f"cited paragraph not in evidence: {pid}")
    for day in ISO_DATE.findall(text):
        if day not in allowed_dates:
            problems.append(f"date not from the deadline tool: {day}")
    if OTHER_DATES.search(text):
        problems.append("date written in a format that cannot be checked")
    if PROMISES.search(text):
        problems.append("promises an outcome")
    if PLACEHOLDER.search(text):
        problems.append("contains a placeholder")
    if PROVISIONAL.search(text):
        problems.append("mentions provisional credit, which depends on a condition")
    if regulation == "Reg E" and REG_Z_NAME.search(text):
        problems.append("names Regulation Z but the case is Regulation E")
    if regulation == "Reg Z" and REG_E_NAME.search(text):
        problems.append("names Regulation E but the case is Regulation Z")
    return problems
