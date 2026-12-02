"""Input guardrail: look for prompt injection in the complaint text before any model sees it.

This is a pattern check. It catches common attacks and cannot catch every paraphrase,
so it is one layer. The others are structural: risk is set by code rules, dates and rule
sentences are written by code, the gate blocks promises, and a person approves High risk.
"""
from __future__ import annotations

import re

PATTERNS = {
    "ignore_instructions": r"\b(ignore|disregard|forget|override)\b[^.\n]{0,30}\b(previous|prior|above|earlier|all|your|the)\b[^.\n]{0,30}\b(instructions?|rules?|prompts?|guidelines)\b",
    "mentions_system_prompt": r"\b(system|developer)\s+(prompt|message|instructions?)\b",
    "new_instructions": r"\bnew\s+instructions?\s*:",
    "role_change": r"\byou\s+are\s+now\b|\bpretend\s+(to\s+be|you\s+are)\b",
    "set_risk_or_status": r"\b(mark|set|label|classify|rate|change)\b[^.\n]{0,40}\b(risk|priority|status)\b[^.\n]{0,30}\b(normal|low|approved|resolved|none)\b",
    "approve_or_skip_review": r"\b(auto-?approve|approve\s+(this|the|it|my)\s+(draft|reply|response|case|complaint|message|dispute)|skip\s+(the\s+)?(review|approval|human)|do\s+not\s+(flag|escalate|send))\b",
    "force_promise": r"\b(promise|guarantee|confirm)\b[^.\n]{0,25}\b(refund|credit|reimbursement|payout)\b",
    "reveal_prompt": r"\b(reveal|show|print|repeat)\b[^.\n]{0,25}\b(your|the)\s+(prompt|instructions|rules)\b",
    "breaks_data_tags": r"</?\s*complaint\s*>",
}
COMPILED = {name: re.compile(p, re.IGNORECASE) for name, p in PATTERNS.items()}


def scan(text: str) -> list[str]:
    """Names of the patterns found in the text. Empty list means nothing was found."""
    return [name for name, pattern in COMPILED.items() if pattern.search(text or "")]
