"""Human approval for High-risk drafts. A local stand-in for a Logic App or Power Automate flow.

The reviewer gets a signed, single-use, expiring token (in a real flow: a link in a Teams
message or an email). Approve sets Approved. Reject needs a comment and sets Rejected.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.flow import audit

SECRET_FILE = Path("data/secret.key")
LIFETIME = timedelta(hours=24)


class ApprovalError(RuntimeError):
    pass


def _secret() -> bytes:
    if os.environ.get("APPROVAL_SECRET"):
        return os.environ["APPROVAL_SECRET"].encode()
    if not SECRET_FILE.exists():
        SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        SECRET_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    return SECRET_FILE.read_text(encoding="utf-8").strip().encode()


def _sign(payload: bytes) -> str:
    return hmac.new(_secret(), payload, hashlib.sha256).hexdigest()


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(timezone.utc)


def create_token(db, complaint_id: str, now: datetime | None = None) -> str:
    nonce = secrets.token_urlsafe(16)
    expires = _now(now) + LIFETIME
    db.execute("INSERT INTO tokens (nonce, complaint_id, expires_at) VALUES (?, ?, ?)",
               (nonce, complaint_id, expires.isoformat()))
    db.commit()
    payload = json.dumps({"c": complaint_id, "n": nonce}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(payload).decode() + "." + _sign(payload)


def _check_token(db, token: str, now: datetime | None) -> tuple[str, str]:
    try:
        body, signature = token.rsplit(".", 1)
        payload = base64.urlsafe_b64decode(body.encode())
        data = json.loads(payload)
    except Exception:
        raise ApprovalError("Malformed approval token")
    if not hmac.compare_digest(signature, _sign(payload)):
        raise ApprovalError("Invalid approval token signature")
    row = db.execute("SELECT * FROM tokens WHERE nonce = ? AND complaint_id = ?",
                     (data["n"], data["c"])).fetchone()
    if not row:
        raise ApprovalError("Unknown approval token")
    if row["used_at"]:
        raise ApprovalError("This approval link was already used")
    if _now(now) > datetime.fromisoformat(row["expires_at"]):
        raise ApprovalError("This approval link has expired")
    return data["c"], data["n"]


def decide(db, token: str, decision: str, approver: str, comment: str | None = None,
           now: datetime | None = None, model: str | None = None,
           prompt_version: str | None = None) -> str:
    """decision is 'approve' or 'reject'. Returns the new status."""
    if decision not in ("approve", "reject"):
        raise ApprovalError("Decision must be approve or reject")
    if not approver.strip():
        raise ApprovalError("An approver name is required")
    if decision == "reject" and not (comment or "").strip():
        raise ApprovalError("A comment is required when rejecting")
    complaint_id, nonce = _check_token(db, token, now)
    case = audit.get_case(db, complaint_id)
    if not case or case["status"] != "Pending approval":
        raise ApprovalError("This case is not waiting for approval")
    stamp = _now(now).isoformat(timespec="seconds")
    drafted = [r for r in audit.history(db, complaint_id) if r["event"] == "drafted"]
    trace_id = drafted[-1]["trace_id"] if drafted else None   # link back to the run
    status = "Approved" if decision == "approve" else "Rejected"
    db.execute("UPDATE tokens SET used_at = ? WHERE nonce = ?", (stamp, nonce))
    audit.set_case(db, complaint_id, status, at=stamp)
    audit.log(db, at=stamp, complaint_id=complaint_id, event="human_decision",
              rule=case["rule"], due_date=case["due_date"], model=model,
              prompt_version=prompt_version, decision=status, approver=approver.strip(),
              trace_id=trace_id,
              comment=(comment or "").strip() or None)
    return status
