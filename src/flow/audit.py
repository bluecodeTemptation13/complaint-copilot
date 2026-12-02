"""Audit trail: one row per event, written to SQLite, never changed or deleted.

Triggers in the database refuse UPDATE and DELETE on the audit table, so the
history cannot be rewritten through this code or by accident.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/copilot.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  complaint_id TEXT NOT NULL,
  event TEXT NOT NULL,
  rule TEXT, due_date TEXT, model TEXT, prompt_version TEXT,
  decision TEXT, approver TEXT, comment TEXT, trace_id TEXT
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
  BEGIN SELECT RAISE(ABORT, 'audit rows cannot be changed'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
  BEGIN SELECT RAISE(ABORT, 'audit rows cannot be deleted'); END;
CREATE TABLE IF NOT EXISTS cases (
  complaint_id TEXT PRIMARY KEY, status TEXT NOT NULL, risk TEXT,
  draft_text TEXT, rule TEXT, due_date TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS tokens (
  nonce TEXT PRIMARY KEY, complaint_id TEXT NOT NULL, expires_at TEXT NOT NULL,
  used_at TEXT
);
"""

COLUMNS = ("complaint_id", "event", "rule", "due_date", "model", "prompt_version",
           "decision", "approver", "comment", "trace_id")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def log(db, at: str | None = None, **fields) -> None:
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown audit fields: {sorted(unknown)}")
    row = {c: fields.get(c) for c in COLUMNS}
    db.execute(f"INSERT INTO audit (at, {', '.join(COLUMNS)}) VALUES (?, {', '.join('?' * len(COLUMNS))})",
               [at or now_iso(), *row.values()])
    db.commit()


def history(db, complaint_id: str | None = None) -> list[dict]:
    query, args = "SELECT * FROM audit", []
    if complaint_id:
        query, args = query + " WHERE complaint_id = ?", [complaint_id]
    return [dict(r) for r in db.execute(query + " ORDER BY id", args)]


def set_case(db, complaint_id: str, status: str, risk=None, draft_text=None,
             rule=None, due_date=None, at: str | None = None) -> None:
    db.execute(
        "INSERT INTO cases (complaint_id, status, risk, draft_text, rule, due_date, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(complaint_id) DO UPDATE SET "
        "status = excluded.status, risk = COALESCE(excluded.risk, risk), "
        "draft_text = COALESCE(excluded.draft_text, draft_text), "
        "rule = COALESCE(excluded.rule, rule), due_date = COALESCE(excluded.due_date, due_date), "
        "updated_at = excluded.updated_at",
        (complaint_id, status, risk, draft_text, rule, due_date, at or now_iso()))
    db.commit()


def get_case(db, complaint_id: str) -> dict | None:
    row = db.execute("SELECT * FROM cases WHERE complaint_id = ?", (complaint_id,)).fetchone()
    return dict(row) if row else None
