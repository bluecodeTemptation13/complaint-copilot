"""Print the audit trail.

  python -m scripts.show_audit               (all rows)
  python -m scripts.show_audit 23052448      (one complaint)
"""
import sys

from src.flow import audit

sys.stdout.reconfigure(encoding="utf-8")
rows = audit.history(audit.connect(), sys.argv[1] if len(sys.argv) > 1 else None)
if not rows:
    print("No audit rows yet.")
for r in rows:
    print(f"{r['at']}  {r['complaint_id']}  {r['event']:<15} rule={r['rule']}  due={r['due_date']}  "
          f"model={r['model']}  prompts={r['prompt_version']}  decision={r['decision']}  "
          f"approver={r['approver']}  comment={r['comment']}  trace={r['trace_id']}")
