"""Run one build-set complaint through the full flow.

  python -m scripts.run_flow 44

Prints the outcome. If a human must approve, it prints the approval token (in a real
flow this would be a link in a Teams message or an email).
"""
import argparse
import csv
import sys

from src.agents.llm import load_model_config, make_client
from src.core.store import load_chunks
from src.flow import audit
from src.flow.pipeline import case_from_row, process
from src.flow.tracing import setup

parser = argparse.ArgumentParser()
parser.add_argument("row", type=int, help="row number in build_70.csv")
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

setup()
rows = list(csv.DictReader(open("data/processed/build_70.csv", encoding="utf-8", newline="")))
config = load_model_config()
db = audit.connect()
out = process(case_from_row(rows[args.row]), make_client(config), load_chunks(), config, db)

t, r = out["triage"], out["resolution"]
print(f"Complaint   {out['complaint_id']}")
print(f"Product     {t['product']}   Issue: {t['issue']}")
print(f"Risk        {t['risk_level']}  {t['risk_reasons']}")
print(f"Decision    {r['decision']}")
print(f"Status      {out['status']}")
if r["reply_text"]:
    print(f"\nDraft reply:\n{r['reply_text']}\nCited: {', '.join(r['cited_paragraph_ids'])}")
if r["problems"]:
    print("\nNotes:", "; ".join(r["problems"])[:400])
if out["approval_token"]:
    print(f"\nApproval needed. Token (keep private):\n{out['approval_token']}")
    print("\nThen run:\n  python -m scripts.decide <token> approve --approver NAME\n"
          "  python -m scripts.decide <token> reject --approver NAME --comment \"why\"")
