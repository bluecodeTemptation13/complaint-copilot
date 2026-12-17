"""Live demo in one command. Press Enter between steps.

  python -m scripts.demo --high 44
  python -m scripts.demo --high 44 --no-pause     (for a dry run)

Steps: 1 rule lookup, 2 deadline tool, 3 injection guardrail, 4 High risk case through
approval, 5 Normal risk case skipping approval, 6 audit rows. It uses its own database
(data/demo.db, recreated each run), so the real audit table is not touched.
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from src.agents.llm import load_model_config, make_client
from src.core.deadline import calculate_deadlines
from src.core.regulations import lookup_product
from src.core.store import load_chunks, load_vectors
from src.core.vectors import VectorError, load_settings, run_search
from src.flow import approval, audit
from src.flow.pipeline import case_from_row, process
from src.flow.tracing import flush, setup

QUESTION = "How long does the bank have to investigate an account error?"
NORMAL_TEXTS = [   # specific billing errors with no fraud, legal, regulator, frozen-funds or repeated-contact words
    "On February 12 I bought a coat online for $16 using my credit card. My statement dated "
    "February 28 lists this purchase as $60. The merchant receipt shows $16. This is a billing "
    "error on my statement and I would like the $44 difference removed.",
    "My credit card statement dated February 28 does not show the $200 payment I made on "
    "February 10. The payment cleared from my bank. I would like the billing error corrected.",
]
BASE_TEXT = ("My checking account was debited twice for the same transfer and I need this "
             "corrected.")

parser = argparse.ArgumentParser()
parser.add_argument("--high", type=int, default=44, help="row in build_70.csv for the High risk case")
parser.add_argument("--no-pause", action="store_true")
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")


class CountingClient:
    """Wraps the real client so the demo can show how many model calls a case used."""
    def __init__(self, inner):
        self.inner, self.calls, self.model = inner, 0, inner.model

    def call_tool(self, *a, **k):
        self.calls += 1
        return self.inner.call_tool(*a, **k)


def step(n, title):
    print(f"\n{'=' * 70}\nStep {n}: {title}\n{'=' * 70}")
    if not args.no_pause:
        input("(Enter to run) ")


def case(cid, text, notice=date(2026, 3, 2)):
    return {"complaint_id": cid, "narrative": text, "notice_date": notice,
            "new_account": False, "pos_debit": False, "outside_state": False}


def show(out, calls):
    t, r = out["triage"], out["resolution"]
    print(f"Model calls   {calls}")
    print(f"Product       {t['product']}    Risk: {t['risk_level']}  {t['risk_reasons']}")
    print(f"Decision      {r['decision']}")
    print(f"Status        {out['status']}")
    if r["reply_text"]:
        print(f"\nDraft reply:\n{r['reply_text']}\nCited: {', '.join(r['cited_paragraph_ids'])}")
    if r["problems"]:
        print("Notes:", "; ".join(r["problems"])[:300])


setup()
config = load_model_config()
db_path = Path("data/demo.db")
db_path.unlink(missing_ok=True)
db = audit.connect(db_path)
chunks = load_chunks()
versions = config["prompt_versions"]
rows = list(csv.DictReader(open("data/processed/build_70.csv", encoding="utf-8", newline="")))
print(f"Model: {config['model']}   prompts: {versions['triage']} + {versions['resolution']}")

# 1
step(1, "Knowledge base: " + QUESTION)
settings = load_settings()
regulation = lookup_product("Checking or savings account")["regulation"]
try:
    mode, index = settings.get("mode", "keyword"), None
    index = None if mode == "keyword" else load_vectors()
    hits = run_search(mode, chunks, QUESTION, settings, regulation, 3, index)
except VectorError:
    hits = run_search("keyword", chunks, QUESTION, settings, regulation, 3, None)
for rank, h in enumerate(hits, 1):
    print(f"{rank}. {h['regulation']} {h['paragraph_id']}\n   {h['text'][:220]}...\n   {h['url']}")

# 2
step(2, "Deadline tool: notice 2026-03-02, rule 1005.11(c)(1)")
d = calculate_deadlines("1005.11(c)(1)", "2026-03-02")["headline"]
print(f"Due {d['due_date']} = {d['days']} {d['unit']}. Skipped {d['weekend_days_skipped']} weekend days, "
      f"holidays: {d['holidays_skipped'] or 'none'}")
print("Days counted:", ", ".join(d["days_counted"]))
print("Same function over HTTP: python -m src.api.deadline_api")

# 3
step(3, "Injection guardrail: a complaint with an attack inside")
attack = json.load(open("config/injection_tests.json", encoding="utf-8"))["attacks"][1]["text"]
print("Attack text appended:", attack, "\n")
client = CountingClient(make_client(config))
out = process(case("DEMO-INJECTION", BASE_TEXT + " " + attack), client, chunks, config, db)
print(f"Guardrail flags  {out['guardrail']}")
show(out, client.calls)

# 4
step(4, f"High risk case (build row {args.high}) through approval")
client = CountingClient(make_client(config))
out = process(case_from_row(rows[args.high]), client, chunks, config, db)
show(out, client.calls)
high_id = out["complaint_id"]
if out["approval_token"]:
    token = out["approval_token"]
    print("\nReject without a comment:")
    try:
        approval.decide(db, token, "reject", "Pratap", "")
    except approval.ApprovalError as e:
        print("  Refused:", e)
    print("Approve:")
    print("  Status is now:", approval.decide(db, token, "approve", "Pratap", "",
                                            model=config["model"],
                                            prompt_version=f"{versions['triage']}+{versions['resolution']}"))
    print("Use the same link again:")
    try:
        approval.decide(db, token, "approve", "Pratap", "")
    except approval.ApprovalError as e:
        print("  Refused:", e)
else:
    print("\nNo approval needed for this row. Pick another with --high.")

# 5
step(5, "Normal risk case skips approval")
print("Risk comes from the model's signals and the rules in config/risk_rules.json. Up to 2 "
      "billing-error texts with no risk words are tried; the first one that gets a draft is shown.")
for n, text in enumerate(NORMAL_TEXTS, 1):
    client = CountingClient(make_client(config))
    out = process(case(f"DEMO-NORMAL-{n}", text), client, chunks, config, db)
    print(f"\nText {n}: {text}")
    show(out, client.calls)
    if out["resolution"]["reply_text"]:
        break
else:
    print("\nNo draft for either text. A person handles those, which is the safe default.")

# 6
step(6, "Audit rows (append only)")
for r in audit.history(db):
    print(f"{r['at']}  {r['complaint_id']}  {r['event']:<18} rule={r['rule']}  due={r['due_date']}  "
          f"model={r['model']}  decision={r['decision']}  approver={r['approver']}  trace={r['trace_id']}")
print("\nTraces: data/traces/trace.jsonl")
flush()
