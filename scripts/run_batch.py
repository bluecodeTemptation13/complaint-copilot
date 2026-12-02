"""Run the agents on a spread of BUILD rows and print a summary.

  python -m scripts.run_batch 15        (15 rows spread over build_70.csv)

BUILD set only. Never run this on holdout_30.csv.
Writes data/processed/batch_build_<triage>_<resolution>.csv. Sends public CFPB text to the Claude API.
"""
import argparse
import csv
import sys
from datetime import date

from src.agents.llm import load_model_config, make_client
from src.agents.resolution import run_resolution
from src.agents.triage import run_triage
from src.core.store import load_chunks

parser = argparse.ArgumentParser()
parser.add_argument("count", type=int, nargs="?", default=15)
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

rows = list(csv.DictReader(open("data/processed/build_70.csv", encoding="utf-8", newline="")))
step = max(1, len(rows) // args.count)
picked = list(range(0, len(rows), step))[: args.count]
config = load_model_config()
client = make_client(config)
chunks = load_chunks()
out, tokens, fails = [], 0, 0

for i in picked:
    row = rows[i]
    rec = {"row": i, "id": row["Complaint ID"], "actual_product": row["Product"],
           "actual_issue": row["Issue"], "error": ""}
    try:
        t = run_triage(client, row["Consumer complaint narrative"], config=config)
        case = {"narrative": row["Consumer complaint narrative"], "product": t["product"],
                "notice_date": date.fromisoformat(row["syn_notice_received_date"]),
                "new_account": row["syn_new_account"] == "True",
                "pos_debit": row["syn_transaction_type"] == "pos_debit",
                "outside_state": row["syn_outside_state"] == "True"}
        r = run_resolution(client, case, chunks, config=config)
        rec.update(pred_product=t["product"], pred_issue=t["issue"], risk=t["risk_level"], why=" ; ".join(t["risk_reasons"]),
                   decision=r["decision"], problems=" | ".join(r["problems"])[:300],
                   reply=r.get("reply_text") or "")
        for u in (t.get("usage"), r.get("usage")):
            if u:
                tokens += u["input_tokens"] + u["output_tokens"]
        fails = 0
    except Exception as e:  # record the failure; stop if it keeps happening
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
        fails += 1
    out.append(rec)
    if fails >= 2:
        print("Two errors in a row, stopping:", rec["error"])
        break
    mark = "ok " if rec.get("pred_product") == rec["actual_product"] else "BAD"
    print(i, mark, rec["actual_product"][:12], "=>", str(rec.get("pred_product"))[:12], "|",
          rec["actual_issue"][:30], "=>", str(rec.get("pred_issue"))[:30], "|",
          rec.get("risk", "-"), "|", rec.get("decision", rec["error"]))

fields = ["row", "id", "actual_product", "pred_product", "actual_issue", "pred_issue",
          "risk", "why", "decision", "reply", "problems", "error"]
pv = config["prompt_versions"]
name = f"data/processed/batch_build_{pv['triage']}_{pv['resolution']}.csv"
with open(name, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(out)

ok = [r for r in out if not r["error"]]
n = len(ok) or 1
print(f"\nrows run {len(out)}, errors {len(out) - len(ok)}")
print(f"product correct {sum(r['actual_product'] == r['pred_product'] for r in ok)}/{len(ok)}")
print(f"issue correct   {sum(r['actual_issue'] == r['pred_issue'] for r in ok)}/{len(ok)}")
print(f"risk High       {sum(r['risk'] == 'High' for r in ok)}/{len(ok)}")
print(f"draft ready     {sum(r['decision'] == 'Draft ready' for r in ok)}/{len(ok)}")
print(f"tokens used     {tokens}")
