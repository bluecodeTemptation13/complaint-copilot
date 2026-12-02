"""Score triage on the 30 held-back complaints.

  python -m scripts.eval_triage

The holdout is run ONCE per model and prompt version. If a results file already exists
the script stops, so the held-back cases cannot be used to tune quietly. Use --rerun only
after a recorded change; the new file is marked as a rerun.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.agents.llm import load_model_config, make_client
from src.agents.triage import run_triage

parser = argparse.ArgumentParser()
parser.add_argument("--rerun", action="store_true")
parser.add_argument("--change", default=None, help="what changed since the first run")
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

config = load_model_config()
tag = f"{config['prompt_versions']['triage']}_{config['model'].replace(':', '-')}"
out_dir = Path("data/eval")
target = out_dir / f"triage_holdout_{tag}.json"
if target.exists() and not args.rerun:
    raise SystemExit(f"Already run: {target}. The holdout is used once per model and prompt "
                     f"version. Pass --rerun only after a recorded change.")
if args.rerun:
    target = out_dir / f"triage_holdout_{tag}_rerun_{datetime.now():%Y%m%d%H%M}.json"

path = Path("data/processed/holdout_30.csv")
rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
client = make_client(config)
results = []
for i, row in enumerate(rows):
    t = run_triage(client, row["Consumer complaint narrative"], config=config)
    results.append({"complaint_id": row["Complaint ID"], "actual_product": row["Product"],
                    "pred_product": t["product"], "actual_issue": row["Issue"],
                    "pred_issue": t["issue"], "risk": t["risk_level"],
                    "risk_reasons": t["risk_reasons"], "invalid": bool(t["problems"])})
    print(f"{i + 1}/{len(rows)} {'ok ' if results[-1]['actual_product'] == t['product'] else 'BAD'} "
          f"{row['Product'][:14]} => {str(t['product'])[:14]} | {t['risk_level']}")

n = len(results)
product_ok = sum(r["actual_product"] == r["pred_product"] for r in results)
issue_ok = sum(r["actual_issue"] == r["pred_issue"] for r in results)
by_product = {}
for r in results:
    c = by_product.setdefault(r["actual_product"], [0, 0])
    c[0] += r["actual_product"] == r["pred_product"]
    c[1] += 1
reg = lambda p: "Reg Z" if p == "Credit card" else "Reg E"
wrong_regulation = sum(reg(r["actual_product"]) != reg(r["pred_product"]) for r in results
                       if r["pred_product"])
summary = {
    "model": client.model, "triage_prompt": config["prompt_versions"]["triage"], "cases": n,
    "product_accuracy": f"{product_ok}/{n}", "issue_accuracy_exact": f"{issue_ok}/{n}",
    "wrong_regulation": f"{wrong_regulation}/{n}",
    "risk_high": f"{sum(r['risk'] == 'High' for r in results)}/{n}",
    "invalid_output": f"{sum(r['invalid'] for r in results)}/{n}",
    "product_by_class": {k: f"{a}/{b}" for k, (a, b) in by_product.items()},
    "rerun": args.rerun, "change": args.change, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "holdout_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
}
out_dir.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps({"summary": summary, "rows": results}, indent=1), encoding="utf-8")
print("\n" + json.dumps(summary, indent=1))
print("Product confusions:", dict(Counter((r["actual_product"][:12], str(r["pred_product"])[:12])
      for r in results if r["actual_product"] != r["pred_product"])))
