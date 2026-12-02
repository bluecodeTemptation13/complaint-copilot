"""Run triage and resolution on one complaint from the BUILD set.

  python -m scripts.run_case 0            (row number in build_70.csv)

Needs ANTHROPIC_API_KEY in .env. Sends the complaint text, which is public
CFPB data, to the Claude API. Never point this at real customer data.
"""
import argparse
import csv
import json
import sys
from datetime import date

from src.agents.llm import load_model_config, make_client
from src.agents.resolution import run_resolution
from src.agents.triage import run_triage
from src.core.store import load_chunks

parser = argparse.ArgumentParser()
parser.add_argument("row", type=int)
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

rows = list(csv.DictReader(open("data/processed/build_70.csv", encoding="utf-8", newline="")))
row = rows[args.row]
config = load_model_config()
client = make_client(config)

triage = run_triage(client, row["Consumer complaint narrative"], config=config)
case = {
    "narrative": row["Consumer complaint narrative"],
    "product": triage["product"],   # what triage decided, not the answer key
    "notice_date": date.fromisoformat(row["syn_notice_received_date"]),
    "new_account": row["syn_new_account"] == "True",
    "pos_debit": row["syn_transaction_type"] == "pos_debit",
    "outside_state": row["syn_outside_state"] == "True",
}
resolution = run_resolution(client, case, load_chunks(), config=config)
print(json.dumps({"complaint_id": row["Complaint ID"], "model": client.model,
                  "actual_product": row["Product"], "actual_issue": row["Issue"],
                  "triage": triage, "resolution": resolution}, indent=2, default=str))
