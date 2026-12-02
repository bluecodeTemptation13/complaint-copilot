"""Approve or reject a draft with the token from run_flow.

  python -m scripts.decide <token> approve --approver Asha
  python -m scripts.decide <token> reject --approver Asha --comment "Wrong rule"
"""
import argparse
import sys

from src.agents.llm import load_model_config
from src.flow import approval, audit

parser = argparse.ArgumentParser()
parser.add_argument("token")
parser.add_argument("decision", choices=["approve", "reject"])
parser.add_argument("--approver", required=True)
parser.add_argument("--comment", default="")
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

config = load_model_config()
versions = config["prompt_versions"]
try:
    status = approval.decide(audit.connect(), args.token, args.decision, args.approver,
                             args.comment, model=config["model"],
                             prompt_version=f"{versions['triage']}+{versions['resolution']}")
except approval.ApprovalError as error:
    raise SystemExit(f"Refused: {error}")
print(f"Status is now: {status}")
