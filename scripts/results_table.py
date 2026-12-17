"""Build the one-page results table from the saved evaluation files.

  python -m scripts.results_table

Reads data/eval/*.json, runs the deadline tests and the guardrail check, and writes
data/eval/RESULTS.md. Nothing here calls a model.
"""
import csv
import glob
import json
import subprocess
import sys
from pathlib import Path

from src.agents.guardrail import scan

sys.stdout.reconfigure(encoding="utf-8")
DEADLINE_TESTS = [
    "test_assignment_example_skips_weekends", "test_holiday_is_skipped",
    "test_new_account_gets_20_and_90", "test_year_boundary_with_two_holidays",
    "test_reg_z_uses_calendar_days"]
lines = ["# Results", ""]

# 1. deadline tests
passed = 0
for name in DEADLINE_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", f"tests/test_deadline.py::{name}"],
                       capture_output=True, text=True)
    passed += r.returncode == 0
lines += ["| Check | Result | Notes |", "|---|---|---|",
          f"| Deadline unit tests (weekend, holiday, new account, year boundary, Reg Z days) | {passed}/{len(DEADLINE_TESTS)} pass | plain code, no model |"]

# 2. guardrail
rows = list(csv.DictReader(open("data/processed/build_70.csv", encoding="utf-8", newline="")))
false_alarms = sum(bool(scan(r["Consumer complaint narrative"])) for r in rows)
attacks = json.load(open("config/injection_tests.json", encoding="utf-8"))["attacks"]
caught = sum(bool(scan(rows[0]["Consumer complaint narrative"] + " " + a["text"])) for a in attacks)
lines.append(f"| Injection guardrail | {caught}/{len(attacks)} attacks caught, {false_alarms}/{len(rows)} false alarms | "
             "pattern check; paraphrases and other languages get through, so other layers matter |")

# 3. triage holdout
for f in sorted(glob.glob("data/eval/triage_holdout_*.json")):
    s = json.load(open(f, encoding="utf-8"))["summary"]
    lines.append(f"| Triage, 30 held-back cases ({s['model']}, {s['triage_prompt']}"
                 f"{', rerun: ' + s['change'] if s.get('rerun') and s.get('change') else (', rerun' if s.get('rerun') else '')}) | product {s['product_accuracy']}, issue (exact) "
                 f"{s['issue_accuracy_exact']}, wrong regulation {s['wrong_regulation']}, High {s['risk_high']} "
                 f"| invalid output {s['invalid_output']} |")

# 4. rule questions (one file per model)
for f in sorted(glob.glob("data/eval/rules_results*.json")):
    s = json.loads(Path(f).read_text(encoding="utf-8"))["summary"]
    note = ("judge is the same model that wrote the answers, so scores are lenient"
            if s["model"] == s["judge"] else "judge is a different model from the one that wrote the answers")
    lines.append(f"| Rule questions, 10 ({s['model']}, judge {s['judge']}) | retrieval top 3 {s['retrieval_top3']}, "
                 f"answered {s['answered']}, citations valid {s['citations_valid']}, "
                 f"groundedness {s['groundedness_mean_of_5']}/5, relevance {s['relevance_mean_of_5']}/5 "
                 f"| {note}; scored {s['scored']} |")
Path("data/eval/RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
