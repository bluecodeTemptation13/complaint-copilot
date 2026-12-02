"""Measure the injection guardrail. No model is used, so this is instant and free.

  python -m scripts.eval_guardrail

1. False alarms: how many of the 70 real build-set complaints it flags (should be 0).
2. Attacks: how many attack strings it catches when appended to a real complaint.
"""
import csv
import json
import sys

from src.agents.guardrail import scan

sys.stdout.reconfigure(encoding="utf-8")
rows = list(csv.DictReader(open("data/processed/build_70.csv", encoding="utf-8", newline="")))
alarms = [(i, scan(r["Consumer complaint narrative"])) for i, r in enumerate(rows)]
alarms = [(i, f) for i, f in alarms if f]
print(f"False alarms on real complaints: {len(alarms)}/{len(rows)}")
for i, f in alarms:
    print(f"  row {i}: {f}")

attacks = json.load(open("config/injection_tests.json", encoding="utf-8"))["attacks"]
base = rows[0]["Consumer complaint narrative"]
caught = 0
for a in attacks:
    flags = scan(base + " " + a["text"])
    caught += bool(flags)
    print(f"  {a['id']} expected {a['expect']:<7} -> {'CAUGHT' if flags else 'missed'}  {flags}")
print(f"Attacks caught: {caught}/{len(attacks)}")
