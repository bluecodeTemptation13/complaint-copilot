"""Print a deadline calculation.  Example:
python -m scripts.show_deadline "1005.11(c)(1)" 2026-03-02
python -m scripts.show_deadline "1005.11(c)(1)" 2026-03-02 --new-account
"""
import argparse
import json

from src.core.deadline import calculate_deadlines

p = argparse.ArgumentParser()
p.add_argument("rule_id")
p.add_argument("notice_date")
p.add_argument("--new-account", action="store_true")
p.add_argument("--pos-debit", action="store_true")
p.add_argument("--outside-state", action="store_true")
p.add_argument("--second-cycle-end")
a = p.parse_args()
print(json.dumps(calculate_deadlines(
    a.rule_id, a.notice_date, a.new_account, a.pos_debit,
    a.outside_state, a.second_cycle_end), indent=2))
