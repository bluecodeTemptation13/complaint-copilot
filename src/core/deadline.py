"""Deterministic deadline calculator. No model calls in this module.

Assumptions (state these in the demo):
1. Counting starts the day after the bank receives the notice.
2. "Business day" means not a weekend and not a US federal holiday.
   This follows the assignment. A real bank would use its own calendar.
3. Limits written as plain "days" are counted as calendar days and are
   not moved when they end on a weekend or holiday.
4. The 60-day notice window is not assessed (no statement dates).
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "config"


class DeadlineError(ValueError):
    """Raised instead of returning a date we cannot stand behind."""


def _load(name: str) -> dict:
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


_CAL = _load("holidays.json")
_RULES = _load("deadline_rules.json")
HOLIDAYS = {date.fromisoformat(k): v for k, v in _CAL["holidays"].items()}
COVER_START = date.fromisoformat(_CAL["covers"]["start"])
COVER_END = date.fromisoformat(_CAL["covers"]["end"])


def _check_coverage(day: date) -> None:
    if not COVER_START <= day <= COVER_END:
        raise DeadlineError(
            f"{day} is outside the holiday calendar ({COVER_START} to {COVER_END})"
        )


def _business_days(start: date, count: int) -> dict:
    day, counted, weekend_days, skipped = start, [], 0, []
    while len(counted) < count:
        day += timedelta(days=1)
        _check_coverage(day)
        if day.weekday() >= 5:  # Saturday or Sunday
            weekend_days += 1
        elif day in HOLIDAYS:
            skipped.append({"date": day.isoformat(), "name": HOLIDAYS[day]})
        else:
            counted.append(day.isoformat())
    return {
        "due_date": day.isoformat(),
        "unit": "business_days",
        "days": count,
        "days_counted": counted,
        "weekend_days_skipped": weekend_days,
        "holidays_skipped": skipped,
    }


def _calendar_days(start: date, count: int) -> dict:
    due = start + timedelta(days=count)
    _check_coverage(due)
    return {
        "due_date": due.isoformat(),
        "unit": "calendar_days",
        "days": count,
        "falls_on_non_business_day": due.weekday() >= 5 or due in HOLIDAYS,
    }


def _milestone(name: str, citation: str, applies: str, working: dict) -> dict:
    return {"name": name, "citation": citation, "applies": applies, **working}


def _reg_e(start: date, new_account: bool, pos_debit: bool, outside_state: bool):
    cfg = _RULES["reg_e"]
    short = cfg["investigate_days"]["new_account" if new_account else "standard"]
    longer = new_account or pos_debit or outside_state
    extended = cfg["extended_days"]["longer" if longer else "standard"]
    short_cite = "1005.11(c)(3)(i)" if new_account else "1005.11(c)(1)"
    long_cite = "1005.11(c)(3)(ii)" if longer else "1005.11(c)(2)"
    milestones = [
        _milestone("determine_whether_error_occurred", short_cite, "always",
                   _business_days(start, short)),
        _milestone("provisional_credit", "1005.11(c)(2)(i)",
                   "only if the investigation will be extended",
                   _business_days(start, short)),
        _milestone("extended_investigation_limit", long_cite,
                   "only if the conditions for extension are met",
                   _calendar_days(start, extended)),
    ]
    follow_ups = [
        "Report results within 3 business days after completing the investigation",
        "Correct a confirmed error within 1 business day after determining it",
        "If provisionally credited, tell the consumer within 2 business days",
    ]
    return milestones, follow_ups


def _reg_z(start: date, second_cycle_end: date | None):
    cfg = _RULES["reg_z"]
    resolve = _calendar_days(start, cfg["resolve_max_days"])
    notes = []
    if second_cycle_end is None:
        notes.append("Billing cycle dates unknown: showing the 90-day outer limit only. "
                     "The two-cycle limit may be earlier.")
    else:
        if second_cycle_end <= start:
            raise DeadlineError("second_cycle_end must be after the notice date")
        if second_cycle_end < date.fromisoformat(resolve["due_date"]):
            _check_coverage(second_cycle_end)
            resolve = {
                "due_date": second_cycle_end.isoformat(),
                "unit": "billing_cycles",
                "days": (second_cycle_end - start).days,
            }
    milestones = [
        _milestone("acknowledge_notice", "1026.13(c)(1)",
                   "unless the dispute is resolved within this period",
                   _calendar_days(start, cfg["acknowledge_days"])),
        _milestone("resolve_dispute", "1026.13(c)(2)", "always", resolve),
    ]
    return milestones, notes


def calculate_deadlines(
    rule_id: str,
    notice_received_date: date | str,
    new_account: bool = False,
    pos_debit: bool = False,
    outside_state: bool = False,
    second_cycle_end: date | str | None = None,
) -> dict:
    """Return every milestone for the rule, with the working shown."""
    if isinstance(notice_received_date, str):
        notice_received_date = date.fromisoformat(notice_received_date)
    if isinstance(second_cycle_end, str):
        second_cycle_end = date.fromisoformat(second_cycle_end)
    _check_coverage(notice_received_date)

    if rule_id.startswith(_RULES["reg_e"]["citation_prefix"]):
        milestones, notes = _reg_e(notice_received_date, new_account,
                                   pos_debit, outside_state)
        headline = "determine_whether_error_occurred"
    elif rule_id.startswith(_RULES["reg_z"]["citation_prefix"]):
        milestones, notes = _reg_z(notice_received_date, second_cycle_end)
        headline = "acknowledge_notice"
    else:
        raise DeadlineError(f"No deadline rule for '{rule_id}'. Needs specialist review.")

    return {
        "rule_id": rule_id,
        "rule_table_version": _RULES["version"],
        "start_date": notice_received_date.isoformat(),
        "headline": next(m for m in milestones if m["name"] == headline),
        "milestones": milestones,
        "notes": notes + ["60-day notice timeliness not assessed"],
    }
