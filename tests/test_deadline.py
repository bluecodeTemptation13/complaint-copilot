import pytest

from src.core.deadline import DeadlineError, calculate_deadlines

E1 = "1005.11(c)(1)"


def by_name(result, name):
    return next(m for m in result["milestones"] if m["name"] == name)


def test_assignment_example_skips_weekends():
    r = calculate_deadlines(E1, "2026-03-02")
    assert r["headline"]["due_date"] == "2026-03-16"
    assert r["headline"]["weekend_days_skipped"] == 4
    assert len(r["headline"]["days_counted"]) == 10
    assert by_name(r, "extended_investigation_limit")["due_date"] == "2026-04-16"


def test_holiday_is_skipped():
    # Thanksgiving, 26 Nov 2026, falls inside the window
    r = calculate_deadlines(E1, "2026-11-20")
    assert r["headline"]["due_date"] == "2026-12-07"
    assert [h["date"] for h in r["headline"]["holidays_skipped"]] == ["2026-11-26"]


def test_new_account_gets_20_and_90():
    r = calculate_deadlines(E1, "2026-03-02", new_account=True)
    assert r["headline"]["due_date"] == "2026-03-30"
    assert r["headline"]["citation"] == "1005.11(c)(3)(i)"
    assert by_name(r, "extended_investigation_limit")["due_date"] == "2026-05-31"
    assert by_name(r, "extended_investigation_limit")["falls_on_non_business_day"]


@pytest.mark.parametrize("flag", ["pos_debit", "outside_state"])
def test_pos_or_outside_state_extends_only_the_long_limit(flag):
    r = calculate_deadlines(E1, "2026-03-02", **{flag: True})
    assert r["headline"]["due_date"] == "2026-03-16"
    assert by_name(r, "extended_investigation_limit")["days"] == 90


def test_year_boundary_with_two_holidays():
    r = calculate_deadlines(E1, "2026-12-23")
    assert r["headline"]["due_date"] == "2027-01-08"
    assert [h["date"] for h in r["headline"]["holidays_skipped"]] == [
        "2026-12-25", "2027-01-01"]


def test_reg_z_uses_calendar_days():
    r = calculate_deadlines("1026.13(c)(1)", "2026-03-02")
    assert r["headline"]["due_date"] == "2026-04-01"
    assert by_name(r, "resolve_dispute")["due_date"] == "2026-05-31"


def test_reg_z_billing_cycle_can_shorten_the_limit():
    r = calculate_deadlines("1026.13(c)(2)", "2026-03-02",
                            second_cycle_end="2026-05-05")
    assert by_name(r, "resolve_dispute")["due_date"] == "2026-05-05"


def test_reg_z_billing_cycle_never_exceeds_90_days():
    r = calculate_deadlines("1026.13(c)(2)", "2026-03-02",
                            second_cycle_end="2026-06-15")
    assert by_name(r, "resolve_dispute")["due_date"] == "2026-05-31"


def test_unknown_rule_fails_loudly():
    with pytest.raises(DeadlineError):
        calculate_deadlines("1005.6(b)", "2026-03-02")


@pytest.mark.parametrize("notice", ["2025-12-31", "2027-12-27"])
def test_outside_calendar_fails_loudly(notice):
    with pytest.raises(DeadlineError):
        calculate_deadlines(E1, notice)
