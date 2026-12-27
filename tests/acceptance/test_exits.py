"""Acceptance tests. Exit rules of plans/preregistration.md §2.2, hand-derived."""
import pandas as pd
import pytest
data = pytest.importorskip("ecl.data")
exits = pytest.importorskip("ecl.exits")
M = data.month_index
S = data.SNAPSHOT


def loans(rows):
    cols = ["id", "issue_m", "term", "status", "state", "last_pymnt_m", "settle_flag", "settle_flag_m"]
    df = pd.DataFrame(rows, columns=cols)
    df["last_pymnt_m"] = pd.array(df["last_pymnt_m"], dtype="Int64")
    df["settle_flag_m"] = pd.array(df["settle_flag_m"], dtype="Int64")
    return df


def ex(rows, k=6, **kw):
    return exits.exit_table(loans(rows), k, **kw).set_index("id")


def test_charge_off_dates_last_payment_plus_k():
    t = ex([(1, M("Jan-2015"), 36, "Charged Off", "CA", M("Jun-2016"), "N", None)])
    assert t.loc[1, "exit"] == "default"
    assert t.loc[1, "exit_m"] == M("Jun-2016") + 6
    assert t.loc[1, "exit_age"] == M("Jun-2016") + 6 - M("Jan-2015")


def test_settled_charge_off_uses_earlier_of_last_payment_and_flag_date():
    t = ex([(1, M("Jan-2015"), 36, "Charged Off", "CA", M("Jun-2016"), "Y", M("Mar-2016")),
            (2, M("Jan-2015"), 36, "Charged Off", "CA", M("Jun-2016"), "Y", M("Dec-2016"))])
    assert t.loc[1, "exit_m"] == M("Mar-2016") + 6
    assert t.loc[2, "exit_m"] == M("Jun-2016") + 6


def test_charge_off_without_payment_uses_issue_plus_k_and_cap_at_snapshot():
    t = ex([(1, M("Jan-2015"), 36, "Charged Off", "CA", None, "N", None),
            (2, M("Jan-2018"), 36, "Charged Off", "CA", M("Dec-2018"), "N", None)])
    assert t.loc[1, "exit_m"] == M("Jan-2015") + 6
    assert t.loc[2, "exit_m"] == S          # Dec-2018 + 6 = Jun-2019, capped at Mar-2019
    assert t.loc[2, "exit"] == "default"


def test_prepay_needs_three_months_before_maturity_else_matured_censored():
    issue = M("Jan-2015")
    t = ex([(1, issue, 36, "Fully Paid", "CA", issue + 33, "N", None),   # maturity - 3: prepay
            (2, issue, 36, "Fully Paid", "CA", issue + 34, "N", None),   # maturity - 2: matured
            (3, issue, 36, "Fully Paid", "CA", issue + 10, "N", None)])
    assert t.loc[1, "exit"] == "prepay" and t.loc[1, "exit_m"] == issue + 33
    assert t.loc[2, "exit"] == "censored" and t.loc[2, "exit_m"] == issue + 34
    assert t.loc[3, "exit"] == "prepay" and t.loc[3, "exit_age"] == 10


def test_open_loans_censored_at_snapshot():
    for st in ("Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)"):
        t = ex([(1, M("Jan-2017"), 36, st, "CA", M("Jan-2019"), "N", None)])
        assert t.loc[1, "exit"] == "censored" and t.loc[1, "exit_m"] == S


def test_exclusions_flagged_not_dropped():
    t = ex([(1, M("Jan-2010"), 36, "Does not meet the credit policy. Status:Charged Off", "CA", M("Jun-2011"), "N", None),
            (2, M("Jan-2015"), 36, "Current", "IA", M("Jan-2019"), "N", None),
            (3, M("Jan-2015"), 36, "Current", "CA", M("Jan-2019"), "N", None)])
    assert bool(t.loc[1, "excluded"]) and bool(t.loc[2, "excluded"]) and not bool(t.loc[3, "excluded"])
    t2 = ex([(1, M("Jan-2010"), 36, "Does not meet the credit policy. Status:Charged Off", "CA", M("Jun-2011"), "N", None)],
            exclude_policy=False)
    assert not bool(t2.loc[1, "excluded"]) and t2.loc[1, "exit"] == "default"


def test_k_changes_only_default_dates():
    rows = [(1, M("Jan-2015"), 36, "Charged Off", "CA", M("Jun-2016"), "N", None),
            (2, M("Jan-2015"), 36, "Fully Paid", "CA", M("Jun-2016"), "N", None)]
    a, b = ex(rows, k=5), ex(rows, k=6)
    assert b.loc[1, "exit_m"] - a.loc[1, "exit_m"] == 1
    assert a.loc[2, "exit_m"] == b.loc[2, "exit_m"]
