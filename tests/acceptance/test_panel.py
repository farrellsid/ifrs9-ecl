"""Acceptance tests. Loan-month cells: at-risk and event counts, hand-derived."""
import pandas as pd
import pytest
panel = pytest.importorskip("ecl.panel")


def test_cells_count_at_risk_and_events():
    loans = pd.DataFrame({"id": [1, 2, 3, 4], "issue_m": [100, 100, 101, 100], "grade": ["A", "A", "A", "B"]})
    exits = pd.DataFrame({"id": [1, 2, 3, 4], "exit": ["default", "prepay", "censored", "default"],
                          "exit_m": [103, 102, 103, 101], "exit_age": [3, 2, 2, 1],
                          "excluded": [False, False, False, True], "reason": ["", "", "", "state"]})
    c = panel.build_cells(loans, exits, ["grade"])
    c = c.set_index(["grade", "age", "cal_m"]).sort_index()
    # loan 1: ages 1,2,3 (cal 101,102,103), default at 3; loan 2: ages 1,2 (101,102), prepay at 2;
    # loan 3: ages 1,2 (102,103), censored; loan 4 excluded.
    assert c.loc[("A", 1, 101), "at_risk"] == 2
    assert c.loc[("A", 2, 102), "at_risk"] == 2 and c.loc[("A", 2, 102), "n_prepay"] == 1
    assert c.loc[("A", 1, 102), "at_risk"] == 1 and c.loc[("A", 1, 102), "n_default"] == 0
    assert c.loc[("A", 3, 103), "n_default"] == 1
    assert c.loc[("A", 2, 103), "at_risk"] == 1 and c.loc[("A", 2, 103), "n_default"] == 0
    assert "B" not in c.index.get_level_values(0)
    assert int(c["at_risk"].sum()) == 3 + 2 + 2
    assert int(c["n_default"].sum()) == 1 and int(c["n_prepay"].sum()) == 1
