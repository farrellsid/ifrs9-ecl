"""Unit tests for ecl.y2020 (the 2020 test + disclosure twin). No acceptance test in
tests/acceptance/ covers this module (same as ecl.g1/ecl.asof/ecl.scenarios/ecl.predict2020) --
extend this file rather than assuming
correctness is pinned elsewhere.

Everything here is synthetic and exercises only the pure functions. The real run
(`python -m ecl.y2020 run`) touches real files (frozen/predictions_2020.parquet,
results/experiments.csv, results/ecl.json, results/scenarios.json, data/raw/lc2020/..., etc.)
and cannot be unit-tested with fixtures.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecl import publish, y2020


# ---------------------------------------------------------------------------
# the module must call the freeze gate before it can read any 2020 outcome
# ---------------------------------------------------------------------------

def test_module_calls_require_frozen_2020():
    src = Path(y2020.__file__).read_text(encoding="utf-8")
    assert "require_frozen_2020" in src


# ---------------------------------------------------------------------------
# classify_distress
# ---------------------------------------------------------------------------

def test_classify_distress_flags_late_31_120_default_and_charged_off():
    status = np.array(["Current", "Late (31-120 days)", "Default", "Charged Off",
                       "Fully Paid", "Late (16-30 days)", "In Grace Period"])
    hardship = np.array([None] * len(status))
    got = y2020.classify_distress(status, hardship, include_hardship=False)
    np.testing.assert_array_equal(
        got, [False, True, True, True, False, False, False]
    )


def test_classify_distress_hardship_toggle_adds_active_hardship_loans_only():
    status = np.array(["Current", "Current", "Late (31-120 days)"])
    hardship = np.array(["ACTIVE", "COMPLETE", None])
    off = y2020.classify_distress(status, hardship, include_hardship=False)
    on = y2020.classify_distress(status, hardship, include_hardship=True)
    np.testing.assert_array_equal(off, [False, False, True])
    np.testing.assert_array_equal(on, [True, False, True])


def test_classify_distress_strips_the_does_not_meet_policy_prefix():
    status = np.array(["Does not meet the credit policy. Status:Charged Off"])
    hardship = np.array([None])
    got = y2020.classify_distress(status, hardship, include_hardship=False)
    assert got[0]


# ---------------------------------------------------------------------------
# aggregate_observed
# ---------------------------------------------------------------------------

def _pop(n_per_cell=60):
    states = ["CA"] * n_per_cell + ["WY"] * 3
    grades = ["C"] * n_per_cell + ["C"] * 3
    funded = np.array([1000.0] * (n_per_cell + 3))
    distress = np.array([False, True] * (n_per_cell // 2) + [False, False, False])
    return pd.DataFrame({"state": states, "grade": grades}), funded, distress


def test_aggregate_observed_drops_cells_under_the_floor_and_reports_the_drop():
    pop, funded, distress = _pop(n_per_cell=150)
    table, dropped = y2020.aggregate_observed(pop["state"].to_numpy(), pop["grade"].to_numpy(),
                                              funded, distress, min_cell=100)
    assert dropped == 3          # the WY/C cell (3 loans) is below the 100-loan floor
    assert len(table) == 1
    assert table.iloc[0]["n_loans"] == 150
    publish.check_table(table)   # survives the publish gate


def test_aggregate_observed_pct_columns_are_correct():
    state = np.array(["CA"] * 100)
    grade = np.array(["C"] * 100)
    funded = np.full(100, 1000.0)
    distress = np.array([True] * 20 + [False] * 80)
    table, dropped = y2020.aggregate_observed(state, grade, funded, distress, min_cell=100)
    assert dropped == 0
    row = table.iloc[0]
    assert row["n_distress"] == 20
    assert row["distress_pct"] == pytest.approx(20.0)
    assert row["distress_funded_usd"] == pytest.approx(20_000.0)
    assert row["distress_funded_pct"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# cibc_triplet
# ---------------------------------------------------------------------------

def test_cibc_triplet_matches_the_already_computed_engine_numbers():
    out = y2020.cibc_triplet(
        reserve_usd=1197208595.5798464,
        reserve_no_stage2_usd=1100845423.9198685,
        ecl_weighted_usd=1209724067.0454733,
        ecl_base_only_usd=1197208595.5798464,
        ecl_downside_only_usd=1236146202.9289863,
    )
    assert out["without_staging_usd"] == pytest.approx(96363171.66, abs=1.0)
    assert out["without_staging_pct_of_reserve"] == pytest.approx(8.048987621, abs=1e-3)
    assert out["base_only_usd"] == pytest.approx(12515471.47, abs=1.0)
    assert out["base_only_pct_of_weighted"] == pytest.approx(1.034517, abs=1e-3)
    assert out["downside_only_usd"] == pytest.approx(26422135.88, abs=1.0)
    assert out["downside_only_pct_of_weighted"] == pytest.approx(2.1842, abs=1e-3)


def test_cibc_triplet_signs_match_the_cibc_convention():
    # CIBC: "without staging" and "base only" are LOWER than the actual/weighted reserve;
    # "downside only" is HIGHER. The engine's numbers must carry the same signs (all three
    # returned deltas are positive magnitudes; direction is fixed by construction, not data).
    out = y2020.cibc_triplet(100.0, 90.0, 100.0, 95.0, 110.0)
    assert out["without_staging_usd"] == pytest.approx(10.0)   # 100 - 90, staging adds 10
    assert out["base_only_usd"] == pytest.approx(5.0)          # 100 - 95, base is 5 lower
    assert out["downside_only_usd"] == pytest.approx(10.0)     # 110 - 100, downside is 10 higher


# ---------------------------------------------------------------------------
# _latest_metric
# ---------------------------------------------------------------------------

def test_latest_metric_reads_the_last_matching_row(tmp_path):
    path = tmp_path / "experiments.csv"
    path.write_text(
        "run_id,date,commit,arm,metric,value,baseline_run_id,outcome,notes\n"
        "r001,2026-01-01,abc,freeze 2020,reserve_usd_sep2020,100.0,,baseline,x\n"
        "r002,2026-01-01,abc,freeze 2020,reserve_usd_sep2020,200.0,,kept,y\n",
        encoding="utf-8",
    )
    assert y2020._latest_metric("freeze 2020", "reserve_usd_sep2020", path=path) == 200.0


def test_latest_metric_raises_clearly_when_nothing_matches(tmp_path):
    path = tmp_path / "experiments.csv"
    path.write_text("run_id,date,commit,arm,metric,value,baseline_run_id,outcome,notes\n",
                    encoding="utf-8")
    with pytest.raises(SystemExit):
        y2020._latest_metric("freeze 2020", "reserve_usd_sep2020", path=path)
