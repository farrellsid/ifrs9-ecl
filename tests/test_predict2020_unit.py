"""Unit tests for ecl.predict2020 (freezing the 2020 predictions). No acceptance test in
tests/acceptance/ covers this module (same as ecl.g1/ecl.asof/ecl.scenarios) -- extend this file rather than assuming correctness is pinned
elsewhere.

Everything here is synthetic and exercises only the new pure functions. The real run
(`python -m ecl.predict2020 freeze`) touches real files (results/k.json, results/lgd_fit.json,
results/g2.json, data/processed/models/m0.pkl, data/processed/open_2019_matched_ids.parquet,
data/raw/fred, data/raw/accepted_varchar.parquet) and cannot be unit-tested with fixtures.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecl import data, engine, predict2020


# ---------------------------------------------------------------------------
# the module must never touch the 2020 file, by construction the gate code scan checks
# ---------------------------------------------------------------------------

def test_module_source_contains_no_banned_2020_strings():
    src = Path(predict2020.__file__).read_text(encoding="utf-8")
    for banned in ("lc2020", "2007-2020", "20072020"):
        assert banned not in src, f"predict2020.py must not contain {banned!r}"


# ---------------------------------------------------------------------------
# target_months
# ---------------------------------------------------------------------------

def test_target_months_is_jan_through_sep_2020_in_order():
    months = predict2020.target_months()
    labels = [data.month_label(m) for m in months]
    assert labels == [f"{m}-2020" for m in
                      ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep")]
    assert all(b == a + 1 for a, b in zip(months, months[1:]))


def test_target_months_are_all_after_the_snapshot():
    assert all(m > data.SNAPSHOT for m in predict2020.target_months())


# ---------------------------------------------------------------------------
# stage_for_month: same rule as engine.stage_vector, but pd_ratio passed explicitly
# ---------------------------------------------------------------------------

def _pop(statuses, msl, fico_drop):
    return pd.DataFrame({
        "base_status": statuses,
        "months_since_last_payment": msl,
        "fico_drop": fico_drop,
    })


def test_stage_for_month_matches_engine_stage_vector_for_the_same_pd_ratio():
    pop = _pop(
        ["Current", "Late (31-120 days)", "Late (31-120 days)", "Default", "Current"],
        [0, 1, 5, 0, 0],
        [0.0, 0.0, 0.0, 0.0, 10.0],
    )
    pd_ratio = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    expected = engine.stage_vector(pop.assign(pd_ratio=pd_ratio), 2.0, 40.0)
    got = predict2020.stage_for_month(pop, pd_ratio, 2.0, 40.0)
    np.testing.assert_array_equal(got, expected)


def test_stage_for_month_backstop_and_fico_rules_are_fixed_across_pd_ratio():
    pop = _pop(["Late (31-120 days)", "Current"], [1, 0], [0.0, 50.0])
    for pd_ratio in (np.array([0.1, 0.1]), np.array([5.0, 0.1])):
        st = predict2020.stage_for_month(pop, pd_ratio, 2.0, 40.0)
        assert st[0] == 2          # 30-DPD backstop, independent of pd_ratio
        assert st[1] == 2          # refreshed-FICO drop rule, independent of pd_ratio


def test_stage_for_month_pd_ratio_alone_moves_a_performing_loan_to_stage_2():
    pop = _pop(["Current"], [0], [0.0])
    assert predict2020.stage_for_month(pop, np.array([1.0]), 2.0, 40.0)[0] == 1
    assert predict2020.stage_for_month(pop, np.array([2.0]), 2.0, 40.0)[0] == 2


def test_stage_for_month_nan_pd_ratio_does_not_stage_up():
    pop = _pop(["Current"], [0], [0.0])
    st = predict2020.stage_for_month(pop, np.array([np.nan]), 2.0, 40.0)
    assert st[0] == 1


# ---------------------------------------------------------------------------
# reserve_from_stage
# ---------------------------------------------------------------------------

def test_reserve_from_stage_picks_the_right_horizon_per_loan():
    stage = np.array([1, 2, 3])
    e12 = np.array([10.0, 20.0, 30.0])
    elt = np.array([40.0, 80.0, 120.0])
    stage3_ecl = np.array([0.0, 0.0, 500.0])
    reserve = predict2020.reserve_from_stage(stage, e12, elt, stage3_ecl)
    np.testing.assert_allclose(reserve, [10.0, 80.0, 500.0])


# ---------------------------------------------------------------------------
# cumulative_default
# ---------------------------------------------------------------------------

def test_cumulative_default_sums_marginal_probabilities_up_to_month_ahead():
    pd_matrix = np.array([
        [0.01, 0.02, 0.03, 0.04, 0.05],
        [0.10, 0.10, 0.10, 0.10, 0.10],
    ])
    profile_id = np.array([0, 1, 0])
    got = predict2020.cumulative_default(pd_matrix, profile_id, month_ahead=3)
    np.testing.assert_allclose(got, [0.06, 0.30, 0.06])


def test_cumulative_default_ignores_months_beyond_month_ahead():
    pd_matrix = np.array([[0.1, 0.1, 100.0]])   # month 3 would dominate if included
    got = predict2020.cumulative_default(pd_matrix, np.array([0]), month_ahead=2)
    assert got[0] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# aggregate_cell
# ---------------------------------------------------------------------------

def test_aggregate_cell_sums_and_means_correctly():
    pop = pd.DataFrame({
        "state": ["CA", "CA", "NY"],
        "grade": ["A", "A", "B"],
    })
    columns = {
        "reserve_usd": (np.array([100.0, 200.0, 50.0]), "sum"),
        "predicted_cum_default_rate": (np.array([0.1, 0.3, 0.2]), "mean"),
    }
    table, dropped = predict2020.aggregate_cell(pop, columns, min_cell=2)
    ca = table[(table["state"] == "CA") & (table["grade"] == "A")].iloc[0]
    assert ca["n_loans"] == 2
    assert ca["reserve_usd"] == pytest.approx(300.0)
    assert ca["predicted_cum_default_rate"] == pytest.approx(0.2)
    # the NY/B cell has only 1 loan, below min_cell=2: dropped, not merged into another row
    assert not ((table["state"] == "NY") & (table["grade"] == "B")).any()
    assert dropped == 1


def test_aggregate_cell_drops_are_disclosed_not_silently_merged():
    pop = pd.DataFrame({"state": ["WY"] * 3, "grade": ["G"] * 3})
    columns = {"reserve_usd": (np.array([1.0, 2.0, 3.0]), "sum")}
    table, dropped = predict2020.aggregate_cell(pop, columns, min_cell=100)
    assert len(table) == 0
    assert dropped == 3


# ---------------------------------------------------------------------------
# sha256_file
# ---------------------------------------------------------------------------

def test_sha256_file_matches_hashlib_on_known_bytes(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello world" * 1000)
    expected = hashlib.sha256(b"hello world" * 1000).hexdigest()
    assert predict2020.sha256_file(p) == expected


# ---------------------------------------------------------------------------
# economy_aware (the second frozen series): economy_ur_lookup_month
# ---------------------------------------------------------------------------

def test_economy_ur_lookup_month_uses_history_before_the_lag_catches_up():
    month_ahead = np.array([1, 2])
    got = predict2020.economy_ur_lookup_month(month_ahead, snapshot=0, eval_month=5, lag=2)
    # c = [1, 2]; c - lag = [-1, 0]; both < eval_month=5 -> actual history, unchanged
    np.testing.assert_array_equal(got, [-1, 0])


def test_economy_ur_lookup_month_persists_eval_months_level_once_the_lag_catches_up():
    month_ahead = np.array([8, 9, 20])
    got = predict2020.economy_ur_lookup_month(month_ahead, snapshot=0, eval_month=5, lag=2)
    # c = [8, 9, 20]; c - lag = [6, 7, 18], all > eval_month=5 -> persisted at eval_month
    np.testing.assert_array_equal(got, [5, 5, 5])


def test_economy_ur_lookup_month_first_persists_exactly_lag_months_after_eval_month():
    # c - lag == eval_month at c == eval_month + lag: still the real (coincidentally equal) level
    at_boundary = predict2020.economy_ur_lookup_month(
        np.array([5 + 2]), snapshot=0, eval_month=5, lag=2)
    assert at_boundary[0] == 5
    # one month later, c - lag = eval_month + 1 > eval_month: persistence now actually binds
    after_boundary = predict2020.economy_ur_lookup_month(
        np.array([5 + 2 + 1]), snapshot=0, eval_month=5, lag=2)
    assert after_boundary[0] == 5


# ---------------------------------------------------------------------------
# economy_ur_path
# ---------------------------------------------------------------------------

def test_economy_ur_path_matches_lookup_month_per_state():
    ur_wide = pd.DataFrame(
        {-1: [5.0, 50.0], 0: [6.0, 60.0], 5: [9.0, 90.0]},
        index=["CA", "NY"],
    )
    got = predict2020.economy_ur_path(ur_wide, ["CA", "NY"], snapshot=0, eval_month=5, lag=2,
                                      max_month_ahead=2)
    # month_ahead=1 -> lookup=-1, month_ahead=2 -> lookup=0 (same lookups as the tests above)
    np.testing.assert_allclose(got, [[5.0, 6.0], [50.0, 60.0]])


def test_economy_ur_path_missing_cells_are_nan_not_guessed():
    ur_wide = pd.DataFrame({0: [6.0]}, index=["CA"])
    got = predict2020.economy_ur_path(ur_wide, ["CA"], snapshot=0, eval_month=5, lag=2,
                                      max_month_ahead=1)
    # month_ahead=1 -> lookup=-1, a column ur_wide does not have
    assert np.isnan(got[0, 0])


# ---------------------------------------------------------------------------
# economy_pair_ur_issue
# ---------------------------------------------------------------------------

def test_economy_pair_ur_issue_uses_the_true_issue_month_regardless_of_caller_snapshot():
    snap = data.SNAPSHOT
    pop = pd.DataFrame({
        "profile_id": [0, 1],
        "state": ["CA", "NY"],
        "age": [12, 24],
    })
    ur = pd.DataFrame({
        "state": ["CA", "CA", "NY", "NY"],
        "cal_m": [snap, snap - 12, snap, snap - 24],
        "ur_value": [6.0, 4.0, 7.0, 3.5],
    })
    h_default = np.full((2, 3), 0.01)
    h_prepay = np.zeros((2, 3))
    got = predict2020.economy_pair_ur_issue(pop, None, h_default, h_prepay, ur)
    got = got.set_index(["profile_id", "state"])
    assert got.loc[(0, "CA"), "ur_issue"] == pytest.approx(4.0)
    assert got.loc[(1, "NY"), "ur_issue"] == pytest.approx(3.5)


# ---------------------------------------------------------------------------
# economy_reprice
# ---------------------------------------------------------------------------

def _pad60(row) -> np.ndarray:
    """A (1, 60) array: `row`'s values followed by zeros -- `ecl.engine.loan_ecl` hardcodes its
    month axis to `MAX_MONTHS` (60) regardless of the pd_matrix it is given, so every array
    reaching it in these tests must be exactly that wide."""
    out = np.zeros((1, engine.MAX_MONTHS))
    out[0, :len(row)] = row
    return out


def test_economy_reprice_beta_zero_reproduces_the_unshifted_loan_ecl():
    pop = pd.DataFrame({
        "profile_id": [0, 0],
        "state": ["CA", "NY"],
        "funded_amnt": [1000.0, 2000.0],
        "int_rate": [0.0, 0.0],
        "installment": [0.0, 0.0],
        "age": [0, 0],
    })
    h_default = _pad60([0.1, 0.2, 0.0])
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    ur_issue_pairs = pd.DataFrame({
        "profile_id": [0, 0], "state": ["CA", "NY"], "ur_issue": [4.0, 5.0],
    })
    states = ["CA", "NY"]
    ur_matrix = np.vstack([np.full(engine.MAX_MONTHS, 4.0), np.full(engine.MAX_MONTHS, 5.0)])
    e12, elt, pd_matrix_econ, pair_id = predict2020.economy_reprice(
        pop, h_default, h_prepay, ur_issue_pairs, states, ur_matrix, k=0, lgd=0.5, beta_ur=0.0,
    )
    pd_matrix_plain = engine.marginal_default(h_default, h_prepay)
    e12_expected, elt_expected, _ = engine.loan_ecl(
        pop.assign(profile_id=[0, 0]), pd_matrix_plain, 0, 0.5)
    np.testing.assert_allclose(e12, e12_expected)
    np.testing.assert_allclose(elt, elt_expected)


def test_economy_reprice_nonzero_beta_matches_manual_shift_and_marginal():
    pop = pd.DataFrame({
        "profile_id": [0],
        "state": ["CA"],
        "funded_amnt": [1000.0],
        "int_rate": [0.0],
        "installment": [0.0],
        "age": [0],
    })
    h_default = _pad60([0.1, 0.2, 0.0])
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    ur_issue_pairs = pd.DataFrame({"profile_id": [0], "state": ["CA"], "ur_issue": [4.0]})
    states = ["CA"]
    ur_matrix = _pad60([5.0, 6.0, 7.0])
    k, lgd, beta_ur = 0, 0.5, 0.1

    e12, elt, pd_matrix_econ, pair_id = predict2020.economy_reprice(
        pop, h_default, h_prepay, ur_issue_pairs, states, ur_matrix, k, lgd, beta_ur,
    )

    delta = beta_ur * (ur_matrix - 4.0)
    hd_econ = engine._shift_default_hazard(h_default, delta)
    pd_expected = engine.marginal_default(hd_econ, h_prepay)
    np.testing.assert_allclose(pd_matrix_econ[pair_id[0]], pd_expected[0])

    e12_expected, elt_expected, _ = engine.loan_ecl(
        pop.assign(profile_id=[pair_id[0]]), pd_matrix_econ, k, lgd)
    np.testing.assert_allclose(e12, e12_expected)
    np.testing.assert_allclose(elt, elt_expected)


# ---------------------------------------------------------------------------
# hazards_from_age_j / price_at_j (age the frozen curve to each evaluation month)
# ---------------------------------------------------------------------------

def test_hazards_from_age_j_identity_at_j_zero():
    h = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    np.testing.assert_array_equal(predict2020.hazards_from_age_j(h, 0), h)
    np.testing.assert_array_equal(predict2020.hazards_from_age_j(h, -3), h)


def test_hazards_from_age_j_slides_columns_left_and_zero_pads_the_tail():
    h = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    got = predict2020.hazards_from_age_j(h, 2)
    np.testing.assert_allclose(got, [[0.3, 0.4, 0.5, 0.0, 0.0]])


def test_hazards_from_age_j_j_at_or_past_the_horizon_is_all_zero():
    h = np.array([[0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(predict2020.hazards_from_age_j(h, 3), np.zeros((1, 3)))
    np.testing.assert_array_equal(predict2020.hazards_from_age_j(h, 10), np.zeros((1, 3)))


def _flat_hazard_pop(term_months: int = 12, installment: float = 100.0,
                     funded: float = 1200.0):
    pop = pd.DataFrame({
        "profile_id": [0], "funded_amnt": [funded], "int_rate": [0.0],
        "installment": [installment], "age": [0],
    })
    h_default = np.zeros((1, engine.MAX_MONTHS))
    h_default[0, :term_months] = 0.02
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    return pop, h_default, h_prepay


def test_price_at_j_matches_the_plain_loan_ecl_at_j_zero():
    pop, h_default, h_prepay = _flat_hazard_pop()
    k, lgd = 0, 1.0
    pd_matrix = engine.marginal_default(h_default, h_prepay)
    e12_expected, elt_expected, ead_expected = engine.loan_ecl(pop, pd_matrix, k, lgd)

    e12, elt, stage3_ecl = predict2020.price_at_j(pop, h_default, h_prepay, k, lgd, 0)
    np.testing.assert_allclose(e12, e12_expected)
    np.testing.assert_allclose(elt, elt_expected)
    np.testing.assert_allclose(stage3_ecl, lgd * ead_expected)


def test_price_at_j_reserve_falls_as_the_book_runs_off():
    pop, h_default, h_prepay = _flat_hazard_pop(term_months=12)
    k, lgd = 0, 0.5
    elt_by_j = [predict2020.price_at_j(pop, h_default, h_prepay, k, lgd, j)[1][0]
               for j in (0, 3, 6, 9, 12)]
    assert all(a > b for a, b in zip(elt_by_j, elt_by_j[1:]))
    # by j=12 the 12-month term has fully run off: nothing left to reserve for
    assert elt_by_j[-1] == pytest.approx(0.0, abs=1e-9)


def test_price_at_j_e12_window_never_includes_a_month_before_the_evaluation_month():
    pop = pd.DataFrame({
        "profile_id": [0], "funded_amnt": [1000.0], "int_rate": [0.0],
        "installment": [0.0], "age": [0],
    })
    h_default = np.zeros((1, engine.MAX_MONTHS))
    h_default[0, 0] = 0.9  # a huge hazard at month 1 of the ORIGINAL (snapshot) curve
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    k, lgd, j = 0, 1.0, 5

    # month 1 of the original curve is 5 months before this evaluation month (j=5): it must not
    # leak into e12's window, which starts at month j+1, not month 1 of the snapshot.
    e12, elt, _ = predict2020.price_at_j(pop, h_default, h_prepay, k, lgd, j)
    assert e12[0] == pytest.approx(0.0)
    assert elt[0] == pytest.approx(0.0)


def test_old_unaged_pricing_was_bugged_constant_across_evaluation_months():
    """An earlier version had every evaluation month's reserve identical ($1,196,806,220) because
    `freeze()` priced e12/elt/stage3_ecl once, at the population's original (unaged) snapshot
    age, and reused them for all nine months. Reproduced here on a minimal synthetic book --
    `price_at_j` must NOT reproduce it."""
    pop, h_default, h_prepay = _flat_hazard_pop(term_months=12)
    k, lgd = 0, 1.0
    pd_matrix = engine.marginal_default(h_default, h_prepay)

    # the old (buggy) way: computed once, reused for every month regardless of which month.
    _, elt_old, _ = engine.loan_ecl(pop, pd_matrix, k, lgd)
    reused_for_every_month = [float(elt_old[0]) for _ in range(3)]
    assert reused_for_every_month == [reused_for_every_month[0]] * 3  # reproduces the bug

    # the fixed way: elt actually falls as the book ages, it is not just re-read.
    elt_by_j = [predict2020.price_at_j(pop, h_default, h_prepay, k, lgd, j)[1][0]
               for j in (0, 4, 8)]
    assert elt_by_j[0] > elt_by_j[1] > elt_by_j[2]
    assert elt_by_j[0] == pytest.approx(float(elt_old[0]))  # j=0 still matches the base case


# ---------------------------------------------------------------------------
# economy_reprice's own j-aging (same fix, applied to the macro-repriced series)
# ---------------------------------------------------------------------------

def test_economy_reprice_j_zero_matches_pre_p17_behaviour():
    pop = pd.DataFrame({
        "profile_id": [0], "state": ["CA"], "funded_amnt": [1000.0], "int_rate": [0.0],
        "installment": [0.0], "age": [0],
    })
    h_default = _pad60([0.1, 0.2, 0.0])
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    ur_issue_pairs = pd.DataFrame({"profile_id": [0], "state": ["CA"], "ur_issue": [4.0]})
    states = ["CA"]
    ur_matrix = _pad60([5.0, 6.0, 7.0])
    k, lgd, beta_ur = 0, 0.5, 0.1

    e12_j0, elt_j0, _, _ = predict2020.economy_reprice(
        pop, h_default, h_prepay, ur_issue_pairs, states, ur_matrix, k, lgd, beta_ur)
    e12_explicit, elt_explicit, _, _ = predict2020.economy_reprice(
        pop, h_default, h_prepay, ur_issue_pairs, states, ur_matrix, k, lgd, beta_ur, j=0)
    np.testing.assert_allclose(e12_j0, e12_explicit)
    np.testing.assert_allclose(elt_j0, elt_explicit)


def test_economy_reprice_ages_the_book_when_j_is_positive():
    pop = pd.DataFrame({
        "profile_id": [0], "state": ["CA"], "funded_amnt": [1200.0], "int_rate": [0.0],
        "installment": [100.0], "age": [0],
    })
    h_default = np.zeros((1, engine.MAX_MONTHS))
    h_default[0, :12] = 0.02
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    ur_issue_pairs = pd.DataFrame({"profile_id": [0], "state": ["CA"], "ur_issue": [4.0]})
    states = ["CA"]
    ur_matrix = np.full((1, engine.MAX_MONTHS), 4.0)  # no UR change -> beta_ur has no effect
    k, lgd, beta_ur = 0, 1.0, 0.1

    elt_by_j = [
        predict2020.economy_reprice(
            pop, h_default, h_prepay, ur_issue_pairs, states, ur_matrix, k, lgd, beta_ur, j=j,
        )[1][0]
        for j in (0, 6, 12)
    ]
    assert elt_by_j[0] > elt_by_j[1] > elt_by_j[2]
    assert elt_by_j[-1] == pytest.approx(0.0, abs=1e-9)


def test_economy_reprice_differentiates_by_state_within_the_same_profile():
    pop = pd.DataFrame({
        "profile_id": [0, 0],
        "state": ["CA", "NY"],
        "funded_amnt": [1000.0, 1000.0],
        "int_rate": [0.0, 0.0],
        "installment": [0.0, 0.0],
        "age": [0, 0],
    })
    h_default = _pad60([0.1, 0.0, 0.0])
    h_prepay = np.zeros((1, engine.MAX_MONTHS))
    ur_issue_pairs = pd.DataFrame({
        "profile_id": [0, 0], "state": ["CA", "NY"], "ur_issue": [4.0, 4.0],
    })
    states = ["CA", "NY"]
    ur_matrix = np.vstack([np.full(engine.MAX_MONTHS, 4.0), np.full(engine.MAX_MONTHS, 10.0)])
    e12, elt, pd_matrix_econ, pair_id = predict2020.economy_reprice(
        pop, h_default, h_prepay, ur_issue_pairs, states, ur_matrix, k=0, lgd=0.5, beta_ur=0.2,
    )
    ca_row, ny_row = pair_id[0], pair_id[1]
    assert not np.allclose(pd_matrix_econ[ca_row], pd_matrix_econ[ny_row])
    assert elt[1] > elt[0]
