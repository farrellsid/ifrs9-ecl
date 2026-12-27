"""Unit tests for ecl.engine (A10: the ECL engine, §2.5 staging, A21 refreshed-FICO SICR).

tests/acceptance/test_engine.py is the spec for `stage`, `ecl_loan` and `weighted`. These
cover what the engine builds on top of them, and in particular they pin the two *block* forms against the
scalar ones, because the real run cannot afford 1.17M Python-level calls:

    stage_vector  <->  stage       (row by row, over every status/threshold combination)
    loan_ecl      <->  ecl_loan    (row by row, on real-shaped loans)

Everything here is synthetic. The real run is `python -m ecl.engine run`.
"""
import numpy as np
import pandas as pd
import pytest

from ecl import data, ead, engine, fit, hazard

B0_DEFAULT, B0_PREPAY = -4.6, -3.5
K = 6
GRADES = ["A", "C", "F"]
TERMS_M = [36, 60]
VINTAGES = [2014, 2015, 2016]
BANDS = ["<670", "700-729", ">=760"]
GRADE_EFF = {"A": -1.2, "C": 0.0, "F": 1.1}
BAND_EFF = {"<670": 0.5, "700-729": 0.0, ">=760": -0.6}


def _sim_cells(seed: int = 0) -> pd.DataFrame:
    """Loan-month cells with known effects, shaped like the real panel (post-maturity months in,
    prepay impossible in the last 3 contractual months)."""
    rng = np.random.default_rng(seed)
    rows = []
    for grade in GRADES:
        for term in TERMS_M:
            for vintage in VINTAGES:
                for band in BANDS:
                    for age in range(1, term + 4):
                        n = int(rng.integers(900, 1400))
                        lin_d = B0_DEFAULT + GRADE_EFF[grade] + BAND_EFF[band] + 0.02 * age
                        p_d = 1 / (1 + np.exp(-lin_d)) if age >= K else 0.0
                        p_p = (1 / (1 + np.exp(-(B0_PREPAY + 0.01 * age)))
                               if age <= term - fit.PREPAY_TAIL_MONTHS else 0.0)
                        rows.append((grade, term, vintage, band, age, 0, n,
                                     int(round(n * p_d)), int(round(n * p_p))))
    return pd.DataFrame(rows, columns=["grade", "term", "vintage", "fico_band", "age", "cal_m",
                                       "at_risk", "n_default", "n_prepay"])


@pytest.fixture(scope="module")
def model():
    cells = _sim_cells(11)
    d = fit.design_cells(cells[fit.default_possible(cells["age"], K)])
    p = fit.design_cells(cells[fit.prepay_possible(cells["age"], cells["term"])])
    return fit.M0Model(
        default=hazard.fit_cause(d, "default", fit.TERMS),
        prepay=hazard.fit_cause(p, "prepay", fit.TERMS),
        k=K, l2=0.0,
    )


# ---------------------------------------------------------------------------
# stage(): the cases the acceptance test does not cover
# ---------------------------------------------------------------------------

def test_base_status_strips_the_policy_prefix():
    assert engine.base_status("Current") == "Current"
    assert engine.base_status("Does not meet the credit policy. Status:Current") == "Current"
    assert engine.base_status(
        "Does not meet the credit policy. Status:Late (31-120 days)") == "Late (31-120 days)"


def test_stage_handles_policy_prefixed_and_charged_off_statuses():
    assert engine.stage("Does not meet the credit policy. Status:Default", 0, 1.0, 2.0) == 3
    assert engine.stage("Charged Off", 0, 1.0, 2.0) == 3
    # a policy-prefixed late loan still gets the backstop, not an "unknown status" stage 1
    assert engine.stage(
        "Does not meet the credit policy. Status:Late (31-120 days)", 1, 1.0, 2.0) == 2


def test_stage_ignores_missing_sicr_inputs_rather_than_staging_up():
    assert engine.stage("Current", 0, float("nan"), 2.0) == 1
    assert engine.stage("Current", 0, None, 2.0) == 1
    assert engine.stage("Current", 0, 1.0, 2.0, fico_drop=float("nan"), fico_threshold=40) == 1
    # both rules off entirely -> nothing can leave stage 1
    assert engine.stage("Current", 0, 9.0, None, fico_drop=900, fico_threshold=None) == 1


def test_stage_late_31_120_with_no_payment_month_falls_back_to_the_backstop():
    assert engine.stage(LATE := "Late (31-120 days)", float("nan"), 1.0, 2.0) == 2
    assert engine.stage(LATE, None, 1.0, 2.0) == 2


def test_stage_is_exactly_at_the_threshold_on_both_sicr_rules():
    assert engine.stage("Current", 0, 2.0, 2.0) == 2
    assert engine.stage("Current", 0, 1.0, 2.0, fico_drop=40, fico_threshold=40) == 2


def test_stage3_months_sensitivity_only_moves_the_late_bucket():
    # §2.5's named sensitivity: 3 months instead of 4
    assert engine.stage("Late (31-120 days)", 3, 1.0, 2.0, stage3_months=3) == 3
    assert engine.stage("Late (31-120 days)", 2, 1.0, 2.0, stage3_months=3) == 2
    assert engine.stage("In Grace Period", 9, 1.0, 2.0, stage3_months=3) == 1


# ---------------------------------------------------------------------------
# ecl_loan() and weighted(): the cases the acceptance test does not cover
# ---------------------------------------------------------------------------

def test_ecl_loan_rejects_an_unknown_stage():
    with pytest.raises(ValueError):
        engine.ecl_loan(np.full(12, 0.01), 0.8, 1000.0, 12.0, 4)


def test_ecl_loan_on_an_empty_horizon_is_zero_but_stage_3_still_reserves():
    assert engine.ecl_loan(np.zeros(0), 0.8, 1000.0, 12.0, 2) == 0.0
    assert engine.ecl_loan(np.zeros(0), 0.8, 1000.0, 12.0, 1) == 0.0
    assert engine.ecl_loan(np.zeros(0), 0.8, 500.0, 12.0, 3) == pytest.approx(400.0)


def test_stage_3_with_a_vector_ead_uses_the_current_month():
    eads = np.array([900.0, 850.0, 800.0])
    assert engine.ecl_loan(np.full(3, 0.01), 0.5, eads, 12.0, 3) == pytest.approx(450.0)


def test_zero_rate_loan_is_undiscounted():
    pd_ = np.full(3, 0.1)
    assert engine.ecl_loan(pd_, 1.0, 100.0, 0.0, 2) == pytest.approx(30.0)


def test_weighted_rejects_a_negative_weight():
    with pytest.raises(ValueError):
        engine.weighted({"a": 1.0, "b": 2.0}, {"a": 1.5, "b": -0.5})


# ---------------------------------------------------------------------------
# the block forms are the scalar functions, applied row-wise
# ---------------------------------------------------------------------------

def _sim_population(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    statuses = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)",
                "Default"]
    return pd.DataFrame({
        "base_status": rng.choice(statuses, n),
        "months_since_last_payment": rng.integers(0, 8, n).astype(float),
        "pd_ratio": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0.5, 5.0, n)),
        "fico_drop": np.where(rng.random(n) < 0.2, np.nan, rng.integers(-80, 120, n)),
    })


@pytest.mark.parametrize("pd_threshold", [None, 1.5, 2.0, 4.0])
@pytest.mark.parametrize("fico_threshold", [None, 20, 40, 60])
@pytest.mark.parametrize("stage3_months", [3, 4])
def test_stage_vector_agrees_with_stage_row_by_row(pd_threshold, fico_threshold, stage3_months):
    pop = _sim_population()
    got = engine.stage_vector(pop, pd_threshold, fico_threshold, stage3_months)
    want = [
        engine.stage(row.base_status, row.months_since_last_payment, row.pd_ratio,
                     pd_threshold, stage3_months=stage3_months, fico_drop=row.fico_drop,
                     fico_threshold=fico_threshold)
        for row in pop.itertuples()
    ]
    assert list(got) == want


def test_loan_ecl_agrees_with_ecl_loan_row_by_row(model):
    rng = np.random.default_rng(5)
    n = 60
    pop = pd.DataFrame({
        "grade": rng.choice(GRADES, n),
        "term": rng.choice(TERMS_M, n),
        "vintage": rng.choice(VINTAGES, n),
        "fico_band": rng.choice(BANDS, n),
        "age": rng.integers(3, 40, n),
        "funded_amnt": rng.uniform(1000, 35000, n).round(2),
        "int_rate": rng.uniform(6.0, 28.0, n).round(2),
    })
    pop["term"] = pop["term"].astype("int64")
    pop["age"] = pop["age"].astype("int64")
    r = pop["int_rate"] / 1200.0
    pop["installment"] = (pop["funded_amnt"] * r / (1 - (1 + r) ** -pop["term"])).round(2)

    prof = engine._profiles(pop)
    pop = pop.merge(prof[engine.PROFILE_COLUMNS + ["profile_id"]],
                    on=engine.PROFILE_COLUMNS, how="left")
    h_d, h_p = engine.profile_hazards(model, prof)
    pd_matrix = engine.marginal_default(h_d, h_p)
    e12, elt, ead_now = engine.loan_ecl(pop, pd_matrix, K, lgd=0.9, chunk=17)

    for i, row in enumerate(pop.itertuples()):
        horizon = int(np.clip(row.term - row.age, 0, engine.MAX_MONTHS))
        marginal = pd_matrix[row.profile_id][:horizon]
        exposure = ead.ead(row.funded_amnt, row.int_rate, row.installment,
                           np.arange(row.age + 1, row.age + horizon + 1), K)
        assert elt[i] == pytest.approx(
            engine.ecl_loan(marginal, 0.9, exposure, row.int_rate, 2), rel=1e-10, abs=1e-9)
        assert e12[i] == pytest.approx(
            engine.ecl_loan(marginal, 0.9, exposure, row.int_rate, 1), rel=1e-10, abs=1e-9)
        assert ead_now[i] == pytest.approx(
            ead.ead(row.funded_amnt, row.int_rate, row.installment, row.age, K))


# ---------------------------------------------------------------------------
# curves: the block recursion is ecl.fit.lifetime_curves
# ---------------------------------------------------------------------------

def test_marginal_default_matches_cumulative_incidence_row_by_row():
    rng = np.random.default_rng(7)
    h_d = rng.uniform(0, 0.03, (5, engine.MAX_MONTHS))
    h_p = rng.uniform(0, 0.05, (5, engine.MAX_MONTHS))
    got = engine.marginal_default(h_d, h_p)
    for i in range(5):
        want = hazard.cumulative_incidence(h_d[i], h_p[i])["marginal_default"]
        assert np.allclose(got[i], want)


def test_profile_curves_match_lifetime_curves(model):
    prof = pd.DataFrame({
        "grade": ["A", "C", "F", "C"],
        "term": [36, 60, 36, 36],
        "vintage": [2014, 2015, 2016, 2015],
        "fico_band": ["<670", "700-729", ">=760", "<670"],
        "age": [3, 24, 10, 40],          # the last one is past its contractual maturity
    })
    prof["horizon"] = np.clip(prof["term"] - prof["age"], 0, engine.MAX_MONTHS)
    prof["profile_id"] = np.arange(len(prof))
    h_d, h_p = engine.profile_hazards(model, prof)
    marg = engine.marginal_default(h_d, h_p)

    for i, row in prof.iterrows():
        curve = fit.lifetime_curves(
            model, {"grade": row["grade"], "term": row["term"], "vintage": row["vintage"],
                    "fico_band": row["fico_band"]},
            age_from=int(row["age"]),
        )
        horizon = int(row["horizon"])
        assert len(curve) == horizon
        if horizon:
            assert np.allclose(marg[i][:horizon], curve["marginal_default"].to_numpy())
        # nothing accrues past the contractual term
        assert np.allclose(marg[i][horizon:], 0.0)


def test_profile_hazards_respect_both_structural_zeros(model):
    prof = pd.DataFrame({
        "grade": ["C"], "term": [36], "vintage": [2015], "fico_band": ["<670"], "age": [0],
        "horizon": [36], "profile_id": [0],
    })
    h_d, h_p = engine.profile_hazards(model, prof)
    # default cannot be dated before age k
    assert np.allclose(h_d[0][:K - 1], 0.0)
    assert h_d[0][K - 1] > 0
    # prepay is impossible in the contract's last 3 months
    assert np.allclose(h_p[0][36 - fit.PREPAY_TAIL_MONTHS + 1:36], 0.0)
    assert h_p[0][36 - fit.PREPAY_TAIL_MONTHS - 1] > 0


# ---------------------------------------------------------------------------
# the macro shift behind the PD ratio
# ---------------------------------------------------------------------------

def test_shift_keeps_structural_zeros_and_is_the_identity_at_zero():
    h = np.array([[0.0, 0.0, 0.01, 0.02, 0.0]])
    assert np.allclose(engine._shift_default_hazard(h, 0.0), h)
    up = engine._shift_default_hazard(h, 0.5)
    assert np.allclose(up[0, [0, 1, 4]], 0.0)            # structural zeros stay zero
    assert (up[0, [2, 3]] > h[0, [2, 3]]).all()          # a positive shift raises the hazard
    down = engine._shift_default_hazard(h, -0.5)
    assert (down[0, [2, 3]] < h[0, [2, 3]]).all()


def test_shift_matches_the_scalar_logit_formula():
    from scipy.special import expit, logit
    h = np.array([[0.004, 0.019]])
    got = engine._shift_default_hazard(h, 0.3)
    assert np.allclose(got, expit(logit(h) + 0.3))


def _ur_frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [{"state": st, "cal_m": m, "ur_value": v} for (st, m), v in values.items()]
    )


def test_pd_ratio_is_one_when_unemployment_has_not_moved(model):
    snapshot = data.SNAPSHOT
    pop = pd.DataFrame({
        "profile_id": [0], "state": ["CA"], "age": [12],
        "grade": ["C"], "term": [36], "vintage": [2018], "fico_band": ["<670"],
    })
    prof = pd.DataFrame({"grade": ["C"], "term": [36], "vintage": [2018],
                         "fico_band": ["<670"], "age": [12], "horizon": [24],
                         "profile_id": [0]})
    h_d, h_p = engine.profile_hazards(model, prof)
    ur = _ur_frame({("CA", snapshot): 4.2, ("CA", snapshot - 12): 4.2})
    out = engine.pd_ratio_table(pop, prof, h_d, h_p, 0.05, ur, snapshot)
    assert out.loc[0, "ur_delta"] == pytest.approx(0.0)
    assert out.loc[0, "pd_ratio"] == pytest.approx(1.0)


def test_pd_ratio_rises_with_unemployment_and_falls_when_it_drops(model):
    snapshot = data.SNAPSHOT
    pop = pd.DataFrame({
        "profile_id": [0, 1], "state": ["CA", "TX"], "age": [12, 12],
        "grade": ["C", "C"], "term": [36, 36], "vintage": [2018, 2018],
        "fico_band": ["<670", "<670"],
    })
    prof = pd.DataFrame({"grade": ["C", "C"], "term": [36, 36], "vintage": [2018, 2018],
                         "fico_band": ["<670", "<670"], "age": [12, 12], "horizon": [24, 24],
                         "profile_id": [0, 1]})
    h_d, h_p = engine.profile_hazards(model, prof)
    ur = _ur_frame({("CA", snapshot): 7.0, ("CA", snapshot - 12): 4.0,
                    ("TX", snapshot): 3.0, ("TX", snapshot - 12): 5.0})
    out = engine.pd_ratio_table(pop, prof, h_d, h_p, 0.5, ur, snapshot).set_index("state")
    assert out.loc["CA", "pd_ratio"] > 1.0          # unemployment rose by 3pp
    assert out.loc["TX", "pd_ratio"] < 1.0          # unemployment fell by 2pp


def test_pd_ratio_is_one_past_contractual_maturity(model):
    snapshot = data.SNAPSHOT
    pop = pd.DataFrame({"profile_id": [0], "state": ["CA"], "age": [48],
                        "grade": ["C"], "term": [36], "vintage": [2015],
                        "fico_band": ["<670"]})
    prof = pd.DataFrame({"grade": ["C"], "term": [36], "vintage": [2015],
                         "fico_band": ["<670"], "age": [48], "horizon": [0], "profile_id": [0]})
    h_d, h_p = engine.profile_hazards(model, prof)
    ur = _ur_frame({("CA", snapshot): 9.0, ("CA", snapshot - 48): 4.0})
    out = engine.pd_ratio_table(pop, prof, h_d, h_p, 0.5, ur, snapshot)
    assert out.loc[0, "pd_lifetime_now"] == 0.0
    assert out.loc[0, "pd_ratio"] == pytest.approx(1.0)


def test_pd_ratio_falls_back_to_no_change_when_the_ur_series_is_missing(model):
    snapshot = data.SNAPSHOT
    pop = pd.DataFrame({"profile_id": [0], "state": ["ZZ"], "age": [12],
                        "grade": ["C"], "term": [36], "vintage": [2018],
                        "fico_band": ["<670"]})
    prof = pd.DataFrame({"grade": ["C"], "term": [36], "vintage": [2018],
                         "fico_band": ["<670"], "age": [12], "horizon": [24],
                         "profile_id": [0]})
    h_d, h_p = engine.profile_hazards(model, prof)
    ur = _ur_frame({("CA", snapshot): 4.0, ("CA", snapshot - 12): 4.0})
    out = engine.pd_ratio_table(pop, prof, h_d, h_p, 0.5, ur, snapshot)
    assert bool(out.loc[0, "ur_missing"])
    assert out.loc[0, "pd_ratio"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# the reserve and its CIBC-style counterfactual
# ---------------------------------------------------------------------------

def _reserve_pop(n: int = 300, seed: int = 9):
    rng = np.random.default_rng(seed)
    pop = _sim_population(n, seed)
    pop["funded_amnt"] = rng.uniform(1000, 30000, n)
    e12 = rng.uniform(10, 300, n)
    elt = e12 * rng.uniform(1.5, 4.0, n)
    stage3 = rng.uniform(500, 5000, n)
    return pop, e12, elt, stage3


def test_reserve_matches_a_hand_sum_over_the_stage_vector():
    pop, e12, elt, stage3 = _reserve_pop()
    r = engine.reserve_at(pop, e12, elt, stage3, 2.0, 40)
    st = engine.stage_vector(pop, 2.0, 40)
    want = stage3[st == 3].sum() + elt[st == 2].sum() + e12[st == 1].sum()
    assert r.reserve_usd == pytest.approx(want)
    assert r.n_stage1 + r.n_stage2 + r.n_stage3 == len(pop)
    assert r.reserve_no_stage2_usd == pytest.approx(
        stage3[st == 3].sum() + e12[st != 3].sum())
    assert r.sicr_share_of_reserve == pytest.approx(
        (r.reserve_usd - r.reserve_no_stage2_usd) / r.reserve_usd)
    assert r.ecl_per_1000_lent == pytest.approx(
        1000.0 * r.reserve_usd / pop["funded_amnt"].sum())


def test_a_tighter_threshold_never_raises_the_reserve():
    pop, e12, elt, stage3 = _reserve_pop()
    reserves = [engine.reserve_at(pop, e12, elt, stage3, t, None).reserve_usd
                for t in engine.PD_RATIO_THRESHOLDS]
    assert reserves == sorted(reserves, reverse=True)      # lifetime >= 12m for every loan here


def test_turning_both_sicr_rules_off_leaves_only_the_backstop():
    pop, e12, elt, stage3 = _reserve_pop()
    r = engine.reserve_at(pop, e12, elt, stage3, None, None)
    assert r.n_stage2 == r.n_stage2_backstop
    assert r.n_stage2_pd_rule == 0 and r.n_stage2_fico_rule == 0
    # the backstop is not a judgement call, but it is still stage 2, so the share is non-zero
    assert r.sicr_share_of_reserve > 0


def test_sicr_share_is_zero_when_nothing_is_stage_2():
    pop, e12, elt, stage3 = _reserve_pop()
    pop = pop[pop["base_status"] != "Late (31-120 days)"].reset_index(drop=True)
    n = len(pop)
    r = engine.reserve_at(pop, e12[:n], elt[:n], stage3[:n], 1e9, 1e9)
    assert r.n_stage2 == 0
    assert r.sicr_share_of_reserve == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# the population
# ---------------------------------------------------------------------------

def test_open_book_keeps_default_status_and_drops_closed_and_excluded_loans():
    snapshot = data.SNAPSHOT
    loans = pd.DataFrame({
        "id": pd.array([1, 2, 3, 4, 5, 6], dtype="Int64"),
        "issue_m": pd.array([snapshot - 12] * 6, dtype="Int64"),
        "term": pd.array([36] * 6, dtype="Int64"),
        "status": ["Current", "Charged Off", "Fully Paid", "Default", "Current",
                   "Does not meet the credit policy. Status:Current"],
        "state": ["CA", "CA", "CA", "CA", "IA", "CA"],
        "last_pymnt_m": pd.array([snapshot - 1] * 6, dtype="Int64"),
        "settle_flag": ["N"] * 6,
        "settle_flag_m": pd.array([pd.NA] * 6, dtype="Int64"),
        "int_rate": [12.0] * 6,
        "installment": [330.0] * 6,
        "funded_amnt": [10000.0] * 6,
        "grade": ["C"] * 6,
        "fico_range_low": pd.array([700] * 6, dtype="Int64"),
        "last_fico_range_low": pd.array([640, 640, 640, 640, 640, 640], dtype="Int64"),
    })
    pop = engine.open_book(loans, K, snapshot)
    assert sorted(pop["id"].tolist()) == [1, 4]          # 2/3 closed, 5 is IA, 6 is policy
    assert set(pop["base_status"]) == {"Current", "Default"}
    assert (pop["age"] == 12).all()
    assert (pop["horizon"] == 24).all()
    assert (pop["fico_drop"] == 60).all()
    assert (pop["months_since_last_payment"] == 1).all()


def test_open_book_treats_an_unavailable_refreshed_fico_as_missing():
    snapshot = data.SNAPSHOT
    loans = pd.DataFrame({
        "id": pd.array([1, 2], dtype="Int64"),
        "issue_m": pd.array([snapshot - 6] * 2, dtype="Int64"),
        "term": pd.array([36] * 2, dtype="Int64"),
        "status": ["Current", "Current"],
        "state": ["CA", "CA"],
        "last_pymnt_m": pd.array([pd.NA, snapshot], dtype="Int64"),
        "settle_flag": ["N"] * 2,
        "settle_flag_m": pd.array([pd.NA] * 2, dtype="Int64"),
        "int_rate": [12.0] * 2,
        "installment": [330.0] * 2,
        "funded_amnt": [10000.0] * 2,
        "grade": ["C"] * 2,
        "fico_range_low": pd.array([700] * 2, dtype="Int64"),
        "last_fico_range_low": pd.array([0, 690], dtype="Int64"),
    })
    pop = engine.open_book(loans, K, snapshot).sort_values("id").reset_index(drop=True)
    assert pd.isna(pop.loc[0, "last_fico"]) and pd.isna(pop.loc[0, "fico_drop"])
    assert pop.loc[1, "fico_drop"] == 10
    # no last-payment month -> months since last payment falls back to the loan's age
    assert pop.loc[0, "months_since_last_payment"] == 6


# ---------------------------------------------------------------------------
# the published tables
# ---------------------------------------------------------------------------

def test_sweep_frame_carries_n_loans_so_the_publish_gate_can_check_it():
    pop, e12, elt, stage3 = _reserve_pop()
    rows = [engine.reserve_at(pop, e12, elt, stage3, t, None)
            for t in engine.PD_RATIO_THRESHOLDS]
    sweep = engine._sweep_frame(rows, len(pop))
    assert "n_loans" in sweep.columns
    assert len(sweep) == len(engine.PD_RATIO_THRESHOLDS)
    assert set(sweep["fico_threshold"]) == {"off"}


def test_small_counts_are_masked_but_zero_is_not():
    df = pd.DataFrame({"n_a": [0, 1, 99, 100, 5000]})
    out = engine._mask_small_counts(df, ["n_a"])
    assert list(out["n_a"]) == [0, "<100", "<100", 100, 5000]


def test_by_grade_masks_a_sub_floor_stage_count():
    rng = np.random.default_rng(21)
    n = 400
    pop = pd.DataFrame({
        "grade": ["A"] * 350 + ["G"] * 50,
        "funded_amnt": rng.uniform(1000, 30000, n),
    })
    st = np.ones(n, dtype=np.int64)
    st[-10:] = 3                      # 10 stage-3 loans, all in grade G: under the floor
    st[:200] = 2
    g = engine._by_grade(pop, np.full(n, 10.0), np.full(n, 30.0), np.full(n, 500.0), st)
    row = g.set_index("grade").loc["G"]
    assert row["n_stage3"] == "<100"
    assert g.set_index("grade").loc["A", "n_stage3"] == 0


def test_md_renders_a_table_without_tabulate():
    df = pd.DataFrame({"a": [1234567, 2], "b": [0.12345, float("nan")], "c": ["x", "y"]})
    out = engine._md(df, 3)
    lines = out.splitlines()
    assert lines[0] == "| a | b | c |"
    assert lines[1] == "|---|---|---|"
    assert lines[2] == "| 1,234,567 | 0.123 | x |"
    assert lines[3] == "| 2 | n/a | y |"
