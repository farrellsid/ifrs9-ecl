"""Unit tests for ecl.fit (A3: the M0 cause-specific hazard fit) and for the two things
it adds to ecl.hazard (the sparse fixed-effect design and the log-likelihood).

tests/acceptance/test_hazard.py is the spec for fit_cause/predict/cumulative_incidence;
these cover what ecl.fit builds on top of it: the age tail pooling, the prepay risk-set rule, the
cal_m aggregation being likelihood-exact, lifetime_curves, and the pre-registration gate on the
real fit path. Everything runs on simulated cells, not the real fit.
"""
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecl import fit, gate, hazard

# ---------------------------------------------------------------------------
# simulated cells: known age / grade / term / vintage / fico_band effects, plus the two
# structural features of the real panel (post-maturity months, prepay impossible near maturity)
# ---------------------------------------------------------------------------

B0_DEFAULT, B0_PREPAY = -4.6, -3.5
B_GRADE = {"A": 0.0, "B": 0.6, "C": 1.2}
B_FICO = {"<670": 0.4, ">=760": 0.0}
B_TERM = {36: 0.0, 60: 0.5}
B_VINTAGE = {2014: 0.0, 2015: 0.3}


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


K = 6


def _sim_cells(seed=0, at_risk=120_000, overhang=4, k=K):
    """Loan-month cells shaped like cells_m0_k6: one row per key x age x cal_m, with ages running
    a few months past each loan's own term (the +k dating overhang the real panel has), no
    default before age k and no prepay in the last 3 months (the two structural zeros §2.2
    creates, which the real panel has exactly)."""
    rng = np.random.default_rng(seed)
    rows = []
    for grade, bg in B_GRADE.items():
        for term, bt in B_TERM.items():
            for vintage, bv in B_VINTAGE.items():
                for band, bf in B_FICO.items():
                    for age in range(1, term + overhang + 1):
                        age_eff = 0.02 * age
                        eta_d = B0_DEFAULT + bg + bt + bv + bf + age_eff
                        eta_p = B0_PREPAY + bt + 0.01 * age
                        for cal_m in (24_000, 24_001):
                            n = at_risk // (term + overhang)
                            n_d = rng.binomial(n, _logistic(eta_d)) if age >= k else 0
                            n_p = (rng.binomial(n, _logistic(eta_p))
                                   if age <= term - fit.PREPAY_TAIL_MONTHS else 0)
                            rows.append((grade, term, vintage, band, age, cal_m, n, n_d, n_p))
    return pd.DataFrame(rows, columns=["grade", "term", "vintage", "fico_band", "age", "cal_m",
                                       "at_risk", "n_default", "n_prepay"])


def _design(cells, cause, k=K):
    """The risk set ecl.fit.fit_m0 builds for one cause."""
    if cause == "default":
        return fit.design_cells(cells[fit.default_possible(cells["age"], k)])
    return fit.design_cells(cells[fit.prepay_possible(cells["age"], cells["term"])])


# ---------------------------------------------------------------------------
# ecl.hazard: the sparse design and the log-likelihood
# ---------------------------------------------------------------------------

def test_sparse_and_dense_designs_give_the_same_fit():
    cells = _sim_cells(1)
    terms = ["grade", "term"]
    dense = hazard.fit_cause(cells, "default", terms, sparse=False)
    sparse = hazard.fit_cause(cells, "default", terms, sparse=True)
    new = pd.DataFrame({"grade": ["A", "C"], "term": [36, 60]})
    assert np.allclose(dense.predict(new), sparse.predict(new), atol=1e-8)
    assert np.isclose(hazard.loglik(dense, cells, "default"),
                      hazard.loglik(sparse, cells, "default"), atol=1e-6)


def test_sparse_design_is_actually_sparse_and_handles_unseen_levels():
    cells = _sim_cells(2)
    categories = {"grade": ["A", "B", "C"], "age": ["01", "02"]}
    frame = pd.DataFrame({"grade": ["A", "B", "ZZ"], "age": ["01", "02", "99"]})
    X = hazard._dummy_matrix(frame, ["grade", "age"], categories, sparse=True)
    dense = hazard._dummy_matrix(frame, ["grade", "age"], categories, sparse=False)
    assert X.shape == (3, 3)                      # (B, C) + (02); first level is the reference
    assert np.array_equal(X.toarray(), dense)
    assert dense[2].sum() == 0                    # unseen 'ZZ'/'99' -> all-zero -> reference
    assert dense[0].sum() == 0                    # reference levels 'A'/'01' -> all-zero too
    del cells


def test_loglik_is_maximised_at_the_fitted_coefficients():
    cells = _sim_cells(3)
    m = hazard.fit_cause(cells, "default", ["grade", "term"])
    best = hazard.loglik(m, cells, "default")
    for bump in (-0.25, 0.25):
        import copy
        worse = copy.deepcopy(m)
        worse.glm.coef_ = worse.glm.coef_ + bump
        assert hazard.loglik(worse, cells, "default") < best


def test_loglik_matches_a_hand_computed_bernoulli_sum():
    # two levels, one cell each -> the fit is saturated, so each hazard is its raw rate and the
    # log-likelihood can be written out by hand
    cells = pd.DataFrame({"grade": ["A", "B"], "at_risk": [1000, 1000], "n_default": [30, 50]})
    m = hazard.fit_cause(cells, "default", ["grade"])
    p = np.asarray(m.predict(cells), dtype=float)
    # glum stops at its default gradient tolerance, so the saturated fit lands within ~1e-4
    assert np.allclose(p, [0.03, 0.05], atol=1e-4)
    expected = (30 * np.log(p[0]) + 970 * np.log(1 - p[0])
                + 50 * np.log(p[1]) + 950 * np.log(1 - p[1]))
    assert np.isclose(hazard.loglik(m, cells, "default"), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# ecl.fit: design helpers
# ---------------------------------------------------------------------------

def test_age_category_pools_only_above_the_cap_and_sorts_in_age_order():
    cats = fit.age_category([1, 9, 10, 60, 61, 72], age_cap=60)
    assert list(cats) == ["01", "09", "10", "60", "61+", "61+"]
    assert sorted(set(cats))[0] == "01"          # age 1 becomes the reference level


def test_prepay_possible_is_the_section_2_2_window():
    age = np.array([33, 34, 36, 57, 58, 60])
    term = np.array([36, 36, 36, 60, 60, 60])
    assert list(fit.prepay_possible(age, term)) == [True, False, False, True, False, False]


def test_default_possible_starts_at_age_k():
    age = np.array([1, 5, 6, 7, 60])
    assert list(fit.default_possible(age, 6)) == [False, False, True, True, True]
    assert list(fit.default_possible(age, 5)) == [False, True, True, True, True]


def test_design_cells_sums_over_cal_m_without_changing_the_likelihood():
    cells = _sim_cells(4)
    agg = fit.design_cells(cells)
    assert agg["at_risk"].sum() == cells["at_risk"].sum()
    assert agg["n_default"].sum() == cells["n_default"].sum()
    assert len(agg) < len(cells)                 # the two cal_m values (and the age tail) collapse

    # the same fit on raw cells (with age_cat added) must give the same coefficients
    raw = cells.copy()
    raw["age_cat"] = fit.age_category(raw["age"])
    m_raw = hazard.fit_cause(raw, "default", fit.TERMS)
    m_agg = hazard.fit_cause(agg, "default", fit.TERMS)
    probe = pd.DataFrame({"age_cat": ["05", "30"], "grade": ["A", "C"], "term": [36, 60],
                          "vintage": [2014, 2015], "fico_band": ["<670", ">=760"]})
    assert np.allclose(m_raw.predict(probe), m_agg.predict(probe), atol=1e-7)


def test_prepay_design_drops_only_the_structurally_impossible_months():
    cells = _sim_cells(5)
    full = fit.design_cells(cells)
    prep = _design(cells, "prepay")
    assert len(prep) < len(full)
    assert prep["n_prepay"].sum() == cells["n_prepay"].sum()   # no prepay event is dropped
    # every month kept is inside the window, and the dropped months carry no prepays
    assert fit.prepay_possible(
        np.array([int(a) for a in prep["age_cat"]]), prep["term"].to_numpy()
    ).all()


def test_default_design_starts_at_age_k_and_keeps_every_datable_default():
    cells = _sim_cells(5)
    dflt = _design(cells, "default")
    assert dflt["n_default"].sum() == cells["n_default"].sum()  # nothing datable is dropped
    assert sorted(dflt["age_cat"].unique())[0] == f"{K:02d}"    # age k is the reference level
    # the post-maturity overhang is kept for default (real events) but not for prepay
    assert dflt[dflt["age_cat"] == "40"]["at_risk"].sum() > 0


# ---------------------------------------------------------------------------
# ecl.fit: the gated end-to-end fit, in a throwaway git repo
# ---------------------------------------------------------------------------

def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo_with_cells(tmp_path, monkeypatch):
    """A tmp git repo holding results/k.json and data/processed/cells_m0_k6.parquet, with the
    pre-registration NOT yet committed (so the gate test can run first)."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "results").mkdir()
    (tmp_path / "results/k.json").write_text('{"k": 6, "other": 5}', encoding="utf-8")
    (tmp_path / "data/processed").mkdir(parents=True)
    _sim_cells(6).to_parquet(tmp_path / "data/processed/cells_m0_k6.parquet")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _commit_preregistration(repo):
    (repo / "plans").mkdir(exist_ok=True)
    (repo / "plans/preregistration.md").write_text("bars", encoding="utf-8")
    _git(repo, "add", "plans/preregistration.md")
    _git(repo, "commit", "-q", "-m", "pre-registration")


def test_fit_m0_refuses_to_run_before_the_preregistration_is_committed(repo_with_cells):
    with pytest.raises(gate.GateClosed):
        fit.fit_m0(k_arg="auto")
    assert not fit.model_path().exists()         # nothing was written on the closed path


def test_fit_m0_writes_the_model_logs_three_metrics_and_recovers_the_effects(repo_with_cells):
    _commit_preregistration(repo_with_cells)
    model = fit.fit_m0(k_arg="auto")

    assert fit.model_path().exists()
    with open(fit.model_path(), "rb") as f:
        reloaded = pickle.load(f)
    assert reloaded.k == 6 and reloaded.terms == fit.TERMS
    assert reloaded.loglik_default < 0 and reloaded.loglik_prepay < 0
    assert reloaded.n_defaults_dropped_before_k == 0   # the simulator has no default before k

    logged = pd.read_csv("results/experiments.csv")
    assert set(logged["metric"]) == {"m0_loglik_default", "m0_loglik_prepay", "m0_n_cells",
                                     "m0_defaults_dropped_before_k"}
    assert (logged["arm"] == fit.ARM).all()
    n_cells = logged.loc[logged["metric"] == "m0_n_cells", "value"].iloc[0]
    assert int(n_cells) == model.n_design_rows_default
    assert Path("results/m0_fit.json").exists()

    # the simulated grade and term effects come back out of the default hazard
    base = {"age_cat": "12", "term": 36, "vintage": 2014, "fico_band": ">=760"}
    probe = pd.DataFrame([{**base, "grade": g} for g in ("A", "B", "C")])
    p = np.asarray(model.default.predict(probe), dtype=float)
    fitted_gap = np.log(p[2] / (1 - p[2])) - np.log(p[0] / (1 - p[0]))
    assert abs(fitted_gap - (B_GRADE["C"] - B_GRADE["A"])) < 0.08


def test_sample_frac_probe_writes_a_separate_pickle_and_logs_nothing(repo_with_cells):
    _commit_preregistration(repo_with_cells)
    fit.fit_m0(k_arg="auto", sample_frac=0.5, seed=1)
    assert fit.model_path(0.5).exists()
    assert not fit.model_path().exists()
    assert not Path("results/experiments.csv").exists()
    assert not Path("results/m0_fit.json").exists()


# ---------------------------------------------------------------------------
# ecl.fit: model_path's k-awareness (added for A17, so the k-sensitivity fit gets its own
# file instead of overwriting the registered k=6 pickle)
# ---------------------------------------------------------------------------

def test_model_path_with_no_arguments_is_unchanged():
    assert fit.model_path() == fit.MODEL_DIR / "m0.pkl"


def test_model_path_at_the_registered_k_is_still_the_bare_name(repo_with_cells):
    assert fit.model_path(k=6) == fit.MODEL_DIR / "m0.pkl"


def test_model_path_at_a_non_registered_k_gets_its_own_file(repo_with_cells):
    assert fit.model_path(k=5) == fit.MODEL_DIR / "m0_k5.pkl"


def test_model_path_falls_back_to_the_bare_name_without_k_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert fit.model_path(k=5) == fit.MODEL_DIR / "m0.pkl"


def test_model_path_sample_frac_takes_priority_over_k(repo_with_cells):
    assert fit.model_path(0.5, k=5) == fit.MODEL_DIR / "m0_sample0.5.pkl"


def test_fit_m0_at_a_sensitivity_k_does_not_overwrite_the_registered_pickle(repo_with_cells):
    _commit_preregistration(repo_with_cells)
    fit.fit_m0(k_arg="auto")                 # k=6, writes m0.pkl
    assert fit.model_path().exists()
    registered_mtime = fit.model_path().stat().st_mtime

    other_cells = _sim_cells(6, k=5)
    other_cells.to_parquet("data/processed/cells_m0_k5.parquet")
    fit.fit_m0(k_arg="5")                     # must not touch m0.pkl

    assert fit.model_path(k=5).exists()
    assert fit.model_path(k=5) != fit.model_path()
    assert fit.model_path().stat().st_mtime == registered_mtime
    reloaded = fit.load_m0(fit.model_path(k=5))
    assert reloaded.k == 5


# ---------------------------------------------------------------------------
# ecl.fit: lifetime_curves
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted_model():
    """A model fitted directly (not through the gated CLI) so the curve tests stay fast."""
    cells = _sim_cells(7)
    return fit.M0Model(
        default=hazard.fit_cause(_design(cells, "default"), "default", fit.TERMS),
        prepay=hazard.fit_cause(_design(cells, "prepay"), "prepay", fit.TERMS),
        k=K, l2=0.0,
    )


PROFILE_36 = {"grade": "C", "term": 36, "vintage": 2015, "fico_band": "<670"}


def test_lifetime_curves_runs_to_the_contractual_term_and_is_a_valid_cif(fitted_model):
    curve = fit.lifetime_curves(fitted_model, PROFILE_36)
    assert list(curve["month_ahead"]) == list(range(1, 37))
    assert list(curve["age"]) == list(range(1, 37))
    assert (curve["cif_default"].diff().dropna() >= 0).all()
    assert np.isclose(curve["marginal_default"].sum(), curve["cif_default"].iloc[-1])
    assert ((curve["cif_default"] + curve["cif_prepay"] + curve["surv"] - 1.0).abs() < 1e-9).all()
    assert (curve["surv"].diff().dropna() <= 0).all()


def test_lifetime_curves_carry_no_default_risk_before_age_k(fitted_model):
    curve = fit.lifetime_curves(fitted_model, PROFILE_36)
    early = curve[curve["age"] < K]
    assert (early["hazard_default"] == 0).all()
    assert (early["cif_default"] == 0).all()
    assert (curve[curve["age"] >= K]["hazard_default"] > 0).all()
    # the k-month dating lag is a right-shift, not a loss: prepay still runs from month 1
    assert (early["hazard_prepay"] > 0).all()
    # ...and a loan younger than k at the snapshot gets its first months at zero default risk too
    rest = fit.lifetime_curves(fitted_model, PROFILE_36, age_from=3)
    assert list(rest[rest["hazard_default"] == 0]["age"]) == [4, 5]


def test_predict_hazards_is_the_only_safe_entry_point_outside_the_fitted_window(fitted_model):
    frame = pd.DataFrame({"age": [2, 10, 35], "grade": ["C"] * 3, "term": [36] * 3,
                          "vintage": [2015] * 3, "fico_band": ["<670"] * 3})
    h_default, h_prepay = fitted_model.predict_hazards(frame)
    assert h_default[0] == 0 and h_prepay[2] == 0          # outside each cause's §2.2 window
    assert h_default[1] > 0 and h_prepay[1] > 0
    # the raw GLM would instead fall back to its reference age level -- which is why it is wrapped
    raw = frame.assign(age_cat=fit.age_category(frame["age"]))
    assert np.asarray(fitted_model.default.predict(raw))[0] > 0


def test_lifetime_curves_zeroes_prepay_in_the_last_three_months(fitted_model):
    curve = fit.lifetime_curves(fitted_model, PROFILE_36)
    tail = curve[curve["age"] > 36 - fit.PREPAY_TAIL_MONTHS]
    assert (tail["hazard_prepay"] == 0).all()
    assert (curve[curve["age"] <= 33]["hazard_prepay"] > 0).all()
    # ...and the 60-month profile prepays right up to age 57
    curve60 = fit.lifetime_curves(fitted_model, {**PROFILE_36, "term": 60})
    assert (curve60[curve60["age"] <= 57]["hazard_prepay"] > 0).all()
    assert (curve60[curve60["age"] > 57]["hazard_prepay"] == 0).all()


def test_lifetime_curves_from_a_current_age_is_conditional_on_surviving_to_it(fitted_model):
    full = fit.lifetime_curves(fitted_model, PROFILE_36)
    rest = fit.lifetime_curves(fitted_model, PROFILE_36, age_from=12)
    assert list(rest["age"]) == list(range(13, 37))
    # same hazards, restarted survival: the first remaining month has prior survival 1
    assert np.allclose(rest["hazard_default"].to_numpy(),
                       full["hazard_default"].to_numpy()[12:], atol=1e-12)
    assert np.isclose(rest["marginal_default"].iloc[0], rest["hazard_default"].iloc[0])
    # and the unconditional marginals are the conditional ones scaled by survival to age 12
    scale = full["surv"].iloc[11]
    assert np.allclose(full["marginal_default"].to_numpy()[12:],
                       rest["marginal_default"].to_numpy() * scale, atol=1e-12)


def test_lifetime_curves_handles_an_exhausted_horizon(fitted_model):
    empty = fit.lifetime_curves(fitted_model, PROFILE_36, age_from=36)
    assert len(empty) == 0
    assert list(empty.columns) == fit._CURVE_COLUMNS


def test_lifetime_curves_riskier_grade_has_more_lifetime_default(fitted_model):
    low = fit.lifetime_curves(fitted_model, {**PROFILE_36, "grade": "A"})
    high = fit.lifetime_curves(fitted_model, {**PROFILE_36, "grade": "C"})
    assert high["cif_default"].iloc[-1] > low["cif_default"].iloc[-1]
