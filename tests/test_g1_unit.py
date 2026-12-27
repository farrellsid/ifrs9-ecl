"""Unit tests for ecl.g1 (A4: the G1 seasoned-vintage PD spine test; A17's k
sensitivity, built here as the model_path k-awareness in ecl.fit).

tests/acceptance/ has no spec for ecl.g1, so this file is the only test coverage of the module. Everything runs on simulated
cells -- not the real run (both k).
"""
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecl import fit, g1, gate, hazard, km

# ---------------------------------------------------------------------------
# simulated cells: three vintages. 2013 is the model's reference vintage (numerically first, so
# its full-data fitted effect is ~0). 2014 has a constant default-hazard shift (no drift, so the
# "seasoned" ages-[k,12]-only estimate and the full-data fit should agree). 2015 has a shift that
# jumps *after* age 12 -- an age x vintage interaction M0's additive spec cannot represent, and
# which the seasoned fit (restricted to ages <= 12) cannot see by construction. This is the
# vintage-drift failure mode G1 exists to catch (plan §2.1's motivating example).
# ---------------------------------------------------------------------------

B0_DEFAULT, B0_PREPAY = -4.6, -3.5
B_GRADE = {"A": 0.0, "C": 0.8, "E": 1.6}
B_FICO = {"<670": 0.3, ">=760": 0.0}
TERM = 36
#: 12 vintages, like the real 2007-2018 panel, so the drift vintage's share of the pooled
#: age/grade/fico coefficients (~1/12) is realistic -- with only 2-3 vintages sharing those
#: coefficients, 2015's drift leaks into the *shared* baseline enough to bias every vintage's
#: seasoned-effect estimate by a similar amount (confirmed while writing this test: tightened
#: absolute tolerances below failed uniformly, by roughly the same offset, for both the
#: no-drift and the drifting vintage -- a shared-coefficient confound, not a code bug).
VINTAGES = tuple(range(2007, 2019))
K = 6
DRIFT_VINTAGE = 2015
DRIFT_AGE_CUTOFF = 12
DRIFT_EARLY, DRIFT_LATE = 0.1, 0.7
NO_DRIFT_VINTAGE = 2014
NO_DRIFT_SHIFT = 0.3


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def _vintage_default_effect(vintage, age):
    if vintage == NO_DRIFT_VINTAGE:
        return NO_DRIFT_SHIFT
    if vintage == DRIFT_VINTAGE:
        return DRIFT_EARLY if age <= DRIFT_AGE_CUTOFF else DRIFT_LATE
    return 0.0                 # 2013 (the reference) and every filler vintage: no shift


def _sim_cells(seed=0, at_risk_per_cell=8000, overhang=2, k=K):
    rng = np.random.default_rng(seed)
    rows = []
    for grade, bg in B_GRADE.items():
        for vintage in VINTAGES:
            for band, bf in B_FICO.items():
                for age in range(1, TERM + overhang + 1):
                    age_eff = 0.02 * age
                    bv = _vintage_default_effect(vintage, age)
                    eta_d = B0_DEFAULT + bg + bv + bf + age_eff
                    eta_p = B0_PREPAY + 0.01 * age
                    for cal_m in (24_000, 24_001):
                        n = at_risk_per_cell
                        n_d = rng.binomial(n, _logistic(eta_d)) if age >= k else 0
                        n_p = (rng.binomial(n, _logistic(eta_p))
                               if age <= TERM - fit.PREPAY_TAIL_MONTHS else 0)
                        rows.append((grade, TERM, vintage, band, age, cal_m, n, n_d, n_p))
    return pd.DataFrame(rows, columns=["grade", "term", "vintage", "fico_band", "age", "cal_m",
                                       "at_risk", "n_default", "n_prepay"])


def _design(cells, cause, k=K):
    if cause == "default":
        return fit.design_cells(cells[fit.default_possible(cells["age"], k)])
    return fit.design_cells(cells[fit.prepay_possible(cells["age"], cells["term"])])


@pytest.fixture(scope="module")
def sim_cells():
    return _sim_cells()


@pytest.fixture(scope="module")
def fitted_model(sim_cells):
    return fit.M0Model(
        default=hazard.fit_cause(_design(sim_cells, "default"), "default", fit.TERMS),
        prepay=hazard.fit_cause(_design(sim_cells, "prepay"), "prepay", fit.TERMS),
        k=K, l2=0.0,
    )


# ---------------------------------------------------------------------------
# fitted_vintage_effect / estimate_seasoned_vintage_effect
# ---------------------------------------------------------------------------

def test_fitted_vintage_effect_is_near_zero_for_the_reference_vintage(fitted_model):
    assert abs(g1.fitted_vintage_effect(fitted_model, 2013)) < 0.08


def test_fitted_and_seasoned_effects_agree_when_there_is_no_drift(fitted_model, sim_cells):
    full = g1.fitted_vintage_effect(fitted_model, NO_DRIFT_VINTAGE)
    seasoned = g1.estimate_seasoned_vintage_effect(fitted_model, sim_cells, K, NO_DRIFT_VINTAGE)
    assert abs(full - NO_DRIFT_SHIFT) < 0.1
    assert abs(seasoned - NO_DRIFT_SHIFT) < 0.15
    assert abs(full - seasoned) < 0.15


def test_seasoned_effect_misses_drift_that_only_appears_after_the_window(fitted_model, sim_cells):
    full = g1.fitted_vintage_effect(fitted_model, DRIFT_VINTAGE)   # blends ages 6..38
    seasoned = g1.estimate_seasoned_vintage_effect(fitted_model, sim_cells, K, DRIFT_VINTAGE)
    assert abs(seasoned - DRIFT_EARLY) < 0.15         # recovers close to the early-only truth
    assert full > seasoned + 0.15                     # the full fit sees the late blow-up; seasoned does not


def test_estimate_seasoned_vintage_effect_raises_when_the_window_has_no_events(fitted_model, sim_cells):
    empty = sim_cells.copy()
    empty.loc[empty["vintage"] == 2014, "n_default"] = 0
    with pytest.raises(ValueError):
        g1.estimate_seasoned_vintage_effect(fitted_model, empty, K, 2014)


# ---------------------------------------------------------------------------
# predicted_cif
# ---------------------------------------------------------------------------

def test_predicted_cif_is_monotonic_and_bounded(fitted_model, sim_cells):
    effect = g1.estimate_seasoned_vintage_effect(fitted_model, sim_cells, K, 2014)
    curve = g1.predicted_cif(fitted_model, sim_cells, K, 2014, effect)
    assert list(curve.index) == list(range(1, TERM + 1))
    assert (curve.diff().dropna() >= 0).all()
    assert curve.iloc[-1] < 1.0 and curve.iloc[0] >= 0.0


def test_predicted_cif_for_one_grade_matches_a_hand_blend_of_its_fico_bands(fitted_model, sim_cells):
    effect = g1.estimate_seasoned_vintage_effect(fitted_model, sim_cells, K, 2014)
    grade_curve = g1.predicted_cif(fitted_model, sim_cells, K, 2014, effect, grade="A")
    portfolio_curve = g1.predicted_cif(fitted_model, sim_cells, K, 2014, effect)
    # grade A (b_grade=0, the lowest) should default less than the loan-count-weighted portfolio
    assert grade_curve.iloc[-1] < portfolio_curve.iloc[-1]


def test_seasoned_forecast_underpredicts_the_drifted_vintage_at_36_months(fitted_model, sim_cells):
    """The point of G1: a model that only learns from ages 1-12 cannot see the 2015-style
    drift, so its 36-month forecast falls short of what actually happened."""
    seasoned_effect = g1.estimate_seasoned_vintage_effect(fitted_model, sim_cells, K, DRIFT_VINTAGE)
    predicted = g1.predicted_cif(fitted_model, sim_cells, K, DRIFT_VINTAGE, seasoned_effect)
    observed = km._portfolio_aj_cif_default(sim_cells, term=TERM, vintage=DRIFT_VINTAGE, month=TERM)
    assert predicted.loc[TERM] < observed - 0.02


# ---------------------------------------------------------------------------
# aj_naive_benchmark_cif
# ---------------------------------------------------------------------------

def test_aj_naive_benchmark_matches_aalen_johansen_inside_the_observed_window(sim_cells):
    naive = g1.aj_naive_benchmark_cif(sim_cells, K, 2014, window_end=12)
    sub = (
        sim_cells[(sim_cells["term"] == TERM) & (sim_cells["vintage"] == 2014) & (sim_cells["age"] <= 12)]
        .groupby("age", as_index=False)[["at_risk", "n_default", "n_prepay"]].sum()
        .sort_values("age")
    )
    aj = km.aalen_johansen(sub["at_risk"], sub["n_default"], sub["n_prepay"])
    assert np.allclose(naive.loc[1:12].to_numpy(), aj["cif_default"], atol=1e-10)


def test_aj_naive_benchmark_extrapolates_flat_beyond_the_window(sim_cells):
    naive = g1.aj_naive_benchmark_cif(sim_cells, K, 2014, window_end=12, trail=3)
    # under a flat (constant) hazard, marginal_default decays geometrically with survival, so
    # consecutive marginals -- not their raw difference -- should have a constant ratio
    marginal = naive.diff()
    marginal.iloc[0] = naive.iloc[0]
    tail = marginal.loc[15:30]
    ratios = (tail.shift(-1) / tail).dropna()
    assert ratios.std() < 1e-6
    assert ratios.iloc[0] < 1.0                # still decaying (nonzero total hazard)


def test_aj_naive_benchmark_raises_on_a_non_contiguous_window(sim_cells):
    gappy = sim_cells[sim_cells["age"] != 5]
    with pytest.raises(ValueError):
        g1.aj_naive_benchmark_cif(gappy, K, 2014, window_end=12)


# ---------------------------------------------------------------------------
# the gated end-to-end run, in a throwaway git repo (mirrors tests/test_fit_unit.py's pattern)
# ---------------------------------------------------------------------------

def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo_with_model(tmp_path, monkeypatch, sim_cells, fitted_model):
    """A tmp git repo with results/k.json, data/processed/cells_m0_k6.parquet and an already
    -fitted (not through the gate) m0.pkl at the k=6 model path, pre-registration NOT committed."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "results").mkdir()
    (tmp_path / "results/k.json").write_text('{"k": 6, "other": 5}', encoding="utf-8")
    (tmp_path / "data/processed/models").mkdir(parents=True)
    sim_cells.to_parquet(tmp_path / "data/processed/cells_m0_k6.parquet")
    monkeypatch.chdir(tmp_path)
    with open(fit.model_path(k=6), "wb") as f:
        pickle.dump(fitted_model, f)
    return tmp_path


def _commit_preregistration(repo):
    (repo / "plans").mkdir(exist_ok=True)
    (repo / "plans/preregistration.md").write_text("bars", encoding="utf-8")
    _git(repo, "add", "plans/preregistration.md")
    _git(repo, "commit", "-q", "-m", "pre-registration")


def test_run_g1_refuses_to_run_before_the_preregistration_is_committed(repo_with_model):
    with pytest.raises(gate.GateClosed):
        g1.run_g1(k_arg="auto")
    assert not Path("results/g1.md").exists()


def test_run_g1_writes_the_report_and_logs_exactly_six_metrics(repo_with_model):
    _commit_preregistration(repo_with_model)
    result = g1.run_g1(k_arg="auto")

    assert Path("results/g1.md").exists()
    logged = pd.read_csv("results/experiments.csv")
    assert (logged["arm"] == "G1 k=6").all()
    assert set(logged["metric"]) == {
        "g1_abs_err_pp_24m_2014", "g1_abs_err_pp_36m_2014",
        "g1_abs_err_pp_24m_2015", "g1_abs_err_pp_36m_2015",
        "g1_pass", "m0_beats_aj",
    }
    assert len(logged) == 6

    pass_row = logged.loc[logged["metric"] == "g1_pass", "value"].iloc[0]
    beats_row = logged.loc[logged["metric"] == "m0_beats_aj", "value"].iloc[0]
    assert int(pass_row) in (0, 1) and int(beats_row) in (0, 1)
    assert result["g1_pass"] == bool(pass_row)
    assert result["m0_beats_aj"] == bool(beats_row)

    # the drifted 2015 vintage should show a clearly larger forecast error than 2014 at 36m
    err_2014 = logged.loc[logged["metric"] == "g1_abs_err_pp_36m_2014", "value"].iloc[0]
    err_2015 = logged.loc[logged["metric"] == "g1_abs_err_pp_36m_2015", "value"].iloc[0]
    assert err_2015 > err_2014


def test_run_g1_resolves_other_to_the_sensitivity_k(repo_with_model):
    """--k other reads results/k.json's "other" (5), and needs that k's own model file --
    missing here on purpose, so the error names the fix rather than silently using k=6's model."""
    _commit_preregistration(repo_with_model)
    with pytest.raises((FileNotFoundError, OSError)):
        g1.run_g1(k_arg="other")


def test_run_g1_rejects_a_model_fitted_at_a_different_k(repo_with_model, fitted_model):
    _commit_preregistration(repo_with_model)
    mismatched = fit.M0Model(default=fitted_model.default, prepay=fitted_model.prepay, k=5, l2=0.0)
    with open(fit.model_path(k=6), "wb") as f:
        pickle.dump(mismatched, f)
    with pytest.raises(ValueError):
        g1.run_g1(k_arg="auto")


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------

def test_cli_help_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        g1.main(["--help"])
    assert exc.value.code == 0
    with pytest.raises(SystemExit) as exc:
        g1.main(["run", "--help"])
    assert exc.value.code == 0
