"""Unit tests for ecl.scenarios (A11/A12). No acceptance test exists for this
module (same as ecl.g1/ecl.asof), so extend this
file rather than assuming correctness is pinned elsewhere."""
import numpy as np
import pandas as pd
import pytest

from ecl import engine, scenarios


# ---------------------------------------------------------------------------
# scenario paths
# ---------------------------------------------------------------------------

def test_base_path_is_always_zero():
    months = np.arange(1, 61)
    assert np.all(scenarios.scenario_delta("base", months) == 0.0)


def test_upside_ramps_then_holds_flat():
    assert scenarios.scenario_delta("upside", 0) == pytest.approx(0.0)
    assert scenarios.scenario_delta("upside", 6) == pytest.approx(-0.25)   # halfway to -0.5 at 12
    assert scenarios.scenario_delta("upside", 12) == pytest.approx(-0.5)
    assert scenarios.scenario_delta("upside", 24) == pytest.approx(-0.5)   # held, not re-descending
    assert scenarios.scenario_delta("upside", 1000) == pytest.approx(-0.5)


def test_adverse_and_severe_peak_at_quarter_7_then_ease_and_hold():
    for name, peak, eased in (("adverse", 3.2, 2.5), ("severe", 6.2, 4.8)):
        assert scenarios.scenario_delta(name, 0) == pytest.approx(0.0)
        assert scenarios.scenario_delta(name, 21) == pytest.approx(peak)       # quarter 7
        assert scenarios.scenario_delta(name, 39) == pytest.approx(eased)      # quarter 13
        assert scenarios.scenario_delta(name, 60) == pytest.approx(eased)      # held thereafter
        assert scenarios.scenario_delta(name, 500) == pytest.approx(eased)     # far beyond horizon
        # monotone rise to the peak
        assert scenarios.scenario_delta(name, 10) < scenarios.scenario_delta(name, 21)


def test_weighted_path_delta_is_a_convex_combination():
    months = np.array([0.0, 21.0, 39.0])
    weights = {"base": 0.4, "upside": 0.3, "adverse": 0.2, "severe": 0.1}
    got = scenarios.weighted_path_delta(weights, months)
    expected = sum(w * scenarios.scenario_delta(s, months) for s, w in weights.items())
    np.testing.assert_allclose(got, expected)
    # at month 0 every path is 0, so the blend must be exactly 0 too
    assert got[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# hazard shifting
# ---------------------------------------------------------------------------

def test_build_scenario_hazards_preserves_structural_zeros():
    h = np.array([[0.0, 0.0, 0.01, 0.02]])      # ages below k are structurally 0
    delta = np.array([0.0, 50.0, 50.0, 50.0])    # a huge shock
    shifted = scenarios.build_scenario_hazards(h, beta_ur=1.0, delta_ur=delta)
    assert shifted[0, 0] == 0.0
    assert shifted[0, 1] == 0.0
    assert shifted[0, 2] > h[0, 2]                # a real hazard moves with a positive shock
    assert shifted[0, 3] > h[0, 3]


def test_build_scenario_hazards_matches_hand_computed_logit_shift():
    h = np.array([[0.02]])
    delta = np.array([1.5])
    beta = 0.05
    shifted = scenarios.build_scenario_hazards(h, beta, delta)
    from scipy.special import expit, logit
    expected = expit(logit(0.02) + beta * 1.5)
    assert shifted[0, 0] == pytest.approx(expected)


def test_zero_shock_is_a_no_op():
    h = np.array([[0.0, 0.01, 0.03, 0.05]])
    months = np.arange(1, 5)
    delta = scenarios.scenario_delta("base", months)
    shifted = scenarios.build_scenario_hazards(h, beta_ur=0.0394, delta_ur=delta)
    np.testing.assert_allclose(shifted, h)


# ---------------------------------------------------------------------------
# weight sets
# ---------------------------------------------------------------------------

def test_every_weight_set_covers_all_four_scenarios_and_sums_to_one():
    dummy_ecl = {s: 100.0 for s in scenarios.SCENARIOS}
    for label, weights in scenarios.WEIGHT_SETS.items():
        assert set(weights) == set(scenarios.SCENARIOS), label
        assert all(w >= 0 for w in weights.values()), label
        engine.weighted(dummy_ecl, weights)  # raises if the weights don't validate


def test_registered_weights_match_preregistration():
    assert scenarios.REGISTERED_WEIGHTS == {
        "base": 0.40, "upside": 0.30, "adverse": 0.20, "severe": 0.10,
    }
    assert scenarios.WEIGHT_SETS["registered_40_30_20_10"] == scenarios.REGISTERED_WEIGHTS


def test_no_upside_renormalized_drops_upside_and_keeps_the_others_proportional():
    w = scenarios.WEIGHT_SETS["no_upside_renormalized"]
    assert w["upside"] == 0.0
    # base:adverse:severe stay in the registered 4:2:1 ratio
    assert w["base"] / w["adverse"] == pytest.approx(
        scenarios.REGISTERED_WEIGHTS["base"] / scenarios.REGISTERED_WEIGHTS["adverse"]
    )
    assert sum(w.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# reserve combination (the staging-split arithmetic in scenarios._reserve)
# ---------------------------------------------------------------------------

def test_reserve_combines_stages_with_the_right_horizon(monkeypatch):
    # three loans: stage 1, stage 2, stage 3
    is1 = np.array([True, False, False])
    is2 = np.array([False, True, False])
    is3 = np.array([False, False, True])
    stage3_ecl = np.array([0.0, 0.0, 500.0])

    def fake_loan_ecl(pop, pd_matrix, k, lgd, chunk=None):
        e12 = np.array([10.0, 20.0, 30.0])
        elt = np.array([40.0, 80.0, 120.0])
        ead_now = np.array([0.0, 0.0, 0.0])
        return e12, elt, ead_now

    monkeypatch.setattr(engine, "loan_ecl", fake_loan_ecl)
    pop = pd.DataFrame({"x": [1, 2, 3]})
    reserve = scenarios._reserve(pop, pd_matrix=None, k=6, lgd=0.9,
                                 is1=is1, is2=is2, is3=is3, stage3_ecl=stage3_ecl)
    # stage1 loan contributes its 12-month ECL (10), stage2 its lifetime ECL (80),
    # stage3 its LGD x EAD (500) -- never e12/elt
    assert reserve == pytest.approx(10.0 + 80.0 + 500.0)
