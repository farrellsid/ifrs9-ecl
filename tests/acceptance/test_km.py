"""Acceptance tests. Competing-risk benchmark (Aalen-Johansen) and the hazard -> CIF map."""
import numpy as np
import pytest
km = pytest.importorskip("ecl.km")
hazard = pytest.importorskip("ecl.hazard")


def test_aalen_johansen_hand_derived():
    # age 1: 100 at risk, 2 default, 8 prepay; age 2: 90 at risk, 9 default, 0 prepay
    r = km.aalen_johansen([100, 90], [2, 9], [8, 0])
    assert np.allclose(r["cif_default"], [0.02, 0.02 + 0.90 * 0.10])
    assert np.allclose(r["cif_prepay"], [0.08, 0.08])
    assert np.allclose(r["surv"], [0.90, 0.90 * 0.90])


def test_cif_from_hazards_matches_aalen_johansen_on_empirical_hazards():
    n = np.array([1000, 900, 800, 600]); d = np.array([10, 20, 5, 30]); p = np.array([90, 80, 195, 10])
    a = km.aalen_johansen(n, d, p)
    b = hazard.cumulative_incidence(d / n, p / n)
    assert np.allclose(a["cif_default"], b["cif_default"])
    assert np.allclose(np.diff(np.concatenate([[0], b["cif_default"]])), b["marginal_default"])
    assert np.allclose(b["cif_default"] + b["cif_prepay"] + b["surv"], 1.0)
