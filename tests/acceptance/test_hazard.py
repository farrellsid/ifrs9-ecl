"""Acceptance tests. Cause-specific binomial hazard fit on cells recovers known effects."""
import numpy as np
import pandas as pd
import pytest
hazard = pytest.importorskip("ecl.hazard")


def _sim(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    b0, bage, bgrade = -4.0, {1: 0.0, 2: 0.5, 3: 1.0}, {"A": 0.0, "B": 0.7, "C": 1.4}
    for g in "ABC":
        for a in (1, 2, 3):
            for s in range(20):                       # 20 cells per (grade, age)
                n = 5000
                eta = b0 + bage[a] + bgrade[g]
                pd_ = 1 / (1 + np.exp(-eta))
                rows.append((g, a, f"S{s}", n, rng.binomial(n, pd_), rng.binomial(n, 0.02)))
    return pd.DataFrame(rows, columns=["grade", "age", "state", "at_risk", "n_default", "n_prepay"]), b0, bage, bgrade


def test_fit_recovers_logit_effects_and_predicts_probabilities():
    cells, b0, bage, bgrade = _sim()
    m = hazard.fit_cause(cells, "default", ["grade", "age"])
    new = pd.DataFrame({"grade": ["A", "C"], "age": [1, 3]})
    p = np.asarray(m.predict(new))
    true = 1 / (1 + np.exp(-(b0 + np.array([0.0, 1.0 + 1.4]))))
    assert np.all(np.abs(np.log(p / (1 - p)) - np.log(true / (1 - true))) < 0.08)
    assert np.all((p > 0) & (p < 1))


def test_fit_handles_unseen_category_level_safely():
    cells, *_ = _sim(1)
    m = hazard.fit_cause(cells, "prepay", ["grade"])
    p = np.asarray(m.predict(pd.DataFrame({"grade": ["B"]})))
    assert abs(p[0] - 0.02) < 0.003
