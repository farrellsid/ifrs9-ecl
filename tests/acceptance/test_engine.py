"""Acceptance tests. Staging rules (§2.5), ECL arithmetic, scenario weighting."""
import numpy as np
import pytest
engine = pytest.importorskip("ecl.engine")


def test_staging_rules():
    S = engine.stage
    assert S("Default", 0, 1.0, 2.0) == 3
    assert S("Late (31-120 days)", 4, 1.0, 2.0) == 3
    assert S("Late (31-120 days)", 3, 1.0, 2.0) == 2                   # 30-DPD backstop
    assert S("Late (31-120 days)", 3, 1.0, 2.0, stage3_months=3) == 3  # sensitivity
    assert S("In Grace Period", 1, 1.0, 2.0) == 1                      # not a backstop hit
    assert S("Late (16-30 days)", 1, 2.5, 2.0) == 2                    # PD-ratio rule
    assert S("Current", 0, 1.99, 2.0) == 1
    assert S("Current", 0, 1.0, 2.0, fico_drop=60, fico_threshold=40) == 2
    assert S("Current", 0, 1.0, 2.0, fico_drop=20, fico_threshold=40) == 1


def test_ecl_12_month_vs_lifetime_vs_stage3():
    pd_ = np.full(24, 0.01)
    r = 12.0 / 1200
    df = (1 + r) ** -np.arange(1, 25)
    e12 = engine.ecl_loan(pd_, 0.8, 1000.0, 12.0, 1)
    elt = engine.ecl_loan(pd_, 0.8, 1000.0, 12.0, 2)
    assert e12 == pytest.approx(np.sum(0.01 * 0.8 * 1000.0 * df[:12]))
    assert elt == pytest.approx(np.sum(0.01 * 0.8 * 1000.0 * df))
    assert engine.ecl_loan(pd_, 0.8, 1000.0, 12.0, 3) == pytest.approx(800.0)
    eads = np.linspace(1000, 100, 24)
    assert engine.ecl_loan(pd_, 0.8, eads, 12.0, 2) == pytest.approx(np.sum(0.01 * 0.8 * eads * df))
    assert engine.ecl_loan(pd_[:5], 0.8, 1000.0, 12.0, 1) == pytest.approx(np.sum(0.008 * 1000 * df[:5]))


def test_scenario_weighting_validates():
    e = {"base": 100.0, "up": 80.0, "adverse": 150.0, "severe": 300.0}
    w = {"base": 0.4, "up": 0.3, "adverse": 0.2, "severe": 0.1}
    assert engine.weighted(e, w) == pytest.approx(40 + 24 + 30 + 30)
    with pytest.raises(ValueError):
        engine.weighted(e, {**w, "base": 0.5})
    with pytest.raises(ValueError):
        engine.weighted({"base": 1.0}, w)
