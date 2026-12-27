"""Unit tests for ecl.macro (menu A5).

tests/acceptance/test_macro.py is the acceptance spec and only pins cr2_vcov's two
limiting cases and the verdict table. Everything else in the module -- the FRED loaders, the UR
alignment, the ladder's design blocks, the IRLS pieces CR2 is computed from -- has no acceptance
test, so it is covered here. All fixtures are synthetic; nothing in this file reads the real
panel, fits a real model or logs a run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from ecl import fit as _fit
from ecl import macro


# ---------------------------------------------------------------------------
# FRED loaders
# ---------------------------------------------------------------------------

def _write_fred(path: Path, series: str, rows, freq_months: int = 1, start=(2007, 1)):
    year, month = start
    lines = [f"observation_date,{series}"]
    for value in rows:
        lines.append(f"{year:04d}-{month:02d}-01,{value}")
        month += freq_months
        while month > 12:
            month -= 12
            year += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def fred(tmp_path):
    """A two-state FRED directory: monthly UR for AA/BB, quarterly HPI for AA/BB and US."""
    d = tmp_path / "fred"
    d.mkdir()
    _write_fred(d / "AAUR.csv", "AAUR", [5.0 + 0.1 * i for i in range(48)])
    _write_fred(d / "BBUR.csv", "BBUR", [8.0 - 0.05 * i for i in range(48)])
    _write_fred(d / "UNRATE.csv", "UNRATE", [6.0 + 0.02 * i for i in range(48)])
    _write_fred(d / "AASTHPI.csv", "AASTHPI", [100.0 * (1.01 ** i) for i in range(16)],
                freq_months=3)
    _write_fred(d / "BBSTHPI.csv", "BBSTHPI", [200.0 * (0.99 ** i) for i in range(16)],
                freq_months=3)
    _write_fred(d / "USSTHPI.csv", "USSTHPI", [150.0] * 16, freq_months=3)
    return d


def test_month_index_matches_ecl_data_convention(fred):
    from ecl import data as ecl_data

    ur = macro.load_state_ur(fred)
    first = ur.loc[ur["state"] == "AA", "cal_m"].min()
    assert first == ecl_data.month_index("Jan-2007")


def test_fred_states_excludes_unrate_and_finds_both_states(fred):
    assert macro.fred_states(fred) == ["AA", "BB"]


def test_load_state_ur_shape_and_values(fred):
    ur = macro.load_state_ur(fred)
    assert set(ur.columns) == {"state", "cal_m", "ur"}
    assert len(ur) == 96
    aa = ur[ur["state"] == "AA"].sort_values("cal_m")
    assert aa["ur"].iloc[0] == pytest.approx(5.0)
    assert aa["ur"].iloc[-1] == pytest.approx(5.0 + 0.1 * 47)


def test_fred_missing_marker_becomes_nan(tmp_path):
    p = tmp_path / "ZZUR.csv"
    p.write_text("observation_date,ZZUR\n2007-01-01,5.0\n2007-02-01,.\n", encoding="utf-8")
    out = macro._read_fred_csv(p)
    assert out["value"].isna().tolist() == [False, True]


def test_hpi_growth_is_four_quarter_percent_change_expanded_to_months(fred):
    g = macro.state_hpi_growth(fred)
    aa = g[g["state"] == "AA"].sort_values("cal_m")
    # 1 % per quarter compounding -> 1.01**4 - 1 = 4.06 % year on year, constant
    assert aa["hpi_growth"].round(4).nunique() == 1
    assert aa["hpi_growth"].iloc[0] == pytest.approx((1.01 ** 4 - 1) * 100, rel=1e-9)
    # every quarter becomes exactly three consecutive months
    months = aa["cal_m"].to_numpy()
    assert np.all(np.diff(months) == 1)
    assert len(months) % 3 == 0
    # the first four quarters have no 4-quarter base and are dropped
    assert months.min() == macro._read_fred_csv(fred / "AASTHPI.csv")["cal_m"].iloc[4]
    assert "US" not in set(g["state"])


# ---------------------------------------------------------------------------
# CR2
# ---------------------------------------------------------------------------

def _wls(X, y, w):
    W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    return beta, y - X @ beta


def test_cr2_matches_a_direct_small_cluster_computation():
    """Brute-force CR2 on a problem small enough to form (I - H_gg)^(-1/2) explicitly."""
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(5), 6)
    n = len(g)
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    w = rng.uniform(0.4, 2.5, size=n)
    y = X @ [0.5, 1.0, -0.3] + rng.normal(size=n)
    beta, e = _wls(X, y, w)

    sw = np.sqrt(w)
    Xt = X * sw[:, None]
    et = sw * e
    B = np.linalg.inv(Xt.T @ Xt)
    H = Xt @ B @ Xt.T
    meat = np.zeros((X.shape[1], X.shape[1]))
    for cluster in np.unique(g):
        idx = np.flatnonzero(g == cluster)
        block = np.eye(len(idx)) - H[np.ix_(idx, idx)]
        vals, vecs = np.linalg.eigh(block)
        A = vecs @ np.diag(vals ** -0.5) @ vecs.T
        u = Xt[idx].T @ (A @ et[idx])
        meat += np.outer(u, u)
    expected = B @ meat @ B

    assert np.allclose(macro.cr2_vcov(X, e, w, g), expected, rtol=1e-8, atol=1e-12)


def test_cr2_is_invariant_to_a_rescaling_of_the_weights():
    rng = np.random.default_rng(11)
    g = np.repeat(np.arange(8), 5)
    n = len(g)
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    w = rng.uniform(0.5, 3.0, size=n)
    y = X @ [1.0, 2.0] + rng.normal(size=n)
    _, e = _wls(X, y, w)
    a = macro.cr2_vcov(X, e, w, g)
    b = macro.cr2_vcov(X, e, 137.0 * w, g)
    assert np.allclose(a, b, rtol=1e-9)


def test_cr2_accepts_a_sparse_design_and_agrees_with_the_dense_one():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(6), 7)
    n = len(g)
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    w = rng.uniform(0.5, 2.0, size=n)
    y = X @ [0.2, -1.1] + rng.normal(size=n)
    _, e = _wls(X, y, w)
    dense = macro.cr2_vcov(X, e, w, g)
    sparse = macro.cr2_vcov(sp.csr_matrix(X), e, w, g)
    assert np.allclose(dense, sparse, rtol=1e-9, atol=1e-14)


def test_cr2_survives_a_cluster_fixed_effect_that_makes_i_minus_h_singular():
    """With the cluster's own dummy in the design, I - H_gg is exactly singular. The
    Moore-Penrose branch has to keep the covariance finite and PSD, and the dropped direction has
    to be one the within-cluster residuals were orthogonal to anyway."""
    rng = np.random.default_rng(5)
    G, m = 7, 9
    g = np.repeat(np.arange(G), m)
    n = G * m
    x = rng.normal(size=n)
    dummies = np.zeros((n, G - 1))
    for j in range(1, G):
        dummies[g == j, j - 1] = 1.0
    X = np.column_stack([np.ones(n), x, dummies])
    w = rng.uniform(0.5, 2.0, size=n)
    y = X[:, :2] @ [1.0, 0.7] + rng.normal(size=n)
    _, e = _wls(X, y, w)

    # the first-order condition that makes I - H_gg singular also kills the residual there
    for cluster in range(G):
        idx = g == cluster
        assert abs(np.sum(w[idx] * e[idx])) < 1e-9

    v = macro.cr2_vcov(X, e, w, g)
    assert np.all(np.isfinite(v))
    assert np.allclose(v, v.T)
    assert np.all(np.linalg.eigvalsh(v) >= -1e-10)
    assert v[1, 1] > 0


def test_cr2_rejects_mismatched_lengths():
    X = np.ones((4, 2))
    with pytest.raises(ValueError):
        macro.cr2_vcov(X, np.zeros(3), np.ones(4), np.arange(4))


def test_cr2_raises_a_named_error_on_a_singular_design():
    X = np.column_stack([np.ones(6), np.ones(6)])      # duplicated column
    with pytest.raises(RuntimeError, match="singular"):
        macro.cr2_vcov(X, np.zeros(6), np.ones(6), np.arange(6))


def test_t_interval_and_pvalue_use_the_registered_fifty_degrees_of_freedom():
    lo, hi = macro.t_interval(1.0, 0.5)
    assert (hi - lo) / 2 / 0.5 == pytest.approx(2.00856, abs=1e-4)
    assert macro.t_pvalue(0.0, 0.5) == pytest.approx(1.0)
    assert macro.t_pvalue(10.0, 0.5) < 1e-10
    assert macro.t_pvalue(1.0, 0.0) == 1.0


# ---------------------------------------------------------------------------
# the verdict
# ---------------------------------------------------------------------------

def test_verdict_handles_a_reversed_ci_and_a_zero_beta():
    assert macro.g2_verdict(0.5, 0.1, 0.3, 0.35, 0.25, 0.4) == "estimated"
    assert macro.g2_verdict(0.1, 0.5, 0.0, 0.0, None, 0.4) == "not identified"
    assert macro.g2_verdict(0.1, 0.5, 0.3, float("nan"), None, 0.4) == "not identified"
    assert macro.g2_verdict(0.1, 0.5, 0.3, 0.35, None, float("nan")) == "not identified"


def test_verdict_boundary_is_inclusive_at_exactly_fifty_percent():
    assert macro.g2_verdict(0.1, 0.5, 0.2, 0.3, None, 0.4) == "estimated"          # off by 50 %
    assert macro.g2_verdict(0.1, 0.5, 0.2, 0.3001, None, 0.4) == "not identified"
    assert macro.g2_verdict(0.1, 0.5, 0.2, 0.3, None, 0.05) == "not identified"    # p == alpha


def test_verdict_zero_in_the_ci_interior_or_on_an_endpoint_is_not_identified():
    assert macro.g2_verdict(0.0, 0.5, 0.3, 0.35, None, 0.4) == "not identified"
    assert macro.g2_verdict(-0.5, 0.0, -0.3, -0.35, None, 0.4) == "not identified"


# ---------------------------------------------------------------------------
# designs
# ---------------------------------------------------------------------------

def _panel(n_states=3, n_issue_months=24, ages=(6, 7, 8, 9), seed=0):
    """A synthetic macro panel with exactly the columns macro_panel produces.

    Built the way the real one is -- issue month x age, so cal_m = issue_m + age and vintage =
    issue_m // 12 carry the real age/period/cohort structure -- and with state unemployment that
    genuinely deviates from the national path (a per-state random walk on top of a common cycle).
    That last part matters: a UR series that is an exact function of (state, calendar month)
    would be perfectly absorbed by M3's state and quarter fixed effects, and the design would be
    singular for reasons that have nothing to do with the code under test.
    """
    rng = np.random.default_rng(seed)
    states = [f"S{i}" for i in range(n_states)]
    base = 2010 * 12
    span = range(base - 24, base + n_issue_months + max(ages) + 24)
    national = {m: 6.0 + 2.0 * np.sin((m - base) / 9.0) for m in span}
    ur = {}
    for i, st in enumerate(states):
        walk = np.cumsum(rng.normal(0.0, 0.25, size=len(span)))
        for j, m in enumerate(span):
            ur[(st, m)] = national[m] + 0.4 * i + walk[j]
    hpi = {key: rng.normal(2.0, 3.0) for key in ur}

    rows = []
    for st in states:
        for offset in range(n_issue_months):
            issue_m = base + offset
            for age in ages:
                cal_m = issue_m + age
                rows.append({
                    "grade": "C", "term": 36, "vintage": issue_m // 12, "state": st,
                    "age": age, "cal_m": cal_m, "at_risk": 500 + int(rng.integers(0, 50)),
                    "n_default": 0, "n_prepay": 0,
                    "ur_state": ur[(st, cal_m - 6)],
                    "ur_state_lead12": ur[(st, cal_m + 6)],
                    "ur_national": national[cal_m - 6],
                    "hpi_growth": hpi[(st, cal_m - 6)],
                })
    df = pd.DataFrame(rows)
    df["age_cat"] = _fit.age_category(df["age"])
    df["quarter"] = df["cal_m"] // 3
    df["ur_month"] = df["cal_m"] - 6
    df["t_years"] = (df["cal_m"] - df["cal_m"].mean()) / 12.0
    return df.sort_values("state", kind="stable").reset_index(drop=True)


def test_dummy_block_drops_the_lowest_sorted_level_as_the_reference():
    block, names = macro._dummy_block(["b", "a", "c", "a"], "g")
    assert names == ["g=b", "g=c"]
    assert block.toarray().tolist() == [[1, 0], [0, 0], [0, 1], [0, 0]]


def test_state_trend_block_drops_one_state_and_carries_centred_time():
    states = np.array(["A", "A", "B", "B"])
    t = np.array([-1.0, 1.0, -1.0, 1.0])
    block, names = macro._state_trend_block(states, t)
    assert names == ["trend=B"]
    assert block.toarray().ravel().tolist() == [0.0, 0.0, -1.0, 1.0]


def test_build_design_column_layout_per_rung():
    panel = _panel()
    for rung in macro.LADDER:
        X, names = macro.build_design(panel, rung)
        assert X.shape[0] == len(panel)
        assert X.shape[1] == len(names)
        assert names[0] == "intercept"
        assert names[1] == rung.ur
        assert np.allclose(X[:, 0].toarray().ravel(), 1.0)
        assert ("hpi_growth" in names) is rung.hpi
        assert any(nm.startswith("state=") for nm in names) is rung.state_fe
        assert any(nm.startswith("quarter=") for nm in names) is rung.quarter_fe
        assert any(nm.startswith("trend=") for nm in names) is rung.state_trends
        # every base control with more than one level in the panel contributes dummies; a
        # single-level control (this fixture holds grade and term fixed) contributes none,
        # because the reference level is dropped
        for term in macro.BASE_TERMS:
            expected = max(panel[term].nunique() - 1, 0)
            assert sum(nm.startswith(f"{term}=") for nm in names) == expected


def test_every_rung_is_full_rank_on_a_realistically_shaped_panel():
    """The age/vintage/quarter block is the one place the ladder could be rank deficient by
    construction: cal_m = issue_m + age makes vintage a coarsening of (quarter - age), the classic
    age-period-cohort identity. The three are at different granularities here (monthly age,
    quarterly period, yearly cohort), which breaks the exact identity -- this test pins that, and
    pins that adding state trends on top does not reintroduce it."""
    panel = _panel(n_states=4, n_issue_months=36, ages=tuple(range(6, 14)), seed=2)
    for rung in macro.LADDER:
        dense = macro.build_design(panel, rung)[0].toarray()
        assert np.linalg.matrix_rank(dense) == dense.shape[1], rung.name


# ---------------------------------------------------------------------------
# the panel builder
# ---------------------------------------------------------------------------

def test_macro_panel_aligns_ur_at_the_lag_and_the_placebo_twelve_months_ahead(tmp_path, fred):
    cells = pd.DataFrame({
        "grade": ["C", "C"], "term": [36, 36], "vintage": [2007, 2007], "state": ["AA", "AA"],
        "age": [3, 12], "cal_m": [macro._read_fred_csv(fred / "AAUR.csv")["cal_m"].iloc[0] + 24] * 2,
        "at_risk": [100, 100], "n_default": [1, 2], "n_prepay": [0, 0],
    })
    path = tmp_path / "cells.parquet"
    cells.to_parquet(path)

    panel = macro.macro_panel(6, cells_path=path, fred_dir=fred)
    # age 3 < k = 6 is outside the default risk set and is dropped
    assert len(panel) == 1
    row = panel.iloc[0]
    jan2007 = macro._read_fred_csv(fred / "AAUR.csv")["cal_m"].iloc[0]
    assert row["ur_month"] == jan2007 + 24 - 6
    assert row["ur_state"] == pytest.approx(5.0 + 0.1 * 18)
    assert row["ur_state_lead12"] == pytest.approx(5.0 + 0.1 * 30)
    assert row["ur_national"] == pytest.approx(6.0 + 0.02 * 18)
    assert row["quarter"] == (jan2007 + 24) // 3
    assert row["age_cat"] == "12"


def test_macro_panel_default_lag_is_k_and_can_be_overridden(tmp_path, fred):
    jan2007 = macro._read_fred_csv(fred / "AAUR.csv")["cal_m"].iloc[0]
    cells = pd.DataFrame({
        "grade": ["C"], "term": [36], "vintage": [2007], "state": ["AA"], "age": [12],
        "cal_m": [jan2007 + 24], "at_risk": [100], "n_default": [1], "n_prepay": [0],
    })
    path = tmp_path / "cells.parquet"
    cells.to_parquet(path)
    assert macro.macro_panel(6, cells_path=path, fred_dir=fred).attrs["ur_lag"] == 6
    assert macro.macro_panel(5, cells_path=path, fred_dir=fred).attrs["ur_lag"] == 5
    assert macro.macro_panel(6, ur_lag=0, cells_path=path,
                             fred_dir=fred)["ur_state"].iloc[0] == pytest.approx(5.0 + 0.1 * 24)


def test_macro_panel_sorts_clusters_contiguously(tmp_path, fred):
    jan2007 = macro._read_fred_csv(fred / "AAUR.csv")["cal_m"].iloc[0]
    cells = pd.DataFrame({
        "grade": "C", "term": 36, "vintage": 2007,
        "state": ["BB", "AA", "BB", "AA"], "age": 12,
        "cal_m": [jan2007 + 24, jan2007 + 24, jan2007 + 25, jan2007 + 25],
        "at_risk": 100, "n_default": 1, "n_prepay": 0,
    })
    path = tmp_path / "cells.parquet"
    cells.to_parquet(path)
    panel = macro.macro_panel(6, cells_path=path, fred_dir=fred)
    states = panel["state"].tolist()
    assert states == sorted(states)


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

def _simulated_panel(beta_ur: float, seed: int = 0, n_states: int = 12,
                     n_issue_months: int = 36):
    """A panel whose default counts really were generated by a logit in state UR."""
    rng = np.random.default_rng(seed)
    panel = _panel(n_states=n_states, n_issue_months=n_issue_months, seed=seed)
    eta = -5.0 + beta_ur * panel["ur_state"].to_numpy()
    p = 1.0 / (1.0 + np.exp(-eta))
    at_risk = np.full(len(panel), 4000)
    panel["at_risk"] = at_risk
    panel["n_default"] = rng.binomial(at_risk, p)
    return panel


def test_fit_rung_recovers_a_simulated_coefficient_and_converges():
    panel = _simulated_panel(0.25, seed=1)
    res = macro.fit_rung(panel, macro.LADDER_BY_NAME["M2"], k=6)
    assert res.beta == pytest.approx(0.25, abs=0.05)
    assert res.se > 0
    assert res.ci_lo < res.beta < res.ci_hi
    # CR2 assumes the working normal equations hold at the reported beta; the leftover score has
    # to imply a correction far smaller than one standard error
    assert res.extras["remaining_newton_step_in_se"] < 0.01
    assert res.n_clusters == 12
    assert res.n_defaults == int(panel["n_default"].sum())


def test_every_rung_fits_and_converges_tightly_enough_for_its_standard_error():
    panel = _simulated_panel(0.25, seed=6)
    for rung in macro.LADDER:
        res = macro.fit_rung(panel, rung, k=6)
        assert np.isfinite(res.beta) and res.se > 0
        assert res.extras["remaining_newton_step_in_se"] < 1e-3, rung.name


def test_a_loose_gradient_tolerance_visibly_moves_the_convergence_diagnostic():
    """Guards the GRADIENT_TOL decision: glum's own default is loose enough to matter here."""
    panel = _simulated_panel(0.25, seed=1)
    tight = macro.fit_rung(panel, macro.LADDER_BY_NAME["M2"], k=6)
    loose = macro.fit_rung(panel, macro.LADDER_BY_NAME["M2"], k=6, gradient_tol=1e-4)
    assert loose.extras["remaining_newton_step_in_se"] > \
        100 * tight.extras["remaining_newton_step_in_se"]


def test_fit_rung_reports_the_hpi_coefficient_only_on_the_hpi_rung():
    panel = _simulated_panel(0.2, seed=2)
    assert macro.fit_rung(panel, macro.LADDER_BY_NAME["M3+HPI"], k=6).beta_hpi is not None
    assert macro.fit_rung(panel, macro.LADDER_BY_NAME["M3"], k=6).beta_hpi is None


def test_fit_rung_drops_rows_whose_regressor_is_missing():
    panel = _simulated_panel(0.2, seed=3)
    panel.loc[panel.index[:50], "hpi_growth"] = np.nan
    res = macro.fit_rung(panel, macro.LADDER_BY_NAME["M3+HPI"], k=6)
    assert res.n_cells == len(panel) - 50


def test_fit_rung_raises_when_a_regressor_is_entirely_missing():
    panel = _simulated_panel(0.2, seed=4)
    panel["hpi_growth"] = np.nan
    with pytest.raises(ValueError, match="no cells left"):
        macro.fit_rung(panel, macro.LADDER_BY_NAME["M3+HPI"], k=6)


def test_placebo_rung_reads_the_lead_series_not_the_contemporaneous_one():
    panel = _simulated_panel(0.3, seed=5)
    # make the lead series pure noise, uncorrelated with the generating UR
    rng = np.random.default_rng(99)
    panel["ur_state_lead12"] = rng.normal(6.0, 1.0, size=len(panel))
    res = macro.fit_rung(panel, macro.LADDER_BY_NAME["placebo"], k=6)
    assert res.ur_column == "ur_state_lead12"
    assert abs(res.beta) < 0.3


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def test_precision_note_states_the_registered_shock_count_and_the_lag_reasoning():
    note = macro.precision_note(k=6, ur_lag=6)
    assert "100-150" in note
    assert "not identified" in note
    assert "t(50)" in note
    assert "stopped paying" in note


def test_precision_note_reports_the_realised_panel_dimensions():
    panel = _panel(n_states=4, n_issue_months=12)
    note = macro.precision_note(panel=panel, k=6, ur_lag=6)
    assert "4 state clusters" in note
    assert f"{len(panel):,} loan-month cells" in note


def test_write_precision_note_writes_the_note_and_nothing_else(tmp_path):
    path = tmp_path / "g2.md"
    macro.write_precision_note(path, k=6, ur_lag=6)
    text = path.read_text(encoding="utf-8")
    assert "100-150" in text
    assert "| model |" not in text          # no ladder table yet
    assert "has not been fitted into this file yet" in text


def test_ladder_table_clears_the_publish_gate():
    from ecl import publish

    results = [
        macro.RungResult(
            name=rung.name, arm=rung.arm, spec=rung.spec, ur_column=rung.ur,
            beta=0.1, se=0.02, t_stat=5.0, p_value=0.001, ci_lo=0.06, ci_hi=0.14,
            n_cells=1000, n_defaults=500, n_at_risk=10 ** 6, n_loans_at_k=50_000,
            n_clusters=50, n_coef=200, fit_seconds=1.0, cr2_seconds=0.1,
        )
        for rung in macro.LADDER
    ]
    table = macro._ladder_table(results, "estimated")
    assert publish.check_table(table)
    assert "id" not in table.columns
    assert list(table["model"]) == [r.name for r in macro.LADDER]


def test_bootstrap_cost_note_scales_with_the_measured_fit_time():
    cheap = macro.bootstrap_cost_note(1.0)
    dear = macro.bootstrap_cost_note(100.0)
    assert "compute-hours" in cheap and "compute-hours" in dear
    assert float(dear.split("about ")[1].split(" compute-hours")[0]) > \
        float(cheap.split("about ")[1].split(" compute-hours")[0])


def test_write_report_has_every_rung_the_verdict_and_the_confounds(tmp_path):
    results = [
        macro.RungResult(
            name=rung.name, arm=rung.arm, spec=rung.spec, ur_column=rung.ur,
            beta=0.1, se=0.02, t_stat=5.0, p_value=0.001, ci_lo=0.06, ci_hi=0.14,
            n_cells=1000, n_defaults=500, n_at_risk=10 ** 6, n_loans_at_k=50_000,
            n_clusters=50, n_coef=200, fit_seconds=1.0, cr2_seconds=0.1,
            beta_hpi=(-0.01 if rung.hpi else None),
            extras={"remaining_newton_step_in_se": 1e-9},
        )
        for rung in macro.LADDER
    ]
    path = tmp_path / "g2.md"
    macro._write_report(path, 6, 6, 0.0, results, "estimated", "panel note here", None)
    text = path.read_text(encoding="utf-8")
    for rung in macro.LADDER:
        assert f"| {rung.name} |" in text
    assert "illustrative, not bookable" in text
    assert "house-price recovery" in text.lower()
    assert "ND enters" in text and "marketing mix" in text.lower()
    assert "**estimated**" in text
    assert "SAMPLE PROBE" not in text


def test_write_report_marks_a_sample_probe(tmp_path):
    results = [
        macro.RungResult(
            name=rung.name, arm=rung.arm, spec=rung.spec, ur_column=rung.ur,
            beta=0.1, se=0.02, t_stat=5.0, p_value=0.5, ci_lo=-0.06, ci_hi=0.14,
            n_cells=10, n_defaults=5, n_at_risk=100, n_loans_at_k=10, n_clusters=3,
            n_coef=20, fit_seconds=0.1, cr2_seconds=0.01,
        )
        for rung in macro.LADDER
    ]
    path = tmp_path / "probe.md"
    macro._write_report(path, 6, 6, 0.0, results, "not identified", "note", 0.05)
    assert "SAMPLE PROBE" in path.read_text(encoding="utf-8")


def test_ladder_covers_exactly_the_registered_six_rungs():
    assert [r.name for r in macro.LADDER] == ["M1", "M2", "M3", "M5", "M3+HPI", "placebo"]
    assert [r.arm for r in macro.LADDER] == [
        "G2 M1", "G2 M2", "G2 M3", "G2 M5", "G2 M3+HPI", "G2 placebo",
    ]
    assert macro.LADDER_BY_NAME["M1"].ur == "ur_national"
    assert all(r.ur == "ur_state" for r in macro.LADDER if r.name in {"M2", "M3", "M5", "M3+HPI"})
    assert macro.LADDER_BY_NAME["placebo"].ur == "ur_state_lead12"


def test_cli_parses_both_subcommands_without_running_them(monkeypatch):
    calls = {}
    monkeypatch.setattr(macro, "write_precision_note", lambda *a, **kw: calls.setdefault("note", True))
    monkeypatch.setattr(macro, "run_ladder", lambda **kw: calls.setdefault("ladder", kw))
    macro.main(["precision-note"])
    macro.main(["ladder", "--k", "6", "--ur-lag", "3", "--l2", "1e-8", "--sample-frac", "0.05"])
    assert calls["note"] is True
    assert calls["ladder"] == {"k_arg": "6", "ur_lag": 3, "l2": 1e-8,
                               "sample_frac": 0.05, "seed": 0}


def test_run_ladder_is_gated_on_the_preregistration(tmp_path):
    from ecl import gate

    with pytest.raises(gate.GateClosed):
        macro.run_ladder(repo=tmp_path)
