"""Unit tests for ecl.asof (A13: the calendar as-of backtest, plan §2.7 V2/menu A13).

tests/acceptance/ has no spec for ecl.asof, so this file is the only test coverage of the module. Everything here is synthetic
-- the real backtest runs on the registered k panel.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecl import asof, data as _data, gate, macro as _macro


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ---------------------------------------------------------------------------
# quarter labelling
# ---------------------------------------------------------------------------

def test_quarter_label_matches_calendar_quarters():
    assert asof._quarter_label(_data.month_index("Jan-2016") // 3) == "2016Q1"
    assert asof._quarter_label(_data.month_index("Apr-2016") // 3) == "2016Q2"
    assert asof._quarter_label(_data.month_index("Dec-2015") // 3) == "2015Q4"
    assert asof._quarter_label(_data.month_index("Oct-2018") // 3) == "2018Q4"


# ---------------------------------------------------------------------------
# backtest_table / portfolio_abs_err_pp
# ---------------------------------------------------------------------------

def test_backtest_table_computes_rates_and_abs_err_by_quarter():
    q1 = _data.month_index("Jan-2016")
    q2 = _data.month_index("Apr-2016")
    cells = pd.DataFrame({
        "cal_m": [q1, q1 + 1, q2],
        "at_risk": [1000.0, 1000.0, 2000.0],
        "n_default": [100.0, 50.0, 100.0],
    })
    pred_hazard = np.array([0.08, 0.08, 0.10])
    table = asof.backtest_table(cells, pred_hazard)

    assert list(table["quarter_label"]) == ["2016Q1", "2016Q2"]
    row1 = table.iloc[0]
    assert row1["at_risk"] == 2000.0
    assert row1["n_default"] == 150.0
    assert row1["observed_rate"] == pytest.approx(0.075)
    assert row1["predicted_rate"] == pytest.approx(0.08)
    assert row1["abs_err_pp"] == pytest.approx(0.5)
    row2 = table.iloc[1]
    assert row2["observed_rate"] == pytest.approx(0.05)
    assert row2["predicted_rate"] == pytest.approx(0.10)
    assert row2["abs_err_pp"] == pytest.approx(5.0)


def test_backtest_table_rejects_mismatched_lengths():
    cells = pd.DataFrame({"cal_m": [1], "at_risk": [1.0], "n_default": [0.0]})
    with pytest.raises(ValueError):
        asof.backtest_table(cells, np.array([0.1, 0.2]))


def test_portfolio_abs_err_pp_weights_by_at_risk():
    table = pd.DataFrame({"at_risk": [100.0, 900.0], "abs_err_pp": [10.0, 0.0]})
    assert asof.portfolio_abs_err_pp(table) == pytest.approx(1.0)


def test_portfolio_abs_err_pp_is_nan_with_zero_exposure():
    table = pd.DataFrame({"at_risk": [0.0], "abs_err_pp": [5.0]})
    assert np.isnan(asof.portfolio_abs_err_pp(table))


# ---------------------------------------------------------------------------
# _term_contribution / predict_macro_hazard
# ---------------------------------------------------------------------------

def test_term_contribution_looks_up_known_values_and_falls_back_to_default():
    coef = {"grade=B": 0.5, "grade=C": 1.2}
    values = pd.Series(["A", "B", "C"])
    out = asof._term_contribution(values, "grade", coef)
    assert out.tolist() == pytest.approx([0.0, 0.5, 1.2])

    out_custom_default = asof._term_contribution(values, "grade", coef, default=-9.0)
    assert out_custom_default.tolist() == pytest.approx([-9.0, 0.5, 1.2])


def test_predict_macro_hazard_matches_hand_computed_logit_for_m2():
    rung = _macro.LADDER_BY_NAME["M2"]
    coef = {"intercept": -3.0, "ur_state": 0.2, "state=BB": 0.4}
    panel = pd.DataFrame({
        "ur_state": [5.0, 6.0], "age_cat": ["06", "06"], "grade": ["C", "C"],
        "term": [36, 36], "vintage": [2010, 2010], "state": ["AA", "BB"],
        "quarter": [9999, 9999],   # must be ignored: M2 has no quarter_fe
    })
    hazard = asof.predict_macro_hazard(panel, rung, coef)
    expected_logit = np.array([-3.0 + 0.2 * 5.0, -3.0 + 0.2 * 6.0 + 0.4])
    assert hazard == pytest.approx(_logistic(expected_logit))


def test_predict_macro_hazard_m3_uses_the_frozen_quarter_for_an_unseen_quarter():
    rung = _macro.LADDER_BY_NAME["M3"]
    coef = {"intercept": -3.0, "ur_state": 0.2, "quarter=100": 0.9}
    panel = pd.DataFrame({
        "ur_state": [5.0, 5.0], "age_cat": ["06", "06"], "grade": ["C", "C"],
        "term": [36, 36], "vintage": [2010, 2010], "state": ["AA", "AA"],
        "quarter": [100, 999],   # 100 was trained; 999 was not (the prediction window)
    })
    hazard = asof.predict_macro_hazard(panel, rung, coef, quarter_freeze=0.3)
    base = -3.0 + 0.2 * 5.0
    assert hazard == pytest.approx(_logistic(np.array([base + 0.9, base + 0.3])))


# ---------------------------------------------------------------------------
# fit_macro_rung_asof
# ---------------------------------------------------------------------------

def test_fit_macro_rung_asof_recovers_a_simulated_ur_coefficient_on_m2():
    rng = np.random.default_rng(3)
    states = ["AA", "BB", "CC", "DD"]
    beta_ur = 0.25
    rows = []
    for i, st in enumerate(states):
        for q in range(10):
            ur = 5.0 + i + 0.1 * q
            eta = -4.0 + beta_ur * ur
            at_risk = 2000
            n_default = rng.binomial(at_risk, _logistic(eta))
            rows.append({
                "grade": "C", "term": 36, "vintage": 2010, "state": st,
                "age_cat": "06", "quarter": 1000 + q, "ur_state": ur,
                "at_risk": float(at_risk), "n_default": float(n_default), "n_prepay": 0.0,
            })
    panel = pd.DataFrame(rows)
    fitted = asof.fit_macro_rung_asof(panel, _macro.LADDER_BY_NAME["M2"])
    assert fitted.coef_by_name["ur_state"] == pytest.approx(beta_ur, abs=0.05)
    assert fitted.quarter_freeze is None
    assert fitted.freeze_quarters == []


def test_fit_macro_rung_asof_freezes_m3_at_the_mean_of_the_last_four_trained_quarters():
    rng = np.random.default_rng(4)
    states = ["AA", "BB", "CC"]
    n_q = 8
    rows = []
    for st_i, st in enumerate(states):
        # a per-state random walk, not a deterministic function of (state, quarter) alone: UR
        # that is an exact function of (state, quarter) would be perfectly absorbed by the state
        # and quarter fixed effects below, making the design singular for reasons that have
        # nothing to do with the code under test (ecl.macro's own synthetic panel fixture notes
        # the same trap).
        walk = np.cumsum(rng.normal(0.0, 0.3, size=n_q))
        for q in range(n_q):
            ur = 5.0 + st_i + walk[q]
            eta = -4.0 + 0.1 * ur + 0.05 * q      # a genuine calendar drift across quarters
            at_risk = 3000
            n_default = rng.binomial(at_risk, _logistic(eta))
            rows.append({
                "grade": "C", "term": 36, "vintage": 2010, "state": st,
                "age_cat": "06", "quarter": 2000 + q, "ur_state": ur,
                "at_risk": float(at_risk), "n_default": float(n_default), "n_prepay": 0.0,
            })
    panel = pd.DataFrame(rows)
    fitted = asof.fit_macro_rung_asof(panel, _macro.LADDER_BY_NAME["M3"])
    assert fitted.freeze_quarters == [2004, 2005, 2006, 2007]
    last4 = [fitted.coef_by_name.get(f"quarter={q}", 0.0) for q in fitted.freeze_quarters]
    assert fitted.quarter_freeze == pytest.approx(float(np.mean(last4)))
    early = fitted.coef_by_name.get("quarter=2001", 0.0)
    late = fitted.coef_by_name.get("quarter=2007", 0.0)
    assert late > early


def test_fit_macro_rung_asof_raises_when_the_regressor_is_entirely_missing():
    panel = pd.DataFrame({
        "grade": ["C"], "term": [36], "vintage": [2010], "state": ["AA"],
        "age_cat": ["06"], "quarter": [1], "ur_state": [np.nan],
        "at_risk": [100.0], "n_default": [5.0], "n_prepay": [0.0],
    })
    with pytest.raises(ValueError, match="no cells left"):
        asof.fit_macro_rung_asof(panel, _macro.LADDER_BY_NAME["M2"])


# ---------------------------------------------------------------------------
# fit_m0_asof: the as-of censor itself
# ---------------------------------------------------------------------------

def test_fit_m0_asof_ignores_cells_after_the_censor_date():
    pre = asof.CENSOR_CAL_M - 2
    post = asof.CENSOR_CAL_M + 10
    cells = pd.DataFrame({
        "grade": ["C", "C", "C", "C"], "term": [36, 36, 36, 36],
        "vintage": [2010, 2010, 2010, 2010], "fico_band": ["700-729"] * 4,
        "age": [6, 7, 6, 7], "cal_m": [pre, pre, post, post],
        "at_risk": [1000.0, 1000.0, 1000.0, 1000.0],
        # ~10% pre-censor (9%/11% by age, so glum's starting-value heuristic sees real
        # variation in y -- a uniform rate across both ages raises "No variation in `y`.
        # Coefficients can't be estimated."), ~90% post-censor (88%/92%).
        "n_default": [90.0, 110.0, 880.0, 920.0],
        "n_prepay": [30.0, 40.0, 30.0, 40.0],
    })
    model = asof.fit_m0_asof(cells, k=6)
    predict = pd.DataFrame({
        "age": [6, 7], "grade": ["C", "C"], "term": [36, 36],
        "vintage": [2010, 2010], "fico_band": ["700-729", "700-729"],
    })
    h_default, _ = model.predict_hazards(predict)
    # close to the ~10% pre-censor rates, nowhere near the ~90% the post-censor rows would imply
    # if they had leaked into the fit
    assert h_default == pytest.approx([0.09, 0.11], abs=1e-3)


def test_fit_m0_asof_raises_when_the_censor_leaves_nothing():
    cells = pd.DataFrame({
        "grade": ["C"], "term": [36], "vintage": [2010], "fico_band": ["700-729"],
        "age": [6], "cal_m": [asof.CENSOR_CAL_M + 1],
        "at_risk": [100.0], "n_default": [5.0], "n_prepay": [0.0],
    })
    with pytest.raises(ValueError):
        asof.fit_m0_asof(cells, k=6)


# ---------------------------------------------------------------------------
# the gated end-to-end run, in a throwaway git repo (mirrors test_g1_unit.py's pattern)
# ---------------------------------------------------------------------------

def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _write_fred_series(path: Path, series: str, rows, freq_months: int = 1, start=(2014, 1)):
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
def asof_repo(tmp_path, monkeypatch):
    """A tmp git repo with results/k.json, cells_m0_k6.parquet, cells_macro_k6.parquet and a
    small FRED directory spanning the training and prediction windows. Pre-registration is NOT
    committed (callers that need it call _commit_preregistration)."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")

    (tmp_path / "results").mkdir()
    (tmp_path / "results/k.json").write_text('{"k": 6, "other": 5}', encoding="utf-8")
    (tmp_path / "data/processed").mkdir(parents=True)

    censor = asof.CENSOR_CAL_M
    predict_start = asof.PREDICT_START
    predict_end = asof.PREDICT_END

    # --- M0 cells: one (grade/term/vintage/fico_band), two ages, varying only cal_m. Each age's
    # own training vs. prediction-window default rate differs by a hand-chosen 4pp (age 6: 7% ->
    # 11%; age 7: 9% -> 13%), so the portfolio average moves 8% -> 12% (a known 4pp gap) while
    # still giving glum two distinct cell proportions to fit (a uniform rate across both ages
    # leaves `y` identical for both design rows, which glum's own starting-value heuristic
    # refuses to fit at all: "No variation in `y`. Coefficients can't be estimated.").
    # n_prepay also varies by age (not a uniform rate), for the same reason: a uniform rate
    # leaves glum's starting-value heuristic with identical `y` for every design row.
    m0_rows = []
    for age, train_default, predict_default, prepay in ((6, 70.0, 110.0, 30.0),
                                                         (7, 90.0, 130.0, 40.0)):
        for cal_m in (censor - 9, censor - 6, censor - 3, censor):
            m0_rows.append(("C", 36, 2010, "700-729", age, cal_m, 1000.0, train_default, prepay))
        for cal_m in (predict_start, predict_start + 12, predict_start + 24, predict_end):
            m0_rows.append(("C", 36, 2010, "700-729", age, cal_m, 1000.0, predict_default, prepay))
    cells_m0 = pd.DataFrame(m0_rows, columns=["grade", "term", "vintage", "fico_band", "age",
                                              "cal_m", "at_risk", "n_default", "n_prepay"])
    cells_m0.to_parquet(tmp_path / "data/processed/cells_m0_k6.parquet")

    # --- macro cells: two states, one age, varying cal_m and state ---
    rng = np.random.default_rng(11)
    macro_rows = []
    for state, bump in (("AA", 0.0), ("BB", 0.03)):
        for cal_m in (censor - 9, censor - 6, censor - 3, censor,
                      predict_start, predict_start + 12, predict_start + 24, predict_end):
            at_risk = 2000.0
            n_default = float(rng.binomial(int(at_risk), 0.08 + bump))
            macro_rows.append(("C", 36, 2010, state, 6, cal_m, at_risk, n_default, 60.0))
    cells_macro = pd.DataFrame(macro_rows, columns=["grade", "term", "vintage", "state", "age",
                                                    "cal_m", "at_risk", "n_default", "n_prepay"])
    cells_macro.to_parquet(tmp_path / "data/processed/cells_macro_k6.parquet")

    # --- FRED: monthly UR for AA/BB + UNRATE, quarterly STHPI for AA/BB, from Jan-2014 ---
    # Idiosyncratic monthly noise (not just a state-specific level on a shared linear trend) is
    # deliberate: a UR series that is an exact function of (state, calendar month) would be
    # perfectly absorbed by M3's state and calendar-quarter fixed effects, making its design
    # exactly singular for a reason that has nothing to do with ecl.asof itself (ecl.macro's own
    # synthetic panel fixture carries the same note).
    ur_rng = np.random.default_rng(23)
    fred_dir = tmp_path / "data/raw/fred"
    fred_dir.mkdir(parents=True)
    _write_fred_series(
        fred_dir / "AAUR.csv", "AAUR",
        [5.0 + 0.01 * i + v for i, v in enumerate(ur_rng.normal(0.0, 0.2, 72))], start=(2014, 1),
    )
    _write_fred_series(
        fred_dir / "BBUR.csv", "BBUR",
        [5.5 + 0.01 * i + v for i, v in enumerate(ur_rng.normal(0.0, 0.2, 72))], start=(2014, 1),
    )
    _write_fred_series(fred_dir / "UNRATE.csv", "UNRATE", [6.0 + 0.01 * i for i in range(72)],
                       start=(2014, 1))
    _write_fred_series(fred_dir / "AASTHPI.csv", "AASTHPI", [100.0 * 1.01 ** i for i in range(24)],
                       freq_months=3, start=(2014, 1))
    _write_fred_series(fred_dir / "BBSTHPI.csv", "BBSTHPI", [105.0 * 1.01 ** i for i in range(24)],
                       freq_months=3, start=(2014, 1))

    monkeypatch.chdir(tmp_path)
    return tmp_path, fred_dir


def _commit_preregistration(repo):
    (repo / "plans").mkdir(exist_ok=True)
    (repo / "plans/preregistration.md").write_text("bars", encoding="utf-8")
    _git(repo, "add", "plans/preregistration.md")
    _git(repo, "commit", "-q", "-m", "pre-registration")


def test_run_asof_is_gated_on_the_preregistration(asof_repo):
    repo, fred_dir = asof_repo
    with pytest.raises(gate.GateClosed):
        asof.run_asof(repo=repo, fred_dir=fred_dir)
    assert not Path("results/asof.md").exists()


def test_run_asof_writes_the_report_and_logs_three_rows(asof_repo):
    repo, fred_dir = asof_repo
    _commit_preregistration(repo)
    result = asof.run_asof(repo=repo, fred_dir=fred_dir)

    assert Path("results/asof.md").exists()
    assert Path("results/asof.json").exists()
    logged = pd.read_csv("results/experiments.csv")
    assert set(logged["arm"]) == {"A13 M0", "A13 M2", "A13 M3"}
    assert set(logged["metric"]) == {"asof_abs_err_pp"}
    assert len(logged) == 3
    outcomes = dict(zip(logged["arm"], logged["outcome"]))
    assert outcomes["A13 M0"] == "baseline"
    assert outcomes["A13 M2"] == "kept"
    assert outcomes["A13 M3"] == "kept"

    for m in asof.MODELS:
        assert np.isfinite(result["abs_err_pp"][m])
        assert result["abs_err_pp"][m] >= 0.0

    # M0's training rate (8%, by construction) vs. the predict window's (12%, by construction)
    # is a known, hand-chosen 4pp gap -- the one number in this fixture with an exact answer.
    assert result["abs_err_pp"]["M0"] == pytest.approx(4.0, abs=0.1)

    m3 = result["results"]["M3"]
    assert m3.quarter_freeze is not None
    assert len(m3.freeze_quarters) > 0


def test_run_asof_resolves_k_from_results_k_json(asof_repo):
    repo, fred_dir = asof_repo
    _commit_preregistration(repo)
    result = asof.run_asof(k_arg="auto", repo=repo, fred_dir=fred_dir)
    assert result["k"] == 6


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_parses_run_without_running(monkeypatch):
    calls = {}
    monkeypatch.setattr(asof, "run_asof", lambda **kw: calls.setdefault("run", kw))
    asof.main(["run", "--k", "6", "--l2", "1e-8"])
    assert calls["run"] == {"k_arg": "6", "l2": 1e-8}


def test_cli_help_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        asof.main(["--help"])
    assert exc.value.code == 0
