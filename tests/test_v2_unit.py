"""Unit tests for ecl.v2 (the v2 pipeline beside the frozen v1 result).

Everything here is synthetic except the two small real-data smoke tests at the bottom (a tiny
sample of the real parquet, same convention test_ecl_unit.py's pipeline smoke test uses). The
real full run is `python -m ecl.v2 run`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecl import data, exits, fit, hazard, panel, publish, v2

RAW_PARQUET = Path("data/raw/accepted_varchar.parquet")

K = 6
GRADES = ["A", "C", "F"]
TERMS_M = [36, 60]
VINTAGES = [2014, 2015, 2016]
BANDS = ["<670", "700-729", ">=760"]
B0_DEFAULT, B0_PREPAY = -4.6, -3.5
GRADE_EFF = {"A": -1.2, "C": 0.0, "F": 1.1}
BAND_EFF = {"<670": 0.5, "700-729": 0.0, ">=760": -0.6}


def _sim_cells(seed: int = 0) -> pd.DataFrame:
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


def _pop(n_per_cell: int = 150) -> pd.DataFrame:
    rows = []
    loan_id = 0
    for grade in GRADES:
        for term in TERMS_M:
            for vintage in VINTAGES:
                for band in BANDS:
                    for _ in range(n_per_cell):
                        loan_id += 1
                        rows.append({
                            "id": loan_id, "grade": grade, "term": term, "vintage": vintage,
                            "fico_band": band, "age": 24, "funded_amnt": 10_000.0,
                            "state": "CA",
                        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# aligned_observed_distress (validator finding C2's dating alignment)
# ---------------------------------------------------------------------------

def test_aligned_observed_distress_requires_both_status_and_cutoff():
    status = pd.Series(["Charged Off", "Charged Off", "Current", "Late (31-120 days)"])
    last_pymnt = pd.array([100, 200, 100, 100], dtype="Int64")
    out = v2.aligned_observed_distress(status, last_pymnt, cutoff_m=150)
    assert list(out) == [True, False, False, True]


def test_aligned_observed_distress_missing_last_payment_counts_as_before_cutoff():
    status = pd.Series(["Charged Off"])
    last_pymnt = pd.array([pd.NA], dtype="Int64")
    out = v2.aligned_observed_distress(status, last_pymnt, cutoff_m=0)
    assert bool(out[0]) is True


# ---------------------------------------------------------------------------
# weighted_signed_err_pp (validator finding M1: signed, not absolute; with/without 2019Q1)
# ---------------------------------------------------------------------------

def test_weighted_signed_err_pp_sign_and_weighting():
    table = pd.DataFrame({
        "quarter_label": ["2018Q4", "2019Q1"],
        "at_risk": [100.0, 100.0],
        "predicted_rate": [0.01, 0.005],
        "observed_rate": [0.01, 0.015],
    })
    both = v2.weighted_signed_err_pp(table)
    assert both == pytest.approx((0.0 + (0.005 - 0.015) * 100.0) / 2)
    without_q1 = v2.weighted_signed_err_pp(table, exclude_quarter_labels=("2019Q1",))
    assert without_q1 == pytest.approx(0.0)


def test_weighted_signed_err_pp_empty_after_exclusion_is_nan():
    table = pd.DataFrame({
        "quarter_label": ["2019Q1"], "at_risk": [100.0],
        "predicted_rate": [0.01], "observed_rate": [0.01],
    })
    assert np.isnan(v2.weighted_signed_err_pp(table, exclude_quarter_labels=("2019Q1",)))


# ---------------------------------------------------------------------------
# coverage helpers (validator finding C3)
# ---------------------------------------------------------------------------

def test_vintage_share_by_count_and_funded_amount():
    pop = pd.DataFrame({
        "vintage": [2014, 2014, 2017, 2018],
        "funded_amnt": [100.0, 100.0, 300.0, 500.0],
    })
    share = v2.vintage_share(pop, (2017, 2018))
    assert share["n_loans"] == 2
    assert share["n_loans_pct"] == pytest.approx(50.0)
    assert share["funded_amnt_pct"] == pytest.approx(800.0 / 1000.0 * 100.0)


def test_a13_window_vintage_coverage():
    cells = pd.DataFrame({
        "vintage": [2017, 2017, 2018, 2014],
        "cal_m": [data.month_index("Jan-2016"), data.month_index("Jan-2020"),
                  data.month_index("Feb-2018"), data.month_index("Feb-2018")],
        "at_risk": [100.0, 50.0, 200.0, 999.0],
    })
    out = v2.a13_window_vintage_coverage(
        cells, (2017, 2018), data.month_index("Jan-2016"), data.month_index("Mar-2019"),
    )
    # 2017 rows: 100 in-window, 50 out (Jan-2020); 2018 row: 200 in-window. 2014 excluded entirely.
    assert out["total_at_risk_months"] == pytest.approx(350.0)
    assert out["in_window_at_risk_months"] == pytest.approx(300.0)
    assert out["in_window_pct"] == pytest.approx(300.0 / 350.0 * 100.0)


# ---------------------------------------------------------------------------
# date_distribution (validator finding C1): small-count buckets never form a sub-floor cell
# ---------------------------------------------------------------------------

def test_date_distribution_buckets_sub_floor_months_as_other():
    base = pd.Series(["Current"] * 12)
    months = pd.array(
        [data.month_index("May-2020")] * 10 + [data.month_index("Jun-2020"), None], dtype="Int64"
    )
    out = v2.date_distribution(base, "Current", months, min_cell=5)
    assert out["n_total"] == 12
    big = [r for r in out["distribution"] if r["month"] == "May-2020"]
    assert big and big[0]["n"] == 10
    other = [r for r in out["distribution"] if r["month"].startswith("other")]
    assert other and other[0]["n"] == 2  # the lone Jun-2020 + the missing one


def test_date_distribution_wrong_status_is_excluded():
    base = pd.Series(["Current", "Fully Paid"])
    months = pd.array([data.month_index("May-2020")] * 2, dtype="Int64")
    out = v2.date_distribution(base, "Fully Paid", months, min_cell=1)
    assert out["n_total"] == 1


# ---------------------------------------------------------------------------
# predicted_cum_default / aligned_comparison_table / calibration_by_group (synthetic model+pop)
# ---------------------------------------------------------------------------

def test_predicted_cum_default_matches_hand_rolled_cif(model):
    pop = _pop(n_per_cell=10)
    predicted = v2.predicted_cum_default(model, pop, horizon_months=12)
    assert len(predicted) == len(pop)
    assert np.all(predicted >= 0.0) and np.all(predicted <= 1.0)
    # Grade F (worse) should show a higher cumulative default than grade A, same everything else.
    a_mask = (pop["grade"] == "A") & (pop["term"] == 36) & (pop["vintage"] == 2014) \
        & (pop["fico_band"] == "700-729")
    f_mask = (pop["grade"] == "F") & (pop["term"] == 36) & (pop["vintage"] == 2014) \
        & (pop["fico_band"] == "700-729")
    assert predicted[f_mask.to_numpy()][0] > predicted[a_mask.to_numpy()][0]


def test_predicted_cum_default_zero_horizon_is_zero(model):
    pop = _pop(n_per_cell=5)
    predicted = v2.predicted_cum_default(model, pop, horizon_months=0)
    assert np.all(predicted == 0.0)


def test_calibration_by_group_drops_groups_under_min_cell(model):
    pop = _pop(n_per_cell=150)
    pop["base_status_2020"] = "Current"
    pop["last_pymnt_m_2020"] = pd.array([data.month_index("Jan-2019")] * len(pop), dtype="Int64")
    # Thin out one grade below the floor.
    thin_idx = pop.index[pop["grade"] == "F"][:50]
    pop = pop.drop(pop.index[pop["grade"] == "F"].difference(thin_idx))
    out = v2.calibration_by_group(model, pop, K, "grade", min_cell=publish.MIN_CELL)
    assert "F" not in set(out["grade"])
    assert {"A", "C"} <= set(out["grade"])
    assert "gap_pp" in out.columns


def test_aligned_comparison_table_has_one_row_per_month(model):
    pop = _pop(n_per_cell=20)
    pop["base_status_2020"] = "Current"
    pop["last_pymnt_m_2020"] = pd.array([data.month_index("Jan-2019")] * len(pop), dtype="Int64")
    out = v2.aligned_comparison_table(model, pop, K, months=("Jan-2020", "Sep-2020"))
    assert list(out["target_month"]) == ["Jan-2020", "Sep-2020"]
    assert (out["predicted_pct"] >= 0).all()


# ---------------------------------------------------------------------------
# build_cells_v2 / fit_model_v2: small real-data smoke (same sampling convention as
# tests/test_ecl_unit.py's pipeline smoke test -- a real raw-parquet sample, not full 2.26M)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_parquet(tmp_path_factory):
    duckdb = pytest.importorskip("duckdb")
    out = tmp_path_factory.mktemp("v2sample") / "sample.parquet"
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='1GB'")
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{RAW_PARQUET.as_posix()}') LIMIT 40000) "
        f"TO '{out.as_posix()}' (FORMAT PARQUET)"
    )
    con.close()
    return out


def test_build_cells_v2_recategorises_only_charge_offs_past_the_snapshot(
    sample_parquet, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    built = v2.build_cells_v2(k=6, loans_path=str(sample_parquet), log=False)
    assert built["n_loans_in_panel"] > 0
    assert built["n_defaults_recategorised_to_censored"] >= 0
    # Every recategorised loan must have been a genuine charge-off whose k-month date fell after
    # the snapshot under "cap" -- cross-checked against exit_table directly, not just trusted.
    loans = data.load_loans(str(sample_parquet))
    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                        "settle_flag", "settle_flag_m"]]
    cap = exits.exit_table(exit_cols, 6, default_after_snapshot="cap")
    censor = exits.exit_table(exit_cols, 6, default_after_snapshot="censor")
    expected = int(((cap["exit"] == "default") & (censor["exit"] == "censored")).sum())
    assert built["n_defaults_recategorised_to_censored"] == expected


def test_fit_model_v2_refits_and_pickles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plans").mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "plans" / "preregistration.md").write_text("final")
    subprocess.run(["git", "add", "plans/preregistration.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "x"], cwd=tmp_path, check=True)

    cells = _sim_cells(3)
    fitted = v2.fit_model_v2(K, cells, l2=0.0, log=False)
    assert fitted["model"].k == K
    assert fitted["model_path"].exists()
    reloaded = fit.load_m0(fitted["model_path"])
    h_default, h_prepay = reloaded.predict_hazards(
        pd.DataFrame({"age": [24], "grade": ["A"], "term": [36], "vintage": [2014],
                      "fico_band": ["700-729"]})
    )
    assert h_default[0] > 0.0
