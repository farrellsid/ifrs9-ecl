"""G1: the seasoned-vintage PD spine test (plan §2.1, menu A4), plus A17's k sensitivity and the
D9 trigger (a) check (plan §2.3(a)).

For the 36-month 2014 and 2015 vintages, re-estimate *only* the vintage effect from each
vintage's own loan ages [k, 12] (the informative slice of "ages 1-12" under §2.2's dating rule --
see `estimate_seasoned_vintage_effect`), holding every other M0 term (age, grade, term,
fico_band) fixed at the already-registered full fit. Extrapolate with that one re-estimated
number to predict cumulative default at months 24 and 36, and compare with the observed
Aalen-Johansen cumulative incidence on the same (now-matured) vintage.

Also reported: the "unseasoned" forecast, which carries the 2013 vintage's own fitted effect
forward unchanged (no re-estimation at all) -- the drift exhibit. And a third, model-free
competitor for trigger (a): the empirical (Aalen-Johansen) hazard on the vintage's own early
months, held flat beyond age 12 -- see `aj_naive_benchmark_cif`.

Run as: python -m ecl.g1 run --k auto|other [--l2 X]

Nothing here runs before `plans/preregistration.md` is committed: run_g1 calls
ecl.gate.require_preregistered first.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from glum import GeneralizedLinearRegressor

from . import experiments as _experiments
from . import fit as _fit
from . import gate as _gate
from . import hazard as _hazard
from . import km as _km
from . import publish as _publish

TERM = 36
TARGET_VINTAGES = (2014, 2015)
WINDOW_END_AGE = 12
UNSEASONED_VINTAGE = 2013
HORIZONS = (24, 36)
BENCHMARK_TRAIL_AGES = 3

GRADE_PASS_BAR = ("A", "B", "C", "D")
GRADE_REPORT_ONLY = ("E", "F", "G")

PASS_ABS_ERR_PP = 1.0
PASS_OBS_EXP_LO, PASS_OBS_EXP_HI = 0.85, 1.15

#: Sentinel vintage value: guaranteed absent from any fitted model's vintage categories, so the
#: unseen-level fallback (ecl.hazard._dummy_matrix) zeroes every vintage dummy -- i.e. the
#: prediction excludes the vintage term entirely. See _DIRECT_PREDICT_NOTE.
_NO_VINTAGE = "__g1_no_vintage__"

_DIRECT_PREDICT_NOTE = (
    "this module calls model.default.predict()/model.prepay.predict() directly -- the path "
    "ecl.fit's own docstrings warn nothing outside ecl.fit should use, because an "
    "out-of-risk-set age falls back to the reference age instead of returning 0. G1 needs the "
    "raw per-cause prediction anyway, to decompose it into (baseline excluding vintage) + "
    "(vintage effect) and recompose it with a substitute vintage effect -- M0Model has no API "
    "for that. Every raw prediction this module makes is immediately passed through the same "
    "default_possible/prepay_possible masks ecl.fit.M0Model.predict_hazards applies, so the trap "
    "the warning describes cannot leak through: see _default_hazard_with_effect."
)


# ---------------------------------------------------------------------------
# vintage-effect decomposition
# ---------------------------------------------------------------------------

def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _baseline_logit_excluding_vintage(model: _fit.M0Model, frame: pd.DataFrame) -> np.ndarray:
    """logit(default hazard) from age/grade/term/fico_band alone, with the vintage term's
    contribution forced to 0 via the sentinel (see _NO_VINTAGE)."""
    f = frame.copy()
    f["vintage"] = _NO_VINTAGE
    return _logit(model.default.predict(f))


def fitted_vintage_effect(model: _fit.M0Model, vintage: int) -> float:
    """The logit-scale shift the full M0 fit already assigns to `vintage`, read off by
    subtraction rather than by indexing into glm.coef_ (robust to the dummy-column ordering):
    predict with the real vintage, predict with the sentinel (no vintage), subtract on the logit
    scale. The model is additive in its dummy terms, so this is exact and the same for any
    age/grade/fico_band probe row -- age=12 (informative for both k in {5, 6}), the first grade
    and first fico_band category are used only because some row is needed, not because the
    choice matters.
    """
    probe = pd.DataFrame({
        "age": [12], "age_cat": [_fit.age_category([12], model.age_cap)[0]],
        "grade": [model.default.categories["grade"][0]],
        "term": [TERM],
        "fico_band": [model.default.categories["fico_band"][0]],
    })
    with_v = probe.copy()
    with_v["vintage"] = vintage
    logit_with_v = _logit(model.default.predict(with_v))[0]
    logit_without_v = _baseline_logit_excluding_vintage(model, probe)[0]
    return float(logit_with_v - logit_without_v)


def estimate_seasoned_vintage_effect(model: _fit.M0Model, cells: pd.DataFrame, k: int,
                                      vintage: int, term: int = TERM,
                                      window_end: int = WINDOW_END_AGE, l2: float = 0.0) -> float:
    """Re-estimate `vintage`'s own default-hazard shift from its own loan-months in ages
    [k, window_end] only -- the informative slice of "ages 1-12" (§2.1's test window) once §2.2's
    dating rule is respected: a default cannot be dated before age k, so ages [1, k-1] carry zero
    events by construction, not by the vintage's own early behaviour, and including them would
    bias the one-parameter estimate below toward a lower hazard than the vintage actually showed
    (the M0 fit hits the same structural zero).

    Implementation: an intercept-only weighted binomial GLM, offset by the baseline logit
    (age/grade/term/fico_band, vintage excluded) from the already-fitted full M0 model. The
    fitted intercept is exactly the vintage's own logit-scale shift, estimated from nothing but
    its first `window_end` months.
    """
    window = cells[
        (cells["vintage"] == vintage) & (cells["term"] == term)
        & (cells["age"] >= k) & (cells["age"] <= window_end)
    ]
    if window.empty or window["n_default"].sum() == 0:
        raise ValueError(
            f"no default events for vintage={vintage} term={term} in ages [{k}, {window_end}]: "
            f"cannot estimate a seasoned vintage effect"
        )
    design = _fit.design_cells(window, model.age_cap)
    offset = _baseline_logit_excluding_vintage(model, design)
    at_risk = design["at_risk"].to_numpy(dtype=float)
    y = np.divide(design["n_default"].to_numpy(dtype=float), at_risk,
                  out=np.zeros_like(at_risk), where=at_risk > 0)
    X = np.ones((len(design), 1))
    glm = GeneralizedLinearRegressor(family="binomial", alpha=l2, l1_ratio=0.0, fit_intercept=False)
    try:
        glm.fit(X, y, sample_weight=at_risk, offset=offset)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            f"the seasoned vintage-effect fit for vintage={vintage}, term={term}, ages "
            f"[{k}, {window_end}] separated at l2={l2} ({len(design)} design rows, "
            f"{int(design['n_default'].sum())} events over {at_risk.sum():,.0f} at-risk months). "
            f"Re-run with a small --l2 (1e-8)."
        ) from exc
    return float(glm.coef_[0])


# ---------------------------------------------------------------------------
# predicted curves (seasoned or unseasoned, portfolio or one grade)
# ---------------------------------------------------------------------------

def _cohorts(cells: pd.DataFrame, term: int, vintage: int, grade: str | None = None) -> pd.DataFrame:
    """(grade, fico_band) -> n_loans (age=1 at-risk count, the same cohort-size convention as ecl.kevidence) present
    for this term/vintage, used to blend the per-cell curves into a loan-count-weighted average."""
    sub = cells[(cells["term"] == term) & (cells["vintage"] == vintage) & (cells["age"] == 1)]
    if grade is not None:
        sub = sub[sub["grade"] == grade]
    return (
        sub.groupby(["grade", "fico_band"], as_index=False)["at_risk"].sum()
        .rename(columns={"at_risk": "n_loans"})
    )


def _default_hazard_with_effect(model: _fit.M0Model, ages: np.ndarray, grade: str, term: int,
                                 fico_band: str, k: int, vintage_effect: float) -> np.ndarray:
    frame = pd.DataFrame({
        "age": ages, "age_cat": _fit.age_category(ages, model.age_cap),
        "grade": grade, "term": term, "fico_band": fico_band,
    })
    baseline_logit = _baseline_logit_excluding_vintage(model, frame)
    h_default = _sigmoid(baseline_logit + vintage_effect)
    return np.where(_fit.default_possible(ages, k), h_default, 0.0)


def _prepay_hazard(model: _fit.M0Model, ages: np.ndarray, grade: str, term: int, vintage: int,
                    fico_band: str) -> np.ndarray:
    """M0's own (full-data) prepay hazard, unchanged: G1 tests the default spine, not prepay, so
    the vintage-effect substitution below applies to the default hazard only."""
    frame = pd.DataFrame({
        "age": ages, "age_cat": _fit.age_category(ages, model.age_cap),
        "grade": grade, "term": term, "vintage": vintage, "fico_band": fico_band,
    })
    h_prepay = np.asarray(model.prepay.predict(frame), dtype=float)
    return np.where(_fit.prepay_possible(ages, term), h_prepay, 0.0)


def predicted_cif(model: _fit.M0Model, cells: pd.DataFrame, k: int, vintage: int,
                   vintage_effect: float, term: int = TERM, horizon: int = TERM,
                   grade: str | None = None) -> pd.Series:
    """Loan-count-weighted predicted cumulative default by month, blending every (grade,
    fico_band) cohort present for this term/vintage (or just one grade's cohorts, summed over
    fico_band, if `grade` is given). `vintage_effect` replaces M0's own fitted default-hazard
    vintage shift; everything else (age/grade/term/fico_band profile, and the prepay hazard) is
    M0's registered fit, unchanged.
    """
    cohorts = _cohorts(cells, term, vintage, grade)
    if cohorts.empty:
        raise ValueError(f"no cohorts for grade={grade}, term={term}, vintage={vintage}")
    ages = np.arange(1, horizon + 1)
    total_loans = float(cohorts["n_loans"].sum())
    blended = np.zeros(horizon)
    for _, row in cohorts.iterrows():
        h_default = _default_hazard_with_effect(model, ages, row["grade"], term, row["fico_band"],
                                                 k, vintage_effect)
        h_prepay = _prepay_hazard(model, ages, row["grade"], term, vintage, row["fico_band"])
        cif = _hazard.cumulative_incidence(h_default, h_prepay)
        blended += cif["marginal_default"] * row["n_loans"]
    return pd.Series(np.cumsum(blended) / total_loans, index=ages, name="cif_default")


# ---------------------------------------------------------------------------
# the model-free competitor for trigger (a)
# ---------------------------------------------------------------------------

def aj_naive_benchmark_cif(cells: pd.DataFrame, k: int, vintage: int, term: int = TERM,
                            window_end: int = WINDOW_END_AGE, trail: int = BENCHMARK_TRAIL_AGES,
                            horizon: int = TERM) -> pd.Series:
    """A model-free competitor for trigger (a) (plan §2.3(a), "beat the Aalen-Johansen
    benchmark"): the empirical (Aalen-Johansen) default/prepay hazard on this vintage's own
    ages [1, window_end] -- portfolio level, summed over grade/fico_band, exactly the data M0's
    seasoned fit also sees -- held flat beyond age `window_end` at the pooled rate of its last
    `trail` months. This isolates "a parametric model vs. a nonparametric curve, given the same
    early-age data" from "more data than either had", which is the point of the trigger: if M0's
    seasoned forecast cannot even beat extrapolating the raw curve, the parametric spine adds
    nothing.
    """
    sub = (
        cells[(cells["term"] == term) & (cells["vintage"] == vintage) & (cells["age"] <= window_end)]
        .groupby("age", as_index=False)[["at_risk", "n_default", "n_prepay"]].sum()
        .sort_values("age")
    )
    ages = sub["age"].to_numpy()
    if not np.array_equal(ages, np.arange(1, window_end + 1)):
        raise ValueError(
            f"expected contiguous ages 1..{window_end} for term={term}, vintage={vintage}; "
            f"got {ages.tolist()}"
        )
    at_risk = sub["at_risk"].to_numpy(dtype=float)
    n_default = sub["n_default"].to_numpy(dtype=float)
    n_prepay = sub["n_prepay"].to_numpy(dtype=float)
    h_default = np.divide(n_default, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)
    h_prepay = np.divide(n_prepay, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)

    trail_at_risk = at_risk[-trail:].sum()
    trail_default = n_default[-trail:].sum() / trail_at_risk if trail_at_risk > 0 else 0.0
    trail_prepay = n_prepay[-trail:].sum() / trail_at_risk if trail_at_risk > 0 else 0.0

    n_extra = horizon - window_end
    h_default_full = np.concatenate([h_default, np.full(n_extra, trail_default)])
    h_prepay_full = np.concatenate([h_prepay, np.full(n_extra, trail_prepay)])
    cif = _hazard.cumulative_incidence(h_default_full, h_prepay_full)
    return pd.Series(cif["cif_default"], index=np.arange(1, horizon + 1), name="cif_default")


# ---------------------------------------------------------------------------
# the G1 run
# ---------------------------------------------------------------------------

def _resolve_g1_k(k_arg: str) -> int:
    if k_arg in ("auto", "other"):
        p = Path("results/k.json")
        if not p.exists():
            raise SystemExit(
                "results/k.json not found: --k auto|other needs the k-evidence result (python -m ecl.kevidence); pass "
                "--k as an explicit int (5 or 6) until then"
            )
        key = "k" if k_arg == "auto" else "other"
        return int(json.loads(p.read_text(encoding="utf-8"))[key])
    return int(k_arg)


def _observed_portfolio_cif(cells: pd.DataFrame, vintage: int, month: int) -> float:
    value = _km._portfolio_aj_cif_default(cells, term=TERM, vintage=vintage, month=month)
    if value is None:
        raise ValueError(
            f"no observed Aalen-Johansen default CIF at month={month} for term={TERM}, "
            f"vintage={vintage}: the vintage has not matured that far in the panel"
        )
    return value


def run_g1(k_arg: str = "auto", l2: float = 0.0, repo: str | Path = ".",
           cells_path: str | Path | None = None, model_path: str | Path | None = None,
           report_path: str | Path = Path("results/g1.md"), arm: str | None = None,
           min_cell: int = _publish.MIN_CELL, log: bool = True) -> dict:
    """Run the G1 seasoned-vintage test for one k (plan §2.1), plus the trigger (a) check (§2.3(a)).

    Writes `report_path` (default results/g1.md) and logs 4 portfolio
    absolute-error rows plus g1_pass and m0_beats_aj, under arm "G1 k=<k>" (or `arm`, if given).

    `cells_path`/`model_path`/`arm`/`min_cell` exist for the v2 pipeline (ecl.v2), which refits
    M0 on a differently-dated panel (the "censor" default_after_snapshot mode) and must never
    read or write a v1 file; every default reproduces the registered v1 call exactly.
    """
    _gate.require_preregistered(repo)
    k = _resolve_g1_k(k_arg)
    model = _fit.load_m0(model_path if model_path is not None else _fit.model_path(k=k))
    if model.k != k:
        raise ValueError(
            f"the loaded M0 model was fitted at k={model.k}, not the requested k={k}: fit it "
            f"first with `python -m ecl.fit m0 --k {k}`"
        )
    cells = pd.read_parquet(cells_path if cells_path is not None else f"data/processed/cells_m0_k{k}.parquet")
    arm = arm if arm is not None else f"G1 k={k}"

    unseasoned_effect = fitted_vintage_effect(model, UNSEASONED_VINTAGE)

    per_vintage = {}
    for vintage in TARGET_VINTAGES:
        seasoned_effect = estimate_seasoned_vintage_effect(model, cells, k, vintage, l2=l2)
        seasoned = predicted_cif(model, cells, k, vintage, seasoned_effect)
        unseasoned = predicted_cif(model, cells, k, vintage, unseasoned_effect)
        naive_aj = aj_naive_benchmark_cif(cells, k, vintage)

        horizons = {}
        for month in HORIZONS:
            obs = _observed_portfolio_cif(cells, vintage, month)
            horizons[month] = {
                "obs": obs,
                "seasoned_pred": float(seasoned.loc[month]),
                "unseasoned_pred": float(unseasoned.loc[month]),
                "naive_aj_pred": float(naive_aj.loc[month]),
            }
        per_vintage[vintage] = {
            "seasoned_effect": seasoned_effect,
            "horizons": horizons,
            "grades": _grade_table(model, cells, k, vintage, seasoned_effect),
        }

    abs_err_pp = {
        (v, m): abs(per_vintage[v]["horizons"][m]["seasoned_pred"]
                   - per_vintage[v]["horizons"][m]["obs"]) * 100.0
        for v in TARGET_VINTAGES for m in HORIZONS
    }
    aj_abs_err_pp = {
        (v, m): abs(per_vintage[v]["horizons"][m]["naive_aj_pred"]
                   - per_vintage[v]["horizons"][m]["obs"]) * 100.0
        for v in TARGET_VINTAGES for m in HORIZONS
    }

    portfolio_pass = all(err <= PASS_ABS_ERR_PP for err in abs_err_pp.values())
    grade_pass = all(
        per_vintage[v]["grades"].loc[
            (per_vintage[v]["grades"]["grade"].isin(GRADE_PASS_BAR)), "obs_exp_pass"
        ].all()
        for v in TARGET_VINTAGES
    )
    g1_pass = bool(portfolio_pass and grade_pass)

    # Trigger (a): M0's seasoned forecast fails to beat the AJ benchmark at BOTH horizons, for
    # BOTH vintages -- i.e. every one of the 4 checkpoints is worse, not just one (this
    # is the strict compound reading of "at 24 and 36 months, for both vintages").
    trigger_a_fires = all(abs_err_pp[key] >= aj_abs_err_pp[key] for key in abs_err_pp)
    m0_beats_aj = not trigger_a_fires

    if trigger_a_fires:
        print("=" * 70)
        print(f"G1 k={k}: TRIGGER (a) FIRED -- M0's seasoned forecast does not beat the "
              f"Aalen-Johansen benchmark at 24m AND 36m for BOTH 2014 AND 2015. Plan §2.3(a): "
              f"this is a D9 switch trigger, not an ordinary G1 tolerance miss. Review before "
              f"trusting anything downstream of M0.")
        print("=" * 70)

    if log:
        for vintage in TARGET_VINTAGES:
            for month in HORIZONS:
                _experiments.log_run(
                    arm, f"g1_abs_err_pp_{month}m_{vintage}", abs_err_pp[(vintage, month)], "kept",
                    notes=f"|seasoned M0 pred - observed AJ| at month {month}, 36m {vintage} vintage, "
                          f"portfolio level; seasoned vintage effect re-estimated from ages [{k},"
                          f"{WINDOW_END_AGE}] only ({per_vintage[vintage]['seasoned_effect']:.4f} "
                          f"logit); pass bar {PASS_ABS_ERR_PP}pp",
                )
        _experiments.log_run(
            arm, "g1_pass", int(g1_pass), "kept",
            notes=f"portfolio |pred-obs|<= {PASS_ABS_ERR_PP}pp at 24m & 36m for both vintages: "
                  f"{portfolio_pass}; grade A-D obs/exp in [{PASS_OBS_EXP_LO},{PASS_OBS_EXP_HI}]: "
                  f"{grade_pass}. A fail here is NOT a D9 trigger (§2.1): it means a PD spine with a "
                  f"documented overlay.",
        )
        _experiments.log_run(
            arm, "m0_beats_aj", int(m0_beats_aj), "kept",
            notes=f"trigger (a), plan §2.3(a): fires (m0_beats_aj=0) only if M0's seasoned forecast "
                  f"error is >= the AJ-naive-benchmark's error at ALL of 24m/36m x 2014/2015 "
                  f"(abs_err_pp={abs_err_pp}, aj_benchmark_abs_err_pp={aj_abs_err_pp}). "
                  f"{'TRIGGER FIRED -- review before trusting anything downstream of M0.' if trigger_a_fires else 'not fired.'}",
        )

    _write_report(k, l2, per_vintage, abs_err_pp, aj_abs_err_pp, g1_pass, m0_beats_aj,
                 trigger_a_fires, unseasoned_effect, report_path=report_path, min_cell=min_cell)
    return {
        "k": k, "g1_pass": g1_pass, "m0_beats_aj": m0_beats_aj,
        "trigger_a_fires": trigger_a_fires, "abs_err_pp": abs_err_pp,
        "aj_benchmark_abs_err_pp": aj_abs_err_pp, "per_vintage": per_vintage,
    }


def _grade_table(model: _fit.M0Model, cells: pd.DataFrame, k: int, vintage: int,
                  seasoned_effect: float) -> pd.DataFrame:
    """Per-grade obs/exp at 24m and 36m for one vintage: observed via ecl.km.by_group (already
    the tested AJ-by-grade computation), predicted via the seasoned forecast for that one grade."""
    observed = _km.by_group(cells)
    observed = observed[
        (observed["term"] == TERM) & (observed["vintage"] == vintage) & (observed["month"].isin(HORIZONS))
    ]
    rows = []
    for grade in sorted(set(observed["grade"])):
        pred = predicted_cif(model, cells, k, vintage, seasoned_effect, grade=grade)
        for month in HORIZONS:
            obs_row = observed[(observed["grade"] == grade) & (observed["month"] == month)]
            if obs_row.empty:
                continue
            obs = float(obs_row["cif_default"].iloc[0])
            n_loans = int(obs_row["n_loans"].iloc[0])
            exp = float(pred.loc[month])
            ratio = obs / exp if exp > 0 else float("nan")
            in_bar = grade in GRADE_PASS_BAR
            rows.append({
                "grade": grade, "vintage": vintage, "month": month,
                "cif_obs_aj": obs, "cif_exp_seasoned": exp, "obs_exp_ratio": ratio,
                "n_loans": n_loans,
                "obs_exp_pass": bool(in_bar and PASS_OBS_EXP_LO <= ratio <= PASS_OBS_EXP_HI),
                "reported_only": not in_bar,
            })
    return pd.DataFrame(rows)


def _write_report(k: int, l2: float, per_vintage: dict, abs_err_pp: dict, aj_abs_err_pp: dict,
                   g1_pass: bool, m0_beats_aj: bool, trigger_a_fires: bool,
                   unseasoned_effect: float, report_path: str | Path = Path("results/g1.md"),
                   min_cell: int = _publish.MIN_CELL) -> None:
    lines = [
        f"# G1: seasoned-vintage PD spine test, k={k}",
        "",
        f"Plan §2.1/§2.3(a). 36-month 2014 and 2015 vintages; vintage effect re-estimated from "
        f"each vintage's own loan ages [{k}, {WINDOW_END_AGE}] only (the informative slice of "
        f"\"ages 1-12\"). l2={l2}.",
        "",
        f"**g1_pass = {int(g1_pass)}** (fail is a PD-spine-with-overlay, not a D9 trigger).",
        f"**m0_beats_aj = {int(m0_beats_aj)}** (plan §2.3(a) trigger (a){': FIRED' if trigger_a_fires else ' did not fire'}).",
        "",
    ]
    if trigger_a_fires:
        lines += [
            "> **TRIGGER (a) FIRED.** M0's seasoned forecast does not beat the Aalen-Johansen "
            "benchmark at 24m and 36m, for both 2014 and 2015. Plan §2.3: this is a D9 switch "
            "trigger. This run needs a review before anything "
            "downstream of M0 is trusted.",
            "",
        ]
    lines += ["## Portfolio: seasoned vs. observed, vs. the AJ-naive benchmark and the "
             "unseasoned (2013-carried) drift exhibit", ""]
    lines += ["| vintage | month | observed (AJ) | seasoned pred | abs err (pp) | pass (<=1.0pp) "
             "| AJ-naive pred | AJ-naive abs err (pp) | unseasoned pred (drift exhibit) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for vintage in TARGET_VINTAGES:
        for month in HORIZONS:
            h = per_vintage[vintage]["horizons"][month]
            err = abs_err_pp[(vintage, month)]
            aj_err = aj_abs_err_pp[(vintage, month)]
            lines.append(
                f"| {vintage} | {month} | {h['obs']*100:.2f}% | {h['seasoned_pred']*100:.2f}% | "
                f"{err:.2f} | {'yes' if err <= PASS_ABS_ERR_PP else 'NO'} | "
                f"{h['naive_aj_pred']*100:.2f}% | {aj_err:.2f} | {h['unseasoned_pred']*100:.2f}% |"
            )
    lines += ["", f"Unseasoned forecast carries the {UNSEASONED_VINTAGE} vintage's own fitted "
             f"effect forward unchanged (logit shift {unseasoned_effect:.4f}) -- no "
             f"re-estimation at all. The gap between the unseasoned and seasoned columns at the "
             f"same horizon is this run's own drift exhibit (plan §2.1 cites the "
             f"grade-E 23.3%-to-32.8% finding as the motivating example; the grade table below "
             f"is this run's version of that check).", ""]

    for vintage in TARGET_VINTAGES:
        table = per_vintage[vintage]["grades"]
        small = table[table["n_loans"] < min_cell]
        if len(small):
            print(f"ecl.g1: dropping {len(small)} grade/month row(s) under "
                  f"{min_cell} loans for vintage {vintage}: "
                  f"{small[['grade', 'month', 'n_loans']].to_string(index=False)}")
            table = table[table["n_loans"] >= min_cell].reset_index(drop=True)
        if not table.empty:
            _publish.check_table(table, min_cell=min_cell)
        lines += [f"## Grade-level obs/exp, {vintage} vintage (A-D pass bar "
                 f"[{PASS_OBS_EXP_LO},{PASS_OBS_EXP_HI}]; E-G reported only)", "",
                 "| grade | month | observed (AJ) | expected (seasoned) | obs/exp | pass | n_loans |",
                 "|---|---|---|---|---|---|---|"]
        for _, row in table.sort_values(["grade", "month"]).iterrows():
            pass_str = "n/a (report only)" if row["reported_only"] else ("yes" if row["obs_exp_pass"] else "NO")
            lines.append(
                f"| {row['grade']} | {row['month']} | {row['cif_obs_aj']*100:.2f}% | "
                f"{row['cif_exp_seasoned']*100:.2f}% | {row['obs_exp_ratio']:.3f} | {pass_str} | "
                f"{row['n_loans']} |"
            )
        lines.append("")

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.g1",
        description="Run the G1 seasoned-vintage PD spine test and trigger (a) check (plan §2.1/§2.3(a)).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run G1 at one k and log the results")
    r.add_argument("--k", default="auto",
                   help="'auto' (results/k.json's k), 'other' (its sensitivity value), or an "
                        "explicit int")
    r.add_argument("--l2", type=float, default=0.0,
                   help="ridge penalty on the one-parameter seasoned vintage-effect fit "
                        "(default 0.0; see estimate_seasoned_vintage_effect)")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run_g1(k_arg=args.k, l2=args.l2)


if __name__ == "__main__":
    main()
