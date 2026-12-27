"""The v2 pipeline -- the validator's C4 finding (snapshot-cap dating artefact), refit beside
the frozen v1 result, never overwriting it.

`ecl.exits.exit_table(..., default_after_snapshot="censor")` is the actual fix (v1's "cap" mode is
unchanged and stays the default there). This module rebuilds the loan-month cells under "censor",
refits M0 on them (same spec, same k as v1 -- age/grade/term/vintage/fico_band, results/k.json),
and re-runs G1, the A13 as-of backtest and the ECL engine against that refit, by calling the real
v1 modules' own functions with v2's paths (ecl.g1.run_g1, ecl.asof.run_asof, ecl.engine.run all
grew optional path/arm/min_cell parameters for exactly this; their defaults are untouched, so a
plain v1 call is byte-identical to before v2 existed).

It also runs "the 2020 comparison" under v2 (an aligned, k-dated predicted-vs-observed table at
the four checkpoints the validator used, built fresh -- v2 is not frozen, so there is nothing to
read back from frozen/predictions_2020.parquet) and four post-freeze checks,
for v1 AND v2 together so the two are read off the same loans and the same 2020 outcomes:
  (a) the 2020 file's own as-of month (date distribution for Current/Fully Paid loans);
  (b) pre-COVID calibration: predicted vs. observed 12-month default by grade and by vintage;
  (c) the A13 backtest, signed, per quarter, with and without 2019Q1;
  (d) coverage: how much of the (2017-18-dominated) open book G1/A13 ever actually tested.
All of it is written to results/v2/postfreeze.md/.json (one combined report, so (0) and (a)-(d)
are read off the same run).

Run as: python -m ecl.v2 run [--limit N] [--k auto|<int>] [--l2 X]

Nothing here fits a model (fit_cause) without ecl.gate.require_preregistered, and nothing reads
the 2020 outcome file without ecl.gate.require_frozen_2020. Both files those checks look for
(plans/preregistration.md, plans/prereg-2020.md + frozen/predictions_2020.parquet) are already
committed, so neither call blocks; they are kept because every module that does these things must
call them (tests/acceptance/test_gate.py scans for it).

ALL outputs: data/processed/v2/ and results/v2/. Never data/processed/ or results/ directly --
those are v1's.
"""
from __future__ import annotations

import json
import pickle
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import asof as _asof
from . import data as _data
from . import engine as _engine
from . import exits as _exits
from . import experiments as _experiments
from . import fit as _fit
from . import g1 as _g1
from . import gate as _gate
from . import hazard as _hazard
from . import panel as _panel
from . import publish as _publish
from . import y2020 as _y2020

V2_DATA_DIR = Path("data/processed/v2")
V2_MODEL_DIR = V2_DATA_DIR / "models"
V2_RESULTS_DIR = Path("results/v2")

LOANS_PATH = _engine.LOANS_PATH

#: The four checkpoints the validator's C2 finding used (snapshot Mar-2019 through each of these).
COMPARISON_MONTHS = ("Jan-2020", "Mar-2020", "Jun-2020", "Sep-2020")

#: The horizon the post-freeze check (b) names: "predicted vs observed 12-month default".
CALIBRATION_HORIZON_MONTHS = 12

#: A13's own "worst quarter" per the M1 finding -- excluded in the "without" half of check (c).
M1_SUSPECT_QUARTER = "2019Q1"


# ---------------------------------------------------------------------------
# step 1: rebuild the loan-month cells under default_after_snapshot="censor"
# ---------------------------------------------------------------------------

def _sample_loans_path(loans_path: str | Path, limit: int, out_path: str | Path) -> Path:
    """A uniform random sample of `limit` rows from the whole raw parquet, written to its own
    file so every later v2 step (cells, engine, post-freeze) reads the identical sample.

    Not a head(N) slice: the raw file's natural row order skews toward older vintages (seen
    when building the data layer and panel), which would starve G1 (needs 2014/2015), A13 (needs 2016-2019) and the engine's
    2019-03 open book (needs loans still outstanding then) of exactly the rows they need. A full
    sort by a random key over 2.26M rows is cheap (DuckDB, seconds) next to the panel build itself.
    """
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='3GB'")
    con.execute("PRAGMA threads=4")
    tmp = Path("data/processed/duckdb_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    try:
        con.execute(
            f"COPY (SELECT * FROM read_parquet('{Path(loans_path).as_posix()}') "
            f"ORDER BY random() LIMIT {int(limit)}) "
            f"TO '{Path(out_path).as_posix()}' (FORMAT PARQUET)"
        )
    finally:
        con.close()
    return Path(out_path)


def build_cells_v2(k: int, loans_path: str | Path = LOANS_PATH,
                    out_dir: str | Path = V2_DATA_DIR, log: bool = True) -> dict:
    """Rebuild cells_m0_k<k>/cells_macro_k<k> under default_after_snapshot="censor", written to
    `out_dir` (data/processed/v2/ by default). Reuses ecl.exits.exit_table and
    ecl.panel.build_cells/_prep_loans_with_keys exactly as ecl.panel._build_one does for v1 --
    only the exit rule and the output directory differ. `out_dir`/`log` exist so this module's
    unit tests can run the real function without writing into the live repo or the real
    experiments ledger (see tests/test_v2_unit.py).
    """
    loans = _data.load_loans(loans_path)
    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                        "settle_flag", "settle_flag_m"]]
    exits = _exits.exit_table(exit_cols, k, default_after_snapshot="censor")
    loans_keys = _panel._prep_loans_with_keys(loans)

    n_loans_in_panel = int((~exits["excluded"]).sum())
    # The count validator finding C4 names (~20k at k=6 on the real panel): compare against the
    # same loans under v1's "cap" rule rather than re-deriving the charge-off/Default mask by
    # hand, so this number can never drift from what exit_table itself actually does.
    exits_cap = _exits.exit_table(exit_cols, k, default_after_snapshot="cap")
    n_recategorised_to_censored = int(
        ((exits_cap["exit"] == "default") & (exits["exit"] == "censored")).sum()
    )

    cells_m0 = _panel.build_cells(loans_keys, exits, ["grade", "term", "vintage", "fico_band"])
    cells_macro = _panel.build_cells(loans_keys, exits, ["grade", "term", "vintage", "state"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_m0_path = out_dir / f"cells_m0_k{k}.parquet"
    cells_macro_path = out_dir / f"cells_macro_k{k}.parquet"
    cells_m0.to_parquet(cells_m0_path)
    cells_macro.to_parquet(cells_macro_path)

    if log:
        arm = f"v2 panel_k{k}"
        _experiments.log_run(arm, "n_loans_in_panel", n_loans_in_panel, "kept",
                              notes="same population as v1's panel_k{} -- only the exit rule "
                                    "(default_after_snapshot='censor') differs".format(k))
        _experiments.log_run(
            arm, "n_defaults_recategorised_to_censored", n_recategorised_to_censored, "kept",
            notes="charge-offs whose k-month-dated default month fell after the snapshot: v1 "
                  "('cap') books these as a default dated at the snapshot (validator finding C4, "
                  "~20k at k=6); v2 ('censor') leaves them censored at the snapshot instead",
        )
        _experiments.log_run(arm, "n_cells_m0", int(len(cells_m0)), "kept")
        _experiments.log_run(arm, "n_cells_macro", int(len(cells_macro)), "kept")

    return {
        "cells_m0": cells_m0, "cells_macro": cells_macro,
        "cells_m0_path": cells_m0_path, "cells_macro_path": cells_macro_path,
        "n_loans_in_panel": n_loans_in_panel,
        "n_defaults_recategorised_to_censored": n_recategorised_to_censored,
    }


# ---------------------------------------------------------------------------
# step 2: refit M0 on the v2 cells (same spec as ecl.fit.fit_m0, different cells/output path)
# ---------------------------------------------------------------------------

def fit_model_v2(k: int, cells_m0: pd.DataFrame, l2: float = 0.0, repo: str | Path = ".",
                  log: bool = True) -> dict:
    """M0, same spec as the registered fit (age/grade/term/vintage/fico_band, ecl.fit.TERMS),
    refit on v2's cells. Calls ecl.hazard.fit_cause directly (ecl.fit.fit_m0 cannot be reused
    as-is: it hardcodes data/processed/cells_m0_k<k>.parquet and data/processed/models/m0.pkl,
    both v1 paths) -- the design/fit/loglik functions are the real, reused ones, not forks."""
    _gate.require_preregistered(repo)

    n_cells_input = len(cells_m0)
    in_default_risk_set = _fit.default_possible(cells_m0["age"], k)
    dropped_defaults = int(cells_m0.loc[~in_default_risk_set, "n_default"].sum())
    default_cells = _fit.design_cells(cells_m0[in_default_risk_set], _fit.AGE_CAP)
    prepay_cells = _fit.design_cells(
        cells_m0[_fit.prepay_possible(cells_m0["age"], cells_m0["term"])], _fit.AGE_CAP
    )

    default_model = _hazard.fit_cause(default_cells, "default", _fit.TERMS, l2=l2)
    prepay_model = _hazard.fit_cause(prepay_cells, "prepay", _fit.TERMS, l2=l2)
    ll_default = _hazard.loglik(default_model, default_cells, "default")
    ll_prepay = _hazard.loglik(prepay_model, prepay_cells, "prepay")

    model = _fit.M0Model(
        default=default_model, prepay=prepay_model, k=k, l2=l2, age_cap=_fit.AGE_CAP,
        prepay_tail_months=_fit.PREPAY_TAIL_MONTHS, terms=list(_fit.TERMS),
        n_cells_input=n_cells_input, n_design_rows_default=len(default_cells),
        n_design_rows_prepay=len(prepay_cells), n_defaults_dropped_before_k=dropped_defaults,
        loglik_default=ll_default, loglik_prepay=ll_prepay, fitted_on=date.today().isoformat(),
    )

    V2_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = V2_MODEL_DIR / "m0.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    V2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (V2_RESULTS_DIR / "m0_fit.json").write_text(json.dumps({
        "k": k, "l2": l2, "terms": list(_fit.TERMS),
        "n_cells_input": n_cells_input,
        "n_design_rows_default": len(default_cells), "n_design_rows_prepay": len(prepay_cells),
        "n_defaults_dropped_before_k": dropped_defaults,
        "loglik_default": ll_default, "loglik_prepay": ll_prepay,
        "default_after_snapshot": "censor", "fitted_on": model.fitted_on,
    }, indent=2), encoding="utf-8")

    if log:
        _experiments.log_run(
            "v2 M0 hazards", "m0_loglik_default", ll_default, "kept",
            notes=f"same spec as the registered M0 fit (k={k}, l2={l2}, "
                  f"terms={'+'.join(_fit.TERMS)}), refit on the 'censor' cells",
        )
        _experiments.log_run("v2 M0 hazards", "m0_loglik_prepay", ll_prepay, "kept")

    return {"model": model, "model_path": model_path}


# ---------------------------------------------------------------------------
# steps 3-5: G1 / A13 / engine, re-run against v2's cells+model (thin wrappers around the real,
# reused v1 functions -- every path/arm argument is new for v2, nothing else changed)
# ---------------------------------------------------------------------------

def run_g1_v2(k: int, model_path, cells_m0_path, l2: float = 0.0,
              min_cell: int = _publish.MIN_CELL, log: bool = True) -> dict:
    return _g1.run_g1(
        k_arg=k, l2=l2, cells_path=cells_m0_path, model_path=model_path,
        report_path=V2_RESULTS_DIR / "g1.md", arm=f"v2 G1 k={k}", min_cell=min_cell, log=log,
    )


def run_asof_v2(k: int, cells_m0_path, cells_macro_path, l2: float = 0.0,
                 min_cell: int = _publish.MIN_CELL, log: bool = True) -> dict:
    arm_map = {"M0": "v2 A13 M0", "M2": "v2 A13 M2", "M3": "v2 A13 M3"}
    return _asof.run_asof(
        k_arg=k, l2=l2, cells_m0_path=cells_m0_path, macro_cells_path=cells_macro_path,
        report_path=V2_RESULTS_DIR / "asof.md", summary_path=V2_RESULTS_DIR / "asof.json",
        arm=arm_map, min_cell=min_cell, log=log,
    )


def run_engine_v2(k: int, model_path, loans_path: str | Path = LOANS_PATH,
                   min_cell: int = _publish.MIN_CELL, log: bool = True) -> dict:
    return _engine.run(
        k_arg=k, loans_path=str(loans_path), out_dir=str(V2_RESULTS_DIR), model_path=model_path,
        report_path=V2_RESULTS_DIR / "ecl.md", summary_path=V2_RESULTS_DIR / "ecl.json",
        arm="v2 A10 engine", min_cell=min_cell, log=log, pd_arm_prefix="v2 A10",
        fico_arm_prefix="v2 A21", stage3_arm="v2 A10 stage3 sensitivity 3m",
    )


# ---------------------------------------------------------------------------
# "the 2020 comparison" (aligned, k-dated) + the four post-freeze checks, for v1 AND v2
# ---------------------------------------------------------------------------

def read_2020_profile(ids: pd.Series, csv_path: Path = _y2020.CSV_PATH) -> pd.DataFrame:
    """id, loan_status, hardship_status, and the three as-of-dating columns the validator's C1
    finding reads (last_pymnt_d/next_pymnt_d/last_credit_pull_d), for every id in `ids`, from the
    2020 file. Gated: this is the only function in this module that opens the 2020 outcome file.
    """
    _gate.require_frozen_2020()
    con = _y2020._connect()
    try:
        con.register("ids_df", ids.to_frame("id"))
        out = con.execute(f"""
            SELECT TRY_CAST(t.id AS BIGINT) AS id, t.loan_status, t.hardship_status,
                   t.last_pymnt_d, t.next_pymnt_d, t.last_credit_pull_d
            FROM read_csv_auto('{Path(csv_path).as_posix()}', ALL_VARCHAR=TRUE) t
            INNER JOIN ids_df p ON TRY_CAST(t.id AS BIGINT) = p.id
        """).fetchdf()
    finally:
        con.close()
    out["last_pymnt_m_2020"] = out["last_pymnt_d"].map(_data.month_index).astype("Int64")
    out["next_pymnt_m_2020"] = out["next_pymnt_d"].map(_data.month_index).astype("Int64")
    out["last_credit_pull_m_2020"] = out["last_credit_pull_d"].map(_data.month_index).astype("Int64")
    return out


def date_distribution(base_status_2020: pd.Series, target_status: str, month_values: pd.Series,
                       min_cell: int = _publish.MIN_CELL) -> dict:
    """Validator check (a): month-label counts of `month_values` among loans whose 2020-file
    status is `target_status`, any month with under `min_cell` loans folded into one "other"
    bucket (never a published sub-floor cell)."""
    sub = month_values[base_status_2020.to_numpy() == target_status]
    counts = sub.value_counts(dropna=False)
    rows, other = [], 0
    for month_idx, n in counts.items():
        n = int(n)
        if pd.isna(month_idx) or n < min_cell:
            other += n
            continue
        rows.append({"month": _data.month_label(int(month_idx)), "n": n})
    if other:
        rows.append({"month": f"other/missing (<{min_cell} combined)", "n": int(other)})
    rows.sort(key=lambda r: -r["n"])
    return {"status": target_status, "n_total": int(len(sub)), "distribution": rows}


def predicted_cum_default(model, pop: pd.DataFrame, horizon_months: int) -> np.ndarray:
    """Per-loan cumulative (competing-risk) default probability from the snapshot through
    `horizon_months`, under `model` -- the same profile/hazard machinery ecl.engine.run uses
    (profile_hazards, marginal_default), just without the staging/EAD/discounting on top."""
    prof = _engine._profiles(pop)
    pop_ids = pop.merge(
        prof[_engine.PROFILE_COLUMNS + ["profile_id"]], on=_engine.PROFILE_COLUMNS, how="left"
    )
    h_default, h_prepay = _engine.profile_hazards(model, prof)
    pd_matrix = _engine.marginal_default(h_default, h_prepay)
    width = pd_matrix.shape[1]
    if horizon_months <= 0 or width == 0:
        return np.zeros(len(pop_ids))
    cum = np.cumsum(pd_matrix[:, : min(horizon_months, width)], axis=1)[:, -1]
    return cum[pop_ids["profile_id"].to_numpy()]


def aligned_observed_distress(base_status_2020, last_pymnt_m_2020, cutoff_m: int) -> np.ndarray:
    """Validator finding C2's aligned-dating proxy: a loan counts as an observed default through
    month M only if its 2020-file status is already charge-off/Default/Late-31-120 AND its 2020
    last payment is dated on or before M - k (the same clock ecl.exits books a default on). A
    loan with no recorded last payment at all (never paid) is treated as already before any
    cutoff -- the same "paid nothing, so dated at its earliest possible basis" reading
    ecl.exits.exit_table's issue-month fallback uses for the charge-off dating basis.
    """
    is_distress = np.isin(np.asarray(base_status_2020), sorted(_y2020.DISTRESS_STATUSES))
    lp = pd.Series(last_pymnt_m_2020).astype("float64").to_numpy()
    within_cutoff = np.isnan(lp) | (lp <= cutoff_m)
    return is_distress & within_cutoff


def aligned_comparison_table(model, merged: pd.DataFrame, k: int,
                              months: tuple = COMPARISON_MONTHS) -> pd.DataFrame:
    """"The 2020 comparison" (v2's own, not frozen): predicted cumulative default (funded-amount
    weighted) vs. the aligned observed distress share, at each of `months`, portfolio-level."""
    base_2020 = merged["base_status_2020"].to_numpy()
    last_pymnt_2020 = merged["last_pymnt_m_2020"]
    funded = merged["funded_amnt"].to_numpy(dtype=float)
    rows = []
    for label in months:
        target_m = _data.month_index(label)
        month_ahead = int(target_m - _data.SNAPSHOT)
        predicted = predicted_cum_default(model, merged, month_ahead)
        pred_pct = 100.0 * float(np.average(predicted, weights=funded))
        cutoff_m = target_m - k
        observed = aligned_observed_distress(base_2020, last_pymnt_2020, cutoff_m)
        obs_pct = 100.0 * float(np.average(observed.astype(float), weights=funded))
        rows.append({
            "target_month": label, "month_ahead": month_ahead,
            "observed_cutoff": _data.month_label(cutoff_m),
            "predicted_pct": pred_pct, "observed_aligned_pct": obs_pct,
            "gap_pp": obs_pct - pred_pct,
        })
    return pd.DataFrame(rows)


def calibration_by_group(model, merged: pd.DataFrame, k: int, group_col: str,
                          horizon_months: int = CALIBRATION_HORIZON_MONTHS,
                          min_cell: int = _publish.MIN_CELL) -> pd.DataFrame:
    """Post-freeze check (b): predicted vs. observed (aligned) cumulative default at
    `horizon_months`, by `group_col` (grade or vintage)."""
    predicted = predicted_cum_default(model, merged, horizon_months)
    cutoff_m = _data.SNAPSHOT + horizon_months - k
    observed = aligned_observed_distress(
        merged["base_status_2020"].to_numpy(), merged["last_pymnt_m_2020"], cutoff_m,
    )
    df = pd.DataFrame({
        group_col: merged[group_col].to_numpy(),
        "funded_amnt": merged["funded_amnt"].to_numpy(dtype=float),
        "predicted": predicted, "observed": observed.astype(float),
    })
    rows = []
    for key, g in df.groupby(group_col):
        if len(g) < min_cell:
            continue
        w = g["funded_amnt"].to_numpy(dtype=float)
        rows.append({
            group_col: key, "n_loans": len(g),
            "predicted_pct": 100.0 * float(np.average(g["predicted"], weights=w)),
            "observed_aligned_pct": 100.0 * float(np.average(g["observed"], weights=w)),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["gap_pp"] = out["observed_aligned_pct"] - out["predicted_pct"]
    return out


def weighted_signed_err_pp(table: pd.DataFrame, exclude_quarter_labels: tuple = ()) -> float:
    """Validator finding M1's fix: signed (not absolute), at-risk-weighted mean
    (predicted_rate - observed_rate) in pp, optionally excluding named quarters."""
    t = table[~table["quarter_label"].isin(exclude_quarter_labels)]
    total_at_risk = float(t["at_risk"].sum())
    if total_at_risk <= 0:
        return float("nan")
    signed = (t["predicted_rate"] - t["observed_rate"]) * 100.0
    return float((signed * t["at_risk"]).sum() / total_at_risk)


def vintage_share(pop: pd.DataFrame, vintages) -> dict:
    """Post-freeze check (d): share of the open book, by count and by funded amount, in
    `vintages`."""
    is_target = pop["vintage"].isin(vintages)
    total_funded = float(pop["funded_amnt"].sum())
    funded = float(pop.loc[is_target, "funded_amnt"].sum())
    return {
        "n_loans": int(is_target.sum()),
        "n_loans_pct": 100.0 * float(is_target.sum()) / len(pop) if len(pop) else float("nan"),
        "funded_amnt_usd": funded,
        "funded_amnt_pct": 100.0 * funded / total_funded if total_funded else float("nan"),
    }


def a13_window_vintage_coverage(cells_macro: pd.DataFrame, vintages, predict_start: int,
                                 predict_end: int) -> dict:
    """Post-freeze check (d): of every loan-month `vintages` ever contributes to the macro cells,
    what share falls inside A13's own prediction window -- i.e. "A13 touches these vintages in
    the aggregate calendar sum", which is a different and weaker claim than "A13 tested these
    vintages' own PD spine the way G1 tests 2014/2015"."""
    sub = cells_macro[cells_macro["vintage"].isin(vintages)]
    total_at_risk = float(sub["at_risk"].sum())
    in_window = sub[(sub["cal_m"] >= predict_start) & (sub["cal_m"] <= predict_end)]
    window_at_risk = float(in_window["at_risk"].sum())
    return {
        "total_at_risk_months": total_at_risk, "in_window_at_risk_months": window_at_risk,
        "in_window_pct": 100.0 * window_at_risk / total_at_risk if total_at_risk else float("nan"),
    }


def post_freeze_checks(k: int, loans_path: str | Path, v2_model_path, v2_asof_result: dict,
                        v2_cells_macro_path, min_cell: int = _publish.MIN_CELL,
                        log: bool = True) -> dict:
    """"The 2020 comparison" (fresh, v2) plus the four post-freeze checks (a)-(d), for v1 AND v2.

    v1's model/cells are always the real, already-committed registered artefacts (never rebuilt
    here, regardless of --limit); v2's are whatever this run just built. The population and 2020
    outcomes are read once and shared by both, so the two sides answer the exact same question
    about the exact same loans -- model vs. model, not model vs. a different sample.
    """
    v1_model = _fit.load_m0()
    v2_model = _fit.load_m0(v2_model_path)

    pop = _y2020.frozen_population(k, loans_path)
    outcomes = read_2020_profile(pop["id"].astype("int64"))
    merged = pop.merge(outcomes, on="id", how="left")
    merged["base_status_2020"] = merged["loan_status"].map(_engine.base_status)

    # --- (0) the 2020 comparison + (b) calibration, v1 and v2 -------------
    comparisons, calibration = {}, {}
    for name, model in (("v1", v1_model), ("v2", v2_model)):
        comparisons[name] = aligned_comparison_table(model, merged, k)
        calibration[name] = {
            "by_grade": calibration_by_group(model, merged, k, "grade", min_cell=min_cell),
            "by_vintage": calibration_by_group(model, merged, k, "vintage", min_cell=min_cell),
        }

    # --- (a) the 2020 file's own as-of month -------------------------------
    date_profile = {
        "current_last_pymnt": date_distribution(
            merged["base_status_2020"], "Current", merged["last_pymnt_m_2020"], min_cell),
        "current_next_pymnt": date_distribution(
            merged["base_status_2020"], "Current", merged["next_pymnt_m_2020"], min_cell),
        "current_last_credit_pull": date_distribution(
            merged["base_status_2020"], "Current", merged["last_credit_pull_m_2020"], min_cell),
        "fully_paid_last_pymnt": date_distribution(
            merged["base_status_2020"], "Fully Paid", merged["last_pymnt_m_2020"], min_cell),
    }

    # --- (c) A13 signed errors, with and without 2019Q1, v1 and v2 --------
    v1_asof_recheck = _asof.run_asof(
        k_arg=k, l2=0.0, report_path=V2_RESULTS_DIR / "asof_v1_recheck.md",
        summary_path=V2_RESULTS_DIR / "asof_v1_recheck.json", log=False,
    )
    asof_signed = {}
    for name, res in (("v1", v1_asof_recheck), ("v2", v2_asof_result)):
        asof_signed[name] = {
            m: {
                "with_2019q1_pp": weighted_signed_err_pp(res["results"][m].table),
                "without_2019q1_pp": weighted_signed_err_pp(
                    res["results"][m].table, exclude_quarter_labels=(M1_SUSPECT_QUARTER,)),
            }
            for m in _asof.MODELS
        }

    # --- (d) coverage -------------------------------------------------------
    cells_macro_v2 = pd.read_parquet(v2_cells_macro_path)
    coverage = {
        "g1_target_vintages": list(_g1.TARGET_VINTAGES),
        "open_book_share_g1_vintages": vintage_share(pop, _g1.TARGET_VINTAGES),
        "open_book_share_2017_2018": vintage_share(pop, (2017, 2018)),
        "a13_window_coverage_2017_2018": a13_window_vintage_coverage(
            cells_macro_v2, (2017, 2018), _asof.PREDICT_START, _asof.PREDICT_END,
        ),
    }

    result = {
        "k": k, "n_loans_frozen": len(merged),
        "comparison_months": list(COMPARISON_MONTHS),
        "comparisons": {n: t.to_dict("records") for n, t in comparisons.items()},
        "calibration": {
            n: {g: t.to_dict("records") for g, t in by.items()} for n, by in calibration.items()
        },
        "date_profile": date_profile,
        "asof_signed_err_pp": asof_signed,
        "coverage": coverage,
        "generated_on": date.today().isoformat(),
    }

    V2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (V2_RESULTS_DIR / "postfreeze.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    _write_postfreeze_report(result)

    if log:
        for name in ("v1", "v2"):
            sep = comparisons[name].iloc[-1]
            _experiments.log_run(
                f"v2 postfreeze {name}", "aligned_gap_pp_sep2020", float(sep["gap_pp"]), "kept",
                notes=f"{name}: aligned (k-dated) observed minus predicted cumulative default, "
                      f"funded-weighted, through Sep-2020 -- predicted {sep['predicted_pct']:.2f}%, "
                      f"observed (cutoff {sep['observed_cutoff']}) {sep['observed_aligned_pct']:.2f}%",
            )
            _experiments.log_run(
                f"v2 postfreeze {name}", "asof_m0_signed_err_pp_without_2019q1",
                asof_signed[name]["M0"]["without_2019q1_pp"], "kept",
                notes=f"{name} M0, A13 signed (predicted-observed) at-risk-weighted mean error, "
                      f"{M1_SUSPECT_QUARTER} excluded (validator finding M1)",
            )
        _experiments.log_run(
            "v2 postfreeze", "open_book_share_2017_2018_pct",
            coverage["open_book_share_2017_2018"]["n_loans_pct"], "kept",
            notes="share (by count) of the 2019-03 open book in vintage 2017/2018 -- neither G1 "
                  "nor A13 tests that vintage's own PD spine directly (validator finding C3)",
        )

    return result


def _fmt_pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}%"


def _write_postfreeze_report(result: dict) -> None:
    lines = [
        "# v2 post-freeze checks: the censor-mode refit vs. the frozen v1 result",
        "",
        f"k={result['k']}, {result['n_loans_frozen']:,} loans (the same frozen population the "
        "2020 test used). v1 is the real, already-committed registered model; v2 is this run's refit under "
        "default_after_snapshot='censor' (validator finding C4). Illustrative, not bookable.",
        "",
        "## (0) The 2020 comparison (aligned, k-dated -- validator finding C2), v1 vs v2",
        "",
        "| series | target month | observed cutoff | predicted % | observed (aligned) % | gap (pp) |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("v1", "v2"):
        for row in result["comparisons"][name]:
            lines.append(
                f"| {name} | {row['target_month']} | {row['observed_cutoff']} | "
                f"{row['predicted_pct']:.2f} | {row['observed_aligned_pct']:.2f} | "
                f"{row['gap_pp']:+.2f} |"
            )
    lines += ["", "## (a) The 2020 file's own as-of month (validator finding C1)", ""]
    for key, prof in result["date_profile"].items():
        lines.append(f"**{key}** (status={prof['status']}, n={prof['n_total']:,}):")
        for row in prof["distribution"][:6]:
            lines.append(f"  - {row['month']}: {row['n']:,}")
        lines.append("")
    lines += ["## (b) Pre-COVID calibration: predicted vs. observed 12-month default, "
              "by grade and by vintage", ""]
    for name in ("v1", "v2"):
        for group in ("by_grade", "by_vintage"):
            lines.append(f"**{name}, {group}**:")
            lines += ["| group | n_loans | predicted % | observed (aligned) % | gap (pp) |",
                     "|---|---|---|---|---|"]
            for row in result["calibration"][name][group]:
                key = next(k2 for k2 in row if k2 not in
                          ("n_loans", "predicted_pct", "observed_aligned_pct", "gap_pp"))
                lines.append(
                    f"| {row[key]} | {row['n_loans']:,} | {row['predicted_pct']:.2f} | "
                    f"{row['observed_aligned_pct']:.2f} | {row['gap_pp']:+.2f} |"
                )
            lines.append("")
    lines += ["## (c) A13 signed error (predicted - observed), with and without "
              f"{M1_SUSPECT_QUARTER} (validator finding M1)", "",
              "| series | model | with 2019Q1 (pp) | without 2019Q1 (pp) |",
              "|---|---|---|---|"]
    for name in ("v1", "v2"):
        for m in ("M0", "M2", "M3"):
            e = result["asof_signed_err_pp"][name][m]
            lines.append(
                f"| {name} | {m} | {e['with_2019q1_pp']:+.3f} | {e['without_2019q1_pp']:+.3f} |"
            )
    lines += ["", "## (d) Coverage: how much of the open book G1/A13 ever tested "
              "(validator finding C3)", "",
              f"G1 tests only vintages {result['coverage']['g1_target_vintages']}, 36-month term. "
              f"Share of the open book in those vintages: "
              f"{_fmt_pct(result['coverage']['open_book_share_g1_vintages']['n_loans_pct'])} "
              "by count.",
              f"Share of the open book in vintage 2017/2018 (the book's actual majority): "
              f"{_fmt_pct(result['coverage']['open_book_share_2017_2018']['n_loans_pct'])} by "
              "count, "
              f"{_fmt_pct(result['coverage']['open_book_share_2017_2018']['funded_amnt_pct'])} by "
              "funded amount -- G1 never tests this vintage's own PD spine.",
              f"A13's calendar prediction window covers "
              f"{_fmt_pct(result['coverage']['a13_window_coverage_2017_2018']['in_window_pct'])} "
              "of vintage 2017/2018's loan-months in the aggregate portfolio sum -- a weaker claim "
              "than a vintage-specific backtest (A13 is not split by vintage).",
              "",
              f"Written by `python -m ecl.v2 run` on {result['generated_on']}.", ""]
    out = V2_RESULTS_DIR / "postfreeze.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def run(limit: int | None = None, k_arg: str = "auto", l2: float = 0.0,
        loans_path: str | Path = LOANS_PATH, repo: str | Path = ".") -> dict:
    """The whole v2 pipeline: rebuild cells (censor), refit M0, re-run G1/A13/engine against the
    refit, then the 2020 comparison + the four post-freeze checks for v1 AND v2.

    `limit`, if given, is a smoke test (it does not run the full job):
    samples `limit` loans uniformly before anything else runs, relaxes the 100-loan publish floor
    to 1 (a tiny sample cannot clear it and should not raise for that reason),
    and logs v2_smoke_ok=1 once every step below has completed without error. G1's own data
    requirement (default events for 2014 AND 2015, 36-month, ages [k,12]) can still fail to be
    met on a small enough sample; that failure is caught and disclosed rather than treated as a
    smoke failure, because it is a property of the sample size, not of this module's code.
    """
    _gate.require_preregistered(repo)
    k = _fit._resolve_k(k_arg)
    min_cell = 1 if limit is not None else _publish.MIN_CELL

    V2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    V2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_loans_path = str(loans_path)
    if limit is not None:
        sample_path = V2_DATA_DIR / f"_smoke_loans_sample_{int(limit)}.parquet"
        _sample_loans_path(loans_path, limit, sample_path)
        run_loans_path = str(sample_path)
        print(f"v2 smoke mode: sampled {limit} loans from {loans_path} -> {sample_path}")

    built = build_cells_v2(k, run_loans_path)
    fitted = fit_model_v2(k, built["cells_m0"], l2=l2, repo=repo)
    model_path = fitted["model_path"]

    g1_error = None
    try:
        run_g1_v2(k, model_path, built["cells_m0_path"], l2=l2, min_cell=min_cell)
    except Exception as exc:
        g1_error = f"{type(exc).__name__}: {exc}"
        print(f"v2 G1 skipped (insufficient data for this sample): {g1_error}")

    asof_result = run_asof_v2(
        k, built["cells_m0_path"], built["cells_macro_path"], l2=l2, min_cell=min_cell,
    )
    engine_summary = run_engine_v2(k, model_path, loans_path=run_loans_path, min_cell=min_cell)
    postfreeze = post_freeze_checks(
        k, run_loans_path, model_path, asof_result, built["cells_macro_path"], min_cell=min_cell,
    )

    if limit is not None:
        note = "cells rebuilt (censor), M0 refit, A13 + engine re-run, post-freeze checks computed"
        if g1_error:
            note += f"; G1 skipped on this sample ({g1_error})"
        else:
            note += "; G1 completed too"
        _experiments.log_run(
            "v2 smoke", "v2_smoke_ok", 1, "kept",
            notes=f"python -m ecl.v2 run --limit {limit}: {note}",
        )

    return {
        "k": k, "limit": limit, "model_path": str(model_path),
        "asof": asof_result, "engine": engine_summary, "postfreeze": postfreeze,
        "g1_error": g1_error,
    }


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.v2",
        description="Rebuild cells under default_after_snapshot='censor', refit M0, "
                    "re-run G1/A13/engine, and the 2020 comparison + post-freeze checks.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the whole v2 pipeline")
    r.add_argument("--limit", type=int, default=None,
                   help="smoke test on a uniform random sample of this many loans (does not run "
                        "the full job)")
    r.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    r.add_argument("--l2", type=float, default=0.0, help="ridge penalty on every dummy (default 0)")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run(limit=args.limit, k_arg=args.k, l2=args.l2)


if __name__ == "__main__":
    main()
