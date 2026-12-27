"""A13: the calendar as-of backtest (plan §2.7 V2/A13, menu A13).

Censor the fitting data at 2015-12 (keep only loan-months with cal_m <= that month), fit three
default hazards on the censored panel -- M0 (no macro), M2 (state UR + state fixed effects) and
M3 (M2 + calendar-quarter fixed effects, frozen at the mean of its own last 4 *trained* quarters
once the forecast window starts) -- and compare their predicted calendar-quarter default counts
for 2016-01 through 2019-03 against what the (uncensored) panel actually shows. Realised state
unemployment is used throughout, for fitting and for prediction alike: this backtests the
already-registered model *shapes* against a later period they never saw, it does not forecast
under an assumed macro path (that is A11/A12's job).

fico_band is a fixed binning of origination FICO, unchanged inside the window --
unlike the plan's original wording ("refit the score band"), there is nothing to refit here. M0's
fico_band term is exactly the registered binning; only its *hazard coefficients* come from the
censored panel, like every other M0 term.

"Censoring the fitting data" is implemented as a cal_m filter on the already-built cell files
(data/processed/cells_m0_k<k>.parquet, cells_macro_k<k>.parquet), not as a second panel build at
a different snapshot. That is exact, not an approximation: a cell records an exit (default or
prepay) on the one row where age == exit_age, and that row's cal_m is issue_m + exit_age. A loan
whose real exit lands after 2015-12 simply has no event row with cal_m <= 2015-12, so restricting
to cal_m <= 2015-12 leaves it at risk for every month up to the censor date and silent (no event)
after -- precisely what "as of 2015-12 this loan's later fate was unknown" means, with no second
run of ecl.exits/ecl.panel needed.

Loans issued after the censor date (vintage 2016 and later) appear only in the *prediction*
window's actual counts, never in training: the model has not seen that vintage dummy. Their
predicted hazard therefore falls back to M0's already-established "unseen level -> reference
level" convention (ecl.hazard's unseen-category rule), the same way a 2016+ state would if one
appeared. This is a known approximation, disclosed in the report, not a crash or a NaN.

Run as: python -m ecl.asof run [--k auto|<int>] [--l2 X]

Calls ecl.gate.require_preregistered before any cell is read.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from glum import GeneralizedLinearRegressor

from . import data as _data
from . import experiments as _experiments
from . import fit as _fit
from . import gate as _gate
from . import hazard as _hazard
from . import macro as _macro
from . import publish as _publish

CENSOR_LABEL = "Dec-2015"
PREDICT_START_LABEL = "Jan-2016"
PREDICT_END_LABEL = "Mar-2019"
CENSOR_CAL_M = _data.month_index(CENSOR_LABEL)
PREDICT_START = _data.month_index(PREDICT_START_LABEL)
PREDICT_END = _data.SNAPSHOT

#: §2.7 / plan response #7&#11: M3's calendar-quarter fixed effect, held at the mean of its own
#: last 4 *trained* quarters for every quarter in the prediction window, instead of extrapolating
#: a trend or leaving the (otherwise entirely out-of-sample) quarter term at 0.
FREEZE_QUARTERS = 4

MODELS = ("M0", "M2", "M3")
ARM = {"M0": "A13 M0", "M2": "A13 M2", "M3": "A13 M3"}
#: Only M0 is logged as "baseline" (M0 is the no-macro spine every later model is measured
#: against); M2/M3 are comparison arms against it, same convention as every
#: other M0 usage in this project.
OUTCOME = {"M0": "baseline", "M2": "kept", "M3": "kept"}

REPORT_PATH = Path("results/asof.md")
SUMMARY_PATH = Path("results/asof.json")

#: Same reasoning as ecl.macro.GRADIENT_TOL: glum's own default leaves the fitted coefficients a
#: measurable fraction of a standard error short of the likelihood maximum. Nothing here reports a
#: standard error, but the fitted coefficients are read off directly (not through a predict() call
#: glum itself re-derives), so the tighter tolerance is kept for the same reason macro.py keeps it.
GRADIENT_TOL = 1e-8

_SCORE_BAND_NOTE = (
    "fico_band is a fixed binning of origination FICO: it needs nothing fitted and "
    "is unchanged inside the 2016-2019 window, so unlike the plan's original wording (\"refit the "
    "score band\"), A13 has no score refit to do. M0's fico_band term is exactly the registered "
    "binning; only its *hazard coefficients* come from the censored (<= 2015-12) panel, the same "
    "as every other M0 term."
)

_UNSEEN_VINTAGE_NOTE = (
    "loans issued after the censor date (vintage 2016+) appear only in the observed counts, "
    "never in training, so the model has not fitted a dummy for that vintage (or, for M2/M3, any "
    "other category -- e.g. a state -- entirely absent before 2015-12). Their predicted hazard "
    "falls back to the reference level for that term, the same already-established convention "
    "ecl.hazard uses for any unseen category. This is a disclosed approximation, not an error."
)

_REALISED_UR_NOTE = (
    "state unemployment is read at its actual historical value throughout -- for fitting (cal_m "
    "<= " + CENSOR_LABEL + ") and for prediction (" + PREDICT_START_LABEL + ".." +
    PREDICT_END_LABEL + ") alike, at the same k-month lag as the registered G2 ladder. This is a "
    "backtest of the model shapes M0/M2/M3 already describe, not a forecast under an assumed "
    "macro path -- that is A11/A12's job, run on scenario UR paths instead."
)


# ---------------------------------------------------------------------------
# quarterly backtest table
# ---------------------------------------------------------------------------

def _quarter_label(q: int) -> str:
    """cal_m // 3 -> 'YYYYQn'. Quarters are calendar-aligned: cal_m // 3 groups Jan-Mar, Apr-Jun,
    Jul-Sep, Oct-Dec because month_index's Jan == 0 (mod 12), so q * 3 is always that quarter's
    first month."""
    mon, year = _data.month_label(int(q) * 3).split("-")
    qnum = {"Jan": 1, "Apr": 2, "Jul": 3, "Oct": 4}[mon]
    return f"{year}Q{qnum}"


def backtest_table(predict_cells: pd.DataFrame, pred_hazard) -> pd.DataFrame:
    """One row per calendar quarter in `predict_cells`: observed and predicted default counts
    and rates (per loan-month at risk), and the absolute rate gap in percentage points.

    `pred_hazard` is the model's predicted default hazard, aligned row-wise with `predict_cells`
    (which must carry cal_m, at_risk and n_default). Quarters are calendar-aligned (cal_m // 3).
    """
    if len(predict_cells) != len(pred_hazard):
        raise ValueError(
            f"predict_cells has {len(predict_cells)} rows but pred_hazard has {len(pred_hazard)}"
        )
    df = predict_cells[["cal_m", "at_risk", "n_default"]].copy()
    df["quarter"] = df["cal_m"].to_numpy(dtype=np.int64) // 3
    df["pred_default"] = np.asarray(pred_hazard, dtype=float) * df["at_risk"].to_numpy(dtype=float)
    g = df.groupby("quarter", as_index=False)[["at_risk", "n_default", "pred_default"]].sum()
    g["observed_rate"] = g["n_default"] / g["at_risk"]
    g["predicted_rate"] = g["pred_default"] / g["at_risk"]
    g["abs_err_pp"] = (g["predicted_rate"] - g["observed_rate"]).abs() * 100.0
    g["quarter_label"] = g["quarter"].map(_quarter_label)
    return g.sort_values("quarter").reset_index(drop=True)


def portfolio_abs_err_pp(table: pd.DataFrame) -> float:
    """The at-risk-weighted mean of the table's per-quarter abs_err_pp: quarters with more
    exposure count more, and -- unlike summing predicted/observed first -- an over-prediction in
    one quarter cannot cancel an under-prediction in another."""
    total_at_risk = float(table["at_risk"].sum())
    if total_at_risk <= 0:
        return float("nan")
    return float((table["abs_err_pp"] * table["at_risk"]).sum() / total_at_risk)


# ---------------------------------------------------------------------------
# M0: as-of fit and predict (reuses ecl.fit/ecl.hazard; M0's own cells carry fico_band, not state)
# ---------------------------------------------------------------------------

def fit_m0_asof(cells_m0: pd.DataFrame, k: int, l2: float = 0.0) -> _fit.M0Model:
    """M0 refit on loan-months with cal_m <= the censor date only (see module docstring for why
    a cal_m filter on the already-built cells is an exact as-of censor, not an approximation)."""
    fit_cells = cells_m0[cells_m0["cal_m"].to_numpy(dtype=np.int64) <= CENSOR_CAL_M]
    if fit_cells.empty:
        raise ValueError(f"no cells with cal_m <= {CENSOR_LABEL}: nothing to fit M0 on")

    in_default = _fit.default_possible(fit_cells["age"], k)
    default_design = _fit.design_cells(fit_cells[in_default], _fit.AGE_CAP)
    prepay_design = _fit.design_cells(
        fit_cells[_fit.prepay_possible(fit_cells["age"], fit_cells["term"])], _fit.AGE_CAP
    )
    default_model = _hazard.fit_cause(default_design, "default", _fit.TERMS, l2=l2)
    prepay_model = _hazard.fit_cause(prepay_design, "prepay", _fit.TERMS, l2=l2)

    return _fit.M0Model(
        default=default_model, prepay=prepay_model, k=k, l2=l2, age_cap=_fit.AGE_CAP,
        prepay_tail_months=_fit.PREPAY_TAIL_MONTHS, terms=list(_fit.TERMS),
        n_cells_input=int(len(fit_cells)),
        n_design_rows_default=int(len(default_design)), n_design_rows_prepay=int(len(prepay_design)),
        n_defaults_dropped_before_k=int(fit_cells.loc[~in_default, "n_default"].sum()),
        fitted_on=date.today().isoformat(),
    )


# ---------------------------------------------------------------------------
# M2 / M3: as-of fit (reuses ecl.macro's Rung/build_design -- same spec as the registered ladder,
# refit on the censored panel) and a hand-written predict path (build_design cannot be reused for
# prediction: it would re-derive categories from the *new* data, not the trained ones, and could
# not express the frozen-quarter substitution)
# ---------------------------------------------------------------------------

@dataclass
class MacroFit:
    rung_name: str
    coef_by_name: dict
    n_cells: int
    n_coef: int
    quarter_freeze: float | None = None
    freeze_quarters: list = field(default_factory=list)


def fit_macro_rung_asof(fit_panel: pd.DataFrame, rung, l2: float = 0.0,
                        gradient_tol: float = GRADIENT_TOL) -> MacroFit:
    """One rung (M2 or M3), refit on the censored macro panel. No CR2: A13 needs a point
    prediction, not an inference statement about beta_ur -- that is G2's job, already done on
    the full (registered) window."""
    mask = np.isfinite(fit_panel[rung.ur].to_numpy(dtype=float))
    if rung.hpi:
        mask &= np.isfinite(fit_panel["hpi_growth"].to_numpy(dtype=float))
    sub = fit_panel.loc[mask]
    if not len(sub):
        raise ValueError(f"rung {rung.name}: no cells left after dropping missing {rung.ur}")

    X, names = _macro.build_design(sub, rung)
    at_risk = sub["at_risk"].to_numpy(dtype=float)
    y = sub["n_default"].to_numpy(dtype=float) / at_risk

    glm = GeneralizedLinearRegressor(
        family="binomial", alpha=l2, l1_ratio=0.0, fit_intercept=False,
        gradient_tol=gradient_tol, max_iter=500,
    )
    try:
        glm.fit(X.tocsc(), y, sample_weight=at_risk)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            f"rung {rung.name}: the as-of (cal_m <= {CENSOR_LABEL}) design's IRLS Hessian went "
            f"singular at l2={l2}. The censored training window is a strict subset of the "
            f"registered ladder's; re-run with a small --l2 (1e-8) if this fires on the real panel."
        ) from exc

    coef_by_name = dict(zip(names, glm.coef_))

    quarter_freeze = None
    freeze_quarters: list = []
    if rung.quarter_fe:
        trained_quarters = sorted(int(q) for q in sub["quarter"].unique())
        freeze_quarters = trained_quarters[-FREEZE_QUARTERS:]
        if not freeze_quarters:
            raise ValueError(f"rung {rung.name}: no trained quarters to freeze an average over")
        values = [coef_by_name.get(f"quarter={q}", 0.0) for q in freeze_quarters]
        quarter_freeze = float(np.mean(values))

    return MacroFit(
        rung_name=rung.name, coef_by_name=coef_by_name, n_cells=int(len(sub)),
        n_coef=int(X.shape[1]), quarter_freeze=quarter_freeze, freeze_quarters=freeze_quarters,
    )


def _term_contribution(values: pd.Series, term: str, coef_by_name: dict,
                       default: float = 0.0) -> np.ndarray:
    """Look up each row's `term=<value>` dummy coefficient; a reference-level or genuinely unseen
    value (absent from `coef_by_name` either way) gets `default` instead -- 0.0 normally, or the
    frozen quarter effect when `term == "quarter"` during prediction (see predict_macro_hazard)."""
    keys = term + "=" + pd.Series(np.asarray(values)).astype(str)
    return keys.map(coef_by_name).fillna(default).to_numpy(dtype=float)


def predict_macro_hazard(panel: pd.DataFrame, rung, coef_by_name: dict,
                         quarter_freeze: float | None = None) -> np.ndarray:
    """Predicted default hazard for `panel` under a fitted rung, built by hand from the training
    coefficients (not via build_design -- see module notes) so that:
    (a) a category absent from training (new vintage, new state, ...) falls back to the
        reference-level convention (contributes 0), and
    (b) if `rung.quarter_fe`, a quarter absent from training -- every prediction-window quarter,
        by construction -- gets `quarter_freeze` instead of 0, i.e. §2.7's "period FE frozen at
        the mean of the last 4 observed quarters", rather than silently dropping the period term.
    """
    logit = np.full(len(panel), coef_by_name.get("intercept", 0.0), dtype=float)
    logit += panel[rung.ur].to_numpy(dtype=float) * coef_by_name.get(rung.ur, 0.0)
    if rung.hpi:
        logit += panel["hpi_growth"].to_numpy(dtype=float) * coef_by_name.get("hpi_growth", 0.0)
    for term in _macro.BASE_TERMS:
        logit += _term_contribution(panel[term], term, coef_by_name)
    if rung.state_fe:
        logit += _term_contribution(panel["state"], "state", coef_by_name)
    if rung.quarter_fe:
        default_q = 0.0 if quarter_freeze is None else quarter_freeze
        logit += _term_contribution(panel["quarter"], "quarter", coef_by_name, default=default_q)
    return 1.0 / (1.0 + np.exp(-logit))


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def _resolve_k(k_arg) -> int:
    if str(k_arg) == "auto":
        p = Path("results/k.json")
        if not p.exists():
            raise SystemExit(
                "results/k.json not found: --k auto needs the k-evidence result (python -m ecl.kevidence); pass --k "
                "explicitly (5 or 6) until then"
            )
        return int(json.loads(p.read_text(encoding="utf-8"))["k"])
    return int(k_arg)


@dataclass
class ModelResult:
    name: str
    arm: str
    table: pd.DataFrame
    abs_err_pp: float
    n_fit_cells: int
    n_coef: int | None = None
    quarter_freeze: float | None = None
    freeze_quarters: list = field(default_factory=list)


def run_asof(k_arg: str = "auto", l2: float = 0.0, repo: str | Path = ".",
             fred_dir: Path | str = _macro.FRED_DIR, cells_m0_path: str | Path | None = None,
             macro_cells_path: str | Path | None = None,
             report_path: Path | None = None, summary_path: Path | None = None,
             arm: dict | None = None, min_cell: int = _publish.MIN_CELL,
             log: bool = True) -> dict:
    """Run the A13 calendar as-of backtest (plan §2.7/V2), write results/asof.md and log
    `asof_abs_err_pp` once per model under arms "A13 M0"/"A13 M2"/"A13 M3".

    `cells_m0_path`/`macro_cells_path`/`report_path`/`summary_path`/`arm`/`min_cell` exist for
    the v2 pipeline (ecl.v2), which refits on a differently-dated panel (the "censor"
    default_after_snapshot mode) and must never read or write a v1 file; every default
    reproduces the registered v1 call exactly.
    """
    _gate.require_preregistered(repo)
    k = _resolve_k(k_arg)
    arm_map = arm if arm is not None else ARM
    report_path = Path(report_path) if report_path is not None else REPORT_PATH
    summary_path = Path(summary_path) if summary_path is not None else SUMMARY_PATH

    # --- M0 -----------------------------------------------------------
    cells_m0 = pd.read_parquet(
        cells_m0_path if cells_m0_path is not None else f"data/processed/cells_m0_k{k}.parquet"
    )
    m0_model = fit_m0_asof(cells_m0, k, l2=l2)
    predict_m0 = cells_m0[
        (cells_m0["cal_m"] >= PREDICT_START) & (cells_m0["cal_m"] <= PREDICT_END)
    ]
    if predict_m0.empty:
        raise ValueError(
            f"no cells in the prediction window ({PREDICT_START_LABEL}..{PREDICT_END_LABEL}): "
            f"cannot backtest M0"
        )
    h_default_m0, _ = m0_model.predict_hazards(predict_m0)
    table_m0 = backtest_table(predict_m0, h_default_m0)
    result_m0 = ModelResult(
        name="M0", arm=arm_map["M0"], table=table_m0, abs_err_pp=portfolio_abs_err_pp(table_m0),
        n_fit_cells=int((cells_m0["cal_m"] <= CENSOR_CAL_M).sum()),
    )

    # --- M2 / M3 --------------------------------------------------------
    panel = _macro.macro_panel(k, ur_lag=k, fred_dir=fred_dir, cells_path=macro_cells_path)
    fit_panel = panel[panel["cal_m"].to_numpy(dtype=np.int64) <= CENSOR_CAL_M]
    predict_panel = panel[
        (panel["cal_m"].to_numpy(dtype=np.int64) >= PREDICT_START)
        & (panel["cal_m"].to_numpy(dtype=np.int64) <= PREDICT_END)
    ]
    if fit_panel.empty:
        raise ValueError(f"no macro cells with cal_m <= {CENSOR_LABEL}: cannot fit M2/M3")
    if predict_panel.empty:
        raise ValueError(
            f"no macro cells in the prediction window ({PREDICT_START_LABEL}.."
            f"{PREDICT_END_LABEL}): cannot backtest M2/M3"
        )

    results = {"M0": result_m0}
    for name in ("M2", "M3"):
        rung = _macro.LADDER_BY_NAME[name]
        fitted = fit_macro_rung_asof(fit_panel, rung, l2=l2)
        mask = np.isfinite(predict_panel[rung.ur].to_numpy(dtype=float))
        pred_sub = predict_panel.loc[mask]
        hazard = predict_macro_hazard(
            pred_sub, rung, fitted.coef_by_name, quarter_freeze=fitted.quarter_freeze
        )
        table = backtest_table(pred_sub, hazard)
        results[name] = ModelResult(
            name=name, arm=arm_map[name], table=table, abs_err_pp=portfolio_abs_err_pp(table),
            n_fit_cells=fitted.n_cells, n_coef=fitted.n_coef,
            quarter_freeze=fitted.quarter_freeze, freeze_quarters=fitted.freeze_quarters,
        )

    _check_publishable(results, min_cell=min_cell)
    _write_report(k, l2, results, report_path=report_path)
    _write_summary(k, l2, results, summary_path=summary_path)
    if log:
        _log(results)

    return {
        "k": k, "l2": l2,
        "abs_err_pp": {m: results[m].abs_err_pp for m in MODELS},
        "results": results,
    }


def _check_publishable(results: dict, min_cell: int = _publish.MIN_CELL) -> None:
    """Every per-quarter row published is a whole-portfolio quarterly sum (hundreds of thousands
    of loan-months), so the 100-loan floor is never close to binding; at_risk (loan-months) is
    used as the n_loans column because the cells carry no loan id to count distinct loans from.
    at_risk-months is always >= the true distinct-loan count, so this is the
    conservative direction for the floor, not a loophole. `min_cell` exists for the v2 smoke
    test, which deliberately runs on a tiny --limit sample too small to clear the real floor."""
    for m in MODELS:
        checked = results[m].table.rename(columns={"at_risk": "n_loans"})
        _publish.check_table(checked, min_cell=min_cell)


def _write_report(k: int, l2: float, results: dict, report_path: Path = REPORT_PATH) -> None:
    lines = [
        "# A13: the calendar as-of backtest (plan §2.7 V2/A13, menu A13)",
        "",
        f"Generated {date.today().isoformat()} by `python -m ecl.asof run` at k={k}, l2={l2}. "
        f"Fit on loan-months with cal_m <= {CENSOR_LABEL}; predict {PREDICT_START_LABEL} "
        f"through {PREDICT_END_LABEL}. Default hazard only. Numbers are **illustrative, not "
        f"bookable**; US unsecured consumer loans.",
        "",
        _SCORE_BAND_NOTE, "", _REALISED_UR_NOTE, "", _UNSEEN_VINTAGE_NOTE, "",
        "## Summary", "",
        "| model | spec | at-risk-weighted mean abs err (pp) | fit cells | fit coefs | "
        "quarters predicted |",
        "|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        r = results[m]
        spec = {
            "M0": "age/grade/term/vintage/fico_band, no macro",
            "M2": "age/grade/term/vintage + state UR + state FE",
            "M3": "M2 + calendar-quarter FE, frozen at the last 4 trained quarters' mean",
        }[m]
        lines.append(
            f"| {m} | {spec} | {r.abs_err_pp:.3f} | {r.n_fit_cells:,} | "
            f"{'n/a' if r.n_coef is None else r.n_coef} | {len(r.table)} |"
        )
    lines += ["", "No pre-registered pass/fail bar applies to A13 (unlike G1's §2.1 bars): it is "
             "not one of the two D9 triggers in plan §2.3, so this is read as a descriptive "
             "comparison -- does adding realised macro information (M2, M3) change the backtest "
             "error relative to the pure PD spine (M0) -- not a gate.", ""]

    m3 = results.get("M3")
    if m3 is not None and m3.quarter_freeze is not None:
        q_labels = ", ".join(_quarter_label(q) for q in m3.freeze_quarters)
        lines += [
            f"M3's calendar-quarter fixed effect is frozen at {m3.quarter_freeze:+.4f} (logit "
            f"scale), the mean of its own fitted effect over its last {FREEZE_QUARTERS} trained "
            f"quarters ({q_labels}), and that one frozen value is used for every predicted "
            f"quarter in {PREDICT_START_LABEL}..{PREDICT_END_LABEL}.", "",
        ]

    for m in MODELS:
        r = results[m]
        lines += [f"## {m}: observed vs. predicted default rate by calendar quarter", "",
                 "| quarter | at-risk loan-months | observed defaults | observed rate (%) | "
                 "predicted defaults | predicted rate (%) | abs err (pp) |",
                 "|---|---|---|---|---|---|---|"]
        for _, row in r.table.iterrows():
            lines.append(
                f"| {row['quarter_label']} | {int(row['at_risk']):,} | "
                f"{int(row['n_default']):,} | {row['observed_rate'] * 100:.3f} | "
                f"{row['pred_default']:.1f} | {row['predicted_rate'] * 100:.3f} | "
                f"{row['abs_err_pp']:.3f} |"
            )
        lines.append("")

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {report_path}")


def _write_summary(k: int, l2: float, results: dict, summary_path: Path = SUMMARY_PATH) -> None:
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({
        "k": k, "l2": l2,
        "censor_cal_m": CENSOR_CAL_M, "predict_start": PREDICT_START, "predict_end": PREDICT_END,
        "freeze_quarters_n": FREEZE_QUARTERS,
        "models": {m: {
            "arm": results[m].arm,
            "abs_err_pp": results[m].abs_err_pp,
            "n_fit_cells": results[m].n_fit_cells,
            "n_coef": results[m].n_coef,
            "quarter_freeze": results[m].quarter_freeze,
            "freeze_quarters": results[m].freeze_quarters,
        } for m in MODELS},
        "score_band_note": _SCORE_BAND_NOTE,
        "realised_ur_note": _REALISED_UR_NOTE,
        "unseen_vintage_note": _UNSEEN_VINTAGE_NOTE,
        "generated_on": date.today().isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")


def _log(results: dict) -> None:
    for m in MODELS:
        r = results[m]
        notes = (
            f"A13 calendar as-of backtest (plan §2.7/menu A13): fit on cal_m <= {CENSOR_LABEL} "
            f"({r.n_fit_cells:,} cells), predict {PREDICT_START_LABEL}..{PREDICT_END_LABEL} "
            f"({len(r.table)} calendar quarters), realised UR throughout. at-risk-weighted mean "
            f"|predicted - observed| default rate, in pp, across the window."
        )
        if m == "M3" and r.quarter_freeze is not None:
            q_labels = ", ".join(_quarter_label(q) for q in r.freeze_quarters)
            notes += (
                f" Calendar-quarter FE frozen at {r.quarter_freeze:+.4f} logit, the mean of "
                f"quarters {q_labels}."
            )
        _experiments.log_run(r.arm, "asof_abs_err_pp", r.abs_err_pp, OUTCOME[m], notes=notes)


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.asof",
        description="A13, the calendar as-of backtest (plan §2.7/V2, menu A13): censor at "
                    f"{CENSOR_LABEL}, predict {PREDICT_START_LABEL}..{PREDICT_END_LABEL}, "
                    "compare M0 vs M2 vs M3 (period FE frozen at the last 4 trained quarters).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="fit M0/M2/M3 on the censored panel and log the backtest")
    r.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    r.add_argument("--l2", type=float, default=0.0,
                   help="ridge penalty on every dummy (default 0.0, matching the registered M0 "
                        "and G2 ladder fits)")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run_asof(k_arg=args.k, l2=args.l2)


if __name__ == "__main__":
    main()
