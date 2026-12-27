"""Aalen-Johansen competing-risk benchmark (plan §2.1): the default/prepay cumulative incidence
fit with no model -- the pre-fit benchmark every hazard model is compared against.
1-KM on default alone is biased wherever prepayment is common, because it treats
prepaid loans as if they could still default; Aalen-Johansen is the correct version of the
benchmark the plan calls "KM".

Run as: python -m ecl.km by-group
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiments as _experiments
from . import publish as _publish

TARGET_MONTHS = (12, 24, 36, 60)
ONE_GRADE_FOR_COMPARISON = "C"


def aalen_johansen(at_risk, n_default, n_prepay) -> dict:
    """Discrete-time Aalen-Johansen cumulative incidence for two competing causes.

    at_risk/n_default/n_prepay are one value per age, starting at age 1, ages assumed
    contiguous and increasing. Returns cif_default, cif_prepay (cumulative incidence of each
    cause) and surv (probability of still being event-free), one value per age.
    """
    at_risk = np.asarray(at_risk, dtype=float)
    n_default = np.asarray(n_default, dtype=float)
    n_prepay = np.asarray(n_prepay, dtype=float)
    h_default = np.divide(n_default, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)
    h_prepay = np.divide(n_prepay, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)
    retention = 1.0 - h_default - h_prepay
    surv = np.cumprod(retention)
    surv_prior = np.concatenate(([1.0], surv[:-1]))
    cif_default = np.cumsum(surv_prior * h_default)
    cif_prepay = np.cumsum(surv_prior * h_prepay)
    return {"cif_default": cif_default, "cif_prepay": cif_prepay, "surv": surv}


def one_minus_km_default(at_risk, n_default) -> np.ndarray:
    """1 - Kaplan-Meier on default alone, treating every other exit (prepay, censoring) as
    censoring. Biased high wherever prepayment is common -- kept only so
    by-group's report can show, for one grade, how far it diverges from aalen_johansen."""
    at_risk = np.asarray(at_risk, dtype=float)
    n_default = np.asarray(n_default, dtype=float)
    h_default = np.divide(n_default, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0)
    surv = np.cumprod(1.0 - h_default)
    return 1.0 - surv


def _resolve_k() -> int:
    path = Path("results/k.json")
    if not path.exists():
        raise SystemExit("results/k.json not found: run the k-evidence step (python -m ecl.kevidence) first")
    return int(json.loads(path.read_text(encoding="utf-8"))["k"])


def _curve(sub: pd.DataFrame) -> dict:
    sub = sub.sort_values("age")
    return aalen_johansen(sub["at_risk"].to_numpy(), sub["n_default"].to_numpy(), sub["n_prepay"].to_numpy())


def by_group(cells: pd.DataFrame) -> pd.DataFrame:
    """Cumulative incidence of default and prepay by grade x vintage x term, at the standard
    reporting horizons (12/24/36m, plus 60m for 60-month loans), from loan-month cells (summed
    here over fico_band and cal_m, which cells_m0 carries but this report does not split on)."""
    g = (
        cells.groupby(["grade", "term", "vintage", "age"], as_index=False)[
            ["at_risk", "n_default", "n_prepay"]
        ].sum()
    )
    rows = []
    for (grade, term, vintage), sub in g.groupby(["grade", "term", "vintage"]):
        sub = sub.sort_values("age")
        ages = sub["age"].to_numpy()
        curve = _curve(sub)
        n_loans = int(sub["at_risk"].to_numpy()[0])
        for month in TARGET_MONTHS:
            if month > term:
                continue
            idx = int(np.searchsorted(ages, month))
            if idx >= len(ages) or ages[idx] != month:
                continue
            rows.append({
                "grade": grade, "term": int(term), "vintage": int(vintage), "month": month,
                "cif_default": float(curve["cif_default"][idx]),
                "cif_prepay": float(curve["cif_prepay"][idx]),
                "n_loans": n_loans,
            })
    return pd.DataFrame(rows)


def _portfolio_aj_cif_default(cells: pd.DataFrame, term: int, vintage: int, month: int) -> float | None:
    sub = (
        cells[(cells["term"] == term) & (cells["vintage"] == vintage)]
        .groupby("age", as_index=False)[["at_risk", "n_default", "n_prepay"]]
        .sum()
        .sort_values("age")
    )
    if sub.empty:
        return None
    ages = sub["age"].to_numpy()
    idx = int(np.searchsorted(ages, month))
    if idx >= len(ages) or ages[idx] != month:
        return None
    return float(_curve(sub)["cif_default"][idx])


def _compare_one_grade(cells: pd.DataFrame, grade: str) -> pd.DataFrame:
    """AJ vs naive 1-KM for one grade (summed over term/vintage, i.e. portfolio level within the
    grade), so the size of the competing-risk bias is visible, not just asserted."""
    sub = (
        cells[cells["grade"] == grade]
        .groupby("age", as_index=False)[["at_risk", "n_default", "n_prepay"]]
        .sum()
        .sort_values("age")
    )
    if sub.empty:
        return pd.DataFrame()
    ages = sub["age"].to_numpy()
    aj = _curve(sub)
    naive = one_minus_km_default(sub["at_risk"].to_numpy(), sub["n_default"].to_numpy())
    n_loans = int(sub["at_risk"].to_numpy()[0])
    rows = []
    for month in TARGET_MONTHS:
        idx = int(np.searchsorted(ages, month))
        if idx >= len(ages) or ages[idx] != month:
            continue
        cif_aj = float(aj["cif_default"][idx])
        cif_naive = float(naive[idx])
        rows.append({
            "grade": grade, "month": month,
            "cif_default_aj": cif_aj,
            "cif_default_naive_1_minus_km": cif_naive,
            "gap_pp": (cif_naive - cif_aj) * 100.0,
            "n_loans": n_loans,
        })
    return pd.DataFrame(rows)


def _run_by_group() -> None:
    k = _resolve_k()
    cells = pd.read_parquet(f"data/processed/cells_m0_k{k}.parquet")

    table = by_group(cells)
    small = table[table["n_loans"] < _publish.MIN_CELL]
    if len(small):
        dropped = small[["grade", "term", "vintage"]].drop_duplicates()
        print(f"ecl.km by-group: dropping {len(dropped)} grade x term x vintage cohort(s) "
              f"under {_publish.MIN_CELL} loans:\n{dropped.to_string(index=False)}")
        table = table[table["n_loans"] >= _publish.MIN_CELL].reset_index(drop=True)

    _publish.check_table(table)
    out_path = Path("results/aj_by_grade_vintage.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(table)} rows)")

    for vintage in (2014, 2015):
        value = _portfolio_aj_cif_default(cells, term=36, vintage=vintage, month=36)
        if value is None:
            print(f"ecl.km by-group: no 36m AJ default CIF for the {vintage} vintage "
                  f"(not yet matured in the panel) -- skipped")
            continue
        _experiments.log_run(
            "AJ benchmark", "aj_cif_default_36m", value, "kept",
            notes=f"portfolio level (all grades), term=36, vintage={vintage}",
        )

    cmp_table = _compare_one_grade(cells, ONE_GRADE_FOR_COMPARISON)
    if not cmp_table.empty:
        _publish.check_table(cmp_table)
        cmp_path = Path("results/aj_vs_1minuskm_grade.csv")
        cmp_table.to_csv(cmp_path, index=False)
        print(f"wrote {cmp_path} ({len(cmp_table)} rows, grade {ONE_GRADE_FOR_COMPARISON})")
        row36 = cmp_table[cmp_table["month"] == 36]
        if len(row36):
            _experiments.log_run(
                "AJ benchmark", "aj_vs_1minuskm_gap_pp_36m", float(row36["gap_pp"].iloc[0]), "kept",
                notes=f"grade={ONE_GRADE_FOR_COMPARISON}, portfolio level across term/vintage; "
                      f"1-KM overstates default by treating prepay as censoring",
            )


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m ecl.km")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("by-group")
    args = p.parse_args(argv)
    if args.cmd == "by-group":
        _run_by_group()


if __name__ == "__main__":
    main()
