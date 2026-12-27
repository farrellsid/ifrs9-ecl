"""LGD regime mixture (plan §2.6) and the EAD/curtailment check that §2.6 groups with it.

realized_lgd / mixture are pure arithmetic, exercised directly by
tests/acceptance/test_ead_lgd.py. `fit()` runs the real-data computation this fits no hazard
model, so it needs no pre-registration gate (unlike ecl.hazard's real-cell fit).

Run as: python -m ecl.lgd fit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as _data
from . import ead as _ead
from . import exits as _exits
from . import experiments as _experiments
from . import publish as _publish

LOANS_PATH = "data/raw/accepted_varchar.parquet"

LGD_NONE_VINTAGE = (2007, 2013)
P_SETTLE_VINTAGE = (2016, 2018)
DEFAULT_LAG_MONTHS = 12
LAG_SENSITIVITY_MONTHS = (6, 18)


def realized_lgd(exposure, recoveries, cost, rate_pct, lag_months=12):
    """Realized LGD = 1 - discounted net recoveries / exposure, clipped to [0, 1].

    Net recoveries (recoveries - cost) are discounted back `lag_months` at the monthly rate
    rate_pct/1200 (plan §2.6's 12-month recovery lag; lag_months is the sensitivity knob for
    6 and 18). Scalar or array inputs both work.
    """
    exposure = np.asarray(exposure, dtype=float)
    recoveries = np.asarray(recoveries, dtype=float)
    cost = np.asarray(cost, dtype=float)
    rate_pct = np.asarray(rate_pct, dtype=float)
    lag_months = np.asarray(lag_months, dtype=float)

    r = rate_pct / 1200.0
    net = recoveries - cost
    discounted = net / (1.0 + r) ** lag_months
    value = 1.0 - discounted / exposure
    value = np.clip(value, 0.0, 1.0)
    return float(value) if value.ndim == 0 else value


def mixture(lgd_none, lgd_settle, p_settle):
    """Two-component LGD mixture: lgd_none * (1 - p_settle) + lgd_settle * p_settle."""
    if not (0.0 <= p_settle <= 1.0):
        raise ValueError(f"p_settle must be in [0, 1], got {p_settle}")
    return lgd_none * (1.0 - p_settle) + lgd_settle * p_settle


def _resolve_k() -> int:
    path = Path("results/k.json")
    if not path.exists():
        raise SystemExit("results/k.json not found: run the k-evidence step (python -m ecl.kevidence) first")
    return int(json.loads(path.read_text(encoding="utf-8"))["k"])


def _vintage(issue_m: pd.Series) -> pd.Series:
    return issue_m // 12


def _exposure_at_default(defaults: pd.DataFrame, k: int) -> pd.Series:
    """EAD at default (plan §2.6) for each defaulted loan, via ecl.ead.ead."""
    return pd.Series(
        _ead.ead(
            defaults["funded_amnt"].to_numpy(dtype=float),
            defaults["int_rate"].to_numpy(dtype=float),
            defaults["installment"].to_numpy(dtype=float),
            defaults["exit_age"].to_numpy(dtype=float),
            k,
        ),
        index=defaults.index,
    )


def _weighted_lgd(pop: pd.DataFrame, lag_months: int) -> dict:
    """Exposure-weighted average of per-loan realized_lgd over `pop`. Loans with zero exposure
    (a default whose EAD comes out at exactly 0 -- fully scheduled-paid-off before the default
    age under the amortization formula, a handful of edge cases, not a modelled outcome) are
    dropped: realized_lgd divides by exposure, and they would carry zero weight anyway."""
    pop = pop[pop["exposure"] > 0]
    n = int(len(pop))
    if n == 0:
        return {"lgd": None, "n": 0}
    per_loan = realized_lgd(
        pop["exposure"].to_numpy(dtype=float),
        pop["recoveries"].fillna(0.0).to_numpy(dtype=float),
        pop["collection_recovery_fee"].fillna(0.0).to_numpy(dtype=float),
        pop["int_rate"].to_numpy(dtype=float),
        lag_months=lag_months,
    )
    weights = pop["exposure"].to_numpy(dtype=float)
    lgd_value = float(np.sum(per_loan * weights) / np.sum(weights))
    return {"lgd": lgd_value, "n": n}


def _load_out_prncp(loans_path: str) -> pd.DataFrame:
    """out_prncp (observed principal still outstanding) is post-origination and not part of
    ecl.data.load_loans's fixed column set (test_data.py's fixture does not carry it); read it
    directly here, column-selected, for the curtailment check only."""
    raw = pd.read_parquet(loans_path, columns=["id", "out_prncp"])
    out = pd.DataFrame(index=raw.index)
    out["id"] = pd.to_numeric(raw["id"], errors="coerce").astype("Int64")
    out["out_prncp"] = pd.to_numeric(raw["out_prncp"], errors="coerce")
    return out


def curtailment_by_grade(loans: pd.DataFrame, exits: pd.DataFrame, out_prncp: pd.DataFrame,
                          snapshot: int | None = None) -> pd.DataFrame:
    """Observed (out_prncp) vs scheduled balance among survivors at the snapshot, by grade.

    A survivor is a loan still open and un-exited at the snapshot (exits.exit_table's
    'censored' exits land exactly at the snapshot month only for loans still active there --
    matured Fully-Paid payoffs get their own earlier exit_m). curtailment_ratio < 1 means
    borrowers are paying down faster than the amortization schedule implies (curtailment);
    > 1 would mean the schedule is paying down faster than observed, which plan §2.6 flags as
    the thing V9 (the circular check it replaces) could not catch.
    """
    if snapshot is None:
        snapshot = _data.SNAPSHOT
    joined = loans.merge(exits[["id", "exit", "exit_m", "excluded"]], on="id", how="inner")
    joined = joined.merge(out_prncp, on="id", how="left")
    survivors = joined[
        (joined["exit"] == "censored") & (joined["exit_m"] == snapshot) & (~joined["excluded"])
    ].copy()
    survivors = survivors[survivors["out_prncp"].notna()]

    age_at_snapshot = snapshot - survivors["issue_m"]
    survivors["scheduled_balance"] = _ead.scheduled_balance(
        survivors["funded_amnt"].to_numpy(dtype=float),
        survivors["int_rate"].to_numpy(dtype=float),
        survivors["installment"].to_numpy(dtype=float),
        age_at_snapshot.to_numpy(dtype=float),
    )

    g = survivors.groupby("grade").agg(
        n_loans=("id", "size"),
        observed_out_prncp=("out_prncp", "sum"),
        scheduled_balance=("scheduled_balance", "sum"),
    ).reset_index()
    g["curtailment_ratio"] = g["observed_out_prncp"] / g["scheduled_balance"]
    return g


def fit(loans_path: str = LOANS_PATH, out_dir: str = "results") -> dict:
    k = _resolve_k()
    loans = _data.load_loans(loans_path)
    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                        "settle_flag", "settle_flag_m"]]
    exits = _exits.exit_table(exit_cols, k)

    is_default = exits["exit"].eq("default") & ~exits["excluded"]
    defaults = loans.merge(exits.loc[is_default, ["id", "exit_age"]], on="id", how="inner")
    defaults["vintage"] = _vintage(defaults["issue_m"])
    defaults["exposure"] = _exposure_at_default(defaults, k)
    defaults["is_settle_complete"] = defaults["settlement_status"].eq("COMPLETE")
    defaults["is_non_settled"] = ~defaults["settle_flag"].eq("Y")

    none_pop = defaults[
        defaults["vintage"].between(*LGD_NONE_VINTAGE) & defaults["is_non_settled"]
    ]
    settle_pop = defaults[defaults["is_settle_complete"]]
    p_settle_pop = defaults[defaults["vintage"].between(*P_SETTLE_VINTAGE)]

    none_fit = _weighted_lgd(none_pop, DEFAULT_LAG_MONTHS)
    settle_fit = _weighted_lgd(settle_pop, DEFAULT_LAG_MONTHS)
    n_p_settle = int(len(p_settle_pop))
    p_settle = float(p_settle_pop["is_settle_complete"].mean()) if n_p_settle else None

    lgd_none = none_fit["lgd"]
    lgd_settle = settle_fit["lgd"]
    lgd_mixture_value = mixture(lgd_none, lgd_settle, p_settle) if (
        lgd_none is not None and lgd_settle is not None and p_settle is not None
    ) else None

    out_prncp = _load_out_prncp(loans_path)
    curt = curtailment_by_grade(loans, exits, out_prncp)
    _publish.check_table(curt)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    curt_path = out / "curtailment_by_grade.csv"
    curt.to_csv(curt_path, index=False)

    portfolio_curtailment_ratio = (
        float(curt["observed_out_prncp"].sum() / curt["scheduled_balance"].sum())
        if len(curt) else None
    )

    arm = f"lgd_fit_k{k}"
    _experiments.log_run(arm, "lgd_none", lgd_none, "kept",
                          notes=f"n={none_fit['n']}, vintage {LGD_NONE_VINTAGE}, non-settled "
                                f"charge-offs, exposure-weighted, lag={DEFAULT_LAG_MONTHS}m")
    _experiments.log_run(arm, "lgd_settle", lgd_settle, "kept",
                          notes=f"n={settle_fit['n']}, settlement_status=COMPLETE any vintage, "
                                f"exposure-weighted, lag={DEFAULT_LAG_MONTHS}m")
    _experiments.log_run(arm, "p_settle", p_settle, "kept",
                          notes=f"n={n_p_settle}, vintage {P_SETTLE_VINTAGE} charge-offs, "
                                "labelled a lower bound: settlement_status is still accruing "
                                "towards COMPLETE for the most recent charge-offs")
    _experiments.log_run(arm, "lgd_mixture", lgd_mixture_value, "kept",
                          notes="mixture(lgd_none, lgd_settle, p_settle)")
    if portfolio_curtailment_ratio is not None:
        _experiments.log_run(arm, "curtailment_ratio", portfolio_curtailment_ratio, "kept",
                              notes="portfolio-level sum(out_prncp)/sum(scheduled_balance) "
                                    "among survivors at the snapshot, see "
                                    "results/curtailment_by_grade.csv for the by-grade split")

    sensitivity = {}
    for lag in LAG_SENSITIVITY_MONTHS:
        s_none = _weighted_lgd(none_pop, lag)
        s_settle = _weighted_lgd(settle_pop, lag)
        s_mix = mixture(s_none["lgd"], s_settle["lgd"], p_settle) if (
            s_none["lgd"] is not None and s_settle["lgd"] is not None and p_settle is not None
        ) else None
        sensitivity[lag] = {"lgd_none": s_none["lgd"], "lgd_settle": s_settle["lgd"],
                             "lgd_mixture": s_mix}
        _experiments.log_run(arm, "lgd_mixture", s_mix, "kept",
                              notes=f"recovery-lag sensitivity, lag={lag}m (base case is "
                                    f"{DEFAULT_LAG_MONTHS}m)")

    result = {
        "k": k,
        "lgd_none": lgd_none, "lgd_none_n": none_fit["n"],
        "lgd_settle": lgd_settle, "lgd_settle_n": settle_fit["n"],
        "p_settle": p_settle, "p_settle_n": n_p_settle,
        "lgd_mixture": lgd_mixture_value,
        "curtailment_ratio": portfolio_curtailment_ratio,
        "lag_sensitivity": sensitivity,
    }
    (out / "lgd_fit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m ecl.lgd")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit")
    args = p.parse_args(argv)
    if args.cmd == "fit":
        result = fit()
        print(json.dumps(
            {k: v for k, v in result.items() if k != "lag_sensitivity"}, indent=2
        ))


if __name__ == "__main__":
    main()
