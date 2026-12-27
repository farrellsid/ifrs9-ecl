"""Loan-month cells (at-risk / default / prepay counts), aggregated in DuckDB so the loan-month
expansion (tens of millions of rows for 2.26M loans) never materialises as a pandas frame.

Run as: python -m ecl.panel build --k <int|auto> [--also-sensitivity]
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import data as _data
from . import exits as _exits
from . import experiments as _experiments

K_SENSITIVITY_VALUES = (5, 6)

FICO_BAND_EDGES = (-np.inf, 670, 700, 730, 760, np.inf)
FICO_BAND_LABELS = ("<670", "670-699", "700-729", "730-759", ">=760")


def fico_band(fico_range_low: pd.Series) -> pd.Series:
    """Fixed bins on origination fico_range_low (known at origination,
    unchanged inside the as-of window, so A13's as-of backtest needs no score refit)."""
    return pd.cut(
        fico_range_low.astype("float64"), bins=FICO_BAND_EDGES, right=False, labels=FICO_BAND_LABELS,
    ).astype("object")


def _connect() -> duckdb.DuckDBPyConnection:
    tmp = Path("data/processed/duckdb_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='3GB'")
    con.execute("PRAGMA threads=4")
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    return con


def build_cells(loans: pd.DataFrame, exits: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per (keys..., age, cal_m): at_risk count, and default/prepay counts at exit_age.

    at-risk ages run 1..exit_age (age 0, the issue month itself, carries no risk here); events are
    booked on the row where age == exit_age; cal_m = issue_m + age; excluded loans are dropped.
    """
    con = _connect()
    try:
        con.register("loans_df", loans)
        con.register("exits_df", exits)
        key_cols = ", ".join(keys)
        sql = f"""
            WITH joined AS (
                SELECT l.*, e."exit" AS exit_type, e.exit_age AS exit_age
                FROM loans_df l
                JOIN exits_df e ON l.id = e.id
                WHERE NOT e.excluded AND e.exit_age >= 1
            ),
            expanded AS (
                SELECT *, UNNEST(generate_series(1, exit_age)) AS age
                FROM joined
            )
            SELECT {key_cols}, age, issue_m + age AS cal_m,
                   COUNT(*) AS at_risk,
                   SUM(CASE WHEN age = exit_age AND exit_type = 'default' THEN 1 ELSE 0 END) AS n_default,
                   SUM(CASE WHEN age = exit_age AND exit_type = 'prepay' THEN 1 ELSE 0 END) AS n_prepay
            FROM expanded
            GROUP BY {key_cols}, age, cal_m
        """
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def _resolve_k(k_arg: str) -> int:
    if k_arg == "auto":
        path = Path("results/k.json")
        if not path.exists():
            raise SystemExit(
                "results/k.json not found: --k auto needs the k-evidence result (python -m ecl.kevidence); pass --k "
                "explicitly (5 or 6) until then"
            )
        return int(json.loads(path.read_text(encoding="utf-8"))["k"])
    return int(k_arg)


def _prep_loans_with_keys(loans: pd.DataFrame) -> pd.DataFrame:
    out = loans[["id", "issue_m", "term", "grade", "state", "fico_range_low"]].copy()
    out["vintage"] = out["issue_m"] // 12
    out["fico_band"] = fico_band(out["fico_range_low"])
    return out


def _build_one(k: int, loans_path: str = "data/raw/accepted_varchar.parquet") -> None:
    loans = _data.load_loans(loans_path)
    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                        "settle_flag", "settle_flag_m"]]
    exits = _exits.exit_table(exit_cols, k)
    loans_keys = _prep_loans_with_keys(loans)

    n_loans_in_panel = int((~exits["excluded"]).sum())
    n_excluded_policy = int((exits["reason"] == "policy").sum())
    n_excluded_state = int((exits["reason"] == "state").sum())

    cells_m0 = build_cells(loans_keys, exits, ["grade", "term", "vintage", "fico_band"])
    cells_macro = build_cells(loans_keys, exits, ["grade", "term", "vintage", "state"])

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_m0.to_parquet(out_dir / f"cells_m0_k{k}.parquet")
    cells_macro.to_parquet(out_dir / f"cells_macro_k{k}.parquet")

    arm = f"panel_k{k}"
    _experiments.log_run(arm, "n_loans_in_panel", n_loans_in_panel, "kept")
    _experiments.log_run(arm, "n_excluded_policy", n_excluded_policy, "kept")
    _experiments.log_run(arm, "n_excluded_state", n_excluded_state, "kept")
    _experiments.log_run(arm, "n_cells_m0", int(len(cells_m0)), "kept")
    _experiments.log_run(arm, "n_cells_macro", int(len(cells_macro)), "kept")


def _run_build(k_arg: str, also_sensitivity: bool) -> None:
    k = _resolve_k(k_arg)
    ks = [k]
    if also_sensitivity:
        other = [v for v in K_SENSITIVITY_VALUES if v != k]
        ks.extend(other)
    for one_k in ks:
        _build_one(one_k)


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m ecl.panel")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--k", required=True, help="int, or 'auto' to read results/k.json")
    b.add_argument("--also-sensitivity", action="store_true",
                   help="also build the other value of k in {5, 6}")
    args = p.parse_args(argv)
    if args.cmd == "build":
        _run_build(args.k, args.also_sensitivity)


if __name__ == "__main__":
    main()
