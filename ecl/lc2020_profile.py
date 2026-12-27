"""Structural profile of the 2020 Kaggle file (ethon0426, "Lending Club 2007-2020Q3"),
used only to decide go/no-go on the frozen-model 2020 test (D2). Reports
structural facts only: columns vs the 2018Q4 file, the snapshot month, id overlap with loans
open at 2019-03, and hardship-field existence/null share. It computes NO default, charge-off,
delinquency or hardship-by-status rate for 2019-2020: the 2020 pre-registration addendum
(plans/prereg-2020.md) and frozen predictions (frozen/predictions_2020.parquet) are not
committed yet, so no 2020 outcome may be read for anything beyond these structural checks.

This module's filename contains "profile", the one exemption tests/acceptance/test_gate.py's
code scan allows for code that touches the 2020 file without calling
ecl.gate.require_frozen_2020. Later steps (predict2020 etc.) must call that gate instead of
re-deriving any of this.

Run as: python -m ecl.lc2020_profile
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from . import data as _data
from . import exits as _exits
from . import experiments as _experiments

ZIP_PATH = Path("data/raw/lc2020/lending-club-20072020q1.zip")
EXTRACT_DIR = Path("data/raw/lc2020")
# Despite the ".gzip" extension, this zip member's own bytes are a plain CSV: reading its first
# line through zipfile.ZipFile.open() (which only undoes the zip container's own compression)
# already yields a readable CSV header, with no further gunzip step needed.
CSV_MEMBER = "Loan_status_2007-2020Q3.gzip"
ACCEPTED_PARQUET = Path("data/raw/accepted_varchar.parquet")
MATCHED_IDS_PATH = Path("data/processed/open_2019_matched_ids.parquet")
REPORT_PATH = Path("results/lc2020-profile.md")

GO_MIN_OVERLAP = 0.90
GO_MIN_SNAPSHOT = "Jun-2020"

# The hardship-program fields, exactly as grouped in ecl.data.DENYLIST (not a fresh "startswith
# hardship_" guess): includes deferral_term, payment_plan_start_date and
# orig_projected_additional_accrued_interest, which are hardship-plan fields in LC's own data
# dictionary but are not literally prefixed "hardship_".
HARDSHIP_FIELDS = (
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status", "deferral_term",
    "hardship_amount", "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest", "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
)


def _free_gb(path: Path) -> float:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def unzip(min_headroom_gb: float = 5.0) -> Path:
    """Extract the 2020 zip's members to EXTRACT_DIR. zipfile.extract() streams each member
    through ZipExtFile's own chunked read/copy, so the ~1.8 GB CSV member is never held whole in
    memory. Free space on the resolved target (through the data/ junction, i.e. the E: drive) is
    checked first, against the sum of the members' uncompressed size plus a headroom buffer."""
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        infos = z.infolist()
        need_gb = sum(i.file_size for i in infos) / 1e9
        free_gb = _free_gb(EXTRACT_DIR)
        if free_gb < need_gb + min_headroom_gb:
            raise RuntimeError(
                f"only {free_gb:.1f} GB free at {EXTRACT_DIR}, need ~{need_gb + min_headroom_gb:.1f} GB"
            )
        for info in infos:
            target = EXTRACT_DIR / info.filename
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            z.extract(info, EXTRACT_DIR)
    return EXTRACT_DIR / CSV_MEMBER


def _connect() -> duckdb.DuckDBPyConnection:
    tmp = Path("data/processed/duckdb_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='3GB'")
    con.execute("PRAGMA threads=4")
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    return con


def _header_columns(csv_path: Path) -> list[str]:
    """Just the header row -- pandas stops after it, no row is parsed."""
    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    return [c for c in cols if c and not c.startswith("Unnamed")]


def columns_present(csv_path: Path) -> dict:
    """Column-name comparison against the 2018Q4 accepted-file schema. Names only: no values."""
    cols_2020 = _header_columns(csv_path)
    cols_2018q4 = pq.read_schema(ACCEPTED_PARQUET).names
    only_2020 = sorted(set(cols_2020) - set(cols_2018q4))
    only_2018q4 = sorted(set(cols_2018q4) - set(cols_2020))
    both = sorted(set(cols_2020) & set(cols_2018q4))
    return {
        "n_cols_2020": len(cols_2020),
        "n_cols_2018q4": len(cols_2018q4),
        "n_cols_both": len(both),
        "only_in_2020": only_2020,
        "only_in_2018q4": only_2018q4,
    }


def scan_structural(csv_path: Path) -> dict:
    """One pass over the file: max last_pymnt_d (the snapshot month, as a month only) and the
    overall null share of every hardship-program field present (HARDSHIP_FIELDS). Neither is
    conditioned on loan_status or any other outcome column -- a missingness count and a date
    ceiling, not a rate."""
    present = set(_header_columns(csv_path))
    hardship_cols = [c for c in HARDSHIP_FIELDS if c in present]
    null_exprs = ", ".join(
        f'SUM(CASE WHEN "{c}" IS NULL OR "{c}" = \'\' THEN 1 ELSE 0 END) AS "null_{c}"'
        for c in hardship_cols
    )
    select_extra = f", {null_exprs}" if null_exprs else ""
    sql = f"""
        SELECT
            COUNT(*) AS n_rows,
            MAX(CASE WHEN last_pymnt_d IS NOT NULL AND last_pymnt_d != ''
                     THEN STRPTIME(last_pymnt_d, '%b-%Y') END) AS max_last_pymnt
            {select_extra}
        FROM read_csv_auto('{csv_path.as_posix()}', ALL_VARCHAR=TRUE)
    """
    con = _connect()
    try:
        cols = [d[0] for d in con.execute(sql).description]
        row = con.execute(sql).fetchone()
    finally:
        con.close()
    rec = dict(zip(cols, row))
    n_rows = int(rec["n_rows"])
    null_share = {c: rec[f"null_{c}"] / n_rows for c in hardship_cols}
    return {
        "n_rows": n_rows,
        "snapshot_month": rec["max_last_pymnt"].strftime("%b-%Y"),
        "hardship_cols": hardship_cols,
        "hardship_null_share": null_share,
    }


def _resolve_k() -> int:
    path = Path("results/k.json")
    if not path.exists():
        raise SystemExit(
            "results/k.json not found (written by ecl.kevidence): k is needed to define 'open at 2019-03'"
        )
    return int(json.loads(path.read_text(encoding="utf-8"))["k"])


def open_2019_ids() -> pd.Series:
    """ids of loans whose §2.2 exit is still 'censored' at the 2019-03 snapshot (Current, Late,
    In Grace Period, ... -- anything not yet charged off or fully paid). Uses the already-fixed
    k from results/k.json; this is a deterministic rule applied to the 2018Q4 file, not a
    fitted model, so it needs no pre-registration gate."""
    k = _resolve_k()
    loans = _data.load_loans(ACCEPTED_PARQUET)
    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                        "settle_flag", "settle_flag_m"]]
    ex = _exits.exit_table(exit_cols, k)
    return ex.loc[ex["exit"] == "censored", "id"].dropna().astype("int64")


def id_overlap(csv_path: Path, open_ids: pd.Series) -> dict:
    """Count/share of 2019-03-open ids that also appear in the 2020 file, and writes the
    id-only match parquet ecl.predict2020 will read (so predict2020 never has to open the 2020
    file itself)."""
    con = _connect()
    try:
        con.register("open_2019", open_ids.to_frame("id"))
        MATCHED_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"""
            COPY (
                SELECT DISTINCT o.id AS id
                FROM open_2019 o
                INNER JOIN read_csv_auto('{csv_path.as_posix()}', ALL_VARCHAR=TRUE) t
                    ON TRY_CAST(t.id AS BIGINT) = o.id
            ) TO '{MATCHED_IDS_PATH.as_posix()}' (FORMAT PARQUET)
        """)
        matched = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{MATCHED_IDS_PATH.as_posix()}')"
        ).fetchone()[0]
    finally:
        con.close()
    n_open = int(len(open_ids))
    matched = int(matched)
    return {
        "n_open_2019": n_open,
        "n_matched": matched,
        "share_matched": matched / n_open if n_open else 0.0,
    }


def _write_report(cols: dict, scan: dict, overlap: dict, go: int, snapshot_ok: bool,
                   overlap_ok: bool) -> None:
    blocks = []
    blocks.append("# 2020 file profile: go/no-go (structural facts only)")
    blocks.append(
        "Source: Kaggle ethon0426, \"Lending Club 2007-2020Q3\" "
        "(`data/raw/lc2020/lending-club-20072020q1.zip`). No stated licence: same licence class "
        "as the main accepted file, aggregates-only rule applies. This report computes no "
        "default, charge-off, delinquency or hardship-by-status rate for 2019-2020; the 2020 "
        "pre-registration is not committed yet."
    )
    go_block = [
        "## Go/no-go",
        f"- `lc2020_go` = **{go}** "
        f"(snapshot >= {GO_MIN_SNAPSHOT}: {snapshot_ok}; id overlap >= {GO_MIN_OVERLAP:.0%}: {overlap_ok})",
    ]
    if not go:
        go_block.append(
            "- No-go: the public-aggregate fallback applies for the 2020 test."
        )
    blocks.append("\n".join(go_block))

    blocks.append("\n".join([
        "## Columns present vs the 2018Q4 accepted file",
        f"- 2020 file: {cols['n_cols_2020']} columns. 2018Q4 file: {cols['n_cols_2018q4']} columns. "
        f"In both: {cols['n_cols_both']}.",
        f"- Only in the 2018Q4 file ({len(cols['only_in_2018q4'])}): "
        f"{', '.join(cols['only_in_2018q4']) or '(none)'}",
        f"- Only in the 2020 file ({len(cols['only_in_2020'])}): "
        f"{', '.join(cols['only_in_2020']) or '(none)'}",
    ]))

    blocks.append("\n".join([
        "## Snapshot month",
        f"- max(last_pymnt_d) over all {scan['n_rows']:,} rows: **{scan['snapshot_month']}** "
        "(month only; no payment amount or status is read for this figure).",
    ]))

    blocks.append("\n".join([
        "## Id overlap (loans open at 2019-03)",
        f"- Loans open (censored, i.e. not yet charged off or fully paid) at the 2019-03 "
        f"snapshot in the 2018Q4 file: {overlap['n_open_2019']:,}.",
        f"- Of those, found by `id` in the 2020 file: {overlap['n_matched']:,} "
        f"({overlap['share_matched']:.2%}).",
        f"- The matched-id list (id only, no status/date/outcome) is written to "
        f"`{MATCHED_IDS_PATH.as_posix()}` for the 2020 prediction step (ecl.predict2020).",
    ]))

    hardship_block = ["## Hardship fields"]
    if scan["hardship_cols"]:
        hardship_block.append("| field | null share |")
        hardship_block.append("|---|---|")
        for c in scan["hardship_cols"]:
            hardship_block.append(f"| {c} | {scan['hardship_null_share'][c]:.2%} |")
        hardship_block.append("")
        hardship_block.append(
            "Null share is over all rows, unconditional on `loan_status` or any other outcome "
            "column -- a missingness count, not a rate by outcome."
        )
    else:
        hardship_block.append("No hardship fields found in the 2020 file.")
    blocks.append("\n".join(hardship_block))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def run() -> dict:
    csv_path = unzip()
    cols = columns_present(csv_path)
    scan = scan_structural(csv_path)
    open_ids = open_2019_ids()
    overlap = id_overlap(csv_path, open_ids)

    snapshot_ok = _data.month_index(scan["snapshot_month"]) >= _data.month_index(GO_MIN_SNAPSHOT)
    overlap_ok = overlap["share_matched"] >= GO_MIN_OVERLAP
    go = int(snapshot_ok and overlap_ok)

    _write_report(cols, scan, overlap, go, snapshot_ok, overlap_ok)
    _experiments.log_run(
        "lc2020_profile", "lc2020_go", go, "kept",
        notes=(
            f"overlap={overlap['share_matched']:.4f} ({overlap['n_matched']}/{overlap['n_open_2019']}) "
            f"snapshot={scan['snapshot_month']}"
        ),
    )
    return {"columns": cols, "scan": scan, "overlap": overlap, "go": go}


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m ecl.lc2020_profile")
    p.parse_args(argv)
    result = run()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
