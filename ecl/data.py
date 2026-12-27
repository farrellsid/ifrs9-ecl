"""Month arithmetic, the leak denylist, raw-loan loading, and the pinned-data sha256 check.

Run as: python -m ecl.data verify
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_MONTH_NUM = {m: i for i, m in enumerate(_MONTHS)}


def month_index(s):
    """'Mon-YYYY' -> year*12 + (month-1), zero-based within the year. None/NaN/'' -> None."""
    if pd.isna(s):
        return None
    s = str(s).strip()
    if not s:
        return None
    mon, year = s.split("-")
    return int(year) * 12 + _MONTH_NUM[mon]


def month_label(idx):
    """Inverse of month_index."""
    if pd.isna(idx):
        return None
    idx = int(idx)
    year, mon = divmod(idx, 12)
    return f"{_MONTHS[mon]}-{year}"


SNAPSHOT = month_index("Mar-2019")

# Post-origination / outcome columns in the LC "accepted" schema: anything whose value is set
# or updated after the loan is issued. Kept deliberately broad (not just the test's minimum)
# because the point of a denylist is to make leakage impossible by construction for every later
# step that picks model features, not just the ones named here. Bureau "as-of-application"
# summary fields (tot_cur_bal, open_acc_6m, mo_sin_*, sec_app_*, ...) are NOT included: LC's data
# dictionary describes them as pulled at application time, so they are an origination feature
# like fico_range_low, not an outcome.
DENYLIST = frozenset({
    "loan_status", "pymnt_plan",
    "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "last_fico_range_high", "last_fico_range_low",
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status", "deferral_term",
    "hardship_amount", "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest", "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term",
})


class LeakError(Exception):
    pass


def check_features(features, allow=None):
    """Raise LeakError if any feature is post-origination, unless named in allow."""
    allow = set(allow or ())
    bad = [f for f in features if f in DENYLIST and f not in allow]
    if bad:
        raise LeakError(f"post-origination feature(s) used without allow=: {bad}")


# Raw varchar-parquet columns load_loans needs. Column-selected on read so a 151-column file
# never loads more than this into memory (standing memory rule).
_NEEDED_RAW_COLUMNS = [
    "id", "issue_d", "term", "int_rate", "installment", "funded_amnt", "grade", "sub_grade",
    "addr_state", "loan_status", "last_pymnt_d", "debt_settlement_flag",
    "debt_settlement_flag_date", "settlement_status", "recoveries", "collection_recovery_fee",
    "fico_range_low", "last_fico_range_low", "policy_code",
]


def load_loans(path) -> pd.DataFrame:
    """Load the varchar parquet, column-selected, with origination fields parsed to typed values.

    Dates -> month indices, 'NN months' -> int, numeric strings -> float/Int64. Column names are
    renamed where downstream modules (exits, panel) expect a different name (addr_state -> state,
    loan_status -> status, debt_settlement_flag[_date] -> settle_flag[_m]).
    """
    raw = pd.read_parquet(path, columns=_NEEDED_RAW_COLUMNS)
    out = pd.DataFrame(index=raw.index)
    out["id"] = pd.to_numeric(raw["id"], errors="coerce").astype("Int64")
    out["issue_m"] = raw["issue_d"].map(month_index).astype("Int64")
    out["term"] = (
        raw["term"].str.strip().str.replace(" months", "", regex=False).astype("Int64")
    )
    out["int_rate"] = pd.to_numeric(raw["int_rate"].str.rstrip("%"), errors="coerce")
    out["installment"] = pd.to_numeric(raw["installment"], errors="coerce")
    out["funded_amnt"] = pd.to_numeric(raw["funded_amnt"], errors="coerce")
    out["grade"] = raw["grade"]
    out["sub_grade"] = raw["sub_grade"]
    out["state"] = raw["addr_state"]
    out["status"] = raw["loan_status"]
    out["last_pymnt_m"] = raw["last_pymnt_d"].map(month_index).astype("Int64")
    out["settle_flag"] = raw["debt_settlement_flag"]
    out["settle_flag_m"] = raw["debt_settlement_flag_date"].map(month_index).astype("Int64")
    out["settlement_status"] = raw["settlement_status"]
    out["recoveries"] = pd.to_numeric(raw["recoveries"], errors="coerce")
    out["collection_recovery_fee"] = pd.to_numeric(raw["collection_recovery_fee"], errors="coerce")
    out["fico_range_low"] = pd.to_numeric(raw["fico_range_low"], errors="coerce").astype("Int64")
    out["last_fico_range_low"] = (
        pd.to_numeric(raw["last_fico_range_low"], errors="coerce").astype("Int64")
    )
    out["policy_code"] = raw["policy_code"]
    return out.reset_index(drop=True)


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_hash_file(path: Path) -> dict:
    """basename -> lowercase sha256 hex. Tolerant of 'hash *name' and 'hash  name  (note)'."""
    out = {}
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        digest, name = parts[0], parts[1]
        name = name.lstrip("*")
        out[Path(name).name] = digest.lower()
    return out


def verify(root: Path = Path("data/raw")) -> bool:
    """Recompute sha256 of the pinned raw files and compare with the committed hash files."""
    root = Path(root)
    checks = []

    accepted_hashes = _parse_hash_file(root / "accepted_sha256.txt")
    name = "accepted_2007_to_2018Q4.csv"
    checks.append((name, root / name, accepted_hashes.get(name)))

    lc2020_hashes = _parse_hash_file(root / "lc2020" / "sha256.txt")
    name = "lending-club-20072020q1.zip"
    checks.append((name, root / "lc2020" / name, lc2020_hashes.get(name)))

    fred_hashes = {}
    fred_hashes.update(_parse_hash_file(root / "fred_sha256.txt"))
    fred_hashes.update(_parse_hash_file(root / "fred" / "fred_extra_sha256.txt"))
    for fname, expected in sorted(fred_hashes.items()):
        checks.append((fname, root / "fred" / fname, expected))

    ok = True
    for label, path, expected in checks:
        if expected is None:
            print(f"MISMATCH {label}: no expected hash recorded")
            ok = False
            continue
        if not path.exists():
            print(f"MISMATCH {label}: file missing at {path}")
            ok = False
            continue
        actual = _sha256_file(path)
        if actual != expected:
            print(f"MISMATCH {label}: expected {expected} got {actual}")
            ok = False
        else:
            print(f"OK {label}")
    return ok


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m ecl.data")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    args = p.parse_args(argv)
    if args.cmd == "verify":
        ok = verify()
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
