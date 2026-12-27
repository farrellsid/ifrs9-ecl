"""Publishing gate: nothing that leaves the machine may carry a loan id, a row, or a cell
built from under 100 loans. Call before writing anything under results/ or docs/.
"""
from __future__ import annotations

import pandas as pd

MIN_CELL = 100
_ROW_LEVEL_COLUMNS = frozenset({"id", "loan_id", "member_id"})


class PublishError(Exception):
    pass


def check_table(df: pd.DataFrame, min_cell: int = MIN_CELL) -> bool:
    """Raise PublishError unless every row's n_loans >= min_cell and no row-level identifier
    column is present. Returns True (never False) so a passing call can be asserted directly."""
    bad_cols = sorted(_ROW_LEVEL_COLUMNS & set(df.columns))
    if bad_cols:
        raise PublishError(f"row-level identifier column(s) present: {bad_cols}")
    if "n_loans" not in df.columns:
        raise PublishError("table has no n_loans column: cannot verify the 100-loan floor")
    small = df[df["n_loans"] < min_cell]
    if len(small):
        raise PublishError(f"{len(small)} row(s) under the {min_cell}-loan floor")
    return True
