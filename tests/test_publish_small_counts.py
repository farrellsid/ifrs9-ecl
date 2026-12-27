"""No published csv (results/) may show a raw count of 1-9 inside an otherwise
floor-cleared cell -- e.g. a stage or distress sub-count in `results/y2020_state_grade.csv`.
The row itself already clears the 100-loan floor (`ecl.publish.check_table`); this is a
separate, looser rule about the *sub-counts* carried inside that row, which can still be
small even when the row's own n_loans is not. Values under 10 must be masked as the string
"<10"; 0 and values >= 10 are published as-is.

Not an acceptance test (tests/acceptance/ does not cover this rule), so this file may be
extended.
"""
import csv
from pathlib import Path

#: column-name prefixes that denote a small, cell-level sub-count worth checking. Deliberately
#: prefix-matched, not an exact list, so a future column like `n_stage2_backstop` or
#: `n_distress_funded` is covered without editing this test.
_SMALL_COUNT_PREFIXES = ("n_stage", "n_distress")

#: columns that look like they match the prefixes above but are actually the row's own
#: floor-governed size (already required to be >=100 by `ecl.publish.check_table`), or a
#: portfolio-level dropped-loan count that is never a small sub-count -- not what this rule targets.
_EXEMPT_COLUMNS = {
    "n_loans", "n_loans_predicted", "n_loans_observed", "n_loans_on_book",
    "n_loans_dropped_subfloor", "n_loans_triggered", "n_loans_frozen",
}


def _is_small_count_column(name: str) -> bool:
    if name in _EXEMPT_COLUMNS:
        return False
    return any(name.startswith(p) for p in _SMALL_COUNT_PREFIXES)


def _offenders_in(path: Path) -> list[str]:
    offenders = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return offenders
        cols = [c for c in reader.fieldnames if _is_small_count_column(c)]
        if not cols:
            return offenders
        for i, row in enumerate(reader):
            for col in cols:
                raw = row[col]
                try:
                    value = int(float(raw))
                except (TypeError, ValueError):
                    continue  # already masked ("<10") or not numeric
                if 0 < value < 10:
                    offenders.append(f"{path}:{i + 2} {col}={raw}")
    return offenders


def test_no_published_csv_shows_a_raw_subcount_under_ten():
    offenders = []
    for path in sorted(Path("results").glob("*.csv")):
        offenders += _offenders_in(path)
    assert not offenders, (
        f"{len(offenders)} published cell(s) show a raw sub-count of 1-9 (must be masked as "
        f"'<10'): {offenders[:20]}"
    )
