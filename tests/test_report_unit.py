"""Unit tests for ecl.report (demo page data + README results block). No acceptance test in
tests/acceptance/ covers this module (same as ecl.g1/ecl.asof/ecl.scenarios/ecl.predict2020/
ecl.y2020) -- extend this file rather than assuming correctness is pinned elsewhere.

Everything here is synthetic and exercises only the pure functions. The real build
(`python -m ecl.report build`) reads real committed files (results/*.json, results/*.csv,
plans/prereg-2020.md, data/raw/fred/*UR.csv) and writes docs/assets/*.json + the README results
block; that cannot be unit-tested with fixtures and is checked instead by rebuilding against
the real repo and diffing the output.
"""
from pathlib import Path

import pandas as pd
import pytest

from ecl import publish, report


# ---------------------------------------------------------------------------
# region/name tables stay consistent with each other and with ecl.macro's own state list
# ---------------------------------------------------------------------------

def test_census_regions_cover_exactly_the_51_known_state_codes():
    all_codes = sorted(c for states in report.CENSUS_REGIONS.values() for c in states)
    assert len(all_codes) == 51
    assert len(set(all_codes)) == 51          # no state listed twice
    assert all_codes == sorted(report.STATE_NAMES)


def test_state_names_has_no_blank_and_matches_code_count():
    assert len(report.STATE_NAMES) == 51
    assert all(name for name in report.STATE_NAMES.values())


# ---------------------------------------------------------------------------
# _parse_month_rows / monthly_timeline: the markdown-table reader over
# plans/prereg-2020.md's own committed format
# ---------------------------------------------------------------------------

_FAKE_PREREG = """# 2020 pre-registration addendum

| Month | Reserve ($, portfolio total) | of which SICR, net of aging | n stage 2 | n stage 3 | Max state UR seen |
|---|---|---|---|---|---|
| Jan-2020 | 1,000,000 | 0 | 100 | 10 | 5.0% |
| Feb-2020 | 990,000 | 50 | 105 | 10 | 6.5% |

## economy_aware: a second series

| Month | Reserve @ beta_ur | Reserve @ ci_lo | Reserve @ ci_hi |
|---|---|---|---|
| Jan-2020 | 980,000 | 1,010,000 | 950,000 |
| Feb-2020 | 970,000 | 1,000,000 | 940,000 |
"""


def test_parse_month_rows_finds_every_month_row_in_one_table():
    first_table = _FAKE_PREREG.split("## economy_aware")[0]
    rows = report._parse_month_rows(first_table)
    assert set(rows) == {"Jan-2020", "Feb-2020"}
    assert rows["Jan-2020"][0] == "1,000,000"


def test_parse_month_rows_on_the_full_text_lets_the_later_table_win():
    # monthly_timeline never calls this on the un-split text (it splits on the economy_aware
    # heading first) -- documented here so a future caller does not assume the opposite.
    rows = report._parse_month_rows(_FAKE_PREREG)
    assert rows["Jan-2020"][0] == "980,000"


def test_monthly_timeline_parses_both_tables_and_splits_on_the_economy_aware_heading(tmp_path):
    path = tmp_path / "prereg-2020.md"
    path.write_text(_FAKE_PREREG, encoding="utf-8")
    rows = report.monthly_timeline(prereg_path=path, months=["Jan-2020", "Feb-2020"])
    assert rows[0] == {
        "month": "Jan-2020", "reserve_staging_only_usd": 1_000_000.0, "sicr_extra_usd": 0.0,
        "n_stage2": 100, "n_stage3": 10, "max_state_ur_pct": 5.0,
        "reserve_econ_beta_ur_usd": 980_000.0, "reserve_econ_ci_lo_usd": 1_010_000.0,
        "reserve_econ_ci_hi_usd": 950_000.0,
    }
    assert rows[1]["sicr_extra_usd"] == 50.0
    assert rows[1]["max_state_ur_pct"] == 6.5


def test_monthly_timeline_raises_clearly_when_a_month_is_missing(tmp_path):
    path = tmp_path / "prereg-2020.md"
    path.write_text(_FAKE_PREREG, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Mar-2020"):
        report.monthly_timeline(prereg_path=path, months=["Jan-2020", "Mar-2020"])


def test_num_strips_commas_and_percent_signs():
    assert report._num("1,234,567") == pytest.approx(1234567.0)
    assert report._num("14.0%") == pytest.approx(14.0)
    assert report._num("-5.84") == pytest.approx(-5.84)


# ---------------------------------------------------------------------------
# disclosure_twin_table: stamps n_loans so the result survives the publish gate
# ---------------------------------------------------------------------------

def test_disclosure_twin_table_stamps_n_loans_and_passes_check_table(tmp_path):
    csv_path = tmp_path / "disclosure_twin.csv"
    csv_path.write_text(
        "metric,institution,usd_m_or_pct,unit\n"
        "without_staging,TD (2020),31.0,pct\n",
        encoding="utf-8",
    )
    df = report.disclosure_twin_table(csv_path=csv_path, n_loans=912609)
    assert (df["n_loans"] == 912609).all()
    publish.check_table(df)


def test_disclosure_twin_table_fails_check_table_under_the_100_loan_floor(tmp_path):
    csv_path = tmp_path / "disclosure_twin.csv"
    csv_path.write_text("metric,institution,usd_m_or_pct,unit\nx,y,1.0,pct\n", encoding="utf-8")
    df = report.disclosure_twin_table(csv_path=csv_path, n_loans=50)
    with pytest.raises(publish.PublishError):
        publish.check_table(df)


# ---------------------------------------------------------------------------
# state_ur_timeline: a tiny synthetic FRED directory, 2 states + national
# ---------------------------------------------------------------------------

def _write_fred_csv(path: Path, rows: list[tuple[str, float]]) -> None:
    lines = ["observation_date,VALUE"] + [f"{d},{v}" for d, v in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_state_ur_timeline_pivots_to_month_ordered_lists(tmp_path):
    fred_dir = tmp_path
    _write_fred_csv(fred_dir / "CAUR.csv", [("2019-12-01", 4.0), ("2020-01-01", 5.1),
                                            ("2020-02-01", 5.3)])
    _write_fred_csv(fred_dir / "WYUR.csv", [("2020-01-01", 3.2), ("2020-02-01", 3.4)])
    _write_fred_csv(fred_dir / "UNRATE.csv", [("2020-01-01", 3.6), ("2020-02-01", 14.7)])
    out = report.state_ur_timeline(fred_dir=fred_dir, months=["Jan-2020", "Feb-2020"])
    assert out["state_ur"]["CA"] == [5.1, 5.3]
    assert out["state_ur"]["WY"] == [3.2, 3.4]
    assert out["national_ur"] == [3.6, 14.7]
    assert out["months"] == ["Jan-2020", "Feb-2020"]
    assert out["regions"] == report.CENSUS_REGIONS


def test_state_ur_timeline_fills_a_missing_month_with_none(tmp_path):
    fred_dir = tmp_path
    _write_fred_csv(fred_dir / "CAUR.csv", [("2020-01-01", 5.1)])   # Feb-2020 missing
    _write_fred_csv(fred_dir / "UNRATE.csv", [("2020-01-01", 3.6), ("2020-02-01", 14.7)])
    out = report.state_ur_timeline(fred_dir=fred_dir, months=["Jan-2020", "Feb-2020"])
    assert out["state_ur"]["CA"] == [5.1, None]


# ---------------------------------------------------------------------------
# README results block rewriting
# ---------------------------------------------------------------------------

def test_write_readme_block_replaces_only_the_marked_region(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# title\n\nintro text\n\n<!-- results:start -->\nold stuff\n<!-- results:end -->\n\n"
        "footer text\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(report, "README_PATH", readme)
    report._write_readme_block()
    text = readme.read_text(encoding="utf-8")
    assert "intro text" in text and "footer text" in text
    assert "old stuff" not in text
    assert text.count("<!-- results:start -->") == 1
    assert text.count("<!-- results:end -->") == 1


def test_write_readme_block_raises_if_markers_are_not_exactly_one(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("no markers here\n", encoding="utf-8")
    monkeypatch.setattr(report, "README_PATH", readme)
    with pytest.raises(RuntimeError):
        report._write_readme_block()


def test_readme_block_every_digit_line_cites_a_run():
    import re
    text = report._readme_block()
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        cited = re.findall(r"\[run:([^\]]+)\]", s)
        stripped = re.sub(r"\[run:[^\]]+\]", "", s)
        if re.search(r"\d", stripped):
            assert cited, f"line has a digit but no [run:id] citation: {s[:80]!r}"


# ---------------------------------------------------------------------------
# v2_comparison: the v1-(frozen)-vs-v2-(not blind) toggle data, read from
# results/v2/postfreeze.json + results/v2/ecl.json + results/ecl.json (v1), unchanged
# ---------------------------------------------------------------------------

_FAKE_POSTFREEZE = {
    "n_loans_frozen": 912569,
    "comparisons": {
        "v1": [
            {"target_month": "Jan-2020", "predicted_pct": 9.89, "observed_aligned_pct": 5.89,
             "gap_pp": -4.0},
            {"target_month": "Sep-2020", "predicted_pct": 16.30, "observed_aligned_pct": 9.92,
             "gap_pp": -6.38},
        ],
        "v2": [
            {"target_month": "Jan-2020", "predicted_pct": 7.52, "observed_aligned_pct": 5.89,
             "gap_pp": -1.63},
            {"target_month": "Sep-2020", "predicted_pct": 12.21, "observed_aligned_pct": 9.92,
             "gap_pp": -2.30},
        ],
    },
}
_FAKE_V1_ECL = {"headline": {"reserve_usd": 1197208595.58, "ecl_per_1000_lent": 82.05,
                             "sicr_share_of_reserve": 0.0805}}
_FAKE_V2_ECL = {"headline": {"reserve_usd": 897186531.87, "ecl_per_1000_lent": 61.49,
                             "sicr_share_of_reserve": 0.0804}}


def _write_json(path: Path, obj) -> None:
    import json
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_v2_comparison_reads_three_files_and_passes_check_table(tmp_path):
    pf_path = tmp_path / "postfreeze.json"
    v1_path = tmp_path / "ecl.json"
    v2_path = tmp_path / "v2_ecl.json"
    _write_json(pf_path, _FAKE_POSTFREEZE)
    _write_json(v1_path, _FAKE_V1_ECL)
    _write_json(v2_path, _FAKE_V2_ECL)

    out = report.v2_comparison(postfreeze_path=pf_path, v1_ecl_path=v1_path, v2_ecl_path=v2_path)

    assert out["n_loans"] == 912569
    assert out["checkpoints"]["v1"][1]["predicted_pct"] == 16.30
    assert out["checkpoints"]["v2"][1]["gap_pp"] == -2.30
    assert out["headline_reserve_usd"] == {"v1": 1197208595.58, "v2": 897186531.87}
    assert out["reserve_per_1000_usd"] == {"v1": 82.05, "v2": 61.49}
    assert "not a second frozen prediction" in out["note"]


def test_v2_comparison_fails_check_table_under_the_100_loan_floor(tmp_path):
    pf_path = tmp_path / "postfreeze.json"
    v1_path = tmp_path / "ecl.json"
    v2_path = tmp_path / "v2_ecl.json"
    small = dict(_FAKE_POSTFREEZE)
    small["n_loans_frozen"] = 50
    _write_json(pf_path, small)
    _write_json(v1_path, _FAKE_V1_ECL)
    _write_json(v2_path, _FAKE_V2_ECL)

    with pytest.raises(publish.PublishError):
        report.v2_comparison(postfreeze_path=pf_path, v1_ecl_path=v1_path, v2_ecl_path=v2_path)
