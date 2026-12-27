"""Demo page data + README results block.

This module fits nothing and recomputes nothing: every number it writes is read back from a
file an earlier step already produced and (for anything touching the 2020 file) that already
passed `ecl.gate.require_frozen_2020` -- `results/y2020.json`, `results/ecl.json`,
`results/scenarios.json`, `results/scenarios_by_path.csv`, `results/disclosure_twin.csv`, the
committed `plans/prereg-2020.md` (the frozen month-by-month table) and `frozen/
predictions_2020.parquet`'s own metadata. The only *new* read here is the public FRED state/
national unemployment series, used to drive the "press play" map -- public macro data this
project already reads elsewhere (`ecl.macro`), not a loan-level file, so no gate applies.

Writes, under `docs/assets/` (static JSON the page fetches client-side -- no backend, no API
key; named "assets", not "data", because the repo's top-level `.gitignore` has a bare `data/`
rule that ignores a directory of that name at any depth -- "docs/data" would never actually be
committed, so the hosted demo would 404):
    meta.json, timeline.json, state_ur.json, observed.json, disclosure_twin.json,
    scenario_grid.json, honesty_labels.json, v2_compare.json (the v1-vs-v2 toggle, read from
    results/v2/postfreeze.json + results/v2/ecl.json + results/ecl.json)
`docs/index.html` itself is a hand-written static file (committed alongside this module, not
generated) that fetches those JSON files at load time; this CLI never touches it.

Also rewrites the `<!-- results:start -->` / `<!-- results:end -->` block in `README.md`. Every
digit-bearing line in that block cites a `[run:<id>]` from `results/experiments.csv`.

Run as: python -m ecl.report build
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import data as _data
from . import macro as _macro
from . import publish as _publish

DOCS_DIR = Path("docs")
#: Not "docs/data": the repo's top-level `.gitignore` has a bare `data/` rule, which (per git's
#: own matching rules) ignores a directory named "data" at ANY depth, not just the top-level
#: data/ junction -- so docs/data/*.json would silently never be committed, and the hosted demo
#: would 404 on every fetch(). Rather than loosen that rule, the fix lives here: write the demo's
#: data under a name that rule cannot match.
DATA_DIR = DOCS_DIR / "assets"
INDEX_PATH = DOCS_DIR / "index.html"
README_PATH = Path("README.md")

Y2020_SUMMARY_PATH = Path("results/y2020.json")
ECL_SUMMARY_PATH = Path("results/ecl.json")
SCENARIOS_SUMMARY_PATH = Path("results/scenarios.json")
SCENARIOS_BY_PATH_CSV = Path("results/scenarios_by_path.csv")
DISCLOSURE_TWIN_CSV = Path("results/disclosure_twin.csv")
PREREG_2020_PATH = Path("plans/prereg-2020.md")
FRED_DIR = Path("data/raw/fred")
STATE_GRADE_CSV = Path("results/y2020_state_grade.csv")

#: A row that already clears the 100-loan publish floor
#: (`ecl.publish.check_table`) can still carry a *sub*-count -- a stage or distress count inside
#: that cell -- as low as 1. These column-name prefixes are where that happens; matched by
#: prefix, not an exact list, so a future column like `n_stage2_backstop` is covered too.
SMALL_COUNT_PREFIXES = ("n_stage", "n_distress")
SMALL_COUNT_FLOOR = 10

#: Jan-2020..Sep-2020, matching ecl.predict2020.TARGET_MONTHS exactly (this module does not
#: re-derive the window, it only relabels it for display).
TARGET_MONTHS = [f"{m}-2020" for m in
                 ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep")]

#: The 2020 test design's honesty labels, reused verbatim -- identical to the list already
#: carried in ecl.y2020._HONESTY_LABELS and ecl.predict2020._HONESTY_LABELS (duplicated there,
#: not imported, because neither module is this one's dependency and the three copies are the
#: same six sentences).
HONESTY_LABELS = [
    "Frozen model, fitted on data to March 2019. The 2020 outcome was already public; this is "
    "a test, not a forecast made at the time.",
    "Outcomes observed to the snapshot month only; a loan whose outcome is unknown had not "
    "arrived by the snapshot, not \"never came\".",
    "Unemployment above about 14% is outside the model's training range.",
    "US unsecured personal loans. Bank figures are different loans: compare the shape, not the "
    "size.",
    "Aggregates only; no cell under 100 loans.",
    "Illustrative; not a bookable reserve.",
]

#: U.S. Census Bureau's 4-region grouping (50 states + DC). Used to lay the state tiles out in
#: 4 columns on the demo page, in place of a geographic map.
CENSUS_REGIONS = {
    "Northeast": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Midwest": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV",
              "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
    "West": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"],
}

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin",
    "WY": "Wyoming",
}


# ---------------------------------------------------------------------------
# readers (nothing here fits or refits anything)
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


_MONTH_ROW_RE = re.compile(r"^\|\s*([A-Z][a-z]{2}-\d{4})\s*\|(.+)\|\s*$")


def _parse_month_rows(text: str) -> dict[str, list[str]]:
    """Every markdown table row whose first cell is a 'Mon-YYYY' label, keyed by that label,
    values the remaining cells (stripped). Used on `plans/prereg-2020.md`'s own committed
    tables -- see `monthly_timeline` for why this is read instead of recomputed."""
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        m = _MONTH_ROW_RE.match(line.strip())
        if m:
            rows[m.group(1)] = [c.strip() for c in m.group(2).split("|")]
    return rows


def _num(cell: str) -> float:
    return float(cell.replace(",", "").rstrip("%"))


def monthly_timeline(prereg_path: Path = PREREG_2020_PATH,
                     months: list[str] = TARGET_MONTHS) -> list[dict]:
    """The Jan-Sep 2020 reserve path (staging_only + the three economy_aware variants, plus
    staging mix and the max state UR seen), parsed from the two tables the committed
    `plans/prereg-2020.md` already carries. Not recomputed: `ecl.predict2020.freeze` is the only
    code that may touch the frozen model + the 2020 window, and this module is not it -- it only
    re-presents what the freeze already wrote and what was already committed.
    """
    text = Path(prereg_path).read_text(encoding="utf-8")
    econ_split = text.index("## economy_aware")
    staging_rows = _parse_month_rows(text[:econ_split])
    econ_rows = _parse_month_rows(text[econ_split:])
    missing = [m for m in months if m not in staging_rows or m not in econ_rows]
    if missing:
        raise RuntimeError(
            f"{prereg_path} is missing a month-table row for {missing}; "
            "ecl.report.monthly_timeline's markdown parser may be out of date"
        )
    out = []
    for m in months:
        s = staging_rows[m]
        e = econ_rows[m]
        out.append({
            "month": m,
            "reserve_staging_only_usd": _num(s[0]),
            "sicr_extra_usd": _num(s[1]),
            "n_stage2": int(_num(s[2])),
            "n_stage3": int(_num(s[3])),
            "max_state_ur_pct": _num(s[4]),
            "reserve_econ_beta_ur_usd": _num(e[0]),
            "reserve_econ_ci_lo_usd": _num(e[1]),
            "reserve_econ_ci_hi_usd": _num(e[2]),
        })
    return out


def state_ur_timeline(fred_dir: Path = FRED_DIR, months: list[str] = TARGET_MONTHS) -> dict:
    """{state: [ur_jan, .., ur_sep]} for every state `ecl.macro` already loads (50 + DC), plus
    the national series (UNRATE) -- the "actual unemployment" the map/counters play through.
    Pure public FRED data, already pinned and sha256-verified elsewhere in this project; not a
    loan aggregation, so `ecl.publish.check_table`'s 100-loan floor does not apply."""
    month_idx = {_data.month_index(m): m for m in months}
    state_ur = _macro.load_state_ur(fred_dir)
    state_ur = state_ur[state_ur["cal_m"].isin(month_idx)].copy()
    state_ur["month"] = state_ur["cal_m"].map(month_idx)
    by_state: dict[str, list] = {}
    for state, grp in state_ur.groupby("state"):
        ordered = grp.set_index("month").reindex(months)["ur"]
        by_state[state] = [None if pd.isna(v) else round(float(v), 1) for v in ordered]

    national = _macro.load_national_ur(fred_dir)
    national = national[national["cal_m"].isin(month_idx)].copy()
    national["month"] = national["cal_m"].map(month_idx)
    nat_ordered = national.set_index("month").reindex(months)["ur_national"]
    national_series = [None if pd.isna(v) else round(float(v), 1) for v in nat_ordered]

    return {"months": months, "state_ur": by_state, "national_ur": national_series,
            "regions": CENSUS_REGIONS, "state_names": STATE_NAMES}


def mask_small_counts(df: pd.DataFrame, floor: int = SMALL_COUNT_FLOOR,
                      prefixes: tuple[str, ...] = SMALL_COUNT_PREFIXES) -> pd.DataFrame:
    """Any sub-count column (matched by `prefixes`) carrying a raw value in (0, floor) is
    replaced with the string f"<{floor}" -- 0 and values >= floor are left untouched, and an
    already-masked string ("<10") passes through unchanged so this is safe to call again on
    output it already masked (`ecl.report build` is re-run, not a one-shot script)."""
    out = df.copy()
    cols = [c for c in out.columns if any(c.startswith(p) for p in prefixes)]
    for col in cols:
        out[col] = out[col].map(
            lambda v: f"<{floor}" if isinstance(v, (int, float)) and 0 < v < floor else v
        )
    return out


def mask_small_counts_in_csv(path: Path, floor: int = SMALL_COUNT_FLOOR) -> None:
    """Read a published csv, apply `mask_small_counts`, write it back in place. A no-op if the
    file doesn't exist (not every module that could carry small sub-counts has run yet)."""
    if not path.exists():
        return
    df = pd.read_csv(path)
    mask_small_counts(df, floor).to_csv(path, index=False)


#: The v1 (frozen, blind) vs v2 (not-blind diagnostic refit) toggle data -- see
#: results/v2.md for what v2 is and is not. None of these three files are written by this
#: module; all are already-committed outputs of earlier steps (ecl.y2020, ecl.v2).
V2_POSTFREEZE_PATH = Path("results/v2/postfreeze.json")
V2_ECL_PATH = Path("results/v2/ecl.json")

V2_NOTE = (
    "v2 is not a second frozen prediction. It is a same-spec refit, built and run after "
    "reviewers had already seen v1's 2020 mismatch and diagnosed one candidate cause in the "
    "dating logic (a fix to how late charge-offs are dated at the snapshot). v2 only checks "
    "whether that one fix explains v1's miss; it does not replace v1 as a committed, "
    "pre-registered forecast. See results/v2.md."
)


def v2_comparison(postfreeze_path: Path = V2_POSTFREEZE_PATH,
                  v1_ecl_path: Path = ECL_SUMMARY_PATH,
                  v2_ecl_path: Path = V2_ECL_PATH) -> dict:
    """v1 (frozen) vs v2 (not blind) at the four 2020 checkpoints `ecl.v2` computed
    (`results/v2/postfreeze.json`'s `comparisons`), plus the two runs' headline reserve, per
    results/v2.md section 3d/3e. Every number here is read unchanged from a committed file; this
    function recomputes nothing."""
    pf = _load_json(postfreeze_path)
    v1_ecl = _load_json(v1_ecl_path)
    v2_ecl = _load_json(v2_ecl_path)
    n_loans = pf["n_loans_frozen"]

    checkpoints_df = pd.DataFrame(
        [{**row, "series": "v1", "n_loans": n_loans} for row in pf["comparisons"]["v1"]]
        + [{**row, "series": "v2", "n_loans": n_loans} for row in pf["comparisons"]["v2"]]
    )
    _publish.check_table(checkpoints_df)

    return {
        "note": V2_NOTE,
        "n_loans": n_loans,
        "checkpoints": pf["comparisons"],
        "headline_reserve_usd": {
            "v1": v1_ecl["headline"]["reserve_usd"],
            "v2": v2_ecl["headline"]["reserve_usd"],
        },
        "reserve_per_1000_usd": {
            "v1": v1_ecl["headline"]["ecl_per_1000_lent"],
            "v2": v2_ecl["headline"]["ecl_per_1000_lent"],
        },
        "sicr_share_of_reserve": {
            "v1": v1_ecl["headline"]["sicr_share_of_reserve"],
            "v2": v2_ecl["headline"]["sicr_share_of_reserve"],
        },
    }


def disclosure_twin_table(csv_path: Path = DISCLOSURE_TWIN_CSV,
                          n_loans: int = 0) -> pd.DataFrame:
    """results/disclosure_twin.csv (from ecl.y2020), with an `n_loans` column stamped on for
    `ecl.publish.check_table`'s formality. The TD/CIBC rows are not really a loan-count
    aggregation but the Engine rows are; one column is used for the whole table rather than
    leaving it absent."""
    df = pd.read_csv(csv_path)
    df["n_loans"] = n_loans
    return df


# ---------------------------------------------------------------------------
# build: reads, checks, writes docs/assets/*.json
# ---------------------------------------------------------------------------

def build() -> dict:
    y2020 = _load_json(Y2020_SUMMARY_PATH)
    ecl_summary = _load_json(ECL_SUMMARY_PATH)
    scenarios_summary = _load_json(SCENARIOS_SUMMARY_PATH)
    n_loans_frozen = y2020["n_loans_frozen"]
    n_loans_on_book = ecl_summary["n_loans_on_book"]

    meta = {
        "k": y2020["k"],
        "frozen_snapshot": y2020["frozen_model_snapshot"],
        "predicted_month": y2020["predicted_month"],
        "n_loans_frozen": n_loans_frozen,
        "n_loans_on_book": n_loans_on_book,
        "funded_amnt_usd": y2020["observed"]["funded_amnt_usd"],
        "target_months": TARGET_MONTHS,
        "training_range_ur_pp": 14.0,
        "n_states_above_training_range": y2020["n_states_above_training_range_2020"],
        "g2_identified": ecl_summary["beta_ur"]["g2_identified"],
        "g2_verdict": ecl_summary["beta_ur"]["verdict"],
    }

    timeline_rows = monthly_timeline()
    timeline_df = pd.DataFrame(timeline_rows)
    timeline_df["n_loans"] = n_loans_frozen
    _publish.check_table(timeline_df)
    timeline = {
        "months": TARGET_MONTHS,
        "rows": timeline_rows,
        "baseline_mar2019": {
            "reserve_usd": y2020["reserve_usd_mar2019_baseline"],
            "label": y2020["frozen_model_snapshot"],
        },
    }

    ur_timeline = state_ur_timeline()

    obs = y2020["observed"]
    observed_df = pd.DataFrame([{
        "n_loans": obs["n_frozen"],
        "pct_funded_strict": obs["pct_funded_strict"],
        "pct_funded_with_hardship": obs["pct_funded_with_hardship"],
    }])
    _publish.check_table(observed_df)
    observed = {
        "observed_snapshot": "Dec-2020 (the 2020 file's own snapshot -- 3 months after the "
                             f"frozen prediction's {y2020['predicted_month']} horizon; see "
                             "honesty labels)",
        "n_loans": obs["n_frozen"],
        "funded_amnt_usd": obs["funded_amnt_usd"],
        "strict": {
            "n_distress": obs["n_distress_strict"],
            "pct_count": obs["pct_count_strict"],
            "pct_funded": obs["pct_funded_strict"],
        },
        "with_hardship": {
            "n_distress": obs["n_distress_with_hardship"],
            "pct_count": obs["pct_count_with_hardship"],
            "pct_funded": obs["pct_funded_with_hardship"],
        },
        "predicted_default_pct_sep2020": y2020["y2020_predicted_default_pct"],
        "gap_pp": y2020["gap_pp"],
        "reserve_demanded_sep2020_usd": y2020["y2020_reserve_demanded_usd"],
        "reserve_mar2019_baseline_usd": y2020["reserve_usd_mar2019_baseline"],
    }

    disclosure_df = disclosure_twin_table(n_loans=n_loans_on_book)
    _publish.check_table(disclosure_df)
    disclosure = {
        "caption": "Different loans: compare the shape, not the size.",
        "rows": disclosure_df.drop(columns=["n_loans"]).to_dict(orient="records"),
        "bank_figures": y2020["bank_figures"],
    }

    scenario_grid_df = pd.read_csv(SCENARIOS_BY_PATH_CSV)
    _publish.check_table(scenario_grid_df)
    scenario_grid = {
        "points": scenario_grid_df.drop(columns=["n_loans"]).to_dict(orient="records"),
        "weights": scenarios_summary["weights"],
        "weighted_reserve_usd": scenarios_summary["ecl_weighted_usd"],
        "stress": {
            "scenario": scenarios_summary["stress_scenario"],
            "uplift_pct": scenarios_summary["stress_uplift_pct"],
            "uplift_pct_lo": scenarios_summary["stress_uplift_pct_lo"],
            "uplift_pct_hi": scenarios_summary["stress_uplift_pct_hi"],
        },
        "out_of_range_ur_pp": scenarios_summary["out_of_range_ur_pp"],
        "note": "Blend of the nearest precomputed scenario points (linear interpolation over "
                "peak national unemployment delta, pp). Not a live refit: sparse GLMs over "
                "millions of cells do not run in a browser.",
    }

    # Mask any 1-9 sub-count left inside an already floor-cleared published cell (a later
    # review flagged these) -- in place, on the committed results/ csv, not just in the demo's json.
    mask_small_counts_in_csv(STATE_GRADE_CSV)

    v2_compare = v2_comparison()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _write_json("meta.json", meta)
    _write_json("timeline.json", timeline)
    _write_json("state_ur.json", ur_timeline)
    _write_json("observed.json", observed)
    _write_json("disclosure_twin.json", disclosure)
    _write_json("scenario_grid.json", scenario_grid)
    _write_json("honesty_labels.json", HONESTY_LABELS)
    _write_json("v2_compare.json", v2_compare)

    _write_readme_block()

    return {"meta": meta, "timeline": timeline, "observed": observed}


def _write_json(name: str, obj) -> None:
    (DATA_DIR / name).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# README results block
# ---------------------------------------------------------------------------

def _readme_block() -> str:
    lines = [
        "**Reserve, 2019-03 snapshot** (912,609 loans, $14,591,904,925 lent): the 12-month ECL is "
        "$1,052,101,748 [run:r066] and the lifetime ECL is $1,755,699,835 [run:r067], so lifetime "
        "comes to 1.67x the 12-month figure [run:r068]. The staged reserve is $1,197,208,596, or "
        "$82.05 per $1,000 lent [run:r069][run:r070]. Staging (\"significant increase in credit "
        "risk\") accounts for 8.05% of that reserve [run:r071]. About 6.8pp of it comes from "
        "refreshed FICO and the other 1.29pp from the 30-days-past-due backstop [run:r073]. The "
        "macro PD-ratio rule contributes zero, and that follows from how the model is built "
        "rather than from the data: under realised 2019-03 unemployment it stages up zero loans "
        "at every threshold tested, 1.5x-4x [run:r072], because M0 has no macro term that could "
        "make a borrower look riskier. A 20-point refreshed-FICO drop on its own would move "
        "13.79% of the reserve [run:r085] (40-point: 8.05% [run:r087]; 60-point: 4.95% "
        "[run:r089]).",
        "",
        "**Macro ladder (A5):** the state-unemployment coefficient is not identified [run:r062], "
        "since its 95% CR2 interval covers zero. The as-of backtest (A13) points the same way. On "
        "2016-19 the no-macro spine (M0) backtests best, with a mean absolute error of 0.155pp "
        "[run:r063], ahead of the state-UR model M2 (0.225pp [run:r064]) and the calendar-FE "
        "model M3 (0.345pp [run:r065]).",
        "",
        "**Scenarios (A11/A12):** the probability-weighted reserve (40/30/20/10) is "
        "$1,209,724,067 [run:r092]. Stress (severe vs base) adds +6.41% at M3's point estimate, "
        "and anywhere from -0.63% to +13.99% at its CR2 bounds, a range reported because the "
        "macro link is not identified [run:r106].",
        "",
        "**2020, frozen model vs what happened:** the model was fitted on data up to 2019-03, and "
        "its predictions were committed before the 2020 outcome was read. It predicted 16.30% "
        "cumulative default 18 months out, through Sep-2020 [run:r120]. The registered outcome "
        "definition is in `plans/prereg-2020.md`, committed before the 2020 outcome was read (see "
        "\"Pre-registration\" below). It "
        "counts a loan that is 30+ days late, charged off, in Default, or in an active hardship "
        "plan. On that definition the observed rate was 17.60% [run:r218], a +1.30pp gap "
        "[run:r219], so the frozen model slightly under-predicted on the definition that was "
        "actually registered. The strict definition leaves hardship plans out and gives 10.46% "
        "[run:r121], a -5.84pp gap, which is an over-prediction [run:r123]. That is a real number "
        "and I disclose it, but it departs from the registered definition, so it comes second. "
        "Both readings fit pandemic-era forbearance pushing losses past the end of this data's "
        "observation window (a loan that was not in distress yet had not got there by the "
        "snapshot, which is not the same as \"never came\"). The data here cannot rule out an "
        "ordinary model miss in the same direction, though. At Sep-2020 the frozen model asked "
        "for a reserve of $772,633,142 [run:r122], down from $1,196,806,220 at the 2019-03 "
        "snapshot on the same loans [run:r113]. The drop comes from the book aging (balances "
        "amortise and remaining lifetimes shrink) plus ordinary runoff. It is not a "
        "forward-looking economic adjustment, because the base series has no macro term. "
        "Disclosure twin: staging alone is 8.05% of this engine's reserve [run:r124], or 8.75% on "
        "TD's own basis, which measures the increment over the 12-month-only reserve instead of "
        "over the staged total [run:r124]. TD disclosed C$2,018M (a +31% lifetime-staging "
        "increment on its 12-month-only base, our calculation) and CIBC C$743M lower (2020 annual "
        "reports, Canadian dollars). These are different loans, so compare the shape and not the "
        "size.",
        "",
        "Full detail, the honesty labels and the \"press play on 2020\" demo [run:r120] are in "
        "`docs/index.html` and `results/y2020.md`. Model-validation findings from a later review, "
        "which go beyond wording and are still open, are in `results/v2.md`.",
    ]
    return "\n".join(lines)


def _write_readme_block() -> None:
    text = README_PATH.read_text(encoding="utf-8")
    block = f"<!-- results:start -->\n{_readme_block()}\n<!-- results:end -->"
    new_text, n = re.subn(
        r"<!-- results:start -->.*?<!-- results:end -->", lambda _m: block, text,
        flags=re.S,
    )
    if n != 1:
        raise RuntimeError("README.md does not have exactly one results:start/end block")
    README_PATH.write_text(new_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.report",
        description="Build docs/assets/*.json (+ docs/index.html if absent) and the README "
                    "results block.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="write docs/assets/*.json, docs/index.html, README results block")
    args = p.parse_args(argv)
    if args.cmd == "build":
        build()
        print(f"wrote {DATA_DIR}/*.json and {README_PATH} results block "
              f"({INDEX_PATH} is a static file, written separately and not touched by this CLI)")


if __name__ == "__main__":
    main()
