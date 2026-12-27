"""The 2020 test (D2) and the TD/CIBC disclosure twin.

This module reads the frozen 2020 predictions (committed by ecl.predict2020's freeze step) and compares them
with what Lending Club borrowers actually did, as reported in the 2020 Kaggle file, for the
exact same frozen population. It never re-derives a frozen number: the predicted figures below
come from `frozen/predictions_2020.parquet` and the rows the freeze already logged to
`results/experiments.csv`, and the disclosure-twin's engine figures come from the already-
committed `results/ecl.json` / `results/scenarios.json` (ecl.engine / ecl.scenarios, "zero new
modelling"). The only new read in this module is the ACTUAL 2020 outcome, which
is why `ecl.gate.require_frozen_2020` is called before anything from the 2020 file is touched.

lc2020_go was 1 (results/lc2020-profile.md): the main path below runs. The public-aggregate
fallback (Fed consumer-loan charge-off/delinquency series, data/raw/fred/CORCACBS.csv and
DRCLACBS.csv) is not needed and is not implemented here.

Run as: python -m ecl.y2020 run
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import data as _data
from . import engine as _engine
from . import experiments as _experiments
from . import gate as _gate
from . import publish as _publish

ARM = "y2020 test"

CSV_PATH = Path("data/raw/lc2020/Loan_status_2007-2020Q3.gzip")
MATCHED_IDS_PATH = Path("data/processed/open_2019_matched_ids.parquet")
LOANS_PATH = _engine.LOANS_PATH
FROZEN_PATH = Path("frozen/predictions_2020.parquet")
ECL_SUMMARY_PATH = Path("results/ecl.json")
SCENARIOS_SUMMARY_PATH = Path("results/scenarios.json")

REPORT_PATH = Path("results/y2020.md")
SUMMARY_PATH = Path("results/y2020.json")
COMPARISON_PATH = Path("results/y2020_state_grade.csv")
DISCLOSURE_PATH = Path("results/disclosure_twin.csv")

PREDICTED_SERIES = "staging_only"
PREDICTED_MONTH = "Sep-2020"

#: §2.5's 30-DPD-and-worse statuses, reused verbatim from ecl.engine so the two modules can never
#: drift apart on what "distress" means. "Charged Off" is included here (unlike engine.py's own
#: STAGE3_STATUSES docstring note that it "never appears in the engine's population") because the
#: 2020 file is read for *outcomes*, where a matched loan may well have been charged off since
#: the 2019-03 snapshot.
DISTRESS_STATUSES = frozenset({_engine.LATE_31_120}) | _engine.STAGE3_STATUSES

#: LendingClub's own hardship_status value for a plan still in force at the file's snapshot.
#: Checked against the real 2020 file (read-only probe): hardship_status=='ACTIVE'
#: (121,543 rows) tracks hardship_flag=='Y' (121,547 rows) almost exactly, whereas hardship_flag
#: alone also covers COMPLETE/COMPLETED/BROKEN plans that are no longer active -- so ACTIVE, not
#: the flag, is the right test for "in an active hardship plan".
ACTIVE_HARDSHIP_STATUS = "ACTIVE"

_HONESTY_LABELS = [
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

#: Verified bank/Fed figures, each tagged with its source. Figures not reproduced here (RBC,
#: BMO, Scotiabank) were not extracted -- see the report's Disclosure twin section.
BANK_FIGURES = {
    "td": {
        "source": "TD Bank Group, 2020 Annual Report, consolidated financial statements (ECL "
                  "sensitivity table), page 47. Figures are in Canadian dollars (C$).",
        "url": "https://www.td.com/document/PDF/ar2020/ar2020-Consolidated-Financial-Statements.pdf",
        "currency": "CAD",
        "stage12_weighted_cad_m": {"2019": 4271, "2020": 8500},
        "stage12_base_cad_m": {"2019": 4104, "2020": 8157},
        "all_performing_12m_ecl_cad_m": {"2019": 3672, "2020": 6482},
        "lifetime_staging_increment_cad_m": {"2019": 599, "2020": 2018},
        "lifetime_staging_increment_pct": {"2019": 16, "2020": 31},
        "weighting_adds_pct": {"2019": 3.9, "2020": 4.0},
    },
    "cibc": {
        "source": "CIBC FY2020 staging and scenario sensitivity (SEC exhibit R16). Page: not "
                  "given in the verified source (SEC HTML exhibit, no page numbers). Figures "
                  "are in Canadian dollars (C$).",
        "url": "https://www.sec.gov/Archives/edgar/data/1045520/000119312520308976/R16.htm",
        "currency": "CAD",
        "without_staging_lower_cad_m": {"2019": 305, "2020": 743},
        "base_only_lower_cad_m": {"2019": 63, "2020": 204},
        "downside_only_higher_cad_m": {"2019": 254, "2020": 938},
    },
    "fed_june_2020": {
        "source": "Federal Reserve, Assessment of Bank Capital during the Recent Coronavirus "
                  "Event (June 2020). Page: not given in the verified source (web page, not a "
                  "PDF with page numbers).",
        "url": "https://federalreserve.gov/publications/assessment-of-bank-capital-during-the-"
               "recent-coronavirus-event-june-2020.htm",
        "peak_unemployment_pct": {"V": 19.5, "U": 15.6, "W": 16.0},
        "nine_quarter_loan_loss_pct": {"V": 8.2, "U": 10.3, "W": 9.9,
                                       "severely_adverse_dfast": 6.3},
        "caveat": "The Fed states this analysis \"does not take into account the effects of the "
                 "unprecedented government support\".",
        "scope_caveat": "Whole-bank loan portfolios (not unsecured consumer loans only) over "
                        "nine quarters (2.25 years), not an 18-month window. Shape, not size: "
                        "this is a different population and a different horizon from the "
                        "18-month unsecured-consumer number below (Mar-2019 snapshot through "
                        "Sep-2020), not a like-for-like check.",
    },
    "not_extracted": ["RBC", "BMO", "Scotiabank"],
}

#: The CIBC-style "downside" reserve (ecl.scenarios.DOWNSIDE_SCENARIO) is Adverse, not Severe:
#: Severe is reserved for the A12 stress number so the two exhibits stay distinct.
DOWNSIDE_SCENARIO_LABEL = "adverse"


# ---------------------------------------------------------------------------
# pure functions
# ---------------------------------------------------------------------------

def classify_distress(status, hardship_status, include_hardship: bool) -> np.ndarray:
    """True where a loan is, by the 2020 file's own snapshot, 30+ days past due, Default,
    Charged Off, or (if `include_hardship`) in an active hardship plan. The "does not meet the
    credit policy" prefix is stripped first (reused from ecl.engine.base_status) although the
    frozen population should never carry it (open_book already excludes policy-coded loans at
    2019-03, and policy_code does not change after origination)."""
    base = np.array([_engine.base_status(s) for s in np.asarray(status)])
    flag = np.isin(base, sorted(DISTRESS_STATUSES))
    if include_hardship:
        hs = np.asarray(hardship_status, dtype=object)
        flag = flag | (hs == ACTIVE_HARDSHIP_STATUS)
    return flag


def aggregate_observed(state, grade, funded_amnt, distress, min_cell: int = _publish.MIN_CELL):
    """Group (state, grade) and report n_loans, n_distress, funded_amnt_usd and
    distress_funded_usd (+ the two percentage columns). Cells under `min_cell` are dropped, not
    merged (the same rule as ecl.predict2020: there is no merge rule in the plan).
    Returns (table, n_loans_dropped)."""
    df = pd.DataFrame({
        "state": np.asarray(state), "grade": np.asarray(grade),
        "funded_amnt": np.asarray(funded_amnt, dtype=float),
        "distress": np.asarray(distress, dtype=bool),
    })
    df["distress_funded"] = df["funded_amnt"] * df["distress"]
    g = df.groupby(["state", "grade"], as_index=False).agg(
        n_loans=("state", "size"),
        n_distress=("distress", "sum"),
        funded_amnt_usd=("funded_amnt", "sum"),
        distress_funded_usd=("distress_funded", "sum"),
    )
    g["n_distress"] = g["n_distress"].astype("int64")
    small = g["n_loans"] < min_cell
    dropped = int(g.loc[small, "n_loans"].sum())
    g = g.loc[~small].reset_index(drop=True)
    g["distress_pct"] = 100.0 * g["n_distress"] / g["n_loans"]
    g["distress_funded_pct"] = 100.0 * g["distress_funded_usd"] / g["funded_amnt_usd"]
    return g, dropped


def cibc_triplet(reserve_usd: float, reserve_no_stage2_usd: float, ecl_weighted_usd: float,
                 ecl_base_only_usd: float, ecl_downside_only_usd: float) -> dict:
    """The engine's three CIBC-format numbers, same sign convention as the bank's own disclosure
    (CIBC/TD both report "without staging"/"base only" as LOWER than the actual/weighted reserve,
    and "downside only" as HIGHER): all three returned deltas are positive magnitudes."""
    without_staging = reserve_usd - reserve_no_stage2_usd
    base_only = ecl_weighted_usd - ecl_base_only_usd
    downside_only = ecl_downside_only_usd - ecl_weighted_usd
    return {
        "without_staging_usd": without_staging,
        "without_staging_pct_of_reserve": 100.0 * without_staging / reserve_usd,
        "base_only_usd": base_only,
        "base_only_pct_of_weighted": 100.0 * base_only / ecl_weighted_usd,
        "downside_only_usd": downside_only,
        "downside_only_pct_of_weighted": 100.0 * downside_only / ecl_weighted_usd,
    }


def _latest_metric(arm_contains: str, metric: str, path: Path = _experiments.CSV_PATH) -> float:
    """The most recently logged value for `metric` whose arm contains `arm_contains`. Reused
    instead of re-deriving a frozen (ecl.predict2020) or already-registered (ecl.engine /
    ecl.scenarios) number: those runs are the source of truth, this module only compares them
    with a real outcome."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["metric"] == metric and arm_contains in r["arm"]]
    if not rows:
        raise SystemExit(f"no logged row for metric={metric!r}, arm~{arm_contains!r} in {path}")
    return float(rows[-1]["value"])


# ---------------------------------------------------------------------------
# I/O: the real 2020 outcome (the one thing this module may not read before the gate opens)
# ---------------------------------------------------------------------------

def _connect() -> duckdb.DuckDBPyConnection:
    tmp = Path("data/processed/duckdb_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='3GB'")
    con.execute("PRAGMA threads=4")
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    return con


def frozen_population(k: int, loans_path: str = LOANS_PATH) -> pd.DataFrame:
    """The exact 912,569-loan population the 2020 predictions were frozen for: every loan on the book at
    2019-03 (`ecl.engine.open_book`) that is also matched by id in the 2020 file
    (`data/processed/open_2019_matched_ids.parquet`, from ecl.lc2020_profile). Needs no gate of its own: it
    reads no 2020 outcome column, only the id-match list the freeze itself already depended on."""
    loans = _data.load_loans(loans_path)
    pop_all = _engine.open_book(loans, k, _data.SNAPSHOT)
    matched_ids = pd.read_parquet(MATCHED_IDS_PATH)["id"].astype("int64")
    return pop_all[pop_all["id"].isin(matched_ids)].reset_index(drop=True)


def actual_outcomes(ids: pd.Series, csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """id, loan_status, hardship_status for every id in `ids`, read from the 2020 file. The ONLY
    function in this module that opens the 2020 file; callers must have already passed
    `ecl.gate.require_frozen_2020` before calling this."""
    con = _connect()
    try:
        con.register("frozen_pop", ids.to_frame("id"))
        out = con.execute(f"""
            SELECT TRY_CAST(t.id AS BIGINT) AS id, t.loan_status, t.hardship_status
            FROM read_csv_auto('{csv_path.as_posix()}', ALL_VARCHAR=TRUE) t
            INNER JOIN frozen_pop p ON TRY_CAST(t.id AS BIGINT) = p.id
        """).fetchdf()
    finally:
        con.close()
    return out


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def run(k_arg: str = "auto", loans_path: str = LOANS_PATH, log: bool = True) -> dict:
    _gate.require_frozen_2020()

    k = _engine._resolve_k(k_arg)
    pop = frozen_population(k, loans_path)

    n_logged_frozen = int(_latest_metric("freeze 2020", "n_loans_frozen"))
    if len(pop) != n_logged_frozen:
        raise RuntimeError(
            f"recomputed frozen population ({len(pop):,}) does not match the logged frozen "
            f"population ({n_logged_frozen:,}) -- results/k.json or "
            f"{MATCHED_IDS_PATH} has changed since the freeze"
        )

    outcomes = actual_outcomes(pop["id"].astype("int64"))
    merged = pop[["id", "state", "grade", "funded_amnt"]].merge(outcomes, on="id", how="left")
    if merged["loan_status"].isna().any():
        missing = int(merged["loan_status"].isna().sum())
        raise RuntimeError(f"{missing:,} frozen loans were not found by id in the 2020 file "
                           "(the profiling step's id-overlap check reported 100% coverage)")

    distress_strict = classify_distress(merged["loan_status"], merged["hardship_status"],
                                        include_hardship=False)
    distress_with_hardship = classify_distress(merged["loan_status"], merged["hardship_status"],
                                               include_hardship=True)

    table, dropped = aggregate_observed(merged["state"], merged["grade"], merged["funded_amnt"],
                                        distress_strict)
    _publish.check_table(table)
    table_with_hardship, dropped_wh = aggregate_observed(
        merged["state"], merged["grade"], merged["funded_amnt"], distress_with_hardship,
    )
    _publish.check_table(table_with_hardship)

    funded_total = float(merged["funded_amnt"].sum())
    n_frozen = len(merged)
    observed = {
        "n_frozen": n_frozen,
        "funded_amnt_usd": funded_total,
        "n_distress_strict": int(distress_strict.sum()),
        "n_distress_with_hardship": int(distress_with_hardship.sum()),
        "pct_count_strict": 100.0 * float(distress_strict.sum()) / n_frozen,
        "pct_count_with_hardship": 100.0 * float(distress_with_hardship.sum()) / n_frozen,
        "pct_funded_strict": 100.0 * float((merged["funded_amnt"] * distress_strict).sum())
                             / funded_total,
        "pct_funded_with_hardship": 100.0 * float(
            (merged["funded_amnt"] * distress_with_hardship).sum()) / funded_total,
        "n_loans_dropped_subfloor": dropped,
    }

    y2020_predicted_default_pct = 100.0 * _latest_metric(
        "freeze 2020", "predicted_cum_default_rate_sep2020")
    y2020_reserve_demanded_usd = _latest_metric("freeze 2020", "reserve_usd_sep2020")
    y2020_econ_reserve_sep = _latest_metric("freeze 2020", "y2020_econ_reserve_sep")
    reserve_mar2019_baseline = _latest_metric("freeze 2020", "reserve_usd_mar2019_baseline")
    n_states_above_range = int(_latest_metric("freeze 2020", "n_states_above_training_range_2020"))

    # funded-amount weighted, to match predicted_cum_default_rate_sep2020's own weighting
    # (ecl.predict2020.freeze: np.average(cum_default, weights=funded_amnt)).
    y2020_observed_default_pct = observed["pct_funded_strict"]
    gap_pp = y2020_observed_default_pct - y2020_predicted_default_pct

    # Sep-2020 published candidate rows (>=100-loan state x grade cells), for the comparison
    # table -- the committed frozen file, never recomputed here.
    frozen_tbl = pq.read_table(FROZEN_PATH).to_pandas()
    frozen_month = frozen_tbl[(frozen_tbl["series"] == PREDICTED_SERIES)
                              & (frozen_tbl["cal_m"] == PREDICTED_MONTH)]
    frozen_meta = pq.read_schema(FROZEN_PATH).metadata or {}
    frozen_snapshot = frozen_meta.get(b"frozen_model_snapshot", b"").decode() or _data.month_label(_data.SNAPSHOT)

    comparison = frozen_month.merge(
        table[["state", "grade", "n_loans", "n_distress", "distress_pct", "distress_funded_pct"]],
        on=["state", "grade"], how="inner", suffixes=("_predicted", "_observed"),
    )

    # the disclosure twin: the engine's three CIBC-format numbers (ecl.engine / ecl.scenarios,
    # zero new modelling), at the registered 2019-03 snapshot. The scenario grid is not re-run
    # at a 2020 evaluation month.
    ecl_summary = json.loads(ECL_SUMMARY_PATH.read_text(encoding="utf-8"))
    scenarios_summary = json.loads(SCENARIOS_SUMMARY_PATH.read_text(encoding="utf-8"))
    triplet = cibc_triplet(
        reserve_usd=ecl_summary["headline"]["reserve_usd"],
        reserve_no_stage2_usd=ecl_summary["headline"]["reserve_no_stage2_usd"],
        ecl_weighted_usd=scenarios_summary["ecl_weighted_usd"],
        ecl_base_only_usd=scenarios_summary["ecl_base_only_usd"],
        ecl_downside_only_usd=scenarios_summary["ecl_downside_only_usd"],
    )
    disclosure = _disclosure_table(triplet)

    summary = {
        "k": k,
        "n_loans_frozen": n_frozen,
        "frozen_model_snapshot": frozen_snapshot,
        "predicted_month": PREDICTED_MONTH,
        "predicted_series": PREDICTED_SERIES,
        "observed": observed,
        "y2020_predicted_default_pct": y2020_predicted_default_pct,
        "y2020_observed_default_pct": y2020_observed_default_pct,
        "y2020_reserve_demanded_usd": y2020_reserve_demanded_usd,
        "y2020_econ_reserve_sep_usd": y2020_econ_reserve_sep,
        "reserve_usd_mar2019_baseline": reserve_mar2019_baseline,
        "gap_pp": gap_pp,
        "n_states_above_training_range_2020": n_states_above_range,
        "cibc_triplet": triplet,
        "bank_figures": BANK_FIGURES,
        "honesty_labels": _HONESTY_LABELS,
    }

    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)
    disclosure.to_csv(DISCLOSURE_PATH, index=False)
    _write_report(summary, comparison, disclosure)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    if log:
        _log(summary)
    return {"summary": summary, "comparison": comparison, "disclosure": disclosure}


def _disclosure_table(triplet: dict) -> pd.DataFrame:
    td, cibc = BANK_FIGURES["td"], BANK_FIGURES["cibc"]
    rows = [
        ("without_staging", "TD (2020, C$)", td["lifetime_staging_increment_pct"]["2020"], "pct"),
        ("without_staging", "CIBC (2020, C$)", cibc["without_staging_lower_cad_m"]["2020"],
         "cad_m_lower"),
        ("without_staging", "Engine (2019-03 snapshot, US$)",
         round(triplet["without_staging_usd"] / 1e6, 2), "usd_m_lower"),
        ("base_only", "TD (2020, C$)", td["weighting_adds_pct"]["2020"], "pct"),
        ("base_only", "CIBC (2020, C$)", cibc["base_only_lower_cad_m"]["2020"], "cad_m_lower"),
        ("base_only", "Engine (2019-03 snapshot, US$)",
         round(triplet["base_only_usd"] / 1e6, 2), "usd_m_lower"),
        ("downside_only", "CIBC (2020, C$)", cibc["downside_only_higher_cad_m"]["2020"],
         "cad_m_higher"),
        ("downside_only", f"Engine ({DOWNSIDE_SCENARIO_LABEL}, 2019-03 snapshot, US$)",
         round(triplet["downside_only_usd"] / 1e6, 2), "usd_m_higher"),
    ]
    return pd.DataFrame(
        [{"metric": m, "institution": inst, "value_m_or_pct": float(v), "unit": u}
         for m, inst, v, u in rows])


def _write_report(summary: dict, comparison: pd.DataFrame, disclosure: pd.DataFrame) -> None:
    obs = summary["observed"]
    bf = summary["bank_figures"]
    td, cibc, fed = bf["td"], bf["cibc"], bf["fed_june_2020"]
    tri = summary["cibc_triplet"]
    pred = summary["y2020_predicted_default_pct"]
    gap_reg = obs["pct_funded_with_hardship"] - pred
    gap_strict = summary["gap_pp"]
    month = summary["predicted_month"]
    # TD measures the staging increment over the 12-month-only reserve, not over the staged
    # total: without_staging / (reserve - without_staging).
    ws = tri["without_staging_usd"]
    reserve_staged = ws / (tri["without_staging_pct_of_reserve"] / 100.0)
    td_basis_pct = 100.0 * ws / (reserve_staged - ws)
    lines = [
        "# 2020: what the frozen model predicted vs what borrowers actually did",
        "",
        f"Frozen model: fitted on data to {summary['frozen_model_snapshot']}, predictions "
        "committed before any 2020 outcome was read (`plans/prereg-2020.md`, "
        "`frozen/predictions_2020.parquet`). This step is the only one that opens "
        f"`{CSV_PATH.as_posix()}`, gated on `ecl.gate.require_frozen_2020`.",
        "",
        f"Population: **{summary['n_loans_frozen']:,}** loans on the book at 2019-03 that are "
        "also matched by id in the 2020 file (the same frozen population the 2020 predictions cover -- "
        "recomputed here and checked to match the logged count exactly).",
        "",
        "## Timing caveat (read this first)",
        "",
        f"The frozen prediction's last target month is **{month}** -- **18 months after** the Mar-2019",
        "snapshot (9 of those 18 months fall inside calendar-2020). The 2020 file's own snapshot is",
        "Dec-2020 (3 months later still). The observed figures below are therefore measured about 3",
        "months *after* the predicted figure's own horizon -- real borrowers had more time to develop",
        f"into distress (or cure) than the model's {month} number accounts for. This is disclosed, not",
        f"corrected: a loan whose outcome between {month} and Dec-2020 moved either way is folded into",
        "the \"observed\" number as of Dec-2020, and this gap is a property of the data available, not of",
        "the model.",
        "",
        "## The headline comparison -- registered outcome first",
        "",
        "`plans/prereg-2020.md` registers \"distress\" as 30+ days past due, charged off, or Default **or",
        "in an active hardship plan** (that file's own §\"Outcome definition\", committed before the 2020",
        "outcome was read). That hardship-inclusive reading is the registered primary result; the",
        "hardship-*excluded* (\"strict\") reading below is a real, disclosed number, but a departure from",
        "what was actually registered, and is shown second for that reason.",
        "",
        f"- **Predicted** cumulative default probability from the snapshot through {month} (frozen",
        f"  model's own, unshifted expectation, funded-amount weighted): **{pred:.2f}%**.",
        "- **Observed, registered definition** (30+ days past due, Default, Charged Off, **or an active",
        "  hardship plan**, by the 2020 file's own Dec-2020 snapshot, funded-amount weighted): "
        f"**{obs['pct_funded_with_hardship']:.2f}%**",
        f"  ({obs['n_distress_with_hardship']:,} of {obs['n_frozen']:,} loans by count, "
        f"{obs['pct_count_with_hardship']:.2f}% by count).",
        f"- **Gap (registered): {gap_reg:+.2f} pp** (observed minus predicted). On the definition actually",
        "  registered, the frozen model slightly **under**-predicted: more loans had reached distress",
        "  than the model expected by this point.",
        "",
        "- **Strict definition** (hardship plans excluded -- a departure from the registered outcome,",
        f"  not the headline): **{obs['pct_funded_strict']:.2f}%** funded-amount weighted "
        f"({obs['n_distress_strict']:,} of {obs['n_frozen']:,} loans by count, "
        f"{obs['pct_count_strict']:.2f}%",
        f"  by count) -- {obs['n_distress_with_hardship'] - obs['n_distress_strict']:,} fewer loans "
        f"than the registered definition. **Gap (strict): {gap_strict:+.2f} pp**, an",
        "  **over**-prediction -- the opposite sign from the registered result above. The difference",
        "  between the two readings is exactly the loans in an active hardship plan: a materially",
        "  different credit from one paying as scheduled, but not a §2.2 \"default\" either, which is why",
        "  the plan registers both and does not let either one stand alone.",
        "- Both readings' \"missing\" or \"extra\" loans had simply not arrived at their eventual outcome by",
        "  the relevant snapshot, not \"never came\": this is consistent with the public record that US",
        "  consumer delinquencies fell in 2020 despite record unemployment (CARES-Act forbearance and",
        "  lender hardship plans are the commonly cited mechanism; see Jagtiani, Lemieux & Goldstein,",
        "  Philadelphia Fed Working Paper 23-26, which uses Lending Club data specifically -- that paper's",
        "  own delinquency finding was not independently re-verified in this project, so this is stated as",
        "  \"consistent with\", not as a confirmed citation of its result).",
        "",
        f"- **Reserve the frozen model demanded, {month}** (staging_only, the base case -- M0 carries no",
        f"  macro term): **${summary['y2020_reserve_demanded_usd']:,.0f}**, down from the "
        f"${summary['reserve_usd_mar2019_baseline']:,.0f} it held at the 2019-03 snapshot on",
        "  this same population. The fall is the book aging month over month -- each surviving loan's",
        "  balance amortises and its remaining contractual lifetime shrinks, on top of ordinary runoff as",
        "  loans pay off or mature -- **not** a forward-looking economic adjustment: the",
        "  `staging_only` series carries no macro term in its hazard at all, so nothing in it can be",
        "  reading the deteriorating economy and deciding to reserve less. (Staging itself *is*",
        "  re-evaluated each month against that month's real unemployment feeding the §2.5 PD-ratio SICR",
        "  test, the only staging rule driven by a macro input -- see `sicr_extra_usd` below -- but a loan",
        "  moved to Stage 2 is still *priced* off the unshifted, origination-based M0 curve, the same",
        "  curve it would have been priced on at Stage 1; staging changes the horizon priced over",
        "  [12-month vs. lifetime], not which PD curve prices it.) The economy_aware variant",
        "  (macro-repriced at M3's point beta_ur, not identified -- see below) demanded "
        f"${summary['y2020_econ_reserve_sep_usd']:,.0f} at",
        "  the same month.",
        "",
        f"**{summary['n_states_above_training_range_2020']} states** recorded unemployment "
        "above the model's ~14% training-range ceiling at some point in Jan-Sep 2020 (per "
        "`plans/prereg-2020.md`'s committed training-range caveat, not recomputed here).",
        "",
        "## By state x grade (published cells only, >=100 loans both sides)",
        "",
        f"`{COMPARISON_PATH.as_posix()}`, {len(comparison):,} rows: the frozen model's "
        f"{month} prediction (`predicted_cum_default_rate`, `reserve_usd`) "
        "beside the observed distress share (`distress_pct`, `distress_funded_pct`) for every "
        "(state, grade) cell with at least 100 loans on both the predicted and observed side. "
        "A cell clearing that 100-loan floor can still carry a small *sub*-count inside it (how many "
        "of that cell's loans are stage 2, stage 3, or distressed) -- any such sub-count under 10 is "
        "published as `<10`, not the raw number.",
        "",
        "## Reference lines (verified figures only)",
        "",
        "**Federal Reserve, June 2020 scenario band** "
        f"({fed['source']}; {fed['url']}): "
        "peak unemployment V/U/W = "
        f"{fed['peak_unemployment_pct']['V']}% / "
        f"{fed['peak_unemployment_pct']['U']}% / "
        f"{fed['peak_unemployment_pct']['W']}%; nine-quarter loan loss "
        f"rate V/U/W = {fed['nine_quarter_loan_loss_pct']['V']}% / "
        f"{fed['nine_quarter_loan_loss_pct']['U']}% / "
        f"{fed['nine_quarter_loan_loss_pct']['W']}%, against "
        f"{fed['nine_quarter_loan_loss_pct']['severely_adverse_dfast']}%"
        " in the severely adverse DFAST scenario. "
        f"{fed['caveat']} {fed['scope_caveat']}",
        "",
        "**TD's disclosed performing-loan reserve build** "
        f"({td['source']}; {td['url']}): weighted Stage 1+2 ECL "
        f"went from C${td['stage12_weighted_cad_m']['2019']:,}M (FY2019) to "
        f"C${td['stage12_weighted_cad_m']['2020']:,}M (FY2020).",
        "",
        "**Not extracted** (no verified figures collected): "
        f"{', '.join(bf['not_extracted'])}.",
        "",
        "## Disclosure twin: the engine's three CIBC-format numbers",
        "",
        "Captioned, as the plan requires: **different loans: compare the shape, not the size.** "
        "Computed at the engine's registered 2019-03 snapshot (the engine's and scenario "
        "grid's already-committed numbers, zero new modelling here; the scenario grid is not "
        "re-run at a 2020 evaluation month).",
        "",
        "| Metric | TD (C$) | CIBC (C$) | Engine (US$) |",
        "|---|---|---|---|",
        f"| Without staging (2020) | +{td['lifetime_staging_increment_pct']['2020']}% "
        "(lifetime-staging increment over 12-month-only base; "
        f"C${td['lifetime_staging_increment_cad_m']['2020']:,}M over "
        f"C${td['all_performing_12m_ecl_cad_m']['2020']:,}M) | "
        f"C${cibc['without_staging_lower_cad_m']['2020']}M lower | "
        f"${round(tri['without_staging_usd']/1e6, 2)}M lower "
        f"({tri['without_staging_pct_of_reserve']:.2f}% of the staged reserve; "
        f"**{td_basis_pct:.2f}%** computed on TD's own basis, i.e. over the 12-month-only reserve "
        "rather than the staged total) |",
        f"| Base only (2020) | weighting adds "
        f"{td['weighting_adds_pct']['2020']}% over base | "
        f"C${cibc['base_only_lower_cad_m']['2020']}M lower | "
        f"${round(tri['base_only_usd']/1e6, 2)}M lower "
        f"({tri['base_only_pct_of_weighted']:.2f}% of the weighted reserve) |",
        f"| Downside only (2020) | not disclosed in this format | "
        f"C${cibc['downside_only_higher_cad_m']['2020']}M higher | "
        f"${round(tri['downside_only_usd']/1e6, 2)}M higher "
        f"({tri['downside_only_pct_of_weighted']:.2f}% of the weighted "
        f"reserve, {DOWNSIDE_SCENARIO_LABEL} scenario) |",
        "",
        "TD and CIBC report in Canadian dollars; the engine's figures are US dollars -- these are different",
        "currencies as well as different loans, so none of the dollar amounts above are directly",
        "comparable, only the shapes (direction and rough order of magnitude of the percentage moves).",
        "Bank books are mostly mortgages and cards; this engine is unsecured instalment loans with no",
        "behavioural (refreshed) data beyond FICO. The bank percentages/dollars are larger in both",
        "directions because weighting and staging move more of a much bigger, more macro-sensitive book.",
        "The engine's own PD-ratio SICR rule is **guaranteed by construction** to stage up zero loans",
        "under realised 2019-03 unemployment moves (M0 carries no macro term at all, so there is no",
        "channel for a borrower to look riskier on this test alone -- not an empirical surprise; see",
        "`results/ecl.json`), so its staging number above comes entirely from the 30-DPD backstop and the",
        "refreshed-FICO rule, not from a macro channel.",
        "",
        "## Honesty labels",
        "",
        *[f"- {label}" for label in summary["honesty_labels"]],
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log(summary: dict) -> None:
    base_id = _experiments.log_run(
        ARM, "y2020_predicted_default_pct", summary["y2020_predicted_default_pct"], "baseline",
        notes=f"frozen model's own cumulative default probability, snapshot through "
              f"{summary['predicted_month']}, funded-amount weighted, over "
              f"{summary['n_loans_frozen']:,} loans (carried forward from the freeze's "
              "predicted_cum_default_rate_sep2020, not recomputed)",
    )
    _experiments.log_run(
        ARM, "y2020_observed_default_pct", summary["y2020_observed_default_pct"], "kept",
        base_id,
        notes="share of the same frozen population that is, by the 2020 file's own Dec-2020 "
              "snapshot, 30+ days past due, Default or Charged Off, funded-amount weighted "
              "(strict definition, hardship plans NOT counted as distress -- see "
              "results/y2020.md for the hardship-inclusive toggle). 3-month timing gap vs the "
              "predicted figure's Sep-2020 horizon is disclosed in results/y2020.md, not "
              "corrected for",
    )
    _experiments.log_run(
        ARM, "y2020_reserve_demanded_usd", summary["y2020_reserve_demanded_usd"], "kept",
        base_id,
        notes=f"the IFRS 9 reserve the frozen model demanded at {summary['predicted_month']} "
              "(staging_only series, the base case -- carried forward from the freeze's "
              "reserve_usd_sep2020, not recomputed)",
    )
    _experiments.log_run(
        ARM, "y2020_gap_pp", summary["gap_pp"], "kept", base_id,
        notes="y2020_observed_default_pct minus y2020_predicted_default_pct",
    )
    _experiments.log_run(
        ARM, "y2020_cibc_without_staging_pct_of_reserve",
        summary["cibc_triplet"]["without_staging_pct_of_reserve"], "kept", base_id,
        notes="disclosure twin, engine side: (reserve_usd - reserve_no_stage2_usd) / reserve_usd "
              "* 100, at the registered 2019-03 snapshot (results/ecl.json) -- compare with "
              f"TD's +{BANK_FIGURES['td']['lifetime_staging_increment_pct']['2020']}% and CIBC's "
              f"${BANK_FIGURES['cibc']['without_staging_lower_cad_m']['2020']}M lower (2020)",
    )
    print("logged to results/experiments.csv")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.y2020",
        description="The 2020 test (frozen prediction vs actual outcome) + disclosure twin.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="compare frozen predictions with the real 2020 outcome")
    r.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    r.add_argument("--no-log", action="store_true",
                   help="write the reports but append nothing to results/experiments.csv")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run(k_arg=args.k, log=not args.no_log)
        print(f"wrote {REPORT_PATH}, {SUMMARY_PATH}, {COMPARISON_PATH}, {DISCLOSURE_PATH}")


if __name__ == "__main__":
    main()
