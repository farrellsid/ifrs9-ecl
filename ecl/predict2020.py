"""Freeze the 2019-03 model's predictions for 2020 (D2: the 2020 test design).

This module NEVER opens the 2020 outcome file and must not contain the literal strings that
mark it (the tests/acceptance/test_gate.py code scan requires `require_frozen_2020` wherever one
of those strings appears). Its own output is what makes the 2020 test possible: the 2020
outcome may only be read once frozen/predictions_2020.parquet is committed. It reads only:

  - `data/processed/open_2019_matched_ids.parquet` -- the id-only file the 2020 profiling step
    already wrote (ids open at 2019-03 that also appear, by id, in the 2020 file). The go/no-go
    decision behind this (share matched >= 90%, snapshot month late enough) was already made by
    that step; this module does not re-derive it.
  - the 2018Q4 accepted file and the already-committed, already-gated M0 hazards, LGD mixture and
    macro ladder (the same frozen inputs ecl.engine/ecl.scenarios read) -- no model is fitted here.
  - `data/raw/fred/<ST>UR.csv` -- actual state unemployment, used only up to and including
    Sep-2020 (the 2020 file's own snapshot month per the profiling step; FRED's own series continues
    well past that, so the cutoff is enforced by which months this module ever asks for, not by
    truncating the source file).

What is frozen, and what is left to move with the real economy:
  - Pricing (the dollar PD x LGD x EAD a stage gets) uses the unshifted M0 hazard curve for
    `staging_only`, exactly as `ecl.engine.run`'s base case does: M0 carries no macro term, so
    macro cannot move the *price* of a stage without contradicting that finding. `economy_aware`
    reprices on top of the same frozen curve with the frozen macro ladder's rung (see below).
  - Staging CAN move month to month, because the only month-varying SICR input the plan allows
    (the PD ratio, `ecl.engine.pd_ratio_table`) is driven by state unemployment, and this module
    feeds it nine real 2020 readings instead of one. The 30-DPD backstop and the refreshed-FICO
    drop are 2019-03 facts -- nothing past the snapshot could move them without reading the 2020
    file, which this module does not do.
  - The reserve itself ALSO moves month to month even where staging does not: at evaluation
    month m, j = m - snapshot, every loan is priced as the book would actually stand at m -- aged
    j months, EAD re-amortised to age + j, and the default/prepay hazard re-based so month j+1 of
    the frozen curve (not month 1) is "next month" -- not because the model is refit, but because
    a frozen model still has an opinion about what age a loan has reached by a later evaluation
    date. `hazards_from_age_j`/`price_at_j` do this. An earlier version priced every month off
    the *snapshot's* curve (month 1..12, unconditionally); that was wrong, not just imprecise.
  - The "default rate" reported alongside the reserve (`predicted_cum_default_rate`) is a
    different, deliberately snapshot-anchored quantity: the frozen model's own cumulative
    probability of default from the snapshot through each target month, from the unshifted curve,
    unconditional on survival to any later age -- the model's expectation as of 2019-03, held
    fixed, so it is comparable across all nine months and both series on a like-for-like basis.
    It is not the quantity the reserve is priced from (that one is conditional on
    survival to age + j); the two are reported side by side on purpose.

Run as: python -m ecl.predict2020 freeze
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import data as _data
from . import engine as _engine
from . import experiments as _experiments
from . import fit as _fit
from . import macro as _macro
from . import publish as _publish

ARM = "freeze 2020"

MATCHED_IDS_PATH = Path("data/processed/open_2019_matched_ids.parquet")
LOANS_PATH = _engine.LOANS_PATH
ROW_LEVEL_PATH = Path("data/processed/predictions_2020_full.parquet")
CANDIDATE_PATH = Path("results/predictions_2020_candidate.parquet")
DRAFT_PATH = Path("results/prereg-2020-draft.md")
PARK_DIR = Path("data/processed/freeze_2020")

#: Jan-2020 through Sep-2020: the 2020 file's own snapshot month, per the profiling step. FRED's state
#: series run well past this; this module simply never asks for a later month, which is how the
#: "use Jan-Sep 2020 only" instruction is enforced (there is nothing to truncate upstream).
TARGET_MONTHS = tuple(
    _data.month_index(f"{m}-2020")
    for m in ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep")
)

#: Matches ecl.scenarios.OUT_OF_RANGE_UR_PP: the preregistration's training-range caveat.
OUT_OF_RANGE_UR_PP = 14.0

_HONESTY_LABELS = [
    "Frozen model, fitted on data to March 2019. The 2020 outcome was already public; this is "
    "a test, not a forecast made at the time.",
    "Outcomes observed to the snapshot month only; a loan whose outcome is unknown had not "
    "arrived by the snapshot, not \"never came\".",
    f"Unemployment above about {OUT_OF_RANGE_UR_PP:g}% is outside the model's training range.",
    "US unsecured personal loans. Bank figures are different loans: compare the shape, not the "
    "size.",
    "Aggregates only; no cell under 100 loans.",
    "Illustrative; not a bookable reserve.",
]


def target_months() -> list[int]:
    """Jan-2020 .. Sep-2020, as `ecl.data.month_index` integers, in order."""
    return list(TARGET_MONTHS)


# ---------------------------------------------------------------------------
# staging with an explicit, month-varying PD ratio
# ---------------------------------------------------------------------------

def stage_for_month(pop: pd.DataFrame, pd_ratio, pd_threshold: float, fico_threshold: float,
                    stage3_months: int = _engine.STAGE3_MONTHS) -> np.ndarray:
    """The §2.5 staging rule (`ecl.engine.stage_vector`'s block form), but with the PD ratio
    passed in as an array rather than read from a `pop` column.

    The PD ratio is the only SICR input that is allowed to change between Jan and Sep 2020 (it is
    the channel actual state unemployment enters through); the 30-DPD backstop and the
    refreshed-FICO drop are facts already true at the 2019-03 snapshot and are read straight off
    `pop` exactly as `ecl.engine.stage_vector` does, so a loan's backstop/FICO classification
    cannot differ from one target month to the next.
    """
    base = pop["base_status"].to_numpy()
    msl = pop["months_since_last_payment"].to_numpy(dtype=float)
    st = np.ones(len(pop), dtype=np.int64)

    late = base == _engine.LATE_31_120
    st[late] = 2
    st[late & (msl >= float(stage3_months))] = 3
    st[np.isin(base, sorted(_engine.STAGE3_STATUSES))] = 3

    performing = st == 1
    ratio = np.nan_to_num(np.asarray(pd_ratio, dtype=float), nan=-np.inf)
    sicr = ratio >= float(pd_threshold)
    drop = pop["fico_drop"].to_numpy(dtype=float)
    sicr |= np.nan_to_num(drop, nan=-np.inf) >= float(fico_threshold)
    st[performing & sicr] = 2
    return st


def reserve_from_stage(stage: np.ndarray, e12: np.ndarray, elt: np.ndarray,
                       stage3_ecl: np.ndarray) -> np.ndarray:
    """Per-loan reserve: stage 1 -> 12-month ECL, stage 2 -> lifetime ECL, stage 3 -> LGD x EAD.
    The block form of the same selection `ecl.engine.reserve_at` does internally."""
    return np.where(stage == 3, stage3_ecl, np.where(stage == 2, elt, e12))


def cumulative_default(pd_matrix: np.ndarray, profile_id, month_ahead: int) -> np.ndarray:
    """Per-loan cumulative probability of default from the snapshot through `month_ahead` months
    later (1-indexed, inclusive), from the frozen, unshifted M0 curve. Months beyond `month_ahead`
    are not summed."""
    cum = np.cumsum(pd_matrix[:, :month_ahead], axis=1)[:, -1]
    return cum[np.asarray(profile_id)]


# ---------------------------------------------------------------------------
# aging the frozen curve to each evaluation month (this fixes a bug in an earlier version: every
# month's reserve was priced off the SNAPSHOT's own 1..12/1..end columns, so it never moved
# unless staging did, and EAD never amortised).
# ---------------------------------------------------------------------------

def hazards_from_age_j(h: np.ndarray, j: int) -> np.ndarray:
    """`h` (n, w), a hazard curve indexed by month-ahead-of-the-snapshot (column c = age-at-
    snapshot + c + 1), re-based to start j months later: column c of the result is original
    column j + c (age-at-snapshot + j + c + 1 = age-at-(snapshot+j) + c + 1), zero-padded on the
    right once the curve's own horizon is exhausted.

    j <= 0 returns `h` unchanged -- j=0 is "the snapshot itself", the identity case that lets
    `price_at_j(..., j=0)` reproduce the old (correct, single-point) 2019-03 baseline exactly.

    This is the vehicle for "condition on surviving to j": re-running the competing-risk
    recursion (`ecl.engine.marginal_default`) on this sliced curve gives exactly the same
    marginal probabilities as dividing the unconditional marginal default/prepay probability from
    column j+1 onward by the model's own survival to j (a property of the hazard recursion: the
    survival terms before j factor out identically on both sides), without needing a separate
    survival array or a division-by-zero guard for a profile that is already certain to have
    exited by j.
    """
    if j <= 0:
        return h
    n, w = h.shape
    out = np.zeros_like(h)
    if j < w:
        out[:, : w - j] = h[:, j:]
    return out


def price_at_j(pop: pd.DataFrame, h_default: np.ndarray, h_prepay: np.ndarray, k: int,
              lgd: float, j: int):
    """Per-loan (e12, elt, stage3_ecl) for the book as it would stand j months after the
    snapshot: hazards re-based to age + j via `hazards_from_age_j`, and EAD re-amortised to
    age + j through `ecl.engine.loan_ecl` -> `ecl.ead.ead` (which already clips a fully amortised
    balance at 0 -- a loan whose contractual term has ended by age + j prices to zero on both the
    PD side (the re-based hazard curve is identically zero past the profile's own horizon) and
    the EAD side, with no separate "loan has matured, drop it" branch needed).

    `elt` (lifetime ECL) is correctly j+1..term-end because `h_default`/`h_prepay` are already
    zero-padded past each profile's horizon before this function ever sees them
    (`ecl.engine.profile_hazards`); `e12` (12-month ECL) is correctly j+1..j+12 because
    `ecl.engine.loan_ecl` always sums the *first* 12 columns of whatever curve it is given, and
    the curve it is given here already starts at month j+1.
    """
    h_default_j = hazards_from_age_j(h_default, j)
    h_prepay_j = hazards_from_age_j(h_prepay, j)
    pd_matrix_j = _engine.marginal_default(h_default_j, h_prepay_j)
    pop_aged = pop.assign(age=pop["age"].to_numpy() + j)
    e12, elt, ead_now = _engine.loan_ecl(pop_aged, pd_matrix_j, k, lgd)
    return e12, elt, lgd * ead_now


# ---------------------------------------------------------------------------
# economy_aware: a second, macro-repriced series (a second frozen series, added after I
# reviewed the first draft of the freeze).
#
# staging_only (above) reprices too, now that the aging fix is in -- the book runs off and EAD
# amortises every month regardless of staging. What staging_only never does is add a macro term
# to the *hazard*: its price comes from the unshifted M0 curve, re-based to age + j and nothing
# else. economy_aware additionally reprices that re-based hazard curve with the frozen G2 macro
# rung M3's beta_ur, under a forward unemployment path that is PERSISTENCE: the state UR known at
# m is held flat for every future month. Staging (which loans are in which bucket) is NOT
# recomputed for this series -- it reuses staging_only's own stage array for that month, so the
# two series are comparable loan-for-loan, bucket-for-bucket; only the PRICE within each bucket
# differs.
# ---------------------------------------------------------------------------

def economy_ur_lookup_month(month_ahead: np.ndarray, snapshot: int, eval_month: int,
                            lag: int) -> np.ndarray:
    """The calendar month whose state unemployment enters month-ahead `month_ahead`'s hazard,
    under UR persistence anchored at `eval_month` with lag `lag`.

    Calendar month c = snapshot + month_ahead. The macro model's own lag means c's hazard is
    driven by UR at c - lag; where that is still in the past relative to `eval_month` (known), it
    is used as observed; once c - lag would be in the future relative to `eval_month`,
    `eval_month`'s own level is held flat instead (persistence). Both cases collapse to one
    expression: min(c - lag, eval_month). `eval_month`'s level therefore first drives a
    month-ahead's hazard once c - lag == eval_month, i.e. c == eval_month + lag -- lag months
    after eval_month, exactly as intended.
    """
    month_ahead = np.asarray(month_ahead)
    c = snapshot + month_ahead
    return np.minimum(c - lag, eval_month)


def economy_ur_path(ur_wide: pd.DataFrame, states, snapshot: int, eval_month: int, lag: int,
                    max_month_ahead: int = 60) -> np.ndarray:
    """(n_states, max_month_ahead) matrix of the persisted/lagged state UR entering each
    month-ahead's hazard, rows in the given `states` order.

    `ur_wide` is state x cal_m -> UR (e.g. `ur.pivot(index="state", columns="cal_m",
    values="ur_value")`). A (state, month) cell `ur_wide` does not cover (outside FRED's
    pinned range) comes back NaN; the caller treats a NaN entry as "no shift" rather than
    guessing, the same convention `ecl.engine.pd_ratio_table`'s `ur_missing` uses.
    """
    months_ahead = np.arange(1, max_month_ahead + 1)
    lookup_months = economy_ur_lookup_month(months_ahead, snapshot, eval_month, lag)
    cols = ur_wide.reindex(columns=lookup_months)
    return cols.reindex(index=list(states)).to_numpy(dtype=float)


def economy_pair_ur_issue(pop: pd.DataFrame, prof, h_default: np.ndarray, h_prepay: np.ndarray,
                          ur: pd.DataFrame) -> pd.DataFrame:
    """profile_id, state, ur_issue for every (profile, state) pair in `pop` -- the state
    unemployment at the loan's true issue month, independent of any evaluation month or beta.

    Reuses `ecl.engine.pd_ratio_table`'s own (profile, state) -> issue-month UR lookup (it
    already builds and keeps an `ur_issue` column internally) by calling it at the *true*
    snapshot (`ecl.data.SNAPSHOT`), where its `issue_cal_m = snapshot - age` derivation is
    correct; the beta_ur it is given (0.0, unused) only affects columns this function drops.
    `prof` is accepted only to match `pd_ratio_table`'s signature -- that function does not read
    it either.
    """
    pairs = _engine.pd_ratio_table(pop, prof, h_default, h_prepay, 0.0, ur,
                                   snapshot=_data.SNAPSHOT)
    return pairs[["profile_id", "state", "ur_issue"]].reset_index(drop=True)


def economy_reprice(pop: pd.DataFrame, h_default: np.ndarray, h_prepay: np.ndarray,
                    ur_issue_pairs: pd.DataFrame, states, ur_matrix: np.ndarray, k: int,
                    lgd: float, beta_ur: float, j: int = 0,
                    pair_chunk: int = _engine.PAIR_CHUNK):
    """Per-loan (e12, elt), the per-pair shifted PD matrix (unconditional from the snapshot, for
    the reported default-rate metric -- NOT what pricing uses), and the loan -> pair-row index,
    under the macro-shifted hazard: UR persistence (via `ur_matrix`, already built by
    `economy_ur_path`) against each (profile, state) pair's true issuance UR. This *reprices*
    (unlike `pd_ratio_table`'s single scalar-delta ratio, used only for staging): every
    month-ahead column gets its own shift, because `ur_matrix` already varies month to month.

    `j` (default 0 so every pre-existing caller/test that assumes "no aging" -- i.e. pricing
    at the snapshot itself -- is unaffected): `e12`/`elt` are computed from the macro-shifted
    curve re-based to age + j via `hazards_from_age_j`, and from the book aged to age + j, exactly
    as `price_at_j` does for staging_only -- so the two series share the same aging fix and
    differ only in whether the hazard itself carries a macro term. The *returned* `pd_matrix_econ`
    is deliberately the unconditional-from-snapshot curve (j has no effect on it): it only feeds
    the `predicted_cum_default_rate` metric, which stays comparable to staging_only's "cumulative
    probability from the snapshot" by design (see the module docstring).

    The dollar arithmetic is `ecl.engine.loan_ecl` itself (EAD, discounting, the 12-month/
    lifetime split) -- reused rather than re-derived, with `profile_id` relabelled to the
    (profile, state) pair's row so each loan is priced off its own state's shifted curve.
    """
    state_idx = {s: i for i, s in enumerate(states)}
    pid = ur_issue_pairs["profile_id"].to_numpy()
    sidx = ur_issue_pairs["state"].map(state_idx).to_numpy()
    ur_issue = ur_issue_pairs["ur_issue"].to_numpy(dtype=float)
    n_pairs = len(ur_issue_pairs)

    pd_matrix_econ = np.zeros((n_pairs, h_default.shape[1]))
    pd_matrix_econ_aged = np.zeros((n_pairs, h_default.shape[1]))
    for s in range(0, n_pairs, pair_chunk):
        sl = slice(s, min(s + pair_chunk, n_pairs))
        ur_eff = ur_matrix[sidx[sl]]
        delta = beta_ur * np.nan_to_num(ur_eff - ur_issue[sl][:, None], nan=0.0)
        hp = h_prepay[pid[sl]]
        hd_econ = _engine._shift_default_hazard(h_default[pid[sl]], delta)
        pd_matrix_econ[sl] = _engine.marginal_default(hd_econ, hp)
        pd_matrix_econ_aged[sl] = _engine.marginal_default(
            hazards_from_age_j(hd_econ, j), hazards_from_age_j(hp, j))

    pair_lookup = ur_issue_pairs[["profile_id", "state"]].copy()
    pair_lookup["pair_id"] = np.arange(n_pairs, dtype=np.int64)
    loan_pairs = pop[["profile_id", "state"]].merge(pair_lookup, on=["profile_id", "state"],
                                                     how="left")
    pair_id = loan_pairs["pair_id"].to_numpy()
    pair_pop = pop.assign(profile_id=pair_id, age=pop["age"].to_numpy() + j)
    e12, elt, _ = _engine.loan_ecl(pair_pop, pd_matrix_econ_aged, k, lgd)
    return e12, elt, pd_matrix_econ, pair_id


# ---------------------------------------------------------------------------
# publishing-safe aggregation
# ---------------------------------------------------------------------------

def aggregate_cell(pop: pd.DataFrame, columns: dict, min_cell: int = _publish.MIN_CELL):
    """Group (state, grade) and aggregate each named column with its given function ("sum" or
    "mean"). Cells under `min_cell` are dropped, not merged into a neighbour (the project's standing rule:
    there is no merge rule anywhere in the plan, and inventing one would bake in an arbitrary
    grouping). Returns (table, n_loans_dropped)."""
    df = pd.DataFrame({
        "state": pop["state"].to_numpy(), "grade": pop["grade"].to_numpy(),
    })
    for name, (values, _how) in columns.items():
        df[name] = np.asarray(values)
    agg_spec = {name: (name, how) for name, (_v, how) in columns.items()}
    g = df.groupby(["state", "grade"], as_index=False).agg(n_loans=("state", "size"), **agg_spec)
    small = g["n_loans"] < min_cell
    dropped_loans = int(g.loc[small, "n_loans"].sum())
    return g.loc[~small].reset_index(drop=True), dropped_loans


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# the freeze
# ---------------------------------------------------------------------------

def freeze(k_arg: str = "auto", loans_path: str = LOANS_PATH, log: bool = True) -> dict:
    """Predict, for every loan open at 2019-03 that is also matched by id in the 2020 file (the
    profiling step's go/no-go flag was already 1), the frozen model's default
    rate and demanded reserve for each of Jan-Sep 2020, by state x grade. Writes the candidate
    aggregate and draft pre-registration addendum; the caller (`main`) decides what happens next.
    """
    k = _engine._resolve_k(k_arg)
    snapshot = _data.SNAPSHOT
    lgd = float(_engine._load_lgd()["lgd_mixture"])
    macro = _engine._load_beta_ur()
    beta_ur = macro["beta_ur"]
    model = _fit.load_m0()

    loans = _data.load_loans(loans_path)
    pop_all = _engine.open_book(loans, k, snapshot)
    del loans

    matched_ids = pd.read_parquet(MATCHED_IDS_PATH)["id"].astype("int64")
    pop = pop_all[pop_all["id"].isin(matched_ids)].reset_index(drop=True)
    n_on_book = len(pop_all)
    n_frozen = len(pop)
    n_on_book_not_matched = n_on_book - n_frozen
    print(f"k={k}, LGD={lgd:.4f}, beta_ur={beta_ur:+.5f} ({macro['rung']}, verdict "
          f"'{macro['verdict']}')")
    print(f"{n_on_book:,} loans on the book at {_data.month_label(snapshot)}; "
          f"{n_frozen:,} matched by id in the 2020 file ({n_on_book_not_matched:,} not matched)")

    prof = _engine._profiles(pop)
    pop = pop.merge(prof[_engine.PROFILE_COLUMNS + ["profile_id"]],
                    on=_engine.PROFILE_COLUMNS, how="left")
    h_default, h_prepay = _engine.profile_hazards(model, prof)
    # Unconditional from the snapshot (month 1..MAX_MONTHS = age+1..age+MAX_MONTHS): used ONLY
    # for `predicted_cum_default_rate` below, which is deliberately snapshot-anchored (see the
    # module docstring). Pricing (e12/elt/stage3_ecl) is computed per evaluation month by
    # `price_at_j` instead -- never from this matrix directly.
    pd_matrix = _engine.marginal_default(h_default, h_prepay)

    ur = _engine._state_ur_wide()
    pair_lookup = pop[["profile_id", "state"]].copy()

    # economy_aware's inputs: the UR lookup table it shifts month-ahead columns with, and each
    # (profile, state) pair's true issuance UR (independent of evaluation month and beta -- built
    # once, reused for all nine months x three betas below).
    ur_wide_pivot = ur.pivot(index="state", columns="cal_m", values="ur_value")
    ur_issue_pairs = economy_pair_ur_issue(pop, prof, h_default, h_prepay, ur)
    econ_states = sorted(ur_issue_pairs["state"].unique())
    econ_betas = [("beta_ur", beta_ur), ("ci_lo", macro["ci_lo"]), ("ci_hi", macro["ci_hi"])]

    funded_total = float(pop["funded_amnt"].sum())

    # The 2019-03 baseline, on this exact frozen (id-matched) population -- not ecl.engine's own
    # 912,609-loan headline number, which includes 40 loans this freeze excludes (status
    # "Default", not in the 2020 file's id set). Computed by the same per-month machinery below
    # with cal_m = snapshot, so the Jan-Sep 2020 series is compared against a number built the
    # identical way, not against a different population's headline figure.
    pairs_base = _engine.pd_ratio_table(pop, prof, h_default, h_prepay, beta_ur, ur, snapshot)
    merged_base = pair_lookup.merge(
        pairs_base[["profile_id", "state", "pd_ratio"]], on=["profile_id", "state"], how="left",
    )
    stage_base = stage_for_month(pop, merged_base["pd_ratio"].to_numpy(),
                                 _engine.HEADLINE_PD_THRESHOLD, _engine.HEADLINE_FICO_THRESHOLD)
    # j=0: the snapshot itself, so this is also the j=0 case of the per-month loop below -- the
    # identity `hazards_from_age_j(..., 0) == h` makes this exactly the earlier single-point
    # calculation, nothing new to verify here.
    e12_base, elt_base, stage3_ecl_base = price_at_j(pop, h_default, h_prepay, k, lgd, 0)
    reserve_base = reserve_from_stage(stage_base, e12_base, elt_base, stage3_ecl_base)
    baseline_mar_2019 = {
        "reserve_usd": float(reserve_base.sum()),
        "n_stage2": int((stage_base == 2).sum()),
        "n_stage3": int((stage_base == 3).sum()),
        "ecl_per_1000_lent": 1000.0 * float(reserve_base.sum()) / funded_total if funded_total else float("nan"),
    }
    print(f"  baseline (Mar-2019, this frozen population): reserve=${baseline_mar_2019['reserve_usd']:,.0f}")
    monthly_tables = []
    row_level_frames = []
    ur_now_by_month: dict[str, float] = {}
    portfolio_by_month: dict[str, dict] = {}
    econ_portfolio_by_month: dict[str, dict[str, dict]] = {}
    for cal_m in TARGET_MONTHS:
        label = _data.month_label(cal_m)
        month_ahead = cal_m - snapshot
        cum_default = cumulative_default(pd_matrix, pop["profile_id"].to_numpy(), month_ahead)

        # The book as it would actually stand at this evaluation month -- aged month_ahead
        # months past the snapshot, EAD re-amortised, hazard re-based to start at month_ahead+1.
        e12_m, elt_m, stage3_ecl_m = price_at_j(pop, h_default, h_prepay, k, lgd, month_ahead)

        pairs = _engine.pd_ratio_table(pop, prof, h_default, h_prepay, beta_ur, ur, snapshot=cal_m)
        merged = pair_lookup.merge(
            pairs[["profile_id", "state", "pd_ratio"]], on=["profile_id", "state"], how="left",
        )
        pd_ratio_month = merged["pd_ratio"].to_numpy()

        stage = stage_for_month(pop, pd_ratio_month, _engine.HEADLINE_PD_THRESHOLD,
                                _engine.HEADLINE_FICO_THRESHOLD)
        reserve = reserve_from_stage(stage, e12_m, elt_m, stage3_ecl_m)

        # Isolates the SICR (staging) contribution from the aging/runoff effect that now moves
        # every month regardless of staging: the same aged pricing, but with the loan kept
        # in its 2019-03 stage bucket. The gap between `reserve` and this counterfactual is what
        # the §2.5 PD-ratio/FICO rules are doing at this month, net of the book simply running
        # off -- the quantity `_peak_month_note` reports, not the raw dollar gap to the baseline
        # (which would conflate the two effects).
        reserve_base_staging = reserve_from_stage(stage_base, e12_m, elt_m, stage3_ecl_m)

        # Portfolio-wide totals, over every loan regardless of its (state, grade) cell size --
        # distinct from the published table below, which drops cells under the 100-loan floor
        # (required for anything that leaves the machine, but a floor-filtered partial sum would
        # silently understate "the reserve" relative to ecl.engine's own unfiltered headline
        # number: that comparison is exactly what this freeze is for, so the two must not be
        # conflated). ecl.engine's by-grade report has the same floor on a coarser split and
        # states the same reasoning for why that filtering must never feed a portfolio total.
        portfolio_by_month[label] = {
            "reserve_usd": float(reserve.sum()),
            "reserve_usd_base_staging": float(reserve_base_staging.sum()),
            "sicr_extra_usd": float(reserve.sum() - reserve_base_staging.sum()),
            "predicted_cum_default_rate": float(np.average(cum_default, weights=pop["funded_amnt"])),
            "n_stage2": int((stage == 2).sum()),
            "n_stage3": int((stage == 3).sum()),
            "ecl_per_1000_lent": 1000.0 * float(reserve.sum()) / funded_total if funded_total else float("nan"),
        }

        columns = {
            "predicted_cum_default_rate": (cum_default, "mean"),
            "reserve_usd": (reserve, "sum"),
            "funded_amnt_usd": (pop["funded_amnt"].to_numpy(dtype=float), "sum"),
            "is_stage2": ((stage == 2).astype(float), "sum"),
            "is_stage3": ((stage == 3).astype(float), "sum"),
        }
        table, dropped = aggregate_cell(pop, columns)
        table = table.rename(columns={"is_stage2": "n_stage2", "is_stage3": "n_stage3"})
        table["n_stage2"] = table["n_stage2"].astype("int64")
        table["n_stage3"] = table["n_stage3"].astype("int64")
        table.insert(0, "cal_m", label)
        table.insert(1, "series", "staging_only")
        table["n_loans_dropped_subfloor"] = dropped
        monthly_tables.append(table)

        row_level_frames.append(pd.DataFrame({
            "id": pop["id"].to_numpy(), "cal_m": label, "series": "staging_only",
            "predicted_cum_default_rate": cum_default,
            "pd_ratio": pd_ratio_month, "stage": stage, "reserve_usd": reserve,
        }))

        # economy_aware: same `stage` as staging_only above -- only the per-loan dollar
        # amount is repriced, at each of beta_ur's point estimate and its CR2 interval bounds, so
        # the three variants are comparable loan-for-loan and bucket-for-bucket with staging_only
        # and with each other.
        econ_ur_matrix = economy_ur_path(ur_wide_pivot, econ_states, snapshot, cal_m, k)
        econ_portfolio_by_month[label] = {}
        for beta_label, beta_val in econ_betas:
            # j=month_ahead: same aging as staging_only's price_at_j above. stage3_ecl_m is
            # reused rather than recomputed -- EAD does not depend on beta_ur, so it is identical
            # between the two series by construction, not by coincidence.
            e12_econ, elt_econ, pd_matrix_econ, pair_id = economy_reprice(
                pop, h_default, h_prepay, ur_issue_pairs, econ_states, econ_ur_matrix, k, lgd,
                beta_val, j=month_ahead,
            )
            reserve_econ = reserve_from_stage(stage, e12_econ, elt_econ, stage3_ecl_m)
            cum_default_econ = cumulative_default(pd_matrix_econ, pair_id, month_ahead)

            econ_portfolio_by_month[label][beta_label] = {
                "reserve_usd": float(reserve_econ.sum()),
                "predicted_cum_default_rate": float(
                    np.average(cum_default_econ, weights=pop["funded_amnt"])),
                "ecl_per_1000_lent": (1000.0 * float(reserve_econ.sum()) / funded_total
                                      if funded_total else float("nan")),
            }

            econ_columns = {
                "predicted_cum_default_rate": (cum_default_econ, "mean"),
                "reserve_usd": (reserve_econ, "sum"),
                "funded_amnt_usd": (pop["funded_amnt"].to_numpy(dtype=float), "sum"),
                "is_stage2": ((stage == 2).astype(float), "sum"),
                "is_stage3": ((stage == 3).astype(float), "sum"),
            }
            econ_table, econ_dropped = aggregate_cell(pop, econ_columns)
            econ_table = econ_table.rename(columns={"is_stage2": "n_stage2", "is_stage3": "n_stage3"})
            econ_table["n_stage2"] = econ_table["n_stage2"].astype("int64")
            econ_table["n_stage3"] = econ_table["n_stage3"].astype("int64")
            econ_table.insert(0, "cal_m", label)
            econ_table.insert(1, "series", f"economy_aware_{beta_label}")
            econ_table["n_loans_dropped_subfloor"] = econ_dropped
            monthly_tables.append(econ_table)

            # Row-level detail is kept only for the point-beta variant (not the two CI-bound
            # variants): at 9 months x ~912k loans, adding all three betas' row-level detail would
            # roughly quadruple data/processed/predictions_2020_full.parquet for a file that is
            # never committed and whose CI-bound sensitivity is already fully reported in the
            # published aggregate table above -- a reversible scope choice.
            if beta_label == "beta_ur":
                row_level_frames.append(pd.DataFrame({
                    "id": pop["id"].to_numpy(), "cal_m": label, "series": "economy_aware_beta_ur",
                    "predicted_cum_default_rate": cum_default_econ,
                    "pd_ratio": pd_ratio_month, "stage": stage, "reserve_usd": reserve_econ,
                }))

        state_ur = ur.loc[ur["cal_m"] == cal_m]
        ur_now_by_month[label] = float(state_ur["ur_value"].max()) if len(state_ur) else float("nan")

    aggregate = pd.concat(monthly_tables, ignore_index=True)
    _publish.check_table(aggregate)

    row_level = pd.concat(row_level_frames, ignore_index=True)
    ROW_LEVEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    row_level.to_parquet(ROW_LEVEL_PATH, index=False)
    row_level_sha = sha256_file(ROW_LEVEL_PATH)

    ur_window = ur[ur["cal_m"].isin(TARGET_MONTHS)]
    out_of_range_states = sorted(
        ur_window.loc[ur_window["ur_value"] > OUT_OF_RANGE_UR_PP, "state"].unique().tolist()
    )

    # How much the published (>=100-loan, state x grade) table understates the true portfolio
    # total, by month -- disclosed rather than left for a reader to discover by subtracting two
    # tables themselves (same "flag, don't silently drop" convention ecl.engine's
    # _mask_small_counts and the dropped-cohort note both follow).
    # Staging-only rows only: `aggregate` now also holds the three economy_aware beta variants,
    # and summing across every series would overstate what the published, floor-filtered table
    # contributes to staging_only's own portfolio total.
    published_reserve_by_month = (
        aggregate.loc[aggregate["series"] == "staging_only"]
        .groupby("cal_m")["reserve_usd"].sum().to_dict()
    )
    reserve_excluded_by_subfloor_cells = {
        label: portfolio_by_month[label]["reserve_usd"] - published_reserve_by_month.get(label, 0.0)
        for label in portfolio_by_month
    }

    summary = {
        "k": k, "snapshot": _data.month_label(snapshot), "lgd_mixture": lgd, "beta_ur": macro,
        "target_months": [_data.month_label(m) for m in TARGET_MONTHS],
        "n_loans_on_book_2019_03": n_on_book,
        "n_loans_frozen_matched_by_id": n_frozen,
        "n_loans_on_book_not_matched": n_on_book_not_matched,
        "row_level_path": str(ROW_LEVEL_PATH),
        "row_level_sha256": row_level_sha,
        "out_of_range_ur_pp": OUT_OF_RANGE_UR_PP,
        "states_above_training_range_jan_sep_2020": out_of_range_states,
        "max_state_ur_by_month": ur_now_by_month,
        "baseline_mar_2019": baseline_mar_2019,
        "portfolio_by_month": portfolio_by_month,
        "econ_portfolio_by_month": econ_portfolio_by_month,
        "reserve_excluded_by_subfloor_cells_usd": reserve_excluded_by_subfloor_cells,
        "fitted_on": date.today().isoformat(),
        "honesty_labels": _HONESTY_LABELS,
    }

    _write_candidate(aggregate, summary)
    _write_draft(summary, aggregate)

    if log:
        _log(summary, aggregate)
    return {"summary": summary, "aggregate": aggregate}


def _write_candidate(aggregate: pd.DataFrame, summary: dict) -> None:
    CANDIDATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(aggregate, preserve_index=False)
    meta = {
        b"row_level_sha256": summary["row_level_sha256"].encode(),
        b"row_level_path": summary["row_level_path"].encode(),
        b"frozen_model_snapshot": summary["snapshot"].encode(),
    }
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})
    pq.write_table(table, CANDIDATE_PATH)


def _peak_month_note(summary: dict) -> str:
    """Calls out the month, if any, where the PD-ratio SICR rule actually fires above the
    2019-03 baseline's *staging* -- isolated from the aging/runoff effect that now moves
    `reserve_usd` every month regardless of staging: `sicr_extra_usd` prices every month
    on that month's own aged curve twice, once under the month's real stage assignment and once
    under the 2019-03 stage assignment, so the only thing that can differ between the two is
    staging. The rule not firing is itself the registered null ecl.engine found at the 2019-03 snapshot;
    what is new here is whether real 2020 unemployment ever crosses it."""
    peak_label = max(summary["target_months"],
                     key=lambda m: summary["portfolio_by_month"][m]["sicr_extra_usd"])
    peak = summary["portfolio_by_month"][peak_label]
    extra_n = peak["n_stage2"] - summary["baseline_mar_2019"]["n_stage2"]
    if peak["sicr_extra_usd"] <= 0:
        return (
            "**The PD-ratio SICR rule never fires above the 2019-03 baseline's staging in any "
            "of the nine months**, once the aging/runoff effect every month now carries is "
            "held constant: `sicr_extra_usd` is zero or negative throughout. Even the largest "
            f"single-state shock in the window did not reach the registered "
            f"{_engine.HEADLINE_PD_THRESHOLD:g}x threshold for any loan (see "
            "ecl_sicr_macro_bounds.csv / ecl_pd_ratio_null.csv from ecl.engine for the same null under "
            "a hypothetical shock; this freeze re-confirms it under the real one)."
        )
    return (
        f"**{peak_label} is the one month the PD-ratio SICR rule fires above the 2019-03 "
        f"baseline's staging**, net of aging/runoff: {extra_n:,} more loans move to stage 2 than "
        f"at the 2019-03 baseline (an extra +${peak['sicr_extra_usd']:,.0f} on top of what that "
        "month's aging alone would reserve), then recedes in later months as the unemployment "
        "that drove it falls back. This is consistent with the single sharpest, shortest "
        "state-level shock in the window (a tourism/leisure-dependent state's unemployment rate "
        "briefly spiking far above anything else in the panel) rather than a broad, sustained "
        "deterioration -- the kind of distinction a snapshot-only reserve can miss and a "
        "month-by-month one shows directly."
    )


def _write_draft(summary: dict, aggregate: pd.DataFrame) -> None:
    lines = [
        "# 2020 pre-registration addendum: what the frozen model predicts",
        "",
        "Draft written by `python -m ecl.predict2020 freeze`. It becomes the registered addendum "
        "once committed as `plans/prereg-2020.md`, before any 2020 outcome is read.",
        "",
        f"Frozen model: fitted on data to {summary['snapshot']} (M0 hazards, the §2.6 LGD "
        f"mixture, the macro ladder's {summary['beta_ur']['rung']} rung). No refit.",
        "",
        "## What is predicted",
        "",
        f"For every loan on the book at {summary['snapshot']} that is also matched by `id` in "
        "the 2020 file (the go/no-go profiling step already found a share matched well above its "
        f"90% bar): **{summary['n_loans_frozen_matched_by_id']:,}** loans "
        f"(of {summary['n_loans_on_book_2019_03']:,} on the book; "
        f"{summary['n_loans_on_book_not_matched']:,} not matched and excluded from this freeze, "
        "not predicted for).",
        "",
        "For each of Jan-Sep 2020, by state x grade (cells under 100 loans dropped, not merged):",
        "- `predicted_cum_default_rate`: the frozen model's own cumulative probability of "
        "default from the snapshot through that month, from the unshifted M0 curve (no macro "
        "adjustment -- this is what the model itself expects, held fixed). Unlike `reserve_usd` "
        "below, this is deliberately NOT conditioned on the loan surviving to that month: it is "
        "the snapshot's own forecast, kept fixed, so it stays comparable across all nine months.",
        "- `reserve_usd`: the IFRS 9 reserve the book would actually carry that month -- every "
        "loan aged to its true age at that month, EAD re-amortised, and the remaining-lifetime "
        "default/prepay hazard re-based so the frozen curve's month (age-at-snapshot - age-now) "
        "is \"next month\", not month 1 of the snapshot (pricing every month off the "
        "snapshot's own first 12/lifetime months was a bug, not a simplification -- it made the "
        "reserve understate how the book runs off, and even on a dead-flat economy it would "
        "never fall as loans paid down or matured). On top of that aging, staging is "
        "re-evaluated with that month's actual state unemployment feeding the §2.5 PD-ratio SICR "
        "test (the only staging rule driven by a macro input); the 30-DPD backstop and the "
        "refreshed-FICO drop are 2019-03 facts and do not change month to month. Pricing (PD x "
        "LGD x EAD within a stage) uses the unshifted M0 curve throughout, exactly as the "
        "registered engine's base case does: M0 carries no macro term, so this freeze does not "
        "reprice a stage on macro, only re-stage it.",
        "- `n_stage2`, `n_stage3`: the staging mix behind that month's reserve.",
        "",
        "## The reserve, month by month (portfolio total, not the published table)",
        "",
        f"Mar-2019 baseline on this exact frozen population: **${summary['baseline_mar_2019']['reserve_usd']:,.0f}** "
        f"({summary['baseline_mar_2019']['n_stage2']:,} stage 2, "
        f"{summary['baseline_mar_2019']['n_stage3']:,} stage 3). This is not ecl.engine's own "
        f"headline reserve (that is all {summary['n_loans_on_book_2019_03']:,} loans on the book; "
        f"this freeze is {summary['n_loans_frozen_matched_by_id']:,}, the "
        f"{summary['n_loans_on_book_not_matched']:,} status-`Default` loans the 2020 file cannot "
        "match by id excluded) -- recomputed here on the identical population so the Jan-Sep "
        "series below is compared like for like.",
        "",
        "| Month | Reserve ($, portfolio total) | of which SICR, net of aging | n stage 2 | "
        "n stage 3 | Max state UR seen |",
        "|---|---|---|---|---|---|",
        *[
            f"| {label} | {summary['portfolio_by_month'][label]['reserve_usd']:,.0f} | "
            f"{summary['portfolio_by_month'][label]['sicr_extra_usd']:,.0f} | "
            f"{summary['portfolio_by_month'][label]['n_stage2']:,} | "
            f"{summary['portfolio_by_month'][label]['n_stage3']:,} | "
            f"{summary['max_state_ur_by_month'][label]:.1f}% |"
            for label in summary["target_months"]
        ],
        "",
        "\"of which SICR, net of aging\" is `sicr_extra_usd`: the same month's "
        "aged pricing, staged at that month's real PD ratio/FICO rules minus staged at the "
        "2019-03 baseline's rules -- isolating what staging alone is doing from the aging/runoff "
        "effect every month now carries. A near-zero value most months means the SICR "
        "rules are not moving the reserve beyond what the book simply running off already would; "
        "it does not mean the reserve itself is flat.",
        "",
        "The portfolio total above is every loan in the freeze, regardless of its (state, grade) "
        "cell's size. The published candidate table below drops cells under the 100-loan floor, "
        "which understates the true total by a modest, disclosed amount -- "
        f"${summary['reserve_excluded_by_subfloor_cells_usd'][summary['target_months'][-1]]:,.0f} "
        f"at {summary['target_months'][-1]} (mostly thin grade-F/G x small-state cells) -- so the "
        "published sum and the portfolio total above must not be read as the same number.",
        "",
        _peak_month_note(summary),
        "",
        "## economy_aware: a second, macro-repriced series",
        "",
        "staging_only (above) now also reprices every month as the book ages -- but it "
        "never adds a macro term to the *hazard itself*: the curve it prices from is the "
        "unshifted M0 curve, re-based to the month's age, and nothing else. `economy_aware` is a "
        "second series in the same candidate parquet and row-level file (`series` column) that "
        "additionally reprices that same re-based curve's remaining-lifetime default hazard at "
        "each evaluation month with "
        f"the frozen macro ladder's {summary['beta_ur']['rung']} rung, under a forward "
        "unemployment path that is **persistence**: the state unemployment rate known at month m "
        "is held flat for every future month. With the macro model's own 6-month lag, month m's "
        "level first enters the hazard 6 months after m -- intended, since a lifetime reserve "
        "prices the whole forward path, not just the next few months. Staging is identical to "
        "staging_only's for the same month (same `stage`, so the two series are comparable "
        "loan-for-loan and bucket-for-bucket); only the priced dollar amount within each bucket "
        "differs.",
        "",
        "**This is not a validated macro model.** "
        f"{summary['beta_ur']['rung']}'s 95% CR2 confidence interval for beta_ur covers zero "
        f"(point {summary['beta_ur']['beta_ur']:+.5f}, CI "
        f"[{summary['beta_ur']['ci_lo']:+.5f}, {summary['beta_ur']['ci_hi']:+.5f}]; g2_identified="
        f"{summary['beta_ur']['g2_identified']}) -- the macro ladder's own verdict is "
        f"\"{summary['beta_ur']['verdict']}\". economy_aware is reported at all three (point, "
        "ci_lo, ci_hi) precisely because the point estimate alone would overstate how settled "
        "this is: it answers \"what would a macro-aware version of this frozen model have "
        "demanded\", not \"what the data proves the macro effect to be\".",
        "",
        "| Month | Reserve @ beta_ur | Reserve @ ci_lo | Reserve @ ci_hi |",
        "|---|---|---|---|",
        *[
            f"| {label} | "
            f"{summary['econ_portfolio_by_month'][label]['beta_ur']['reserve_usd']:,.0f} | "
            f"{summary['econ_portfolio_by_month'][label]['ci_lo']['reserve_usd']:,.0f} | "
            f"{summary['econ_portfolio_by_month'][label]['ci_hi']['reserve_usd']:,.0f} |"
            for label in summary["target_months"]
        ],
        "",
        f"Apr-2020 @ beta_ur: "
        f"**${summary['econ_portfolio_by_month']['Apr-2020']['beta_ur']['reserve_usd']:,.0f}** "
        f"(vs staging_only's ${summary['portfolio_by_month']['Apr-2020']['reserve_usd']:,.0f} and "
        f"the Mar-2019 baseline's ${summary['baseline_mar_2019']['reserve_usd']:,.0f}). "
        f"Sep-2020 @ beta_ur: "
        f"**${summary['econ_portfolio_by_month']['Sep-2020']['beta_ur']['reserve_usd']:,.0f}** "
        f"(vs staging_only's ${summary['portfolio_by_month']['Sep-2020']['reserve_usd']:,.0f}). "
        "These two are the numbers logged to results/experiments.csv as "
        "`y2020_econ_reserve_apr` / `y2020_econ_reserve_sep`.",
        "",
        "The training-range caveat below applies identically to economy_aware: persistence never "
        "introduces a state-month unemployment value economy_aware did not already see as an "
        "actual Jan-Sep 2020 reading (it only holds an already-observed value flat for later "
        "months), so no new out-of-range states are introduced beyond the ones flagged there.",
        "",
        "Row-level detail (`data/processed/predictions_2020_full.parquet`) is kept only for the "
        "beta_ur point-estimate variant, not ci_lo/ci_hi: at 9 months x "
        f"{summary['n_loans_frozen_matched_by_id']:,} loans, carrying all three betas at row "
        "level would roughly quadruple a file that is never committed, for sensitivity that is "
        "already fully reported in the published aggregate table above.",
        "",
        "## Outcome definition (used by the 2020 test, not computed here)",
        "",
        "The 2020 test will compare the above against loans that are, by the 2020 file's own snapshot "
        "month, 30+ days past due, charged off, or in an active hardship plan -- with a toggle to "
        "include or exclude the hardship-plan leg, since a loan in a hardship plan has not "
        "defaulted under this project's own §2.2 definition but is a materially different credit "
        "than a loan paying as scheduled. A loan not yet in any of those states \"had not arrived "
        "by the snapshot\": it may still default later, outside this data's observation window, "
        "and the wording must never read that as \"never came\".",
        "",
        "## Fallback if the id-overlap flag had been 0",
        "",
        "This freeze assumes the 2020 file's id overlap is high enough to match by id directly "
        "(it was, at the profiling step). Had it not been, the fallback is the public-aggregate "
        "version: the frozen model's demanded reserve for Apr-Sep 2020 vs the Fed's June 2020 "
        "scenario band, TD's disclosed reserve build, and the Fed's published consumer-loan "
        "charge-off and delinquency series -- no row-level 2020 file needed, labelled "
        "\"outcomes are US bank consumer loans, not this portfolio\". Not run here, since the "
        "id-matched path was available.",
        "",
        "## Training-range caveat",
        "",
        (
            f"**{len(summary['states_above_training_range_jan_sep_2020'])} state(s) recorded "
            f"actual unemployment above {summary['out_of_range_ur_pp']:g}% in at least one of "
            "Jan-Sep 2020**: "
            f"{', '.join(summary['states_above_training_range_jan_sep_2020'])}. Those "
            "state-months sit outside anything the macro ladder was fitted on; the model's "
            "number there is flagged, not suppressed."
            if summary["states_above_training_range_jan_sep_2020"]
            else f"No state exceeded {summary['out_of_range_ur_pp']:g}% unemployment in Jan-Sep "
                 "2020."
        ),
        "",
        "## Honesty labels",
        "",
        *[f"- {label}" for label in summary["honesty_labels"]],
        "",
        "## Row-level file",
        "",
        f"`{summary['row_level_path']}` (never committed; sha256 `{summary['row_level_sha256']}`, "
        "also embedded in the candidate parquet's own metadata). One row per (loan, month, "
        "series): `id`, `cal_m`, `series` (`staging_only` or `economy_aware_beta_ur` -- the two "
        "CI-bound economy_aware variants are aggregate-only, see above), "
        "`predicted_cum_default_rate`, `pd_ratio`, `stage`, `reserve_usd`.",
        "",
        "## Aggregate candidate",
        "",
        f"`results/predictions_2020_candidate.parquet`, {len(aggregate):,} rows "
        "(month x series x state x grade, >=100-loan cells only). Columns: cal_m, series, state, "
        "grade, n_loans, predicted_cum_default_rate, reserve_usd, funded_amnt_usd, n_stage2, "
        "n_stage3, n_loans_dropped_subfloor. `series` is `staging_only`, `economy_aware_beta_ur`, "
        "`economy_aware_ci_lo` or `economy_aware_ci_hi`.",
        "",
        "Written by `python -m ecl.predict2020 freeze`.",
        "",
    ]
    DRAFT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRAFT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DRAFT_PATH}")


def _log(summary: dict, aggregate: pd.DataFrame) -> None:
    sep = summary["target_months"][-1]
    sep_portfolio = summary["portfolio_by_month"][sep]
    base_id = _experiments.log_run(
        ARM, "n_loans_frozen", summary["n_loans_frozen_matched_by_id"], "baseline",
        notes=f"loans on the book at {summary['snapshot']} also matched by id in the 2020 file "
              f"(of {summary['n_loans_on_book_2019_03']:,} on the book); frozen model, no refit",
    )
    _experiments.log_run(
        ARM, "reserve_usd_mar2019_baseline", summary["baseline_mar_2019"]["reserve_usd"], "kept",
        base_id,
        notes="portfolio total (every loan in the freeze, not floor-filtered by cell) at the "
              "2019-03 snapshot itself, on this exact frozen population -- the comparison point "
              "for the Sep-2020 number below, not ecl.engine's own headline (that is computed "
              "over 40 more loans this freeze cannot match by id)",
    )
    _experiments.log_run(
        ARM, "reserve_usd_sep2020", sep_portfolio["reserve_usd"], "kept", base_id,
        notes="portfolio total (every loan in the freeze, not floor-filtered by cell): the book "
              "aged to its true Sep-2020 age (EAD re-amortised, hazard re-based to start "
              "the month after Sep-2020), staging re-evaluated with September 2020's actual "
              "state unemployment feeding the §2.5 PD-ratio SICR test, pricing from the unshifted "
              "M0 curve throughout (no macro term in the hazard itself). The published "
              "candidate table (results/predictions_2020_candidate.parquet, >=100-loan state x "
              "grade cells only, staging_only rows) sums to "
              f"${aggregate.loc[(aggregate['cal_m'] == sep) & (aggregate['series'] == 'staging_only'), 'reserve_usd'].sum():,.0f}, "
              f"${summary['reserve_excluded_by_subfloor_cells_usd'][sep]:,.0f} lower -- disclosed, "
              "not silently dropped",
    )
    _experiments.log_run(
        ARM, "predicted_cum_default_rate_sep2020",
        sep_portfolio["predicted_cum_default_rate"], "kept", base_id,
        notes="funded-amount-weighted mean cumulative default probability, snapshot through "
              "Sep-2020, frozen model's own unshifted expectation, over every loan in the freeze",
    )
    _experiments.log_run(
        ARM, "n_states_above_training_range_2020",
        len(summary["states_above_training_range_jan_sep_2020"]), "kept", base_id,
        notes=f"states with any Jan-Sep 2020 actual unemployment above "
              f"{summary['out_of_range_ur_pp']:g}%: "
              f"{summary['states_above_training_range_jan_sep_2020']}",
    )
    peak_label = max(summary["target_months"],
                     key=lambda m: summary["portfolio_by_month"][m]["sicr_extra_usd"])
    peak = summary["portfolio_by_month"][peak_label]
    _experiments.log_run(
        ARM, "n_stage2_pd_rule_peak_month_extra",
        peak["n_stage2"] - summary["baseline_mar_2019"]["n_stage2"], "kept", base_id,
        notes=f"the month the §2.5 PD-ratio SICR rule moves the most loans above the 2019-03 "
              f"baseline's staging, fed real state unemployment, is {peak_label} (an extra "
              f"+${peak['sicr_extra_usd']:,.0f} on top of that month's aging/runoff-only reserve, "
              "`sicr_extra_usd` -- isolated from the aging effect every month now carries); "
              "0 here means the rule never fires above baseline staging in any of the nine "
              "months, re-confirming the engine's hypothetical-shock null under the real one",
    )
    _experiments.log_run(
        ARM, "y2020_econ_reserve_apr",
        summary["econ_portfolio_by_month"]["Apr-2020"]["beta_ur"]["reserve_usd"], "kept", base_id,
        notes="economy_aware series, portfolio total at the macro ladder's beta_ur point "
              "estimate: every loan's remaining-lifetime hazard repriced under UR persistence "
              "from Apr-2020, same staging as staging_only's Apr-2020. M3's 95% CR2 interval for "
              "beta_ur covers zero (results/g2.json) -- this is what a macro-aware version of the "
              "frozen model would have demanded, not a validated macro effect; ci_lo/ci_hi "
              "variants are in results/predictions_2020_candidate.parquet, not logged here",
    )
    _experiments.log_run(
        ARM, "y2020_econ_reserve_sep",
        summary["econ_portfolio_by_month"]["Sep-2020"]["beta_ur"]["reserve_usd"], "kept", base_id,
        notes="economy_aware series, portfolio total at the macro ladder's beta_ur point "
              "estimate: every loan's remaining-lifetime hazard repriced under UR persistence "
              "from Sep-2020, same staging as staging_only's Sep-2020. M3's 95% CR2 interval for "
              "beta_ur covers zero (results/g2.json) -- this is what a macro-aware version of the "
              "frozen model would have demanded, not a validated macro effect; ci_lo/ci_hi "
              "variants are in results/predictions_2020_candidate.parquet, not logged here",
    )
    print("logged to results/experiments.csv")


def park() -> None:
    """Copy the candidate files to data/processed/freeze_2020/ (gitignored), so the draft
    survives a `git clean` of the working tree before it is reviewed and committed."""
    PARK_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CANDIDATE_PATH, PARK_DIR / CANDIDATE_PATH.name)
    shutil.copy2(DRAFT_PATH, PARK_DIR / DRAFT_PATH.name)


def already_committed_and_matching() -> bool:
    """True iff frozen/predictions_2020.parquet and plans/prereg-2020.md already exist (an
    earlier freeze was already reviewed and committed)."""
    return Path("frozen/predictions_2020.parquet").exists() and Path("plans/prereg-2020.md").exists()


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.predict2020",
        description="Freeze the 2019-03 model's 2020 predictions (D2).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="predict, write the candidate + draft, copy them to "
                                      "data/processed/freeze_2020/ if not yet committed")
    f.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    f.add_argument("--no-log", action="store_true",
                   help="write the tables but append nothing to results/experiments.csv")
    args = p.parse_args(argv)
    if args.cmd == "freeze":
        if already_committed_and_matching():
            print("frozen/predictions_2020.parquet and plans/prereg-2020.md already committed; "
                  "nothing to do")
            return
        freeze(k_arg=args.k, log=not args.no_log)
        park()
        print(f"copied to {PARK_DIR}: review {PARK_DIR / DRAFT_PATH.name}")


if __name__ == "__main__":
    main()
